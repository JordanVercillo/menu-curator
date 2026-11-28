"""
Week 8 — build the v4 fine-tune set: add meal_type as a native adapter target.

The v3 training set (data/finetune_recipe.jsonl, 96 ex) has no meal_type and is
~all mains, so the adapter can't learn breakfast/dessert/component. This:
  1. keeps the 96 verified examples but adds a teacher meal_type label + switches
     the user turn to the 5-field prompt (build_prompt(include_meal_type=True));
  2. ADDS ~26 breakfast/dessert/component examples (teacher-labeled all 4 dims +
     reasoning), leakage-guarded against the 125-recipe eval — so the adapter has
     something to learn breakfast from. This also re-matches the training
     distribution to the (now Easy/cheat-day-heavy) n=125 eval (eureka #30).

Output: data/finetune_recipe_v4.jsonl. Then: train_week5.py (pointed at it) ->
eval -> convert to GGUF -> serve.

Run: uv run python scripts/build_week8_v4_finetune.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import ollama
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from main import SYSTEM_PROMPT, build_prompt, MEAL_TYPE_VALUES  # noqa: E402

DATASET = Path("data/All_Recipe_Web_Scraping_Dataset_Labeled.csv")
V3 = Path("data/finetune_recipe.jsonl")
EVAL = Path("data/prompt_eval_v2.csv")
OUT = Path("data/finetune_recipe_v4.jsonl")
TEACHER = "gemma4:12b"

# New examples to teach the under-represented meal types. Over-selected; capped
# after labeling. Kept modest so complexity/vibe don't over-shift.
NEW_BREAKFAST = [
    "Fluffy Pancakes", "Belgian Waffles", "Classic French Toast", "Cheese Omelette",
    "Vegetable Frittata", "Baked Oatmeal", "Homemade Granola", "Breakfast Burrito",
    "Eggs Benedict", "Shakshuka", "Blueberry Muffins", "Avocado Toast",
    "Corned Beef Hash", "Breakfast Casserole",
]
NEW_DESSERT = [
    "Chocolate Chip Cookies", "Fudge Brownies", "Carrot Cake", "Apple Crisp",
    "Creme Brulee", "Tiramisu", "Bread Pudding", "Lemon Bars", "Vanilla Ice Cream",
    "Cheesecake",
]
NEW_COMPONENT = [
    "Basil Pesto", "Chimichurri Sauce", "Ranch Dressing", "Barbecue Sauce",
    "Guacamole", "Tzatziki Sauce",
]

TEACHER_PROMPT = """Classify this recipe for a menu app and briefly explain.

RECIPE: {name}
INGREDIENTS: {ings}

cuisine: one of American, Italian, Mexican, French, Chinese, Greek, Thai, Japanese, Korean, Portuguese, Indian, Middle Eastern, Filipino, Other
complexity: Easy | Intermediate | Advanced (by technique, not time)
vibe: healthy | cheat day | adventurous
meal_type: breakfast | main | dessert | component (component = a sauce/dip/condiment that is not a standalone meal)

Return JSON only: {{"reasoning": "one sentence", "cuisine": "...", "complexity": "...", "vibe": "...", "meal_type": "...", "chef_note": "1-2 sentences, everyday-luxury voice, no emoji"}}"""

MEAL_ONLY = """Recipe: {name}\nIngredients: {ings}\n\nWhich meal? Return JSON {{"meal_type": one of ["breakfast","main","dessert","component"]}}. component = a sauce/dip/condiment that is not a meal."""


def _ings_from_user(user_content: str) -> str:
    m = re.search(r"INGREDIENTS:\n(.*?)\n\nReturn", user_content, re.S)
    return (m.group(1).strip() if m else "")


def _norm_tokens(s: str) -> set[str]:
    stop = {"with", "easy", "best", "quick", "homemade", "classic", "recipe",
            "chef", "johns", "the", "and", "for", "style", "air", "fryer"}
    return {t for t in re.findall(r"[a-z]{4,}", str(s).lower()) if t not in stop}


def teacher_meal(name: str, ings: str) -> str:
    try:
        r = ollama.generate(model=TEACHER, format="json",
                            prompt=MEAL_ONLY.format(name=name, ings=ings[:500]),
                            options={"temperature": 0})
        mt = str(json.loads(r.response).get("meal_type", "")).strip().lower()
        return mt if mt in MEAL_TYPE_VALUES else "main"
    except Exception:
        return "main"


def teacher_full(name: str, ings: str) -> dict:
    r = ollama.generate(model=TEACHER, format="json",
                        prompt=TEACHER_PROMPT.format(name=name, ings=ings[:500]),
                        options={"temperature": 0})
    return json.loads(r.response)


def make_example(name, ings, reasoning, cuisine, complexity, vibe, meal_type, chef_note):
    """A training record in the v3 schema, but 5-field prompt + meal_type target."""
    user = build_prompt(name, ings, include_meal_type=True)
    target = {"reasoning": reasoning, "cuisine": cuisine, "complexity": complexity,
              "vibe": vibe, "meal_type": meal_type, "chef_note": chef_note}
    return {"messages": [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
        {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)},
    ], "_name": name, "_meal_type": meal_type}


def main():
    out_rows = []

    # 1. Relabel the existing 96 (keep their verified c/c/v + reasoning + chef_note).
    v3 = [json.loads(l) for l in V3.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"Relabeling {len(v3)} existing examples with meal_type...")
    for i, r in enumerate(v3):
        user = [m for m in r["messages"] if m["role"] == "user"][0]["content"]
        asst = json.loads([m for m in r["messages"] if m["role"] == "assistant"][0]["content"])
        name = r.get("_name", ""); ings = _ings_from_user(user)
        mt = teacher_meal(name, ings)
        out_rows.append(make_example(name, ings, asst.get("reasoning", ""),
                                     asst["cuisine"], asst["complexity"], asst["vibe"],
                                     mt, asst.get("chef_note", "")))
        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{len(v3)}")

    # 2. Add new breakfast/dessert/component examples (leakage-guarded).
    df = pd.read_csv(DATASET); df["id_int"] = df.index
    ev = pd.read_csv(EVAL, dtype={"id": str})
    ban_ids = {int(x) for x in ev["id"] if str(x).isdigit()}
    ban_tok = set().union(*[_norm_tokens(n) for n in list(ev["name"]) + [r.get("_name", "") for r in v3]])

    print("\nSelecting + labeling new breakfast/dessert/component examples...")
    added = {"breakfast": 0, "dessert": 0, "component": 0}
    for target_meal, patterns in [("breakfast", NEW_BREAKFAST), ("dessert", NEW_DESSERT),
                                   ("component", NEW_COMPONENT)]:
        for pat in patterns:
            m = df[df["Name"].str.contains(pat, case=False, na=False, regex=False)]
            m = m[~m["id_int"].isin(ban_ids)]
            m = m[m["Ingredients"].astype(str).str.strip().ne("")]
            m = m[~m["Name"].apply(lambda nm: _norm_tokens(nm).issubset(ban_tok) and bool(_norm_tokens(nm)))]
            if len(m) == 0:
                continue
            row = m.sort_values("Rating", ascending=False).iloc[0]
            name, ings = row["Name"], row["Ingredients"]
            try:
                t = teacher_full(name, ings)
            except Exception as e:
                print(f"  (skip {name[:30]}: {e})"); continue
            mt = str(t.get("meal_type", target_meal)).strip().lower()
            if mt not in MEAL_TYPE_VALUES:
                mt = target_meal
            out_rows.append(make_example(name, ings, t.get("reasoning", ""),
                                         t.get("cuisine", "Other"), t.get("complexity", "Easy"),
                                         t.get("vibe", "cheat day"), mt, t.get("chef_note", "")))
            added[mt] = added.get(mt, 0) + 1
            ban_ids.add(int(row["id_int"]))
            print(f"  [{mt:<9}] {name[:44]:<44} {t.get('cuisine','?')}/{t.get('complexity','?')}/{t.get('vibe','?')}")

    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows), encoding="utf-8")
    dist = pd.Series([r["_meal_type"] for r in out_rows]).value_counts().to_dict()
    print(f"\nWrote {len(out_rows)} examples -> {OUT}")
    print(f"meal_type distribution: {dist}")
    print(f"new examples added: {added}")


if __name__ == "__main__":
    main()
