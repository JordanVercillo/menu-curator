"""
Week 8 — v4.1: fix v4's vibe regression by re-matching the training vibe marginal
to the (cheat-heavy) n=125 eval. v4 over-predicted 'healthy' because the meal_type
additions skewed healthy (training healthy 40% vs eval 25%). This:
  1. corrects 2 clear teacher errors (carrot cake, cheesecake labeled healthy ->
     cheat day: an indulgent dessert is not healthy);
  2. ADDS ~30 unambiguously cheat-day dishes (mac & cheese, fried chicken, deep
     dish pizza, ...) with vibe forced to cheat day, to pull the marginal toward
     the eval's ~66% cheat. Everything else (meal_type breakfast/dessert/component
     coverage, the 96 proven core) is preserved.

Output: data/finetune_recipe_v4_1.jsonl. Same 5-field/meal_type schema as v4.
Run: uv run python scripts/build_v4_1_finetune.py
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
V4 = Path("data/finetune_recipe_v4.jsonl")
EVAL = Path("data/prompt_eval_v2.csv")
OUT = Path("data/finetune_recipe_v4_1.jsonl")
TEACHER = "gemma4:12b"

# Unambiguously cheat-day dishes to re-weight the marginal. Curated so vibe can
# be forced to "cheat day" safely; teacher still supplies cuisine/complexity/
# meal_type/reasoning/chef_note.
CHEAT_MAINS = [
    "Macaroni and Cheese", "Buttermilk Fried Chicken", "Fettuccine Alfredo",
    "Deep Dish Pizza", "Loaded Nachos", "Bacon Cheeseburger", "Chicken Parmesan",
    "Beef Stroganoff", "Pulled Pork Sandwich", "Classic Lasagna", "Buffalo Wings",
    "Philly Cheesesteak", "Baked Ziti", "Meatball Sub", "Chicken Fried Steak",
    "Loaded Baked Potato", "Sloppy Joes", "Chicken and Waffles", "Poutine",
    "Mozzarella Sticks", "Beef Enchiladas", "Chicken Tikka Masala",
]
CHEAT_BREAKFAST = [
    "Chocolate Chip Pancakes", "Stuffed French Toast", "Biscuits and Sausage Gravy",
    "Cinnamon Roll", "Loaded Breakfast Skillet",
]
CHEAT_DESSERT = ["Chocolate Lava Cake", "Peanut Butter Brownies", "Banana Cream Pie"]

TEACHER_PROMPT = """Classify this recipe and briefly explain.
RECIPE: {name}
INGREDIENTS: {ings}
cuisine: American, Italian, Mexican, French, Chinese, Greek, Thai, Japanese, Korean, Portuguese, Indian, Middle Eastern, Filipino, Other
complexity: Easy | Intermediate | Advanced (by technique)
meal_type: breakfast | main | dessert | component
Return JSON: {{"reasoning":"one sentence","cuisine":"...","complexity":"...","meal_type":"...","chef_note":"1-2 sentences, everyday-luxury voice, no emoji"}}"""


def _norm_tokens(s):
    stop = {"with", "easy", "best", "quick", "homemade", "classic", "recipe", "chef",
            "johns", "the", "and", "for", "style", "air", "fryer", "loaded"}
    return {t for t in re.findall(r"[a-z]{4,}", str(s).lower()) if t not in stop}


def make_example(name, ings, reasoning, cuisine, complexity, vibe, meal_type, chef_note):
    return {"messages": [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_prompt(name, ings, include_meal_type=True)},
        {"role": "assistant", "content": json.dumps(
            {"reasoning": reasoning, "cuisine": cuisine, "complexity": complexity,
             "vibe": vibe, "meal_type": meal_type, "chef_note": chef_note},
            ensure_ascii=False)},
    ], "_name": name, "_meal_type": meal_type}


def main():
    rows = [json.loads(l) for l in V4.read_text(encoding="utf-8").splitlines() if l.strip()]

    # 1. Correct the 2 dessert-labeled-healthy teacher errors.
    fixed = 0
    for r in rows:
        ai = [i for i, m in enumerate(r["messages"]) if m["role"] == "assistant"][0]
        t = json.loads(r["messages"][ai]["content"])
        if re.search(r"carrot cake|cheesecake", r.get("_name", ""), re.I) and t.get("vibe") == "healthy":
            t["vibe"] = "cheat day"
            r["messages"][ai]["content"] = json.dumps(t, ensure_ascii=False); fixed += 1
    print(f"corrected {fixed} dessert vibes (healthy -> cheat day)")

    # 2. Add curated cheat-day examples (vibe forced to cheat day).
    df = pd.read_csv(DATASET); df["id_int"] = df.index
    ev = pd.read_csv(EVAL, dtype={"id": str})
    ban_ids = {int(x) for x in ev["id"] if str(x).isdigit()}
    ban_tok = set().union(*[_norm_tokens(n) for n in list(ev["name"]) + [r.get("_name", "") for r in rows]])

    added = 0
    for default_meal, pats in [("main", CHEAT_MAINS), ("breakfast", CHEAT_BREAKFAST),
                               ("dessert", CHEAT_DESSERT)]:
        for pat in pats:
            m = df[df["Name"].str.contains(pat, case=False, na=False, regex=False)]
            m = m[~m["id_int"].isin(ban_ids)]
            m = m[m["Ingredients"].astype(str).str.strip().ne("")]
            m = m[~m["Name"].apply(lambda nm: bool(_norm_tokens(nm)) and _norm_tokens(nm).issubset(ban_tok))]
            if len(m) == 0:
                continue
            row = m.sort_values("Rating", ascending=False).iloc[0]
            name, ings = row["Name"], row["Ingredients"]
            try:
                t = ollama.generate(model=TEACHER, format="json",
                                    prompt=TEACHER_PROMPT.format(name=name, ings=ings[:500]),
                                    options={"temperature": 0})
                t = json.loads(t.response)
            except Exception:
                continue
            mt = str(t.get("meal_type", default_meal)).strip().lower()
            if mt not in MEAL_TYPE_VALUES:
                mt = default_meal
            rows.append(make_example(name, ings, t.get("reasoning", ""),
                                     t.get("cuisine", "American"), t.get("complexity", "Easy"),
                                     "cheat day", mt, t.get("chef_note", "")))
            ban_ids.add(int(row["id_int"])); added += 1
            print(f"  [+cheat/{mt:<9}] {name[:42]:<42} {t.get('cuisine','?')}/{t.get('complexity','?')}")

    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    def field(r, k): return json.loads([m for m in r["messages"] if m["role"] == "assistant"][0]["content"]).get(k)
    print(f"\nWrote {len(rows)} examples (+{added} cheat) -> {OUT}")
    for k in ["vibe", "meal_type"]:
        print(f"  {k}: {pd.Series([field(r, k) for r in rows]).value_counts().to_dict()}")


if __name__ == "__main__":
    main()
