"""
Meal-balance expansion — add breakfast + dessert recipes to the gold eval so
meal_type is measurable (was breakfast 2 / dessert 8). Jordan chose to expand
the single 84-set to ~120 (accepting that cuisine/complexity/vibe must be
re-measured and will skew Easy/cheat-day, and that all prior numbers become
non-comparable to the new n).

Same convention as build_week5v2_eval.py: stratified name-pattern selection,
teacher-propose ALL FOUR dimensions (cuisine/complexity/vibe/meal_type) with
gemma4:12b, then HUMAN-VERIFY. Leakage guard checks BOTH the existing eval ids
AND overlap with the training set names (eureka #27) so we don't test on a
recipe the adapter trained on.

Writes candidates + teacher labels to data/_mealbalance_staging.csv (verified=
False). A separate merge step verifies and appends to prompt_eval_v2.csv.

Run: uv run python scripts/build_mealbalance_eval.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import ollama
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from main import SYSTEM_PROMPT, build_prompt  # noqa: E402

DATASET = Path("data/All_Recipe_Web_Scraping_Dataset_Labeled.csv")
EVAL = Path("data/prompt_eval_v2.csv")
TRAIN = Path("data/finetune_recipe.jsonl")
OUT = Path("data/_mealbalance_staging.csv")
TEACHER = "gemma4:12b"

# Over-selected on purpose: some breakfast patterns will teacher-label "main"
# (quiche, egg bakes), so we cast wide to guarantee >=20 breakfast AND >=20
# dessert survive the verify pass. Each entry: (pattern, why/intended cell).
BREAKFAST = [
    ("Buttermilk Pancakes|Fluffy Pancakes", "breakfast; American; cheat"),
    ("Belgian Waffle|Classic Waffle", "breakfast; American; cheat"),
    ("French Toast", "breakfast; American; cheat"),
    ("Cheese Omelette|Western Omelette|Denver Omelette", "breakfast; American; Intermediate"),
    ("Vegetable Frittata|Spinach Frittata", "breakfast; Italian-ish; healthy"),
    ("Overnight Oats|Steel Cut Oatmeal|Baked Oatmeal", "breakfast; healthy"),
    ("Homemade Granola|Granola", "breakfast; healthy"),
    ("Blueberry Muffins|Banana Muffins", "breakfast; American; cheat"),
    ("Breakfast Burrito", "breakfast; Mexican; cheat"),
    ("Breakfast Sandwich|Egg Sandwich", "breakfast; American; cheat"),
    ("Eggs Benedict", "breakfast; French; Advanced (hollandaise)"),
    ("Chilaquiles", "breakfast; Mexican; adventurous-ish"),
    ("Congee|Rice Porridge", "breakfast; Chinese; healthy"),
    ("Shakshuka", "breakfast; Middle Eastern; healthy"),  # id-excluded; picks next
    ("Dutch Baby|German Pancake", "breakfast; German->Other; Intermediate"),
    ("Crepes|Breakfast Crepe", "breakfast; French; Intermediate"),
    ("Hash Browns|Home Fries", "breakfast; American; cheat"),
    ("Breakfast Casserole|Egg Casserole|Strata", "breakfast; American; cheat"),
    ("Smoothie Bowl|Acai Bowl", "breakfast; healthy"),
    ("Cinnamon Rolls", "breakfast; American; cheat"),
    ("Avocado Toast", "breakfast; healthy"),
    ("Breakfast Quesadilla|Egg Quesadilla", "breakfast; Mexican; cheat"),
    ("Scotch Eggs", "breakfast; British->Other; Intermediate; adventurous"),
    ("Shrimp and Grits", "breakfast; American; Intermediate"),
    ("Huevos Rancheros", "breakfast; Mexican; healthy-ish"),
    ("Breakfast Hash|Corned Beef Hash", "breakfast; American; cheat"),
]

DESSERT = [
    ("Chocolate Chip Cookies", "dessert; American; Easy; cheat"),
    ("Snickerdoodle", "dessert; American; Easy; cheat"),
    ("Fudge Brownies|Chewy Brownies", "dessert; American; Easy; cheat"),
    ("Carrot Cake", "dessert; American; Intermediate; cheat"),
    ("Red Velvet Cake", "dessert; American; Intermediate; cheat"),
    ("Apple Pie", "dessert; American; Intermediate; cheat"),
    ("Pumpkin Pie", "dessert; American; Easy; cheat"),
    ("Tiramisu", "dessert; Italian; Intermediate; cheat"),
    ("Creme Brulee|Crème Brûlée", "dessert; French; Advanced; cheat"),
    ("French Macarons|Macaron", "dessert; French; Advanced; cheat"),
    ("Panna Cotta", "dessert; Italian; Intermediate; cheat"),
    ("Homemade Ice Cream|Vanilla Ice Cream", "dessert; American; Easy; cheat"),
    ("Peach Cobbler|Berry Cobbler", "dessert; American; Easy; cheat"),
    ("Bread Pudding", "dessert; American; Easy; cheat"),
    ("Churros", "dessert; Mexican; Intermediate; cheat"),
    ("Flan|Caramel Flan", "dessert; Mexican; Intermediate; cheat"),
    ("Mochi|Mochi Ice Cream", "dessert; Japanese; adventurous"),
    ("Gulab Jamun", "dessert; Indian; adventurous"),
]


def _norm_name(s: str) -> set[str]:
    """Distinctive tokens (4+ chars) from a dish name, for leakage matching."""
    toks = re.findall(r"[a-z]{4,}", str(s).lower())
    stop = {"with", "easy", "best", "quick", "homemade", "style", "classic",
            "recipe", "chef", "johns", "instant", "slow", "cooker", "baked",
            "fried", "grilled", "roasted", "sauce", "made"}
    return {t for t in toks if t not in stop}


def train_tokens() -> set[str]:
    toks: set[str] = set()
    if TRAIN.exists():
        for line in TRAIN.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            # dish name may live in a few shapes; scan the whole record text
            toks |= _norm_name(json.dumps(obj))
    return toks


def teacher_label(name: str, ingredients: str) -> dict:
    prompt = build_prompt(name, ingredients, include_meal_type=True)
    resp = ollama.generate(model=TEACHER, prompt=prompt, system=SYSTEM_PROMPT, format="json")
    return json.loads(resp.response)


def pick(df, patterns, exclude_ids, train_tok, per=1):
    rows, used = [], set(exclude_ids)
    for pattern, why in patterns:
        m = df[df["Name"].str.contains(pattern, case=False, na=False, regex=True)]
        m = m[m["Ingredients"].astype(str).str.strip().ne("")]
        m = m[~m["id_int"].isin(used)]
        # leakage: skip names whose distinctive tokens overlap the training set
        m = m[~m["Name"].apply(lambda nm: bool(_norm_name(nm) & train_tok) and
                               len(_norm_name(nm)) > 0 and
                               _norm_name(nm).issubset(train_tok))]
        if len(m) == 0:
            print(f"  (no match: {pattern})")
            continue
        r = m.sort_values("Rating", ascending=False).iloc[0]
        used.add(int(r["id_int"]))
        rows.append({"id": str(int(r["id_int"])), "name": r["Name"],
                     "ingredients": r["Ingredients"], "why": why})
        print(f"  [{int(r['id_int']):>6}] {str(r['Name'])[:46]:<46} | {why}")
    return rows


def main():
    df = pd.read_csv(DATASET)
    df["id_int"] = df.index
    ev = pd.read_csv(EVAL, dtype={"id": str})
    exclude = {int(x) for x in ev["id"].tolist() if str(x).isdigit()}
    train_tok = train_tokens()
    print(f"Dataset {len(df):,} rows. Excluding {len(exclude)} eval ids + "
          f"{len(train_tok)} training tokens.\n")

    print("BREAKFAST candidates:")
    bk = pick(df, BREAKFAST, exclude, train_tok)
    print("\nDESSERT candidates:")
    ds = pick(df, DESSERT, exclude, train_tok)
    sel = bk + ds
    print(f"\nSelected {len(bk)} breakfast + {len(ds)} dessert = {len(sel)}. "
          f"Teacher-labeling all 4 dims with {TEACHER}...\n")

    recs = []
    for i, row in enumerate(sel):
        try:
            t = teacher_label(row["name"], row["ingredients"])
        except Exception as exc:
            print(f"  [{i+1:>2}/{len(sel)}] ERR {row['name'][:34]!r}: {exc}")
            t = {}
        tc, tx, tv = t.get("cuisine", ""), t.get("complexity", ""), t.get("vibe", "")
        tm = str(t.get("meal_type", "")).strip().lower()
        print(f"  [{i+1:>2}/{len(sel)}] {row['name'][:38]:<38} -> {tc}/{tx}/{tv}/{tm}")
        recs.append({
            "id": row["id"], "name": row["name"], "ingredients": row["ingredients"],
            "why_selected": row["why"],
            "teacher_cuisine": tc, "teacher_complexity": tx, "teacher_vibe": tv,
            "gold_cuisine": tc, "gold_complexity": tx, "gold_vibe": tv,
            "verified": False, "notes": "",
            "teacher_meal_type": tm, "teacher_meal_reason": str(t.get("meal_reason", "")),
            "gold_meal_type": tm,
            "meal_verified": "",
        })

    out = pd.DataFrame(recs)
    out.to_csv(OUT, index=False, encoding="utf-8")
    print(f"\nWrote {len(out)} staged candidates to {OUT}.")
    print("teacher meal_type:", out["teacher_meal_type"].value_counts().to_dict())
    print("teacher complexity:", out["teacher_complexity"].value_counts().to_dict())
    print("teacher vibe:", out["teacher_vibe"].value_counts().to_dict())
    print("\nNEXT: review + verify, then merge into prompt_eval_v2.csv.")


if __name__ == "__main__":
    main()
