"""
Tier 2 meal_type — step 1: teacher-propose labels for the 84-recipe gold set.

Follows the Week 5 v2 convention: the teacher (gemma4:12b) PROPOSES a label +
one-line rationale per recipe; the human-verify pass (Jordan) confirms or
corrects before anything becomes gold (the teacher's proposals are hypotheses,
not truth — eureka #25/#29). Writes teacher_meal_type + teacher_meal_reason
columns into data/prompt_eval_v2.csv in place (additive columns only — the
existing gold_* columns and every downstream eval are untouched).

Run: uv run python scripts/build_meal_type_gold.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import ollama
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from main import MEAL_TYPE_VALUES  # noqa: E402  (breakfast / main / dessert)

EVAL = Path("data/prompt_eval_v2.csv")
TEACHER = "gemma4:12b"

PROMPT = """You are labeling recipes for a menu-curation system.

RECIPE: {name}
INGREDIENTS: {ingredients}

Classify the meal type. Vocabulary (pick EXACTLY one):
- "breakfast" = morning food (pancakes, omelettes, oatmeal, smoothies, breakfast muffins).
- "main" = a lunch or dinner dish (mains, hearty salads, soups, sandwiches, sides served at dinner).
- "dessert" = sweets and baked treats (cookies, cakes, pies, pastries, ice cream).

Return JSON only: {{"meal_type": "...", "reason": "one short sentence"}}"""


def main() -> None:
    df = pd.read_csv(EVAL, dtype={"id": str})
    print(f"Proposing meal_type for {len(df)} gold recipes with {TEACHER}...")

    types, reasons = [], []
    for i, row in df.iterrows():
        try:
            r = ollama.generate(
                model=TEACHER, format="json",
                prompt=PROMPT.format(name=row["name"], ingredients=str(row["ingredients"])[:600]),
                options={"temperature": 0},
            )
            d = json.loads(r.response)
            mt = str(d.get("meal_type", "")).strip().lower()
            if mt not in MEAL_TYPE_VALUES:
                mt, reason = "", f"OUT_OF_VOCAB: {d.get('meal_type')!r}"
            else:
                reason = str(d.get("reason", ""))[:160]
        except Exception as e:
            mt, reason = "", f"ERR: {e}"
        types.append(mt)
        reasons.append(reason)
        print(f"  [{i+1:>2}/{len(df)}] {row['name'][:44]:<44} -> {mt or '???'}")

    df["teacher_meal_type"] = types
    df["teacher_meal_reason"] = reasons
    df.to_csv(EVAL, index=False, encoding="utf-8")

    print("\nDistribution:", pd.Series(types).value_counts().to_dict())
    print(f"Wrote teacher_meal_type + teacher_meal_reason into {EVAL} (additive; gold_* untouched).")
    print("NEXT: human-verify, then write gold_meal_type.")


if __name__ == "__main__":
    main()
