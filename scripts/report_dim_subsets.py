"""
Split the eval_week5 base-vs-adapter results by eval subset, so the n=125
Easy/cheat-day skew (from the breakfast/dessert rebalance) doesn't flatter the
cuisine/complexity/vibe numbers.

The rebalance rows are tagged in prompt_eval_v2.csv (meal_verified contains
"meal-balance expansion"). This reports base vs adapter accuracy on:
  - FULL n=125 (current eval)
  - ORIGINAL 84 (the set stratified FOR these three dimensions)
  - NEW 41 (the breakfast/dessert additions, Easy/cheat-day-heavy)

Run (after scripts/eval_week5.py writes eval_outputs/week5_results.csv):
    uv run python scripts/report_dim_subsets.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

RESULTS = Path("eval_outputs/week5_results.csv")
EVAL = Path("data/prompt_eval_v2.csv")
DIMS = ["cuisine", "complexity", "vibe"]


def main() -> None:
    res = pd.read_csv(RESULTS)
    ev = pd.read_csv(EVAL, dtype={"id": str})
    is_new = ev["meal_verified"].astype(str).str.contains("meal-balance expansion", na=False)
    new_names = set(ev.loc[is_new, "name"])
    orig_names = set(ev.loc[~is_new, "name"])
    print(f"eval split: {len(orig_names)} original + {len(new_names)} new = {len(ev)}")

    def acc(variant: str, names: set[str], dim: str) -> float:
        sub = res[(res["variant"] == variant) & (res["name"].isin(names))]
        return sub[f"correct_{dim}"].mean() if len(sub) else float("nan")

    subsets = [("FULL (n=125)", set(ev["name"])),
               ("ORIGINAL 84 (stratified for these dims)", orig_names),
               ("NEW 41 (breakfast/dessert, Easy/cheat-skewed)", new_names)]

    for title, names in subsets:
        print("\n" + "=" * 66)
        print(title)
        print("=" * 66)
        print(f"{'dimension':<12}{'base':>10}{'adapter':>10}{'delta':>9}")
        for d in DIMS:
            b, a = acc("base", names, d), acc("adapter", names, d)
            print(f"{d:<12}{b:>10.0%}{a:>10.0%}{a-b:>+9.0%}")

    print("\nRead: the ORIGINAL-84 view is the honest cuisine/complexity/vibe")
    print("comparison — the NEW-41 rows are Easy/cheat-day by construction and")
    print("inflate the aggregate on those dims without the adapter changing.")


if __name__ == "__main__":
    main()
