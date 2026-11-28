"""
Tier 2 meal_type — step 2: does adding the field change anything, and is it right?

Runs BASE gemma2:2b (Ollama — the APP's operational path, deliberately not the
HF adapter pipeline, whose measured numbers never see this field) over the
84-recipe gold set TWICE:

  A) the measured 4-field prompt (cuisine/complexity/vibe/chef_note)
  B) the app's 5-field prompt (+ meal_type)

and reports:
  1. per-dimension accuracy under A vs B  -> "remaining the same" (accuracy)
  2. per-recipe agreement rate A vs B     -> "remaining the same" (stability)
  3. meal_type accuracy vs gold_meal_type -> "adds value" (needs the verified
     gold column; skipped with a notice if it doesn't exist yet)

Run: uv run python scripts/eval_meal_type.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import ollama
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from main import SYSTEM_PROMPT, build_prompt  # noqa: E402

EVAL = Path("data/prompt_eval_v2.csv")
MODEL = "gemma2:2b"
DIMS = ["cuisine", "complexity", "vibe"]


def _norm(s) -> str:
    return str(s or "").strip().lower()


def classify(name: str, ingredients: str, include_meal_type: bool) -> dict:
    r = ollama.generate(
        model=MODEL, format="json", system=SYSTEM_PROMPT,
        prompt=build_prompt(name, ingredients, include_meal_type=include_meal_type),
        options={"temperature": 0},
    )
    try:
        return json.loads(r.response)
    except json.JSONDecodeError:
        return {}


def main() -> None:
    gold = pd.read_csv(EVAL, dtype={"id": str})
    has_gold_meal = "gold_meal_type" in gold.columns
    print(f"A/B eval on {len(gold)} recipes  (A = 4-field measured shape, B = +meal_type)")
    if not has_gold_meal:
        print("NOTE: gold_meal_type not present yet — meal accuracy will be skipped.\n")

    recs = []
    for i, row in gold.iterrows():
        a = classify(row["name"], row["ingredients"], include_meal_type=False)
        b = classify(row["name"], row["ingredients"], include_meal_type=True)
        rec = {"name": row["name"]}
        for d in DIMS:
            rec[f"a_{d}"], rec[f"b_{d}"] = a.get(d, ""), b.get(d, "")
            rec[f"gold_{d}"] = row[f"gold_{d}"]
        rec["b_meal_type"] = b.get("meal_type", "")
        if has_gold_meal:
            rec["gold_meal_type"] = row["gold_meal_type"]
        recs.append(rec)
        print(f"  [{i+1:>2}/{len(gold)}] {row['name'][:40]:<40} "
              f"A={_norm(a.get('cuisine'))[:10]}/{_norm(a.get('complexity'))[:3]}/{_norm(a.get('vibe'))[:4]}  "
              f"B=+{_norm(b.get('meal_type')) or '???'}")

    df = pd.DataFrame(recs)
    Path("eval_outputs").mkdir(exist_ok=True)
    df.to_csv("eval_outputs/meal_type_results.csv", index=False, encoding="utf-8")

    print("\n" + "=" * 72)
    print("1) 'Remaining the same' — per-dimension accuracy, 4-field vs 5-field")
    print("=" * 72)
    print(f"{'dimension':<12}{'A (4-field)':>14}{'B (5-field)':>14}{'delta':>9}{'A==B agree':>13}")
    for d in DIMS:
        acc_a = (df[f"a_{d}"].map(_norm) == df[f"gold_{d}"].map(_norm)).mean()
        acc_b = (df[f"b_{d}"].map(_norm) == df[f"gold_{d}"].map(_norm)).mean()
        agree = (df[f"a_{d}"].map(_norm) == df[f"b_{d}"].map(_norm)).mean()
        print(f"{d:<12}{acc_a:>14.0%}{acc_b:>14.0%}{acc_b-acc_a:>+9.0%}{agree:>13.0%}")

    if has_gold_meal:
        print("\n" + "=" * 72)
        print("2) 'Adds value' — meal_type accuracy (B run) vs verified gold")
        print("=" * 72)
        ok = (df["b_meal_type"].map(_norm) == df["gold_meal_type"].map(_norm))
        # Majority baseline, computed from THIS gold set (project convention:
        # never report an accuracy without the baseline it must beat).
        gold_dist = df["gold_meal_type"].map(_norm).value_counts()
        majority = gold_dist.max() / len(df)
        verdict = "beats majority" if ok.mean() > majority else "AT/BELOW majority"
        print(f"meal_type accuracy: {ok.mean():.0%}  ({ok.sum()}/{len(df)})   "
              f"[majority baseline {majority:.0%} -> {verdict}]")
        print("gold distribution:", gold_dist.to_dict())
        # Per-class accuracy — where the honest signal lives (breakfast is weak).
        print("per-class accuracy:")
        for cls in sorted(gold_dist.index):
            sub = df[df["gold_meal_type"].map(_norm) == cls]
            acc = (sub["b_meal_type"].map(_norm) == cls).mean()
            print(f"  {cls:<10} {acc:.0%}  (n={len(sub)})")
        misses = df[~ok]
        if len(misses):
            print("\nMisses:")
            for _, m in misses.iterrows():
                print(f"  {m['name'][:44]:<44} pred={_norm(m['b_meal_type']) or '???':<10} gold={_norm(m['gold_meal_type'])}")

    print("\nSaved eval_outputs/meal_type_results.csv")


if __name__ == "__main__":
    main()
