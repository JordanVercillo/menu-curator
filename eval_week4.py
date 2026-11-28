"""
Week 4 - Prompt variant evaluation (zero-shot vs static few-shot vs retrieval few-shot).

Runs three prompt variants over the 15 human-verified golden recipes in
data/prompt_eval.csv and grades each output PER DIMENSION against the gold_*
labels:

    v1  zero-shot               -> main.classify_recipe
    v2  static few-shot         -> main.classify_recipe_fewshot
    v3  retrieval few-shot      -> main.classify_recipe_with_retrieval

Output:
    - eval_outputs/week4_results.csv  (per recipe x variant x dimension)
    - a 3x3 per-dimension accuracy table (variants x dimensions), NO composite
    - the MAJORITY-CLASS BASELINE per dimension, so accuracy is interpreted
      against "always guess the most common label" (complexity and vibe are
      skewed ~67% toward Easy / cheat day in this eval set)
    - a short failure-mode summary

Run with:
    uv run python eval_week4.py
(Ollama running, gemma2:2b pulled, mpnet cached. The store must be seeded
 excluding the eval recipes: `uv run python -m retrieval.seed_store --num 60
 --reset --exclude-eval`.)
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import pandas as pd

from main import (
    classify_recipe,
    classify_recipe_fewshot,
    classify_recipe_with_retrieval,
)
from retrieval.vector_store import RecipeVectorStore

EVAL_PATH = Path("data/prompt_eval.csv")
RESULTS_PATH = Path("eval_outputs/week4_results.csv")
DIMENSIONS = ["cuisine", "complexity", "vibe"]
VARIANTS = ["v1_zeroshot", "v2_fewshot", "v3_retrieval"]


def _norm(s) -> str:
    """Normalize a label for comparison (case-insensitive, trimmed)."""
    return str(s or "").strip().lower()


def run_variant(variant: str, name: str, ingredients: str, store) -> dict:
    if variant == "v1_zeroshot":
        return classify_recipe(name, ingredients)
    if variant == "v2_fewshot":
        return classify_recipe_fewshot(name, ingredients)
    if variant == "v3_retrieval":
        out = classify_recipe_with_retrieval(name, ingredients, store=store)
        out.pop("_retrieved", None)
        return out
    raise ValueError(variant)


def majority_baseline(gold: pd.DataFrame) -> dict:
    """For each dimension, the accuracy of always guessing the most common gold label."""
    out = {}
    n = len(gold)
    for dim in DIMENSIONS:
        counts = Counter(_norm(v) for v in gold[f"gold_{dim}"])
        top_label, top_count = counts.most_common(1)[0]
        out[dim] = {"label": top_label, "acc": top_count / n if n else 0.0}
    return out


def run_evaluation() -> None:
    if not EVAL_PATH.exists():
        print(f"ERROR: {EVAL_PATH} not found. Build it first.", file=sys.stderr)
        sys.exit(1)

    gold = pd.read_csv(EVAL_PATH, dtype={"id": str})
    unverified = (~gold["verified"].astype(bool)).sum()
    if unverified:
        print(f"WARNING: {unverified} rows are not verified=True. The gold set "
              f"should be fully hand-verified before trusting accuracy.\n")

    print(f"Loaded {len(gold)} golden recipes.\n")

    store = RecipeVectorStore()
    print(f"Vector store holds {store.count()} recipes (eval set excluded).\n")

    records = []
    for variant in VARIANTS:
        print(f"--- Running {variant} ---")
        for _, row in gold.iterrows():
            name, ingredients = row["name"], row["ingredients"]
            try:
                pred = run_variant(variant, name, ingredients, store)
            except Exception as exc:
                print(f"    ERROR {name[:35]!r}: {exc}")
                pred = {}
            rec = {"variant": variant, "id": row["id"], "name": name}
            for dim in DIMENSIONS:
                p = _norm(pred.get(dim))
                g = _norm(row[f"gold_{dim}"])
                rec[f"pred_{dim}"] = pred.get(dim, "")
                rec[f"gold_{dim}"] = row[f"gold_{dim}"]
                rec[f"correct_{dim}"] = int(p == g)
            records.append(rec)
        print()

    res = pd.DataFrame(records)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(RESULTS_PATH, index=False, encoding="utf-8")
    print(f"Wrote {len(res)} rows to {RESULTS_PATH}\n")

    # --- 3x3 accuracy table ---
    base = majority_baseline(gold)
    n = len(gold)

    print("=" * 70)
    print(f"Per-dimension accuracy  (n={n})   [NO composite - dimensions are not equally objective]")
    print("=" * 70)
    header = f"{'variant':<16}" + "".join(f"{d:>16}" for d in DIMENSIONS)
    print("\n" + header)
    print("-" * len(header))
    for variant in VARIANTS:
        sub = res[res["variant"] == variant]
        row = f"{variant:<16}"
        for dim in DIMENSIONS:
            acc = sub[f"correct_{dim}"].mean()
            row += f"{acc:>15.0%} "
        print(row)

    # majority baseline row
    print("-" * len(header))
    base_row = f"{'majority base':<16}"
    for dim in DIMENSIONS:
        base_row += f"{base[dim]['acc']:>15.0%} "
    print(base_row)
    print("\nMajority-class label per dimension (the 'always guess this' baseline):")
    for dim in DIMENSIONS:
        print(f"  {dim:<12} -> '{base[dim]['label']}'  ({base[dim]['acc']:.0%})")
    print("\nA variant only demonstrates real skill on a dimension where it BEATS this baseline.")

    # --- failure-mode summary ---
    print("\n" + "=" * 70)
    print("Failure modes (cells where pred != gold)")
    print("=" * 70)
    for variant in VARIANTS:
        sub = res[res["variant"] == variant]
        print(f"\n{variant}:")
        for dim in DIMENSIONS:
            misses = sub[sub[f"correct_{dim}"] == 0]
            if len(misses) == 0:
                print(f"  {dim}: perfect")
                continue
            examples = ", ".join(
                f"{r['name'][:24]} ({_norm(r[f'pred_{dim}'])}!={_norm(r[f'gold_{dim}'])})"
                for _, r in misses.head(3).iterrows()
            )
            print(f"  {dim}: {len(misses)} miss(es) - {examples}")


if __name__ == "__main__":
    run_evaluation()
