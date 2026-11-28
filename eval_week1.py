"""
Week 1 — Evaluation Harness

Samples 20 diverse recipes from data/All_Recipe_Web_Scraping_Dataset_Labeled.csv,
runs the Week 1 classifier on each, writes the full results to
eval_outputs/week1_results.json, and prints a summary covering:

  - Vocabulary compliance (% of enum fields that land in the controlled lists)
  - Distribution checks (is complexity collapsing to "Easy"? is vibe collapsing?)
  - Out-of-vocabulary drift (which novel values did the model invent?)

Run with:  uv run python eval_week1.py
       or: uv run python main.py --eval

This is NOT a formal LLM-as-judge evaluation — that's deliberately deferred to
later weeks when sample sizes grow. At 20 samples you can eyeball the JSON
faster than building a judge pipeline.
"""

import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

from main import (
    CUISINE_VALUES,
    COMPLEXITY_VALUES,
    VIBE_VALUES,
    classify_recipe,
    validate_output,
)


# --- Configuration ------------------------------------------------------------
DATASET_PATH = Path("data/All_Recipe_Web_Scraping_Dataset_Labeled.csv")
RESULTS_PATH = Path("eval_outputs/week1_results.json")
SAMPLE_SIZE = 20
RANDOM_SEED = 42  # Fixed so evals are reproducible run-to-run.


def sample_diverse_recipes(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """
    Sample n recipes deliberately diverse across the existing time category
    (A-E). We can't stratify by cuisine (that's what we're trying to predict!)
    but stratifying by time category gives us a mix of quick/slow recipes,
    which usually correlates with a mix of complexity and cuisine too.
    """
    if "Category Code" not in df.columns:
        # Fallback: random sample
        return df.sample(n=n, random_state=RANDOM_SEED).reset_index(drop=True)

    # Aim for roughly equal counts across the 5 time categories.
    per_bucket = max(1, n // 5)
    parts = []
    for code in sorted(df["Category Code"].dropna().unique()):
        bucket = df[df["Category Code"] == code]
        if len(bucket) == 0:
            continue
        parts.append(bucket.sample(n=min(per_bucket, len(bucket)), random_state=RANDOM_SEED))
    sampled = pd.concat(parts, ignore_index=True)

    # If we ended up short (e.g. small buckets), top up with random picks.
    if len(sampled) < n:
        remaining = df.drop(sampled.index, errors="ignore")
        extra = remaining.sample(n=n - len(sampled), random_state=RANDOM_SEED)
        sampled = pd.concat([sampled, extra], ignore_index=True)

    return sampled.head(n).reset_index(drop=True)


def summarise(records: list[dict]) -> dict:
    """Compute the headline metrics from the per-recipe results."""
    n = len(records)
    cuisine_counts = Counter(r["output"].get("cuisine") for r in records)
    complexity_counts = Counter(r["output"].get("complexity") for r in records)
    vibe_counts = Counter(r["output"].get("vibe") for r in records)

    cuisine_in_vocab = sum(1 for r in records if r["validation"]["cuisine_in_vocab"])
    complexity_in_vocab = sum(1 for r in records if r["validation"]["complexity_in_vocab"])
    vibe_in_vocab = sum(1 for r in records if r["validation"]["vibe_in_vocab"])

    chef_note_present = sum(1 for r in records if r["validation"]["chef_note_present"])

    # Out-of-vocab values (so we can see what the model is drifting toward)
    ooo_cuisine = sorted({v for v in cuisine_counts if v not in CUISINE_VALUES and v is not None})
    ooo_complexity = sorted({v for v in complexity_counts if v not in COMPLEXITY_VALUES and v is not None})
    ooo_vibe = sorted({v for v in vibe_counts if v not in VIBE_VALUES and v is not None})

    return {
        "sample_size": n,
        "vocabulary_compliance_pct": {
            "cuisine": round(100 * cuisine_in_vocab / n, 1) if n else 0,
            "complexity": round(100 * complexity_in_vocab / n, 1) if n else 0,
            "vibe": round(100 * vibe_in_vocab / n, 1) if n else 0,
        },
        "chef_note_present_pct": round(100 * chef_note_present / n, 1) if n else 0,
        "distribution": {
            "cuisine": dict(cuisine_counts),
            "complexity": dict(complexity_counts),
            "vibe": dict(vibe_counts),
        },
        "out_of_vocabulary_values": {
            "cuisine": ooo_cuisine,
            "complexity": ooo_complexity,
            "vibe": ooo_vibe,
        },
    }


def print_summary(summary: dict) -> None:
    """Human-readable summary printed at the end of the eval run."""
    print()
    print("=" * 60)
    print(f"Evaluation Summary  (n = {summary['sample_size']})")
    print("=" * 60)

    print("\nVocabulary compliance (target: >=90%):")
    for field, pct in summary["vocabulary_compliance_pct"].items():
        marker = "OK" if pct >= 90 else "LOW"
        print(f"  [{marker}] {field:<12} {pct:>5.1f}%")

    print(f"\nchef_note present: {summary['chef_note_present_pct']:.1f}%")

    print("\nDistribution checks (watch for collapse to a single value):")
    for field in ("cuisine", "complexity", "vibe"):
        dist = summary["distribution"][field]
        items = sorted(dist.items(), key=lambda kv: -kv[1])
        print(f"  {field}:")
        for value, count in items:
            tag = "" if value in {*CUISINE_VALUES, *COMPLEXITY_VALUES, *VIBE_VALUES} else "  <-- out of vocab"
            print(f"    {count:>3}  {value}{tag}")

    ooo = summary["out_of_vocabulary_values"]
    if any(ooo.values()):
        print("\nOut-of-vocabulary drift detected:")
        for field, values in ooo.items():
            if values:
                print(f"  {field}: {values}")
    else:
        print("\nNo out-of-vocabulary drift.")


def run_evaluation() -> None:
    """Sample, classify, save, summarise."""
    if not DATASET_PATH.exists():
        print(f"ERROR: dataset not found at {DATASET_PATH}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading dataset from {DATASET_PATH}...")
    df = pd.read_csv(DATASET_PATH)
    print(f"  {len(df):,} recipes available.")

    sample = sample_diverse_recipes(df, SAMPLE_SIZE)
    print(f"Sampled {len(sample)} recipes (seed={RANDOM_SEED}).\n")

    records = []
    for i, row in sample.iterrows():
        recipe_name = str(row.get("Name", "")).strip()
        ingredients = str(row.get("Ingredients", "")).strip()
        if not recipe_name or not ingredients or ingredients == "nan":
            print(f"  [{i+1:>2}/{len(sample)}] skipping {recipe_name!r} (missing data)")
            continue

        print(f"  [{i+1:>2}/{len(sample)}] {recipe_name}")
        try:
            output = classify_recipe(recipe_name, ingredients)
            validation = validate_output(output)
            records.append({
                "input": {
                    "name": recipe_name,
                    "ingredients": ingredients,
                    "category_code": row.get("Category Code"),
                    "category_name": row.get("Category Name"),
                    "total_mins": row.get("total_mins"),
                },
                "output": output,
                "validation": validation,
            })
        except Exception as exc:
            print(f"        ERROR: {exc}")
            records.append({
                "input": {"name": recipe_name, "ingredients": ingredients},
                "output": {},
                "validation": {"error": str(exc)},
            })

    summary = summarise([r for r in records if "error" not in r["validation"]])

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_PATH.open("w", encoding="utf-8") as fp:
        json.dump({"summary": summary, "records": records}, fp, indent=2, ensure_ascii=False)
    print(f"\nResults written to {RESULTS_PATH}")

    print_summary(summary)


if __name__ == "__main__":
    run_evaluation()
