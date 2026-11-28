"""
Week 3 — Seed the recipe vector store with labeled examples.

Samples N recipes from the dataset, labels each by running the EXISTING
zero-shot classifier (main.classify_recipe), and adds them to the vector
store with their labels in metadata.

NOTE on bootstrapping: the seed labels come from the zero-shot classifier
itself, so the few-shot examples are only as good as zero-shot's accuracy.
This is an accepted Week 3 limitation - the point this week is the
retrieval PIPELINE, not perfect labels. Week 4 (prompt tuning) and Week 5
(fine-tuning) are where label quality gets addressed. A future improvement
is to seed from a small hand-verified gold set instead.

Run with:
    uv run python -m retrieval.seed_store --num 50
    uv run python -m retrieval.seed_store --num 50 --reset
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

# Import from the project root (main.py lives there)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from main import classify_recipe  # noqa: E402
from retrieval.vector_store import RecipeVectorStore  # noqa: E402


DATASET_PATH = Path("data/All_Recipe_Web_Scraping_Dataset_Labeled.csv")


def seed(num: int, reset: bool, seed_random: int = 7, exclude_ids: set[str] | None = None) -> None:
    if not DATASET_PATH.exists():
        print(f"ERROR: dataset not found at {DATASET_PATH}", file=sys.stderr)
        sys.exit(1)

    exclude_ids = exclude_ids or set()

    store = RecipeVectorStore()
    if reset:
        print("Resetting collection...")
        store.reset()

    print(f"Loading dataset...")
    df = pd.read_csv(DATASET_PATH)

    # Drop rows with empty ingredients - they can't be embedded meaningfully
    df = df[df["Ingredients"].astype(str).str.strip().ne("")]
    df = df[df["Ingredients"].astype(str).str.lower().ne("nan")]

    # LEAKAGE GUARD: never seed recipes that are in the golden eval set.
    # The dataframe index is the stable id used by the store.
    if exclude_ids:
        before = len(df)
        df = df[~df.index.astype(str).isin(exclude_ids)]
        print(f"Leakage guard: excluded {before - len(df)} eval recipe(s) from the seed pool.")

    sample = df.sample(n=min(num, len(df)), random_state=seed_random).reset_index()
    print(f"Sampled {len(sample)} recipes. Labeling with zero-shot classifier...\n")

    labeled = []
    for i, row in sample.iterrows():
        name = str(row["Name"]).strip()
        ingredients = str(row["Ingredients"]).strip()
        rid = str(row["index"])  # original dataframe index, stable id

        try:
            labels = classify_recipe(name, ingredients)
        except Exception as exc:
            print(f"  [{i+1:>3}/{len(sample)}] SKIP {name!r}: {exc}")
            continue

        labeled.append({
            "id": rid,
            "name": name,
            "ingredients": ingredients,
            "cuisine": labels.get("cuisine", ""),
            "complexity": labels.get("complexity", ""),
            "vibe": labels.get("vibe", ""),
        })
        print(f"  [{i+1:>3}/{len(sample)}] {name[:45]:<45} "
              f"-> {labels.get('cuisine','?')}/{labels.get('complexity','?')}/{labels.get('vibe','?')}")

    added = store.add(labeled)
    print(f"\nAdded {added} new recipes. Collection now holds {store.count()} documents.")


def main():
    parser = argparse.ArgumentParser(description="Seed the recipe vector store")
    parser.add_argument("--num", type=int, default=50, help="How many recipes to seed (default 50)")
    parser.add_argument("--reset", action="store_true", help="Wipe the collection before seeding")
    parser.add_argument(
        "--exclude-eval",
        action="store_true",
        help="Exclude ids found in data/prompt_eval.csv (Week 4 leakage guard)",
    )
    args = parser.parse_args()

    exclude_ids = set()
    if args.exclude_eval:
        import pandas as _pd
        eval_path = Path("data/prompt_eval.csv")
        if eval_path.exists():
            exclude_ids = set(_pd.read_csv(eval_path, dtype={"id": str})["id"].astype(str))
            print(f"Will exclude {len(exclude_ids)} eval ids from data/prompt_eval.csv")
        else:
            print("WARNING: --exclude-eval set but data/prompt_eval.csv not found")

    seed(args.num, args.reset, exclude_ids=exclude_ids)


if __name__ == "__main__":
    main()
