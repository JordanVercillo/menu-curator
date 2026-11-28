"""
Week 7 — receipt-extraction evaluation (precision / recall).

Runs vision.extract_ingredients_from_image on every receipt that has a
hand-verified ground-truth list, and scores the extracted SET against it:

  Precision = of the items extracted, how many are real (measures hallucination)
  Recall    = of the real items, how many were found (measures over-filtering)

Matching is NORMALIZED token overlap (reusing curator.normalize_ingredient +
ingredient_matches), so "vanilla greek yogurt" counts against gold "greek
yogurt" — surface wording differences don't punish a correct extraction. For a
recommender, precision matters slightly more (an invented item -> a recipe the
user can't make; a missed item -> just fewer options).

Run: uv run python scripts/eval_extraction.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from curator import ingredient_matches, normalize_ingredient  # noqa: E402
from vision import ExtractionError, extract_ingredients_from_image  # noqa: E402

RECEIPTS = Path("data/sample_receipts")
GROUND_TRUTH = RECEIPTS / "ground_truth.json"


def _matched(items: list[str], against: list[str]) -> int:
    """How many normalized `items` are covered by any of `against`."""
    against_norm = [normalize_ingredient(a) for a in against]
    n = 0
    for it in items:
        ni = normalize_ingredient(it)
        if ni and ingredient_matches(ni, against_norm):
            n += 1
    return n


def main() -> None:
    gold = json.loads(GROUND_TRUTH.read_text(encoding="utf-8"))
    gold = {k: v for k, v in gold.items() if not k.startswith("_")}
    print(f"Evaluating extraction on {len(gold)} receipts ({RECEIPTS}).\n")

    rows, failures = [], []
    for fname, truth in gold.items():
        img = RECEIPTS / fname
        if not img.exists():
            print(f"  [SKIP] {fname} (image not found)")
            continue
        try:
            pred = extract_ingredients_from_image(img.read_bytes())
        except ExtractionError as e:
            print(f"  [FAIL] {fname[:34]:<34} extraction error: {e}")
            failures.append(fname)
            continue

        tp_p = _matched(pred, truth)          # extracted items that are real
        tp_r = _matched(truth, pred)          # real items that were found
        precision = tp_p / len(pred) if pred else 0.0
        recall = tp_r / len(truth) if truth else 0.0
        rows.append({"file": fname, "n_pred": len(pred), "n_gold": len(truth),
                     "precision": precision, "recall": recall, "pred": pred})
        print(f"  {fname[:32]:<32} P={precision:>4.0%} R={recall:>4.0%} "
              f"(pred {len(pred):>2} / gold {len(truth):>2})")

    if not rows:
        print("\nNo receipts scored (missing images?).")
        return

    n = len(rows)
    macro_p = sum(r["precision"] for r in rows) / n
    macro_r = sum(r["recall"] for r in rows) / n
    print("\n" + "=" * 60)
    print(f"Aggregate over {n} receipts   (precision weighted higher)")
    print("=" * 60)
    print(f"  macro precision: {macro_p:.0%}")
    print(f"  macro recall:    {macro_r:.0%}")
    if failures:
        print(f"  JSON/extraction failures: {len(failures)} -> {failures}")
    print("\ntarget: precision >= 80%, recall >= 70% to trust as a pre-fill.")

    # Per-receipt CSV for inspection.
    Path("eval_outputs").mkdir(exist_ok=True)
    import csv
    with open("eval_outputs/extraction_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "n_pred", "n_gold", "precision", "recall", "predicted"])
        for r in rows:
            w.writerow([r["file"], r["n_pred"], r["n_gold"],
                        f"{r['precision']:.3f}", f"{r['recall']:.3f}", " | ".join(r["pred"])])
    print("Saved eval_outputs/extraction_results.csv")


if __name__ == "__main__":
    main()
