"""
Week 2 / Week 3 - Embedding Evaluation Harness

Reads 20 deliberately-designed domain pairs from
data/week2_domain_pairs.csv, runs them against three embedding models
(gemma2:2b via Ollama, all-MiniLM-L6-v2 via sentence-transformers,
nomic-embed-text via Ollama), computes per-pair cosine similarity, then
reports overall AND per-category gaps.

The Week 3 extension also supports INGREDIENT AUGMENTATION: when a pair's
row has non-empty `ingredients_a` / `ingredients_b` columns, the embedded
text becomes `"{word} - Ingredients: {ingredients}"` instead of just the
word. This lets us test the Week 2 hypothesis that adding ingredient
context raises shared signal between same-cuisine dishes.

Per-category targets (locked in during the Week 3 interview):
  Cuisine -> Region        gap > 0.2
  Dish -> Cuisine          gap > 0.2
  Dish -> Dish             gap > 0.2 (headline test)
  Vibe -> Dish             gap > 0.1 (relaxed - inherently subjective)
  Surface-Overlap Traps    far_mean < 0.5 (lower = trap resisted)

Run with:  uv run python eval_week2.py
(Ollama must be running and gemma2:2b + nomic-embed-text must be pulled;
the first all-MiniLM run downloads ~90 MB of weights.)
"""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import ollama
import pandas as pd
from sentence_transformers import SentenceTransformer


# --- Configuration -----------------------------------------------------------
PAIRS_PATH = Path("data/week2_domain_pairs.csv")
RESULTS_PATH = Path("eval_outputs/embedding_eval.csv")
GAP_THRESHOLD = 0.2

GEMMA_MODEL = "gemma2:2b"
MINILM_MODEL = "all-MiniLM-L6-v2"
NOMIC_MODEL = "nomic-embed-text"
MPNET_MODEL = "all-mpnet-base-v2"  # pre-committed MTEB escalation model

# Per-category targets locked in during the Week 3 interview.
# (category_name -> ("gap" or "far_mean", target_value, comparator))
# comparator: "min" means metric must be >= target; "max" means metric must be <= target
CATEGORY_TARGETS = {
    "Cuisine ↔ Region":     ("gap",      0.2, "min"),
    "Dish ↔ Cuisine":       ("gap",      0.2, "min"),
    "Dish ↔ Dish":          ("gap",      0.2, "min"),
    "Vibe ↔ Dish":          ("gap",      0.1, "min"),
    "Surface-Overlap Traps":("far_mean", 0.5, "max"),
}

# MTEB candidates we would recommend if a category is flagged on BOTH models.
# Order matters - try the lighter one first, then escalate.
MTEB_FALLBACKS = [
    "all-mpnet-base-v2",
    "Alibaba-NLP/gte-Qwen2-1.5B-instruct",
]


# --- Cosine similarity -------------------------------------------------------
def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Standard cosine similarity, defined for 1-D vectors."""
    a = np.asarray(a, dtype=np.float64).flatten()
    b = np.asarray(b, dtype=np.float64).flatten()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


# --- Per-model embedders -----------------------------------------------------
# Every embedder takes (text, role) where role is "query" or "document".
# Only nomic-embed-text uses the role (it was trained with task prefixes);
# the others ignore it. role lets the eval mirror the real retrieval scenario:
# word_a is the new recipe being classified (the QUERY) and word_b is a stored
# candidate recipe (the DOCUMENT).
def embed_gemma(text: str, role: str = "document") -> np.ndarray:
    """Use gemma2:2b as a generative-as-embedder (notebook baseline). Ignores role."""
    resp = ollama.embed(model=GEMMA_MODEL, input=text)
    # ollama.embed returns {"embeddings": [[...]]} for a single input.
    return np.asarray(resp["embeddings"][0], dtype=np.float64)


def embed_nomic(text: str, role: str = "document") -> np.ndarray:
    """
    nomic-embed-text via Ollama - a dedicated 768-dim embedding model.

    nomic was trained with REQUIRED task prefixes. Per the model card:
      - retrieval query    -> "search_query: {text}"
      - retrieval document -> "search_document: {text}"
    Omitting the prefix (as the first run did) degrades quality. We map
    word_a -> query, word_b -> document to mirror the deployment use case.
    """
    prefix = "search_query: " if role == "query" else "search_document: "
    resp = ollama.embed(model=NOMIC_MODEL, input=prefix + text)
    return np.asarray(resp["embeddings"][0], dtype=np.float64)


def make_st_embedder(model_name: str, download_note: str = ""):
    """Load a sentence-transformers model once; return a role-ignoring callable."""
    note = f" ({download_note})" if download_note else ""
    print(f"  loading {model_name}{note}...")
    model = SentenceTransformer(model_name)

    def _embed(text: str, role: str = "document") -> np.ndarray:
        return model.encode(text, normalize_embeddings=False)

    return _embed


# --- Text augmentation -------------------------------------------------------
def augment(word: str, ingredients: str | float | None) -> str:
    """
    Build the actual string we send to the embedder.

    If `ingredients` is non-empty, the embedded text becomes
    `"{word} - Ingredients: {ingredients}"`. Otherwise the embedder sees
    just the word. NaN values from pandas read_csv are treated as empty.
    """
    if ingredients is None:
        return word
    if isinstance(ingredients, float) and np.isnan(ingredients):
        return word
    text = str(ingredients).strip()
    if not text:
        return word
    return f"{word} - Ingredients: {text}"


# --- Eval loop ---------------------------------------------------------------
def score_pairs(pairs: pd.DataFrame, embed_fn, model_label: str) -> list[dict]:
    """Compute cosine similarity for every pair under one embedder.

    Honors `ingredients_a` and `ingredients_b` columns if present:
    the embedded text becomes "{word} - Ingredients: {ingredients}".
    """
    has_ingredients = "ingredients_a" in pairs.columns and "ingredients_b" in pairs.columns

    records = []
    for _, row in pairs.iterrows():
        if has_ingredients:
            text_a = augment(row["word_a"], row.get("ingredients_a"))
            text_b = augment(row["word_b"], row.get("ingredients_b"))
        else:
            text_a = row["word_a"]
            text_b = row["word_b"]
        try:
            # word_a is the QUERY (new recipe), word_b is the DOCUMENT (stored candidate).
            # Only nomic uses these roles; other embedders ignore them.
            v_a = embed_fn(text_a, role="query")
            v_b = embed_fn(text_b, role="document")
            sim = cosine(v_a, v_b)
        except Exception as exc:
            print(f"    ERROR on ({row['word_a']!r}, {row['word_b']!r}): {exc}")
            sim = float("nan")
        records.append({
            "model": model_label,
            "word_a": row["word_a"],
            "word_b": row["word_b"],
            "category": row["category"],
            "expected_association": row["expected_association"],
            "rationale": row["rationale"],
            "augmented_a": text_a != row["word_a"],
            "augmented_b": text_b != row["word_b"],
            "cosine_similarity": round(sim, 4),
        })
    return records


# --- Gap computation ---------------------------------------------------------
def compute_gaps(records: list[dict]) -> dict:
    """
    For one model's records, compute:
      - overall gap (close mean - far mean across all pairs)
      - per-category gap (within each category, close mean - far mean)
    Categories that contain only far pairs (e.g. Surface-Overlap Traps)
    report no gap - just the far mean.
    """
    by_cat = defaultdict(lambda: {"close": [], "far": []})
    all_close, all_far = [], []
    for r in records:
        if np.isnan(r["cosine_similarity"]):
            continue
        bucket = by_cat[r["category"]]
        bucket[r["expected_association"]].append(r["cosine_similarity"])
        if r["expected_association"] == "close":
            all_close.append(r["cosine_similarity"])
        elif r["expected_association"] == "far":
            all_far.append(r["cosine_similarity"])

    per_cat = {}
    for cat, buckets in by_cat.items():
        close_mean = float(np.mean(buckets["close"])) if buckets["close"] else None
        far_mean = float(np.mean(buckets["far"])) if buckets["far"] else None
        gap = (close_mean - far_mean) if (close_mean is not None and far_mean is not None) else None
        per_cat[cat] = {
            "close_mean": close_mean,
            "far_mean": far_mean,
            "gap": gap,
            "n_close": len(buckets["close"]),
            "n_far": len(buckets["far"]),
        }

    overall = {
        "close_mean": float(np.mean(all_close)) if all_close else None,
        "far_mean": float(np.mean(all_far)) if all_far else None,
        "gap": (float(np.mean(all_close)) - float(np.mean(all_far))) if (all_close and all_far) else None,
        "n_close": len(all_close),
        "n_far": len(all_far),
    }

    return {"overall": overall, "per_category": per_cat}


# --- Printing ----------------------------------------------------------------
def _fmt(x):
    return "    n/a" if x is None else f"{x:>7.3f}"


def _metric_for_category(per_category_entry: dict, cat: str) -> tuple[float | None, str]:
    """Pull the relevant metric for this category based on CATEGORY_TARGETS."""
    if cat not in CATEGORY_TARGETS:
        return per_category_entry.get("gap"), "gap"
    metric_name, _, _ = CATEGORY_TARGETS[cat]
    return per_category_entry.get(metric_name), metric_name


def _passes_target(metric_value: float | None, cat: str) -> bool | None:
    """Return True/False if cat has a defined target; None if no target."""
    if cat not in CATEGORY_TARGETS or metric_value is None:
        return None
    _, target, comparator = CATEGORY_TARGETS[cat]
    if comparator == "min":
        return metric_value >= target
    return metric_value <= target


def print_summary(all_results: dict[str, dict]) -> list[str]:
    """Print the summary table; return the list of flagged categories."""
    print()
    print("=" * 92)
    print("Embedding Evaluation Summary  (per-category targets locked in Week 3)")
    print("=" * 92)

    # Categories across all models will be the same set; collect them.
    categories = set()
    for model_summary in all_results.values():
        categories.update(model_summary["per_category"].keys())
    categories = sorted(categories)

    model_labels = list(all_results.keys())

    # Print target legend
    print()
    print("Targets:")
    for cat, (metric, tgt, comp) in CATEGORY_TARGETS.items():
        op = ">=" if comp == "min" else "<="
        print(f"  {cat:<24} {metric} {op} {tgt}")

    # Per-category table
    print()
    header = f"{'Category':<26}{'metric':<11}" + "".join(f"{m[:18]:>22}" for m in model_labels)
    print(header)
    print("-" * len(header))
    flagged_categories = []
    for cat in categories:
        # Get the metric name for this category (gap or far_mean)
        sample_entry = all_results[model_labels[0]]["per_category"].get(cat, {})
        _, metric_name = _metric_for_category(sample_entry, cat)
        row = f"{cat:<26}{metric_name:<11}"
        metrics_for_cat = []
        for model in model_labels:
            entry = all_results[model]["per_category"].get(cat, {})
            value, _ = _metric_for_category(entry, cat)
            passes = _passes_target(value, cat)
            badge = "PASS" if passes is True else ("FAIL" if passes is False else "  --")
            row += f"{_fmt(value):>11} {badge:<10}"
            metrics_for_cat.append((value, passes))
        print(row)
        # Flag if BOTH models fail the target
        defined = [m for m, p in metrics_for_cat if m is not None]
        all_fail = all(p is False for _, p in metrics_for_cat if p is not None) and len(defined) == len(metrics_for_cat)
        if all_fail and len(defined) > 0:
            flagged_categories.append(cat)

    # Overall row
    print()
    overall_row = f"{'OVERALL':<26}{'gap':<11}"
    for model in model_labels:
        overall_row += f"{_fmt(all_results[model]['overall']['gap']):>11} {'':<10}"
    print(overall_row)

    return flagged_categories


def print_flags(flagged: list[str]) -> None:
    print()
    print("=" * 72)
    if not flagged:
        print(f"No category fell below the {GAP_THRESHOLD} gap threshold on BOTH models.")
        print("Embedding-based retrieval is viable for these categories.")
        return
    print(f"FLAGGED: {len(flagged)} category(ies) below {GAP_THRESHOLD} gap on BOTH models.")
    for cat in flagged:
        print(f"  - {cat}")
    print()
    print("Recommended MTEB-leaderboard fallback models, in order:")
    for m in MTEB_FALLBACKS:
        print(f"  - {m}")
    print()
    print("Do NOT switch models this week. The output is the deliverable;")
    print("alternative-model selection is a Week 4+ decision.")


# --- Entry point -------------------------------------------------------------
def run_evaluation() -> None:
    if not PAIRS_PATH.exists():
        print(f"ERROR: pairs file not found at {PAIRS_PATH}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading domain pairs from {PAIRS_PATH}...")
    pairs = pd.read_csv(PAIRS_PATH)
    has_ing = "ingredients_a" in pairs.columns and "ingredients_b" in pairs.columns
    n_aug_a = (pairs["ingredients_a"].astype(str).str.strip() != "").sum() if has_ing else 0
    n_aug_b = (pairs["ingredients_b"].astype(str).str.strip() != "").sum() if has_ing else 0
    print(f"  {len(pairs)} pairs across {pairs['category'].nunique()} categories.")
    if has_ing:
        print(f"  Ingredient augmentation: a={n_aug_a} rows, b={n_aug_b} rows.")
    print()

    # gemma2:2b first - fail fast if Ollama isn't up
    print(f"Scoring with {GEMMA_MODEL} (via Ollama, generative-as-embedder baseline)...")
    gemma_records = score_pairs(pairs, embed_gemma, GEMMA_MODEL)

    print(f"Scoring with {MINILM_MODEL} (via sentence-transformers)...")
    minilm_embed = make_st_embedder(MINILM_MODEL, "~90 MB")
    minilm_records = score_pairs(pairs, minilm_embed, MINILM_MODEL)

    print(f"Scoring with {NOMIC_MODEL} (via Ollama, WITH task prefixes)...")
    nomic_records = score_pairs(pairs, embed_nomic, NOMIC_MODEL)

    print(f"Scoring with {MPNET_MODEL} (via sentence-transformers, MTEB escalation)...")
    mpnet_embed = make_st_embedder(MPNET_MODEL, "~420 MB first run")
    mpnet_records = score_pairs(pairs, mpnet_embed, MPNET_MODEL)

    all_records = gemma_records + minilm_records + nomic_records + mpnet_records

    # Save raw results
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_records).to_csv(RESULTS_PATH, index=False, encoding="utf-8")
    print(f"\nWrote {len(all_records)} rows to {RESULTS_PATH}")

    # Compute gaps and print summary
    all_results = {
        GEMMA_MODEL: compute_gaps(gemma_records),
        MINILM_MODEL: compute_gaps(minilm_records),
        NOMIC_MODEL: compute_gaps(nomic_records),
        MPNET_MODEL: compute_gaps(mpnet_records),
    }
    flagged = print_summary(all_results)
    print_flags(flagged)


if __name__ == "__main__":
    run_evaluation()
