# Evaluation results (aggregate)

The per-recipe result files are not published: each row carries recipe names and ingredient
lists from a dataset whose licence is unknown. These aggregates were computed from them on
2026-11-27. All results use the 125-recipe hand-verified gold set unless a row says otherwise.

## Gold-set class balance (n=125)

| Dimension | Classes | Majority baseline |
|---|---|---|
| cuisine | 14 values; largest is American, 33 of 125 | 26.4% |
| complexity | Easy 65, Intermediate 49, Advanced 11 | 52.0% |
| vibe | cheat day 82, healthy 31, adventurous 12 | 65.6% |
| meal type | main 76, breakfast 25, dessert 24 | 60.8% |

## Shipped adapter: v4.1 (transformers + PEFT, 5-field prompt)

| Measure | Result |
|---|---|
| cuisine | 82.4% (103/125) |
| complexity | 68.0% (85/125) |
| vibe | 76.0% (95/125) |
| meal type | 91.2% (114/125): breakfast 84.0% (21/25), main 90.8% (69/76), dessert 100% (24/24) |
| rare classes | Advanced 9.1% (1/11), adventurous 25.0% (3/12) |
| "adventurous" predictions | 8 (gold has 12) |

## Base model vs adapter, same inference stack

| Comparison | cuisine | complexity | vibe |
|---|---|---|---|
| Transformers + PEFT: base gemma-2-2b-it | 76.0% | 68.0% | 46.4% |
| Transformers + PEFT: v3 adapter | 83.2% | 69.6% | 72.8% |
| Ollama: base gemma2:2b | 78% | 54% | 51% |
| Ollama: served v3 GGUF | 85.6% | 63.2% | 79.2% |

The base model predicts "adventurous" for 70 of 125 recipes; the v3 adapter, 7.

## Base gemma2:2b through Ollama: 4-field (A) vs 5-field (B) prompt

| Prompt | cuisine | complexity | vibe | meal type |
|---|---|---|---|---|
| A (no meal type) | 78.4% | 54.4% | 49.6% | n/a |
| B (with meal type) | 82.4% | 48.0% | 43.2% | 80.8% (breakfast 44.0%, main 88.2%, dessert 95.8%) |

Per-recipe agreement between A and B: 93.6% / 92.0% / 88.8% (cuisine / complexity / vibe).

## Layer-2 retrieval gate sweep (v3 adapter, transformers + PEFT, 45-chunk corpus)

| Gate | cuisine | complexity | vibe | Advanced (n=11) | adventurous (n=12) | injections |
|---|---|---|---|---|---|---|
| none | 83.2% | 69.6% | 72.8% | 0.0% | 25.0% | 0 |
| 0.50 (shipped) | 83.2% | 69.6% | 72.8% | 18.2% | 33.3% | 16 |
| 0.45 | | | | 27.3% | 41.7% | 27 |
| 0.42 | | | | 27.3% | 41.7% | 44 |
| 0.40 | | | | 36.4% | 41.7% | 61 |

Common classes held at every gate (the guardrail in `scripts/eval_week6.py`). Full rows:
[`week6_sweep.csv`](week6_sweep.csv). The public corpus has 28 chunks; the 17 everyday-technique
chunks supplied by the course are not redistributed.

## Earlier stages

| Stage | Result |
|---|---|
| Week 1, n=20 | vocabulary compliance: cuisine 100%, complexity 100%, vibe 90% (one out-of-vocabulary "Adventurous"); chef_note present 95% |
| Week 4 prompting, n=15 | zero-shot 66.7 / 46.7 / 33.3; static few-shot 66.7 / 46.7 / 13.3; retrieved few-shot 53.3 / 26.7 / 20.0; majority 13.3 / 66.7 / 66.7 (cuisine / complexity / vibe) |
| Week 2 embeddings (close minus far mean cosine) | all-mpnet-base-v2 +0.074 (dish to dish +0.124); nomic-embed-text +0.050 (+0.058); all-MiniLM-L6-v2 +0.027 (-0.077). Full rows: [`embedding_eval.csv`](embedding_eval.csv) |

## Receipt extraction (qwen2.5vl:7b)

13 receipts, macro precision 0.795, macro recall 0.737.
