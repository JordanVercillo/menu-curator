# Menu Curator

Menu Curator answers "what's for dinner?" from what you already have. You type your fridge
contents or photograph a grocery receipt, say what you feel like (time, complexity, cuisine,
vibe, meal), and it returns three real recipes from a library of about 12,700, ranked by how
much of your food they use. Under the hood it is a local LLM application: a LoRA-fine-tuned
Gemma 2 2B classifier served through Ollama labels each candidate recipe against closed
vocabularies, a gated retrieval layer injects reference knowledge only when it is relevant, a
vision model turns receipts into an editable ingredient list, and a Streamlit app shows its
reasoning. Model changes were gated on a hand-verified evaluation set that grew to 125
recipes, and the numbers below come from those runs.

The app has three tabs: **What's for dinner?** (fridge and preferences in, three recipe cards
out), **Photo input** (a receipt photo becomes an editable ingredient list) and **Classify a
recipe** (a transparency view with a side-by-side base vs fine-tuned comparison).

![The Classify tab comparing base gemma2:2b with the fine-tuned adapter on the same prompt](docs/img/classify-compare.jpg)

*Same prompt, different weights: the base model calls huevos rancheros "adventurous" (it does
that to 70 of the 125 gold-set recipes); the fine-tuned adapter says "cheat day". The retrieval
gate stays quiet because nothing in the reference corpus is close enough.*

| | |
|---|---|
| **Stack** | Python 3.12, Ollama, Gemma 2 2B + QLoRA (peft, trl, bitsandbytes), llama.cpp GGUF, Chroma, sentence-transformers, qwen2.5vl, Streamlit, uv |
| **Runs on** | one consumer GPU (RTX 4070 Ti, 12 GB), fully local, no API keys |
| **Results** | fine-tuned adapter vs base model: complexity 54% to 68%, vibe 51% to 76%, breakfast 44% to 84% ([details and same-stack checks](#evaluation-and-results)) |
| **Adapter** | [`recipe_classifier_v4_1.gguf`](https://github.com/JordanVercillo/menu-curator/releases/tag/v4.1), under the Gemma Terms of Use ([`adapter/`](adapter/README.md)) |

## Architecture

```mermaid
flowchart TD
    A["Fridge text"] --> M
    R["Receipt photo"] --> V["vision.py<br/>qwen2.5vl:7b, JSON output"]
    V --> E["Editable ingredient list<br/>(human review)"]
    E --> M["curator.find_candidates<br/>time column filter, ingredient coverage + pantry staples,<br/>component guards, top 12 candidates"]
    M --> C{"Classification<br/>cache hit?"}
    C -- no --> L2["Layer 2 retrieval<br/>Chroma + all-mpnet-base-v2<br/>similarity gate 0.50"]
    L2 --> P["Prompt: closed vocabularies<br/>+ optional reference block"]
    P --> O["Ollama: recipe-classifier-v4<br/>LoRA on gemma2:2b, format=json<br/>falls back to base gemma2:2b"]
    O --> F
    C -- yes --> F["Filter and rank<br/>drop components, tiered relaxation,<br/>past-meal affinity, rotation"]
    H["Cooking history"] --> L1["Layer 1: nearest skill profile<br/>similarity gate 0.25"]
    F --> K["3 recipe cards<br/>labels, chef's note, readiness note"]
    L1 --> K
    K --> D["directions.py<br/>gemma2:2b restyles the real method,<br/>steps and numbers preserved, cached"]
```

The pieces, and why they are split this way:

- **Classifier (`main.py`).** One `ollama.generate(format="json")` call returns `cuisine` (14
  values including `Other`), `complexity` (Easy / Intermediate / Advanced), `vibe` (healthy /
  cheat day / adventurous), `meal_type` (breakfast / main / dessert / component) and a one or
  two sentence `chef_note` in an "everyday luxury" brand voice. The vocabularies live in one
  place and feed the prompt, the validator and the UI. Cooking time is never asked of the
  model; it is a dataset column.
- **Fine-tuned model.** `recipe-classifier-v4` is a QLoRA adapter on Gemma 2 2B, converted to
  GGUF with llama.cpp and served by Ollama on top of `gemma2:2b`. If it is not installed, the
  app detects that and uses base `gemma2:2b`.
- **Two retrieval layers that do different jobs.** Fine-tuning changes what the model believes
  by default; retrieval changes what it is told at runtime. Layer 2 embeds the recipe,
  retrieves one technique or ingredient definition from a small hand-written corpus, and
  injects it into the prompt only if cosine similarity clears 0.50. It is allowed to change a
  label, so it is measured. Layer 1 embeds the user's cooking history, picks the nearest of
  three skill profiles, and only changes how a result is framed ("a good stretch" vs
  "comfortably in your wheelhouse"). It never changes a label.
- **Curator (`curator.py`).** Pure Python and testable without Ollama: pandas filtering on the
  `total_mins` column, token-level ingredient coverage with pantry staples and honest
  "needs 2 more" gaps, classification of the top 12 candidates (24 when a cuisine is
  requested) through a schema-versioned JSON cache, then spec matching with a fixed
  relaxation order (vibe, then complexity, then cuisine, then meal type) that is shown to the
  user.
- **Vision (`vision.py`).** A receipt photo is downscaled and sent once to `qwen2.5vl:7b` with
  a JSON-only extraction prompt (translate to English, drop non-food lines, decode receipt
  abbreviations). The result lands in an editable list before anything is recommended.
- **Method restyling (`directions.py`).** The dataset's real directions are rewritten in the
  brand voice by base `gemma2:2b`, with an instruction to keep every step, time, temperature
  and quantity. On any error the original directions are shown.

## What I built, week by week

| Week | Built | What it taught |
|---|---|---|
| 1 | Single-call JSON classifier with closed vocabularies and a persona field; a 20-recipe eval harness | The first eval caught a vibe collapse (most dishes "adventurous") and Italian over-tagging. Added an `Other` bucket and calibration examples. Vocabulary compliance 100 / 100 / 90%. |
| 2 | Embedding evaluation on 20 hand-designed pairs across four embedders, reported per category | Off-the-shelf embeddings are weak at dish-level similarity, and a single overall gap hides which category fails. The comparison picked `all-mpnet-base-v2` for retrieval. |
| 3 | `RecipeVectorStore` (Chroma + mpnet, labels kept in metadata so they never leak into the embedding) and a retrieval few-shot prompt (about 705 tokens) | Semantically similar recipes do not have similar labels. |
| 4 | A 15-recipe gold set and three prompt variants scored per dimension against the majority-class baseline | Retrieved recipes as few-shot examples made every dimension worse. Decision: fine-tune for complexity and vibe. |
| 5 | QLoRA adapter (peft + trl, no Unsloth) and a rebuilt eval set (15 to 84 hand-verified recipes) | v1 improved vibe but regressed complexity. Matching the training label distribution to the eval fixed it (v2); balancing cuisine coverage fixed a cuisine dip (v3). |
| 6 | Gated Layer-2 reference retrieval, a threshold sweep, Layer-1 skill inference, the first Streamlit app; then the curator (fridge to three recipes), a `meal_type` field and an eval rebalance to 125 recipes | Retrieval rescued the class fine-tuning could not teach. Rebalancing the eval exposed a breakfast blind spot that two rows had hidden. |
| 7 | Receipt photo to ingredient list, an editable review step, and a precision / recall eval | A 12B vision model that worked took over 3 minutes per receipt; a 7B that fits in VRAM took about 6 seconds. |
| 8 | Served the adapter through llama.cpp GGUF and Ollama behind an acceptance eval; retrained with `meal_type` as a native target (v4, then v4.1); base vs fine-tuned Compare view; searchable recipe picker with restyled directions; detached Windows launchers | Breakfast went from 44% to 84% once it was trained rather than prompted. |

## Evaluation and results

### How it is measured

- **Gold set.** 125 recipes (`gold_*` labels for all four dimensions), grown from 15 to 84 to
  125. Labels were proposed by a larger teacher model (`gemma4:12b`) and then verified by hand,
  with a one-line rationale for each correction. The human step mattered: the teacher labeled
  **0 of 51** stress-test recipes "Advanced". Class balance: complexity 65 / 49 / 11, vibe
  82 / 31 / 12, meal type 76 main / 25 breakfast / 24 dessert, all 14 cuisines.
- **Metrics.** Accuracy per dimension (no composite score), always next to the majority-class
  baseline, plus per-class accuracy on the rare cells (Advanced, adventurous, breakfast). When
  the eval set changed composition, results were also reported on the original stratified
  subset so a set of easier rows could not flatter the average.
- **Pre-committed acceptance gates in code.** `scripts/eval_v4.py` ships a new adapter only if
  no core dimension drops more than 2 points versus the previous adapter and `meal_type`
  beats the base model. `scripts/eval_adapter_serving.py` ships the served GGUF only if it
  beats the served base model. The Layer-2 gate is the lowest threshold with zero
  degradation on common classes.
- **Two inference stacks measured separately.** Adapter training evals run on Hugging Face
  transformers (4-bit NF4 base + PEFT, greedy decoding). The app runs a quantized GGUF through
  Ollama with JSON-constrained decoding, which can flip borderline labels, so serving got its
  own eval.
- **Deterministic tests.** `scripts/eval_curator.py` runs 44 LLM-free checks on matching,
  coverage math, time filtering, relaxation order, cache versioning, rotation and degenerate
  inputs, using a fake classifier and a temporary cache.
- **Vision.** Precision and recall of extracted ingredients against hand-verified lists, using
  normalized token matching so "vanilla greek yogurt" counts for "greek yogurt".

### Classifier: base model vs fine-tuned (125-recipe gold set)

| Dimension | Majority baseline | Base gemma2:2b (prompt only) | Fine-tuned v4.1 adapter |
|---|---|---|---|
| cuisine | 26% | 78% | **82%** |
| complexity | 52% | 54% | **68%** |
| vibe | 66% | 51% | **76%** |
| meal type | 61% | 81% | **91%** |
| breakfast subset (n=25) | n/a | 44% | **84%** |

Base numbers are from the Ollama serving path (`scripts/eval_meal_type.py`; a later re-run
scored vibe at 50%). Adapter numbers are from `scripts/eval_v4.py` on the transformers + PEFT
stack. Because those are two stacks, here are same-stack comparisons for the previous (v3)
adapter:

| Same-stack check (n=125) | cuisine | complexity | vibe |
|---|---|---|---|
| Transformers + PEFT: base vs v3 adapter | 76% to 83% | 68% to 70% | 46% to 73% |
| Ollama: base vs served v3 GGUF | 78% to 86% | 54% to 63% | 51% to 79% |

Most of the vibe gain is one bias removed. The base model labeled **70 of 125** recipes
"adventurous" when the gold set has 12; it reacts to unfamiliar-sounding dish names. The
fine-tuned adapters predict 7 to 8.

### Layer-2 retrieval: rescuing the rare classes (v3 adapter, n=125)

| Similarity gate | cuisine | complexity | vibe | Advanced (n=11) | adventurous (n=12) | recipes with a chunk injected |
|---|---|---|---|---|---|---|
| none (adapter alone) | 83% | 70% | 73% | 0% | 25% | 0 |
| **0.50 (shipped)** | 83% | 70% | 73% | **18%** | **33%** | 16 |
| 0.45 | 83% | 70% | 71% | 27% | 42% | 27 |
| 0.42 | 84% | 70% | 71% | 27% | 42% | 44 |
| 0.40 | 84% | 70% | 72% | 36% | 42% | 61 |

The adapter never predicts "Advanced" on its own, because the dataset barely contains it.
Injecting a definition ("folded egg whites, fragile bake") gives the model something to reason
with. Lower gates rescue more rare cases but inject more irrelevant context, so the app ships
the conservative end and exposes the gate as a slider on the Classify tab. These numbers were
measured with a 45-chunk corpus that also included a 17-entry everyday-techniques reference
supplied by the course; that file is not redistributed here, so the public corpus has the 28
hand-written chunks in `data/advanced_techniques.md` and `data/exotic_ingredients.md`. At the
shipped gate, 1 of the 16 injections came from the excluded file.

### Prompting alone (Week 4, n=15)

| Variant | cuisine | complexity | vibe |
|---|---|---|---|
| Zero-shot | 67% | 47% | 33% |
| Static few-shot | 67% | 47% | 13% |
| Retrieved recipes as few-shot | 53% | 27% | 20% |
| Majority baseline | 13% | 67% | 67% |

### Receipt extraction and latency

| Measure | Result |
|---|---|
| Ingredient extraction, 13 real receipts (macro average) | precision 80%, recall 74% |
| `qwen2.5vl:7b` per receipt | about 6 s |
| `gemma4:12b` per receipt (same GPU, spilling to CPU) | 3 min 14 s |
| Directions restyling, `gemma2:2b` vs `gemma4:12b` on a clean GPU | 1 to 4 s vs 73 to 86 s (and the 12B dropped a number) |

Everything runs locally on one RTX 4070 Ti (12 GB), including QLoRA training. There is no
per-call API cost.

## Guardrails and design decisions

- **Closed vocabularies with an escape hatch.** Every enum field has a fixed list, `Other`
  exists for cuisines outside it, `validate_output` reports out-of-vocabulary values instead of
  silently fixing them, and the curator compares labels case-insensitively (the model
  sometimes says "Adventurous").
- **Structured output everywhere.** The classifier and the vision step use Ollama's JSON mode.
  The vision step raises a typed `ExtractionError` on a parse or shape failure and the app
  falls back to manual entry; the directions step falls back to the original text.
- **Targeted retries.** The adapter sometimes drops `chef_note` on dessert and condiment
  inputs, so the app regenerates up to twice. No eval reads that field, so the retry lives
  only in the app.
- **Retrieval that knows when to stay quiet.** Without a gate, Grilled Cheese would receive
  the "Anchovies" definition. The injected block is labeled as background to weigh, not an
  answer to copy, and contains no example labels, which is the difference from the Week-4
  approach that hurt accuracy.
- **Personalization never changes the facts.** A soufflé is Advanced for everyone; Layer 1
  only changes the readiness note.
- **Human review where the model is fallible.** Receipt extraction goes through an editable
  list. Gold labels go through a human verify pass. Relaxed recommendations say what was
  relaxed ("Only 1 of 3 fully match your ask").
- **No LLM call for a database lookup.** Time comes from the `total_mins` column; the model
  is used for judgment (cuisine, technique difficulty, indulgence) and voice.
- **Leakage guards.** Training data is filtered against the gold set by id and by distinctive
  dish-name tokens, because hand-written examples have no id.
- **Caches that cannot poison production.** Classification and directions caches are
  schema-versioned, and defaults use `if cache is None`. An earlier `cache or ClassifyCache()`
  treated an empty test cache as falsy and wrote fake test labels into the real cache.
- **Right-sized models.** Context windows are capped (`num_ctx` 8192 for vision, 4096 for
  styling) because large default contexts pushed a 12B model onto the CPU.
- **Graceful degradation.** Base-model fallback when the adapter is missing, a clear message
  when Ollama is down, and a detached launcher so the server outlives the terminal that
  started it.

## How to run it

### Prerequisites

- Python 3.12 and [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com)
- A recipe dataset (see below). The project was built on a web-scraped recipe dataset of
  about 13,000 recipes supplied by the course. Its licence is unknown, so it is not included.
- For training and the transformers-based evals only: a CUDA GPU, Hugging Face access to the
  gated `google/gemma-2-2b-it`, and a llama.cpp checkout for adapter conversion.

`uv sync` installs the CUDA 12.6 build of PyTorch on Windows and Linux and the default build on
macOS. PyTorch runs the embedding model, the training and the transformers-based evals.

### Setup

```bash
git clone https://github.com/JordanVercillo/menu-curator.git
cd menu-curator
uv sync
ollama pull gemma2:2b       # classifier fallback and directions styling
ollama pull qwen2.5vl:7b    # Photo input tab only
```

`all-mpnet-base-v2` downloads automatically on first run.

### Data

Place two CSVs in `data/`:

| File | Required columns | Used by |
|---|---|---|
| `All_Recipe_Web_Scraping_Dataset_Labeled.csv` | `Name`, `Rating`, `Ingredients` (pipe-separated), `total_mins`, `Image URL` | recommendations, `eval_week1.py`, the build scripts |
| `All_Recipe_Web_Scraping_Dataset_With_Directions.csv` | `Name`, `Ingredients`, `directions` | Classify tab picker, "How to make it" |

The app starts without either file. Without the directions file, the Classify tab takes a recipe
you type in. Without the labeled file, the dinner and photo tabs say which file is missing
instead of recommending.

### Run the app

```bash
uv run streamlit run app.py      # http://localhost:8501
```

On Windows, `start_app.bat`, `stop_app.bat` and `status_app.bat` start a detached server,
check its health and stop it.

### With or without the fine-tuned adapter

Without the adapter, everything works on base `gemma2:2b` with the same prompts and retrieval;
the Compare view is hidden and accuracy follows the "base" column above.

To serve the adapter, download `recipe_classifier_v4_1.gguf` from the
[v4.1 release](https://github.com/JordanVercillo/menu-curator/releases/tag/v4.1) and register it
with Ollama. The adapter is a Gemma Model Derivative: it is distributed under the Gemma Terms
of Use, not the MIT licence, and its terms and NOTICE are in [`adapter/`](adapter/README.md).

```bash
printf 'FROM gemma2:2b\nADAPTER ./recipe_classifier_v4_1.gguf\n' > Modelfile
ollama create recipe-classifier-v4 -f Modelfile
```

The app picks it up on the next start. To rebuild from a trained PEFT adapter instead:
`ADAPTER_DIR=adapters/recipe_classifier_v4_1 OLLAMA_NAME=recipe-classifier-v4 bash scripts/build_adapter_gguf.sh ~/llama.cpp`.

### Run the evals

What runs with only this repo and Ollama:

```bash
uv run python main.py                 # classify one sample recipe and validate the JSON
uv run python main.py --reference     # Layer-2 demo: a soufflé gets a chunk, grilled cheese does not
uv run python -m retrieval.reference_store --query "Chocolate Souffle Torte | eggs | dark chocolate | sugar | butter"
uv run python eval_week2.py           # embedding comparison (also needs: ollama pull nomic-embed-text)
```

With a recipe CSV in `data/` (no LLM calls):

```bash
uv run python scripts/eval_curator.py
```

The gold-set evals (`scripts/eval_week5.py`, `eval_week6.py`, `eval_v4.py`,
`eval_meal_type.py`, `eval_adapter_serving.py`) need the 125-recipe gold set, which is built
from the dataset and not included, plus the trained adapters and a CUDA GPU. The scripts that
built it (`scripts/build_week5v2_eval.py`, `verify_week5v2_eval.py`,
`build_mealbalance_eval.py`) and the training data (`scripts/build_week5v3_finetune.py`,
`build_week8_v4_finetune.py`, `build_v4_1_finetune.py`, then `scripts/train_week5.py`) show
the full method. `scripts/eval_extraction.py` scores your own receipts: put images in
`data/sample_receipts/` with a `ground_truth.json` mapping each filename to its ingredient list.

Environment variables: `FINETUNE_DATA` and `ADAPTER_OUT` (training), `ADAPTER` (`eval_v4.py`),
`ADAPTER_DIR` and `OLLAMA_NAME` (`build_adapter_gguf.sh`). No API keys are needed.

## Repo map

```
app.py                  Streamlit UI: dinner, photo input, classify (with base vs fine-tuned compare)
curator.py              recommendation engine; pure Python core with an injectable classifier
main.py                 vocabularies, prompts, zero-shot / few-shot / retrieval / Layer-2 classifiers, validator
vision.py               receipt photo to ingredient list
recipes.py              loader for recipes that have directions
directions.py           polish-only restyling of real directions, with a versioned cache
retrieval/
  reference_store.py    Layer-2 reference corpus store and gated retrieval
  vector_store.py       Week-3 labeled-recipe store (kept as the documented failure)
  seed_store.py         seeds the Week-3 store
data/
  advanced_techniques.md   11 technique definitions (Advanced complexity signal)
  exotic_ingredients.md    17 ingredient definitions (adventurous vibe signal)
  week2_domain_pairs.csv   the 20 embedding-eval pairs
scripts/
  build_*.py            gold-set and fine-tune data builders (teacher propose, human verify, leakage guards)
  train_week5.py        QLoRA training (peft + trl + bitsandbytes)
  build_adapter_gguf.sh PEFT adapter to GGUF to Ollama model
  eval_*.py             acceptance evals, curator checks, extraction eval
  app_control.ps1       start / stop / status for the Windows launchers
eval_week1.py, eval_week2.py, eval_week4.py   early evals
eval_outputs/
  summary.md            every headline number, aggregated from the per-recipe runs
  embedding_eval.csv    embedding comparison rows
  week6_sweep.csv       Layer-2 gate sweep
adapter/                terms, NOTICE and install steps for the released adapter
```

## What I'd do next

- **Re-score the served v4 adapter through Ollama on the full gold set.** The served v3 was
  measured; v4 was measured on the transformers stack and spot-checked in the app.
- **Broaden the reference corpus instead of lowering the gate.** Of 7 dishes whose names are
  not in the corpus, only 1 cleared the gate. "Traditional Haggis" retrieved the right concept
  (offal) at 0.399, and adding the corpus's own words ("offal, organ meats") moved it to 0.522.
  Retrieval here matches vocabulary, not concepts, so each entry needs more aliases, proposed
  by a teacher model and checked by hand. Per-category gates are the other option.
- **Observability on the retrieval to inference handoff.** That is where a bad chunk produces a
  confident wrong label with no error. Log similarity, the injected chunk and the relaxation
  tier per request, and track the share of recommendations that needed relaxing.
- **Measure what is currently unmeasured.** The chef's note voice and overall recommendation
  quality have no eval yet; an LLM judge with a small human-graded calibration set is the
  next step.
- **Let the model drive relaxation.** The relaxation order is hard-coded; a `search_recipes()`
  tool in a loop is the simplest agentic version.
- **Swap in an openly licensed recipe source** so the repo runs end to end for anyone.

## Lessons

- **Evaluation is a design tool.** Meal-type accuracy looked like 96% while the eval held only
  2 breakfast rows; with 25 breakfast rows, breakfast accuracy was 28%. Making the eval harder
  was the most useful thing it did.
- **The training label distribution is a hyperparameter.** Matching the label marginals to the
  eval (v2, v4.1) and balancing cuisine coverage (v3) fixed each regression without touching
  learning rate or rank.
- **Name the failure before picking the tool.** Advanced complexity was missing knowledge, so
  retrieval was the lever (0% to 18% at the shipped gate). Savory breakfast was a wrong prior,
  so fine-tuning was the lever (44% to 84%) after prompting plateaued.
- **A teacher model shares the student's blind spots.** Distillation supplied volume; the rare
  classes had to be written by hand.
- **Fitting in VRAM is not the same as fast enough.** Size interactive steps to the latency
  budget, and cap the context window.
- **Defaults hide bugs.** `x or default` on an object that can be empty, and a broad `except`
  that filled a field with blanks, were the two quietest bugs in the project.

---

Built by Jordan Vercillo during the University of Waterloo WatSPEED *Foundations of Language
Models* course, with Claude Code as a pair programmer. Course materials (notebooks, starter code
and the recipe dataset) are not included in this repository.

The code is MIT licensed ([`LICENSE`](LICENSE)). The fine-tuned adapter is a separate download
under the Gemma Terms of Use ([`adapter/README.md`](adapter/README.md)).
