# The recipe-classifier adapter (v4.1)

`recipe_classifier_v4_1.gguf` (41.6 MB) is attached to the
[v4.1 release](https://github.com/JordanVercillo/menu-curator/releases/tag/v4.1). It is the
adapter the app serves as `recipe-classifier-v4`.

## What it is

A LoRA adapter trained on top of Google's **Gemma 2 2B** (`google/gemma-2-2b-it`), converted to
GGUF with llama.cpp so Ollama can apply it to `gemma2:2b`. It was trained with QLoRA (4-bit NF4
base, r=16, alpha=32, attention and MLP projections, 3 epochs, 138 examples) to return the
classifier's JSON: `cuisine`, `complexity`, `vibe`, `meal_type` and a `chef_note`. It was trained
with the exact `SYSTEM_PROMPT` in `main.py`; results for other prompts are not measured.

**Modification notice.** This file is a modification of Gemma: it changes the behaviour of Gemma 2
2B through fine-tuned low-rank weights. It is a "Model Derivative" under the Gemma Terms of Use.

## Terms of use for the adapter

The MIT licence in this repository covers the **source code only**. The adapter is distributed
under, and subject to, the [Gemma Terms of Use](https://ai.google.dev/gemma/terms), a copy of
which is in [`GEMMA_TERMS.txt`](GEMMA_TERMS.txt). By downloading or using the adapter you agree
to those terms, including this use restriction (Gemma Terms of Use, Section 3.2), which is an
enforceable condition of using the adapter:

> You must not use the adapter, or Gemma, for the restricted uses set out in the Gemma Prohibited
> Use Policy at gemma.ai/resources/prohibited_use_policy, or in violation of applicable
> laws and regulations.

If you redistribute the adapter, pass these terms on with it, include [`NOTICE`](NOTICE) and
`GEMMA_TERMS.txt`, and mark any further modification you make.

The adapter's training examples were drawn from a web-scraped recipe dataset whose licence is
unknown; the dataset itself is not distributed here.

## Install it

```bash
# from the folder holding the downloaded recipe_classifier_v4_1.gguf
ollama pull gemma2:2b
printf 'FROM gemma2:2b\nADAPTER ./recipe_classifier_v4_1.gguf\n' > Modelfile
ollama create recipe-classifier-v4 -f Modelfile
```

The app detects `recipe-classifier-v4` on its next start and shows the base vs fine-tuned
Compare view on the Classify tab.
