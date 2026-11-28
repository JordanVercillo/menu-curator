"""
Week 5 - Before/after evaluation of the fine-tuned adapter.

Runs the BASE model (before) and the BASE+ADAPTER (after) on the same HF
inference stack over the 15 golden recipes in prompt_eval.csv, grades each
output per dimension against gold, and prints the verdict table against the
pre-committed win condition.

Run: uv run python scripts/eval_week5.py
"""
from __future__ import annotations

import gc
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from main import build_prompt, SYSTEM_PROMPT, CUISINE_VALUES, COMPLEXITY_VALUES, VIBE_VALUES  # noqa: E402

EVAL = Path("data/prompt_eval_v2.csv")   # Week 5 v2 gold set (74 verified). Old n=15 set: data/prompt_eval.csv
ADAPTER = "adapters/recipe_classifier"
BASE_MODEL = "google/gemma-2-2b-it"
DIMS = ["cuisine", "complexity", "vibe"]

# Week 4 reference (Ollama zero-shot on the ORIGINAL n=15 set; historical anchor).
WK4_ZEROSHOT = {"cuisine": 0.67, "complexity": 0.47, "vibe": 0.33}
# Majority baselines are computed from the loaded gold set in main() (they change
# with the eval distribution) rather than hardcoded, so this works for any n.


def _norm(s):
    return str(s or "").strip().lower()


def parse_labels(text: str) -> dict:
    """Extract cuisine/complexity/vibe from the model's JSON output (robust)."""
    out = {}
    try:
        s = text[text.index("{"): text.rindex("}") + 1]
        d = json.loads(s)
        for k in DIMS:
            if k in d:
                out[k] = str(d[k])
    except Exception:
        pass
    # regex fallback for any missing dimension
    for k, vocab in (("cuisine", CUISINE_VALUES), ("complexity", COMPLEXITY_VALUES), ("vibe", VIBE_VALUES)):
        if k not in out:
            for v in vocab:
                if re.search(rf'"{k}"\s*:\s*"{re.escape(v)}"', text, re.I):
                    out[k] = v
                    break
    return out


def make_bnb():
    dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_compute_dtype=dt, bnb_4bit_use_double_quant=True), dt


def classify(model, tok, name, ingredients) -> dict:
    user = build_prompt(name, ingredients)
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": f"{SYSTEM_PROMPT}\n\n{user}"}],
        tokenize=False, add_generation_prompt=True)
    inp = tok([prompt], return_tensors="pt").to(model.device)
    out = model.generate(**inp, max_new_tokens=256, do_sample=False)
    gen = out[0][inp["input_ids"].shape[1]:]          # ONLY new tokens
    return parse_labels(tok.decode(gen, skip_special_tokens=True))


def run_pass(label, attach_adapter: bool, gold: pd.DataFrame) -> list[dict]:
    bnb, dt = make_bnb()
    print(f"\nLoading {label}...")
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, quantization_config=bnb, device_map="auto", dtype=dt,
        attn_implementation="eager")
    if attach_adapter:
        model = PeftModel.from_pretrained(model, ADAPTER)
    model.eval()

    recs = []
    for _, row in gold.iterrows():
        pred = classify(model, tok, row["name"], row["ingredients"])
        rec = {"name": row["name"]}
        for d in DIMS:
            rec[f"pred_{d}"] = pred.get(d, "")
            rec[f"correct_{d}"] = int(_norm(pred.get(d)) == _norm(row[f"gold_{d}"]))
        recs.append(rec)
        print(f"  {row['name'][:34]:<34} -> {pred.get('cuisine','?')}/{pred.get('complexity','?')}/{pred.get('vibe','?')}")

    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    return recs


def acc(recs, dim):
    return sum(r[f"correct_{dim}"] for r in recs) / len(recs)


def main():
    for m in ("gemma2:2b", "gemma4:12b", "nomic-embed-text"):
        try:
            subprocess.run(["ollama", "stop", m], capture_output=True, timeout=30)
        except Exception:
            pass

    gold = pd.read_csv(EVAL, dtype={"id": str})
    print(f"Evaluating on {len(gold)} golden recipes.")

    before = run_pass("BASE (no adapter)", False, gold)
    after = run_pass("BASE + ADAPTER", True, gold)

    pd.DataFrame([{**{"variant": "base"}, **r} for r in before]
                 + [{**{"variant": "adapter"}, **r} for r in after]
                 ).to_csv("eval_outputs/week5_results.csv", index=False, encoding="utf-8")

    # Majority baseline per dimension, computed from THIS gold set.
    majority = {d: gold[f"gold_{d}"].value_counts().max() / len(gold) for d in DIMS}

    print("\n" + "=" * 78)
    print(f"Week 5 v2 before/after  (n={len(gold)}, per-dimension, no composite)")
    print("=" * 78)
    hdr = f"{'dimension':<12}{'base(HF)':>10}{'adapter':>10}{'wk4 0-shot':>12}{'majority':>10}{'bar':>13}  verdict"
    print(hdr); print("-" * len(hdr))
    # cuisine: hold the Week 4/5 guard (>=67%). complexity/vibe: beat THIS set's majority.
    for d in DIMS:
        a = acc(after, d); b = acc(before, d)
        if d == "cuisine":
            bar_txt, passed = ">=0.67 guard", (a >= 0.67)
            verdict = "PASS" if passed else ("HELD" if a >= WK4_ZEROSHOT[d] else "miss")
        else:
            bar_txt, passed = f">maj {majority[d]:.0%}", (a > majority[d])
            verdict = "PASS" if passed else "miss"
        print(f"{d:<12}{b:>10.0%}{a:>10.0%}{WK4_ZEROSHOT[d]:>12.0%}{majority[d]:>10.0%}{bar_txt:>13}  {verdict}")
    print("\nbase(HF) = google/gemma-2-2b-it zero-shot on the SAME stack (clean before).")
    print("adapter  = same base + our LoRA adapter (after).")


if __name__ == "__main__":
    main()
