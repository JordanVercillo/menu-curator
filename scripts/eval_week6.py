"""
Week 6 — Layer-2 before/after evaluation (v3 adapter vs v3 adapter + reference RAG).

Measures whether injecting a gated reference chunk (technique / exotic-ingredient
definition) into the classifier prompt improves the RARE classes the adapter
misses — Advanced complexity and adventurous vibe — WITHOUT regressing the common
classes. Same HF adapter inference stack as scripts/eval_week5.py, over the 84
verified recipes in prompt_eval_v2.csv.

Efficiency: retrieval is deterministic, so a recipe's prompt is one of only two
things — plain, or plain+its-top-chunk. We generate each at most once per recipe,
then sweep thresholds by choosing, per recipe, the reference output iff the top
chunk's similarity clears the threshold. So a full sweep costs <= 2 generations
per recipe, not 2 x len(sweep).

Run: uv run python scripts/eval_week6.py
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
from main import (  # noqa: E402
    build_prompt, build_reference_prompt, SYSTEM_PROMPT,
    CUISINE_VALUES, COMPLEXITY_VALUES, VIBE_VALUES,
)
from retrieval.reference_store import ReferenceStore  # noqa: E402

EVAL = Path("data/prompt_eval_v2.csv")
ADAPTER = "adapters/recipe_classifier"
BASE_MODEL = "google/gemma-2-2b-it"
DIMS = ["cuisine", "complexity", "vibe"]
THRESHOLDS = [0.50, 0.45, 0.42, 0.40]


def _norm(s):
    return str(s or "").strip().lower()


def parse_labels(text: str) -> dict:
    """Extract cuisine/complexity/vibe from raw model output (robust).

    Raw model.generate() does NOT enforce JSON (unlike Ollama's format="json"),
    so pull the JSON object out first, then regex-fall-back per dimension.
    """
    out = {}
    try:
        s = text[text.index("{"): text.rindex("}") + 1]
        d = json.loads(s)
        for k in DIMS:
            if k in d:
                out[k] = str(d[k])
    except Exception:
        pass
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


def classify_prompt(model, tok, user_prompt: str) -> dict:
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": f"{SYSTEM_PROMPT}\n\n{user_prompt}"}],
        tokenize=False, add_generation_prompt=True)
    inp = tok([prompt], return_tensors="pt").to(model.device)
    out = model.generate(**inp, max_new_tokens=256, do_sample=False)
    gen = out[0][inp["input_ids"].shape[1]:]
    return parse_labels(tok.decode(gen, skip_special_tokens=True))


def acc(recs, dim, key):
    return sum(int(_norm(r[key][dim]) == _norm(r["gold"][dim])) for r in recs) / len(recs)


def subset_acc(recs, dim, key, gold_value):
    sub = [r for r in recs if _norm(r["gold"][dim]) == _norm(gold_value)]
    if not sub:
        return None, 0
    return sum(int(_norm(r[key][dim]) == _norm(gold_value)) for r in sub) / len(sub), len(sub)


def main():
    # Free the GPU from Ollama before loading the adapter.
    for m in ("gemma2:2b", "gemma4:12b", "gemma4:e4b", "nomic-embed-text"):
        try:
            subprocess.run(["ollama", "stop", m], capture_output=True, timeout=30)
        except Exception:
            pass

    gold = pd.read_csv(EVAL, dtype={"id": str})
    print(f"Evaluating Layer 2 on {len(gold)} recipes ({EVAL}).")

    # --- 1. Retrieve top reference chunk per recipe FIRST (before the LLM loads) ---
    store = ReferenceStore()
    if store.count() == 0:
        print("Building reference store...")
        print(f"  indexed {store.ingest(force=True)} chunks")
    retr = {}
    for _, row in gold.iterrows():
        hits = store.retrieve_topk(row["name"], row["ingredients"], k=1)
        retr[row["name"]] = hits[0] if hits else None
    del store
    gc.collect(); torch.cuda.empty_cache()

    # --- 2. Load the v3 adapter and generate plain + (conditionally) with-reference ---
    bnb, dt = make_bnb()
    print("\nLoading BASE + v3 ADAPTER...")
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, quantization_config=bnb, device_map="auto", dtype=dt,
        attn_implementation="eager")
    model = PeftModel.from_pretrained(model, ADAPTER)
    model.eval()

    min_thr = min(THRESHOLDS)
    recs = []
    for _, row in gold.iterrows():
        name = row["name"]
        chunk = retr[name]
        sim = float(chunk["similarity"]) if chunk else 0.0
        gold_labels = {d: row[f"gold_{d}"] for d in DIMS}

        plain = classify_prompt(model, tok, build_prompt(name, row["ingredients"]))
        # Only pay for the reference generation if it could ever fire in the sweep.
        if chunk and sim >= min_thr:
            ref = classify_prompt(model, tok, build_reference_prompt(name, row["ingredients"], chunk))
        else:
            ref = plain
        recs.append({
            "name": name, "gold": gold_labels, "plain": plain, "ref": ref,
            "sim": sim, "chunk": (chunk["concept"] if chunk else ""),
            "category": (chunk["category"] if chunk else ""),
        })
        fired = "INJ" if (chunk and sim >= min_thr) else "   "
        print(f"  [{fired}] {name[:30]:<30} sim={sim:.3f} {chunk['concept'][:22] if chunk else '':<22}"
              f" plain={plain.get('complexity','?')[:3]}/{plain.get('vibe','?')[:4]}"
              f" ref={ref.get('complexity','?')[:3]}/{ref.get('vibe','?')[:4]}")

    del model, tok
    gc.collect(); torch.cuda.empty_cache()

    # --- 3. Build the effective prediction per threshold and score ---
    def effective(recs, thr):
        """For each recipe, use the reference pred iff its top sim >= thr."""
        eff = []
        for r in recs:
            use_ref = r["sim"] >= thr
            eff.append({"name": r["name"], "gold": r["gold"],
                        "pred": r["ref"] if use_ref else r["plain"], "fired": use_ref})
        return eff

    # Baseline = plain adapter (no injection).
    base = [{"name": r["name"], "gold": r["gold"], "pred": r["plain"]} for r in recs]
    base_acc = {d: acc(base, d, "pred") for d in DIMS}

    print("\n" + "=" * 84)
    print(f"Week 6 Layer-2 sweep (n={len(recs)})  baseline = v3 adapter, no injection")
    print("=" * 84)
    print(f"{'baseline':<10}{'cuisine':>9}{'complexity':>12}{'vibe':>8}"
          f"{'Adv(cx)':>9}{'Advent(vb)':>12}{'#fired':>8}")
    adv_b, adv_n = subset_acc(base, "complexity", "pred", "Advanced")
    ven_b, ven_n = subset_acc(base, "vibe", "pred", "adventurous")
    print(f"{'v3 only':<10}{base_acc['cuisine']:>9.0%}{base_acc['complexity']:>12.0%}"
          f"{base_acc['vibe']:>8.0%}{adv_b:>9.0%}{ven_b:>12.0%}{'-':>8}")
    print("-" * 84)

    rows_out = []
    for thr in THRESHOLDS:
        eff = effective(recs, thr)
        a = {d: acc(eff, d, "pred") for d in DIMS}
        adv, _ = subset_acc(eff, "complexity", "pred", "Advanced")
        ven, _ = subset_acc(eff, "vibe", "pred", "adventurous")
        n_fired = sum(1 for e in eff if e["fired"])
        # Guardrail: cuisine + complexity must not drop below baseline.
        guard = "OK" if (a["cuisine"] >= base_acc["cuisine"] and a["complexity"] >= base_acc["complexity"]) else "REGRESS"
        print(f"thr={thr:<6}{a['cuisine']:>9.0%}{a['complexity']:>12.0%}{a['vibe']:>8.0%}"
              f"{adv:>9.0%}{ven:>12.0%}{n_fired:>8}   [{guard}]")
        rows_out.append({"threshold": thr, **{f"acc_{d}": a[d] for d in DIMS},
                         "adv_complexity": adv, "adventurous_vibe": ven,
                         "n_fired": n_fired, "guardrail": guard})

    print(f"\nRare cells: Advanced complexity n={adv_n}, adventurous vibe n={ven_n}.")
    print("WIN = Adv(cx)/Advent(vb) up vs baseline with guardrail OK (cuisine+complexity"
          " not below baseline).")

    # --- 4. Direct retrieval-precision check on the rare rows ---
    print("\n" + "-" * 84)
    print("Retrieval check on rare rows (did a sensible chunk get pulled?):")
    for r in recs:
        is_adv = _norm(r["gold"]["complexity"]) == "advanced"
        is_ven = _norm(r["gold"]["vibe"]) == "adventurous"
        if is_adv or is_ven:
            tag = ("Adv" if is_adv else "") + ("+Advent" if is_ven else "")
            print(f"  {r['name'][:34]:<34} [{tag:<9}] sim={r['sim']:.3f} -> "
                  f"{r['chunk'][:26] if r['chunk'] else '(none)'} [{r['category']}]")

    # --- 5. Persist per-recipe + sweep summary ---
    Path("eval_outputs").mkdir(exist_ok=True)
    pd.DataFrame([{
        "name": r["name"], "sim": r["sim"], "chunk": r["chunk"], "category": r["category"],
        **{f"gold_{d}": r["gold"][d] for d in DIMS},
        **{f"plain_{d}": r["plain"].get(d, "") for d in DIMS},
        **{f"ref_{d}": r["ref"].get(d, "") for d in DIMS},
    } for r in recs]).to_csv("eval_outputs/week6_results.csv", index=False, encoding="utf-8")
    pd.DataFrame(rows_out).to_csv("eval_outputs/week6_sweep.csv", index=False, encoding="utf-8")
    print("\nSaved eval_outputs/week6_results.csv + eval_outputs/week6_sweep.csv")


if __name__ == "__main__":
    main()
