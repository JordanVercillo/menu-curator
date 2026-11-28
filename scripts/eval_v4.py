"""
Week 8 — acceptance eval for the v4 adapter (meal_type trained natively).

Loads base + a v4 adapter (HF PeftModel stack, same as eval_week5) and scores
ALL FOUR dimensions on the 125-recipe gold using the 5-field prompt (its trained
shape). The gate: keep v4 only if
  (a) cuisine/complexity/vibe DON'T regress vs the v3 adapter, and
  (b) meal_type is LEARNED — beats the base's 81% overall / 44% breakfast.

Run: ADAPTER=adapters/recipe_classifier_v4 uv run python scripts/eval_v4.py
"""
from __future__ import annotations

import gc
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from main import build_prompt, SYSTEM_PROMPT  # noqa: E402

EVAL = Path("data/prompt_eval_v2.csv")
ADAPTER = os.environ.get("ADAPTER", "adapters/recipe_classifier_v4")
BASE_MODEL = "google/gemma-2-2b-it"
DIMS = ["cuisine", "complexity", "vibe", "meal_type"]

# Reference points for the verdict.
V3_ADAPTER = {"cuisine": 0.83, "complexity": 0.70, "vibe": 0.73}   # HF stack, n=125
BASE_MEAL = {"overall": 0.81, "breakfast": 0.44}                   # base gemma2:2b


def _norm(s):
    return str(s or "").strip().lower()


def parse(text: str) -> dict:
    out = {}
    try:
        d = json.loads(text[text.index("{"): text.rindex("}") + 1])
        for k in DIMS:
            if k in d:
                out[k] = str(d[k])
    except Exception:
        pass
    for k in DIMS:
        if k not in out:
            m = re.search(rf'"{k}"\s*:\s*"([^"]+)"', text, re.I)
            if m:
                out[k] = m.group(1)
    return out


def main():
    for m in ("gemma2:2b", "gemma4:12b", "qwen2.5vl:7b", "recipe-classifier-v3", "nomic-embed-text"):
        try:
            subprocess.run(["ollama", "stop", m], capture_output=True, timeout=30)
        except Exception:
            pass

    gold = pd.read_csv(EVAL, dtype={"id": str})
    dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=dt, bnb_4bit_use_double_quant=True)
    print(f"Loading base + {ADAPTER} (5-field prompt, n={len(gold)})...")
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, quantization_config=bnb, device_map="auto", dtype=dt,
        attn_implementation="eager")
    model = PeftModel.from_pretrained(model, ADAPTER)
    model.eval()

    recs = []
    for _, row in gold.iterrows():
        user = build_prompt(row["name"], row["ingredients"], include_meal_type=True)
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": f"{SYSTEM_PROMPT}\n\n{user}"}],
            tokenize=False, add_generation_prompt=True)
        inp = tok([prompt], return_tensors="pt").to(model.device)
        out = model.generate(**inp, max_new_tokens=256, do_sample=False)
        pred = parse(tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True))
        rec = {"name": row["name"]}
        for d in DIMS:
            rec[f"pred_{d}"] = pred.get(d, "")
            rec[f"gold_{d}"] = row[f"gold_{d}"]
            rec[f"ok_{d}"] = int(_norm(pred.get(d)) == _norm(row[f"gold_{d}"]))
        recs.append(rec)
        print(f"  {row['name'][:34]:<34} {_norm(pred.get('cuisine'))[:9]:<9}/"
              f"{_norm(pred.get('complexity'))[:3]}/{_norm(pred.get('vibe'))[:4]}/{_norm(pred.get('meal_type'))}")

    del model, tok
    gc.collect(); torch.cuda.empty_cache()

    df = pd.DataFrame(recs)
    Path("eval_outputs").mkdir(exist_ok=True)
    df.to_csv("eval_outputs/v4_results.csv", index=False, encoding="utf-8")

    print("\n" + "=" * 66)
    print(f"v4 acceptance ({ADAPTER}, n={len(df)})")
    print("=" * 66)
    accs = {d: df[f"ok_{d}"].mean() for d in DIMS}
    ok = True
    for d in ["cuisine", "complexity", "vibe"]:
        v3 = V3_ADAPTER[d]
        flag = "OK" if accs[d] >= v3 - 0.02 else "REGRESS"
        if accs[d] < v3 - 0.02:
            ok = False
        print(f"  {d:<11} v4={accs[d]:.0%}   v3={v3:.0%}   {flag}")
    # meal_type: overall + breakfast subset
    bk = df[df["gold_meal_type"].map(_norm) == "breakfast"]
    bk_acc = bk["ok_meal_type"].mean() if len(bk) else 0
    learned = accs["meal_type"] >= BASE_MEAL["overall"] and bk_acc > BASE_MEAL["breakfast"]
    print(f"  meal_type   v4={accs['meal_type']:.0%}   base={BASE_MEAL['overall']:.0%}   "
          f"{'LEARNED' if accs['meal_type'] >= BASE_MEAL['overall'] else 'below base'}")
    print(f"    breakfast v4={bk_acc:.0%}   base={BASE_MEAL['breakfast']:.0%}   "
          f"(n={len(bk)})  {'IMPROVED' if bk_acc > BASE_MEAL['breakfast'] else 'no gain'}")
    print("\n" + ("SHIP v4 — no regression + meal_type learned." if (ok and learned)
                  else "REVIEW — " + ("regression on a core dim." if not ok else "meal_type not clearly better; weigh it.")))
    print("Saved eval_outputs/v4_results.csv")


if __name__ == "__main__":
    main()
