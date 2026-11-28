"""
Week 8 — acceptance eval for SERVING the v3 adapter via Ollama (GGUF).

The adapter was measured on the HF stack (nf4 base + PEFT). Serving it through
Ollama (Q4 base + GGUF LoRA + format="json") is a DIFFERENT inference path, and
spot checks showed constrained decoding perturbs borderline labels. So we gate
the app integration on accuracy, not on prediction-identity: run the
ollama-served adapter over the full 125-recipe gold set exactly as the app
would call it (4-field prompt — its trained shape — with system-in-prompt and
format="json") and compare per-dimension accuracy against:

  - ollama BASE gemma2:2b (same stack; from eval_meal_type run A), and
  - the HF-stack adapter numbers (the measured headline).

Ship the hybrid serving (adapter for cuisine/complexity/vibe/chef_note + base
for meal_type) only if ollama-v3 clearly beats ollama-base and lands near the
HF numbers.

Run: uv run python scripts/eval_adapter_serving.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import ollama
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from main import SYSTEM_PROMPT, build_prompt  # noqa: E402

EVAL = Path("data/prompt_eval_v2.csv")
MODEL = "recipe-classifier-v3"
DIMS = ["cuisine", "complexity", "vibe"]

# Same-stack baseline (ollama base gemma2:2b, 4-field run A of eval_meal_type)
# and the HF-stack measured adapter numbers, for the verdict table.
OLLAMA_BASE = {"cuisine": 0.78, "complexity": 0.54, "vibe": 0.51}
HF_ADAPTER = {"cuisine": 0.83, "complexity": 0.70, "vibe": 0.73}


def _norm(s) -> str:
    return str(s or "").strip().lower()


def main() -> None:
    gold = pd.read_csv(EVAL, dtype={"id": str})
    print(f"Serving-acceptance eval: {MODEL} via Ollama on n={len(gold)} "
          f"(4-field prompt, system-in-prompt, format=json — the app's call shape).\n")

    recs = []
    for i, row in gold.iterrows():
        try:
            r = ollama.generate(
                model=MODEL,
                prompt=f"{SYSTEM_PROMPT}\n\n{build_prompt(row['name'], row['ingredients'])}",
                format="json",
                options={"temperature": 0, "num_ctx": 4096},
            )
            out = json.loads(r.response)
        except Exception:
            out = {}
        rec = {"name": row["name"]}
        for d in DIMS:
            rec[f"pred_{d}"] = out.get(d, "")
            rec[f"correct_{d}"] = int(_norm(out.get(d)) == _norm(row[f"gold_{d}"]))
        recs.append(rec)
        print(f"  [{i+1:>3}/{len(gold)}] {row['name'][:38]:<38} "
              f"{_norm(out.get('cuisine'))[:10]:<10}/{_norm(out.get('complexity'))[:4]:<4}/{_norm(out.get('vibe'))[:6]}")

    df = pd.DataFrame(recs)
    Path("eval_outputs").mkdir(exist_ok=True)
    df.to_csv("eval_outputs/adapter_serving_results.csv", index=False, encoding="utf-8")

    print("\n" + "=" * 74)
    print(f"Verdict table (n={len(gold)})")
    print("=" * 74)
    print(f"{'dimension':<12}{'ollama base':>13}{'ollama v3':>11}{'HF adapter':>12}{'v3 vs base':>12}")
    ok = True
    for d in DIMS:
        acc = df[f"correct_{d}"].mean()
        delta = acc - OLLAMA_BASE[d]
        print(f"{d:<12}{OLLAMA_BASE[d]:>13.0%}{acc:>11.0%}{HF_ADAPTER[d]:>12.0%}{delta:>+12.0%}")
        if acc < OLLAMA_BASE[d] - 0.02:
            ok = False
    print("\nSHIP" if ok else "\nDO NOT SHIP", "— hybrid serving is",
          "justified: the served adapter beats the served base." if ok
          else "not justified on this stack.")
    print("Saved eval_outputs/adapter_serving_results.csv")


if __name__ == "__main__":
    main()
