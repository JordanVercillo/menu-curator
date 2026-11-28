"""
Week 5 - Train ONE QLoRA adapter on data/finetune_recipe.jsonl.

Mirrors the week5 notebook cell-42 method (peft + trl + bitsandbytes, no
unsloth). Trains a single adapter on the full-output reasoning-first JSON
examples and saves it to adapters/recipe_classifier.

Run: uv run python scripts/train_week5.py
"""
from __future__ import annotations

import gc
import json
import os
import subprocess
from pathlib import Path

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTConfig, SFTTrainer

# Overridable so the Week-8 v4 run can train on the meal_type-inclusive data into
# a separate adapter dir without disturbing the shipped v3 (env vars, no edits).
DATA = Path(os.environ.get("FINETUNE_DATA", "data/finetune_recipe.jsonl"))
ADAPTER_OUT = os.environ.get("ADAPTER_OUT", "adapters/recipe_classifier")
BASE_MODEL = "google/gemma-2-2b-it"

# Hyperparameters (from notes/lora_finetuning_and_dataset_guide.md, matching the
# Week 5 Option-B run).
MAX_SEQ_LENGTH = 2048
LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.0
LEARNING_RATE, NUM_EPOCHS = 2e-4, 3
BATCH_SIZE, GRAD_ACCUM = 1, 8
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def free_ollama_gpu():
    for m in ("gemma2:2b", "gemma4:12b", "gemma4:latest", "nomic-embed-text"):
        try:
            subprocess.run(["ollama", "stop", m], capture_output=True, timeout=30)
        except Exception:
            pass


def format_example(messages, tok) -> str:
    """Flatten system into the first user turn (gemma-2-it has no system role),
    then render the full conversation (assistant turn = training target)."""
    msgs = [m.copy() for m in messages]
    if msgs and msgs[0]["role"] == "system":
        sysmsg = msgs[0]["content"]
        msgs = msgs[1:]
        for m in msgs:
            if m["role"] == "user":
                m["content"] = f"{sysmsg}\n\n{m['content']}"
                break
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)


def main():
    free_ollama_gpu()
    assert torch.cuda.is_available(), "No CUDA GPU"
    print("GPU:", torch.cuda.get_device_name(0))

    dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=dt, bnb_4bit_use_double_quant=True)

    print(f"Loading {BASE_MODEL} in 4-bit...")
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, quantization_config=bnb, device_map="auto",
        dtype=dt, attn_implementation="eager")
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT, bias="none",
        task_type="CAUSAL_LM", target_modules=TARGET_MODULES))
    model.print_trainable_parameters()

    rows = [json.loads(l) for l in DATA.open(encoding="utf-8")]
    ds = Dataset.from_list([{"text": format_example(r["messages"], tok)} for r in rows])
    print(f"\nTraining on {len(ds)} examples. Sample:\n{ds[0]['text'][:500]}\n{'='*70}")

    trainer = SFTTrainer(
        model=model, processing_class=tok, train_dataset=ds,
        args=SFTConfig(
            output_dir=ADAPTER_OUT, num_train_epochs=NUM_EPOCHS,
            per_device_train_batch_size=BATCH_SIZE, gradient_accumulation_steps=GRAD_ACCUM,
            learning_rate=LEARNING_RATE, bf16=torch.cuda.is_bf16_supported(),
            fp16=not torch.cuda.is_bf16_supported(), logging_steps=5,
            save_strategy="epoch", save_total_limit=1, report_to="none",
            max_length=MAX_SEQ_LENGTH, dataset_text_field="text"))
    print("\nTraining...\n")
    trainer.train()

    model.save_pretrained(ADAPTER_OUT)
    tok.save_pretrained(ADAPTER_OUT)
    print(f"\nSaved adapter -> {ADAPTER_OUT}")
    has = Path(ADAPTER_OUT, "adapter_config.json").exists()
    print(f"adapter_config.json present: {has}")

    del model, trainer
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
