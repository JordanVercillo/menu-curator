#!/usr/bin/env bash
# Build the v3 LoRA adapter into an Ollama model so the app can serve it.
# The GGUF is a build artifact (adapters/ is gitignored); rebuild it after a
# fresh clone. Requires: the trained adapter at adapters/recipe_classifier/,
# gemma2:2b pulled, and a llama.cpp checkout for convert_lora_to_gguf.py.
#
# Usage:  bash scripts/build_adapter_gguf.sh [path/to/llama.cpp]
# On the 125-recipe gold set the served adapter beats served-base by
# +8/+9/+28 on cuisine/complexity/vibe (scripts/eval_adapter_serving.py).
set -euo pipefail

LLAMA_CPP="${1:-$HOME/llama.cpp}"
ADAPTER_DIR="${ADAPTER_DIR:-adapters/recipe_classifier}"   # PEFT adapter dir
OLLAMA_NAME="${OLLAMA_NAME:-recipe-classifier-v3}"          # target Ollama model
CONVERT="$LLAMA_CPP/convert_lora_to_gguf.py"
GGUF="${ADAPTER_DIR%/}.gguf"

if [ ! -f "$CONVERT" ]; then
  echo "convert_lora_to_gguf.py not found at $CONVERT"
  echo "  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git $LLAMA_CPP"
  exit 1
fi

echo "Converting PEFT adapter ($ADAPTER_DIR) -> GGUF..."
uv run python "$CONVERT" "$ADAPTER_DIR" --outfile "$GGUF" --outtype f16

echo "Creating Ollama model '$OLLAMA_NAME'..."
printf 'FROM gemma2:2b\nADAPTER ./%s\n' "$GGUF" > Modelfile.adapter
ollama create "$OLLAMA_NAME" -f Modelfile.adapter
rm -f Modelfile.adapter

echo "Done. Serve it by pointing ADAPTER_MODEL at '$OLLAMA_NAME'."
