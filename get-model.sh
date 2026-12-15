#!/bin/sh
# Run once on any machine with internet; copy the resulting models/ folder to the Pi.
set -e
cd "$(dirname "$0")"
M=Xenova/ms-marco-MiniLM-L-6-v2
BASE=https://huggingface.co/$M/resolve/main
mkdir -p "models/$M/onnx"
for f in config.json tokenizer.json tokenizer_config.json special_tokens_map.json vocab.txt onnx/model_quantized.onnx; do
  echo "Downloading $f"
  curl -fL --retry 3 -o "models/$M/$f" "$BASE/$f"
done
echo "Done. Model is in models/$M"
