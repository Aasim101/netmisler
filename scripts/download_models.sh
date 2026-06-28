#!/usr/bin/env bash
# Download all required model weights
set -e
mkdir -p models

model_exists() { [ -f "models/$1/config.json" ]; }

if ! model_exists "Qwen2-VL-7B-Instruct"; then
    echo "[1/3] Downloading Qwen2-VL-7B-Instruct (~15GB)..."
    huggingface-cli download Qwen/Qwen2-VL-7B-Instruct \
        --local-dir ./models/Qwen2-VL-7B-Instruct \
        ${HF_TOKEN:+--token $HF_TOKEN}
else echo "✓ Qwen2-VL-7B-Instruct"; fi

if ! model_exists "Qwen2.5-7B-Instruct"; then
    echo "[2/3] Downloading Qwen2.5-7B-Instruct (~15GB)..."
    huggingface-cli download Qwen/Qwen2.5-7B-Instruct \
        --local-dir ./models/Qwen2.5-7B-Instruct \
        ${HF_TOKEN:+--token $HF_TOKEN}
else echo "✓ Qwen2.5-7B-Instruct"; fi

if ! model_exists "multilingual-e5-large"; then
    echo "[3/3] Downloading multilingual-e5-large (~560MB)..."
    huggingface-cli download intfloat/multilingual-e5-large \
        --local-dir ./models/multilingual-e5-large
else echo "✓ multilingual-e5-large"; fi

echo ""
echo "✓ All models ready. Run: make setup"
