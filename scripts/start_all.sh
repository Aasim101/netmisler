#!/usr/bin/env bash
# ── NOVA — Start all services ────────────────────────────────────────
set -e
NOVA_MODE="${NOVA_MODE:-full}"
echo "════════════════════════════════════════"
echo " NOVA — Starting services (mode: $NOVA_MODE)"
echo "════════════════════════════════════════"

mkdir -p logs cache

# Redis
if ! redis-cli ping &>/dev/null 2>&1; then
    echo "[1/5] Starting Redis..."
    redis-server --daemonize yes --loglevel warning
    sleep 1
fi
echo "✓ Redis"

# RARI index
if [ ! -f "nova/rari/kb_data/faiss.index" ]; then
    echo "[2/5] Building RARI index (first run)..."
    python scripts/build_kb_index.py
else
    echo "✓ RARI index"
fi

# vLLM servers (GPU modes only)
if [[ "$NOVA_MODE" == "full" || "$NOVA_MODE" == "medium" ]]; then
    echo "[3/5] Starting vLLM servers..."
    python -m vllm.entrypoints.openai.api_server \
        --model ./models/Qwen2-VL-7B-Instruct \
        --port 8100 --gpu-memory-utilization 0.45 \
        --max-model-len 4096 --served-model-name qwen2-vl-7b \
        --trust-remote-code > logs/vllm_vlm.log 2>&1 &

    python -m vllm.entrypoints.openai.api_server \
        --model ./models/Qwen2.5-7B-Instruct \
        --port 8101 --gpu-memory-utilization 0.45 \
        --max-model-len 8192 --served-model-name qwen25-7b \
        --guided-decoding-backend outlines > logs/vllm_llm.log 2>&1 &

    echo "  Waiting for vLLM warm-up (90s)..."
    sleep 90
    curl -sf http://localhost:8100/health >/dev/null \
        || { echo "✗ Qwen2-VL failed. Check logs/vllm_vlm.log"; exit 1; }
    curl -sf http://localhost:8101/health >/dev/null \
        || { echo "✗ Qwen2.5 failed. Check logs/vllm_llm.log"; exit 1; }
    echo "✓ vLLM servers"
elif [[ "$NOVA_MODE" == "lightweight" ]]; then
    echo "[3/5] Lightweight mode — checking Ollama..."
    ollama pull qwen2.5:7b 2>/dev/null || true
    ollama pull llava:7b   2>/dev/null || true
    echo "✓ Ollama"
else
    echo "[3/5] Demo mode — skipping model servers"
fi

# Celery
echo "[4/5] Starting Celery worker..."
NOVA_MODE=$NOVA_MODE celery -A api.celery_app worker \
    --loglevel=info --concurrency=2 > logs/celery.log 2>&1 &
echo "✓ Celery"

# FastAPI
echo "[5/5] Starting FastAPI..."
NOVA_MODE=$NOVA_MODE uvicorn api.main:app \
    --host 0.0.0.0 --port 8000 --workers 1 > logs/api.log 2>&1 &
sleep 2
echo "✓ API → http://localhost:8000"

echo ""
echo "════════════════════════════════════════"
echo " NOVA Ready!"
echo " API:       http://localhost:8000/docs"
echo " Dashboard: launching below..."
echo "════════════════════════════════════════"
NOVA_MODE=$NOVA_MODE python ui/dashboard.py
