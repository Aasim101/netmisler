#!/bin/bash
#SBATCH -J NETMISLER_test
#SBATCH -o netmisler_test_%j.log
#SBATCH -e netmisler_test_%j.err
#SBATCH -p a100q
#SBATCH -n 4
#SBATCH -N 1
#SBATCH --mail-type=ALL
#SBATCH --mail-user=keremaliavcioglu3@gmail.com

# Environment setup
source ~/miniconda3/etc/profile.d/conda.sh

conda activate netmisler_env  # Eğer conda kullanıyorsanız

# Job info
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPU: $CUDA_VISIBLE_DEVICES"
echo "Working directory: $(pwd)"
echo "Start time: $(date)"


# Run training
mkdir -p logs cache

# --- Redis ---
if ! redis-cli ping &>/dev/null 2>&1; then
    echo "Starting Redis..."
    redis-server --daemonize yes --loglevel warning
    sleep 1
fi
redis-cli ping
echo "✓ Redis hazır"

# --- RARI index ---
if [ ! -f "nova/rari/kb_data/faiss.index" ]; then
    echo "Building RARI index..."
    python scripts/build_kb_index.py
fi
echo "✓ RARI index hazır"

# --- vLLM servers ---
echo "Starting vLLM servers..."
python -m vllm.entrypoints.openai.api_server \
    --model ./models/Qwen2-VL-7B-Instruct \
    --port 8100 --gpu-memory-utilization 0.45 \
    --max-model-len 2048 --served-model-name qwen2-vl-7b \
    --trust-remote-code > logs/vllm_vlm.log 2>&1 &

python -m vllm.entrypoints.openai.api_server \
    --model ./models/Qwen2.5-7B-Instruct \
    --port 8101 --gpu-memory-utilization 0.45 \
    --max-model-len 16384 --served-model-name qwen25-7b \
    --guided-decoding-backend outlines > logs/vllm_llm.log 2>&1 &

echo "vLLM ısınması bekleniyor (90s)..."
sleep 90

curl -sf http://localhost:8100/health >/dev/null \
    || { echo "✗ Qwen2-VL başlamadı. logs/vllm_vlm.log'a bak"; exit 1; }
curl -sf http://localhost:8101/health >/dev/null \
    || { echo "✗ Qwen2.5 başlamadı. logs/vllm_llm.log'a bak"; exit 1; }
echo "✓ vLLM sunucuları hazır"

# --- Run analysis ---
python main.py --video footage/Test2.mp4
python main.py --video footage/Test1.mp4




echo "End time: $(date)"



conda deactivate
