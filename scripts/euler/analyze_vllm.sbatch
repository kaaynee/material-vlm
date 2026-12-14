#!/bin/bash
#SBATCH --job-name=material-vlm-vllm
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=16G
#SBATCH --gpus=1
#SBATCH --gres=gpumem:80g
#SBATCH --output=logs/%x-%j.out
#
# Like analyze.sbatch, but the VLM is served by vLLM on the same node and the
# pipeline sends it requests, several at a time (zoom crops, verification).
# Needs scripts/euler/setup_vllm.sh once. Submit from the repository root:
#   sbatch scripts/euler/analyze_vllm.sbatch --config configs/models/qwen3-vl-32b.yaml \
#       --config configs/full.yaml --images data/frames/site --output outputs/site/qwen3-vl-32b.json
# All GPUs of the job are used for the model (tensor parallel). Tuning via
# environment variables: VLLM_MAX_MODEL_LEN (default 32768), VLLM_GPU_UTIL
# (0.80, the rest is left for SAM 2/3), VLLM_MAX_IMAGES (8), VLLM_ARGS (extra).
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source scripts/euler/env.sh
source "$VENV_DIR/bin/activate"
VLLM_VENV="${VLLM_VENV:-$PWD/.venv-vllm}"
if [ ! -x "$VLLM_VENV/bin/vllm" ]; then
    echo "vLLM not found in $VLLM_VENV: run scripts/euler/setup_vllm.sh first" >&2
    exit 1
fi

# The model the pipeline will ask for: configs in order, --model-id wins.
model_id=$(python - configs/default.yaml "$@" <<'PY'
import sys, yaml
args = sys.argv[1:]
model = yaml.safe_load(open(args[0]))["model_id"]
override = None
for flag, value in zip(args[1:], args[2:]):
    if flag == "--config":
        model = (yaml.safe_load(open(value)) or {}).get("model_id", model)
    elif flag == "--model-id":
        override = value
print(override or model)
PY
)
gpus=$(nvidia-smi -L | wc -l)
port=$((20000 + SLURM_JOB_ID % 10000))
log="logs/vllm-${SLURM_JOB_ID}.log"
nvidia-smi --query-gpu=name,memory.total --format=csv
echo "Serving $model_id on $gpus GPU(s), port $port (log: $log)"

"$VLLM_VENV/bin/vllm" serve "$model_id" --host 127.0.0.1 --port "$port" \
    --tensor-parallel-size "$gpus" \
    --max-model-len "${VLLM_MAX_MODEL_LEN:-32768}" \
    --gpu-memory-utilization "${VLLM_GPU_UTIL:-0.80}" \
    --limit-mm-per-prompt "{\"image\": ${VLLM_MAX_IMAGES:-8}}" \
    ${VLLM_ARGS:-} > "$log" 2>&1 &
server=$!
trap 'kill "$server" 2>/dev/null || true' EXIT

# Loading a large model can take a while; give up after 40 minutes.
for _ in $(seq 240); do
    if curl -sf --noproxy '*' "http://127.0.0.1:$port/health" > /dev/null; then
        break
    fi
    if ! kill -0 "$server" 2>/dev/null; then
        echo "vLLM exited during startup:" >&2
        tail -n 40 "$log" >&2
        exit 1
    fi
    sleep 10
done
curl -sf --noproxy '*' "http://127.0.0.1:$port/health" > /dev/null || { echo "vLLM did not start" >&2; exit 1; }
echo "vLLM ready"

material-vlm --config configs/default.yaml "$@" \
    --backend vllm --vllm-url "http://127.0.0.1:$port/v1"
