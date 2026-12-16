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
source scripts/euler/vllm_server.sh
start_vllm "$model_id"

material-vlm --config configs/default.yaml "$@" \
    --backend vllm --vllm-url "$VLLM_URL"
