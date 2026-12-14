#!/bin/bash
# Optional, one-time: a separate environment with vLLM for faster serving of the
# VLM (scripts/euler/analyze_vllm.sbatch). Separate, because vLLM pins its own
# torch version. Run from the repository root after setup_env.sh:
#   bash scripts/euler/setup_vllm.sh
set -euo pipefail

source scripts/euler/env.sh
VLLM_VENV="${VLLM_VENV:-$PWD/.venv-vllm}"

python -m venv "$VLLM_VENV"
source "$VLLM_VENV/bin/activate"
pip install --upgrade pip
pip install vllm
vllm --version
echo "vLLM ready in $VLLM_VENV"
