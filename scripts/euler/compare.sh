#!/bin/bash
# Submit one job per model on the same images. Run from the repository root:
#   bash scripts/euler/compare.sh <images> <name> [set] [extra material-vlm args...]
#
#   bash scripts/euler/compare.sh data/frames/site site            # small set
#   bash scripts/euler/compare.sh data/frames/site site large      # largest models per family
#   bash scripts/euler/compare.sh data/frames/site site "qwen3-vl-32b qwen3.5-27b"
#   TIME_LIMIT=12:00:00 bash scripts/euler/compare.sh ...       # override time limits
#   BACKEND=vllm bash scripts/euler/compare.sh ...              # serve with vLLM
#
# Results land in outputs/<name>/<model>.json; afterwards compare them with
#   material-vlm-compare outputs/<name>/*.json --out outputs/<name>/comparison
# Download the weights first (scripts/euler/download.sbatch) so GPU time is not
# spent downloading.
set -euo pipefail

if [ $# -lt 2 ]; then
    sed -n '2,14p' "$0" >&2
    exit 1
fi
images=$1
name=$2
shift 2
if [ ! -e "$images" ]; then
    echo "image path does not exist: $images (relative paths are resolved from $(pwd))" >&2
    exit 1
fi
set_name=small
if [ $# -gt 0 ] && [[ $1 != -* ]]; then
    set_name=$1
    shift
fi

case $set_name in
    small) models="qwen2.5-vl-7b qwen3-vl-8b qwen3.5-9b" ;;
    large) models="qwen2.5-vl-72b qwen3-vl-32b qwen3.5-27b" ;;
    moe)   models="qwen3-vl-30b-a3b qwen3.5-35b-a3b qwen3.5-122b-a10b" ;;
    *)     models=$set_name ;;
esac

source scripts/euler/resources.sh

case ${BACKEND:-hf} in
    hf)   job_script=scripts/euler/analyze.sbatch ;;
    vllm) job_script=scripts/euler/analyze_vllm.sbatch ;;
    *)    echo "BACKEND must be hf or vllm" >&2; exit 1 ;;
esac

for model in $models; do
    if [ ! -f "configs/models/$model.yaml" ]; then
        echo "missing configs/models/$model.yaml" >&2
        exit 1
    fi
    read -r gpus gpumem time_limit <<< "$(resources "$model")"
    time_limit=${TIME_LIMIT:-$time_limit}
    echo "Submitting $model ($gpus GPU x $gpumem, $time_limit)"
    sbatch --job-name="mvlm-$model" --gpus="$gpus" --gres="gpumem:$gpumem" \
        --time="$time_limit" --mem-per-cpu=16G \
        "$job_script" \
        --config "configs/models/$model.yaml" \
        --images "$images" \
        --output "outputs/$name/$model.json" \
        "$@"
done
