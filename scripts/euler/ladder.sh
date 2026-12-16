#!/bin/bash
# Submit the design-A ladder on benchmark datasets, one job per model. Run from
# the repository root:
#   bash scripts/euler/ladder.sh "<models>" <name>=<dataset dir> [<name>=<dataset dir>]
#
#   bash scripts/euler/ladder.sh qwen3-vl-8b cif=data/benchmarks/cif synth=data/benchmarks/synth
#   bash scripts/euler/ladder.sh "qwen3-vl-8b qwen3-vl-32b" cif=... synth=...
#   STEPS="a0_base a1_prompt a2_zoom" bash scripts/euler/ladder.sh ...   # without SAM 3
#   TIME_LIMIT=12:00:00 bash scripts/euler/ladder.sh ...                  # default 24:00:00
#
# Results: outputs/ladder/<model>/<name>/<step>.json, scores in .../<name>/eval/,
# with two datasets also outputs/ladder/<model>/agreement.md and stats.txt.
set -euo pipefail

if [ $# -lt 2 ]; then
    sed -n '2,13p' "$0" >&2
    exit 1
fi
models=$1
shift
for pair in "$@"; do
    dir=${pair#*=}
    if [[ $pair != *=* ]] || [ ! -f "$dir/labels.json" ] || [ ! -d "$dir/images" ]; then
        echo "expected <name>=<dataset dir> with images/ and labels.json: $pair" >&2
        exit 1
    fi
done
source scripts/euler/resources.sh
mkdir -p logs
for model in $models; do
    if [ ! -f "configs/models/$model.yaml" ]; then
        echo "missing configs/models/$model.yaml" >&2
        exit 1
    fi
    read -r gpus gpumem _ <<< "$(resources "$model")"
    echo "Submitting the ladder for $model ($gpus GPU x $gpumem, ${TIME_LIMIT:-24:00:00})"
    sbatch --job-name="mvlm-ladder-$model" --gpus="$gpus" --gres="gpumem:$gpumem" \
        --time="${TIME_LIMIT:-24:00:00}" --export=ALL \
        scripts/euler/ladder.sbatch "$model" "$@"
done
