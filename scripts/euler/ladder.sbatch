#!/bin/bash
#SBATCH --job-name=mvlm-ladder
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=16G
#SBATCH --gpus=1
#SBATCH --gres=gpumem:80g
#SBATCH --output=logs/%x-%j.out
#
# The design-A ladder (configs/ladder/*.yaml) on one or more benchmark
# datasets with one model, served once by vLLM for all runs. Then every
# dataset is scored, and with two datasets their agreement is computed.
# Submit with scripts/euler/ladder.sh, which picks the resources per model.
#   sbatch scripts/euler/ladder.sbatch <model> <name>=<dataset dir> [<name>=<dataset dir>]
# A dataset dir holds images/, labels.json and optionally classes.yaml
# (material-vlm-bench fetch-cif / prepare). Results go to
# outputs/ladder/<model>/<name>/<step>.json; finished runs are skipped, so a
# job that ran out of time can just be submitted again.
# STEPS="a0_base a1_prompt" limits the steps; OUT changes the output directory.
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source scripts/euler/env.sh
source "$VENV_DIR/bin/activate"

model=$1
shift
out=${OUT:-outputs/ladder/$model}
steps=${STEPS:-$(ls configs/ladder/*.yaml | xargs -n1 basename | sed 's/\.yaml$//' | tr '\n' ' ')}
model_id=$(python -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['model_id'])" "configs/models/$model.yaml")

source scripts/euler/vllm_server.sh
start_vllm "$model_id"

names=()
for pair in "$@"; do
    name=${pair%%=*}
    dir=${pair#*=}
    names+=("$name")
    mkdir -p "$out/$name"
    for step in $steps; do
        result="$out/$name/$step.json"
        if [ -f "$result" ]; then
            echo "== $name / $step: done before, skipped"
            continue
        fi
        echo "== $name / $step"
        # A failing step (e.g. no access to SAM 3) does not stop the others.
        material-vlm --config configs/default.yaml --config "configs/models/$model.yaml" \
            --config "configs/ladder/$step.yaml" \
            --images "$dir/images" --output "$result" \
            --backend vllm --vllm-url "$VLLM_URL" || echo "!! $name / $step failed" >&2
    done
    eval_args=(--gt "$dir/labels.json" --out "$out/$name/eval")
    if [ -f "$dir/classes.yaml" ]; then
        eval_args+=(--class-map "$dir/classes.yaml")
    fi
    runs=()
    for step in $steps; do
        if [ -f "$out/$name/$step.json" ]; then
            runs+=("$out/$name/$step.json")
        fi
    done
    if [ ${#runs[@]} -gt 0 ]; then
        material-vlm-eval "${eval_args[@]}" "${runs[@]}"
    fi
done

if [ ${#names[@]} -eq 2 ]; then
    material-vlm-bench stats "${1#*=}" "${2#*=}" --names "${names[@]}" | tee "$out/stats.txt"
    material-vlm-bench agreement "$out/${names[0]}/eval" "$out/${names[1]}/eval" \
        --names "${names[@]}" --out "$out"
fi
