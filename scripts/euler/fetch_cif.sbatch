#!/bin/bash
#SBATCH --job-name=mvlm-fetch-cif
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G
#SBATCH --output=logs/%x-%j.out
#
# Download the CiF test tiles (3.4 GB, cached in $HF_HOME) and sample a
# benchmark set from them. Submit from the repository root:
#   sbatch scripts/euler/fetch_cif.sbatch [extra material-vlm-bench fetch-cif args]
#   N=1000 sbatch scripts/euler/fetch_cif.sbatch
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source scripts/euler/env.sh
source "$VENV_DIR/bin/activate"
material-vlm-bench fetch-cif --out "${OUT:-data/benchmarks/cif}" -n "${N:-600}" "$@"
material-vlm-bench stats "${OUT:-data/benchmarks/cif}"
