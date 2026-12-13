#!/bin/bash
#SBATCH --partition=gpu            # your GPU partition, or pass --partition
#SBATCH --gres=gpu:1               # one 48 GB GPU
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
# Runs any script of the repository on one GPU:  sbatch slurm/job.sbatch scripts/train.py --arm kafe --seed 1
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source experiments/common.sh
nvidia-smi -L
"$PYTHON" "$@"
