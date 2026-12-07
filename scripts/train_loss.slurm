#!/bin/bash
#SBATCH --job-name=expa-loss
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/loss_%A_%a.out
set -euo pipefail
: "${EXPA_PROJECT_ROOT:?Set EXPA_PROJECT_ROOT to the repository path}"
: "${EXPA_VENV:?Set EXPA_VENV to the virtual environment path}"
source "$EXPA_VENV/bin/activate"
cd "$EXPA_PROJECT_ROOT"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8
export NO_ALBUMENTATIONS_UPDATE=1
seeds=(74 1029 1119)
seed=${seeds[$SLURM_ARRAY_TASK_ID]}
python -u run_experiment.py loss --epochs 200 --seeds "$seed"   --output "results/loss_${SLURM_ARRAY_JOB_ID}/seedtask_${seed}"
# Before sbatch: mkdir -p logs; export EXPA_PROJECT_ROOT=/path/to/project EXPA_VENV=/path/to/venv
# Select partition/constraint according to your own cluster before submission.
