#!/bin/bash
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --output=/home/sarun/orcd/scratch/osv5m-geosae/joint/finer_run/logs/%x-%j.log
#
# sbatch -p <partition> --job-name=<name> finer_job.sh <script.py> [arguments]; "--then" separates several commands
set -euo pipefail
cd /home/sarun/osv5m/.claude/worktrees/geosae-summary/scripts/geosae_joint
module load miniforge/25.11.0-0; source ~/envs/osv5m/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
command=()
for word in "$@" --then; do
    if [ "$word" = --then ]; then python "${command[@]}"; command=(); else command+=("$word"); fi
done
