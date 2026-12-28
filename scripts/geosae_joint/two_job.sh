#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/home/sarun/orcd/scratch/osv5m-geosae/joint/two_regions/logs/%x-%j.log
# sbatch --job-name=two_<name> two_job.sh <script.py> [arguments]
set -euo pipefail
cd /home/sarun/osv5m/.claude/worktrees/geosae-summary/scripts/geosae_joint
module load miniforge/25.11.0-0; source ~/envs/osv5m/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
exec python "$@"
