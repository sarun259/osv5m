#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --time=01:00:00
#SBATCH --output=/home/sarun/orcd/scratch/osv5m-geosae/joint/minimal_maps/logs/%x-%j.log
# sbatch --job-name=min_<name> minimal_job.sh <processes> <minimal_run.py arguments>. Each process takes its share of the runs.
set -euo pipefail
cd /home/sarun/osv5m/.claude/worktrees/geosae-summary/scripts/geosae_joint
module load miniforge/25.11.0-0; source ~/envs/osv5m/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=1 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
parts=$1; shift
pids=()
for ((part = 0; part < parts; part++)); do python minimal_run.py --part $part --parts $parts "$@" & pids+=($!); done
failed=0; for pid in "${pids[@]}"; do wait $pid || failed=1; done
exit $failed
