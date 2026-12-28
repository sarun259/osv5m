#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gpus=l40s:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=06:00:00
#SBATCH --output=/home/sarun/orcd/scratch/osv5m-geosae/joint/finer_run/logs/%x-%j.log
#
# sbatch --job-name=<name> finer_train.sh <run in finer_specs.json> [options of full_train.py]
# Trains, or continues, or returns at once if finished. Runs on the development split are then scored on the development photos.

set -euo pipefail
name=$1; shift
RUN=~/orcd/scratch/osv5m-geosae/joint/finer_run
if [ -e "$RUN/$name/finished.txt" ] && [ -z "${SCORE_DEV:-}" ]; then echo "already finished: $(cat "$RUN/$name/finished.txt")"; exit 0; fi
cd /home/sarun/osv5m/.claude/worktrees/geosae-summary/scripts/geosae_joint

# Photos are read in random order, so copy the train tars (307 GB) to this node's disk. See full_copy.sh.
sleep $((SLURM_JOB_ID % 4 * 20))  # so that two jobs starting together on one node don't both copy
LOCAL=/tmp/sarun_osv5m_full_$SLURM_JOB_ID
trap 'rm -rf "$LOCAL"' EXIT
mkdir -p "$LOCAL/train"
source full_copy.sh
copy_train_shards ~/orcd/scratch/osv5m-wds/train "$LOCAL"

module load miniforge/25.11.0-0; source ~/envs/osv5m/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
# Ten minutes are left for the last save and the cleanup.
python finer_train.py "$name" --shards "$LOCAL/train" --workers "${SLURM_CPUS_PER_TASK:-16}" --stop_at $((SLURM_JOB_END_TIME - 600)) "$@"
if [ -n "${SCORE_DEV:-}" ] && [ -e "$RUN/$name/finished.txt" ]; then python finer_evaluate.py dev "$name" --shards "$LOCAL/train"; fi
