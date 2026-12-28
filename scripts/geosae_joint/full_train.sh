#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gpus=l40s:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=06:00:00
#SBATCH --output=/home/sarun/orcd/scratch/osv5m-geosae/joint/full_run/logs/%x-%j.log
#
# sbatch --job-name=<name> full_train.sh <maps|softmax>      Trains, or continues, or returns at once if finished.
# full_submit.sh submits the whole chain.

set -euo pipefail
head=$1; name=${2:-$head}; shift; shift || true
RUN=~/orcd/scratch/osv5m-geosae/joint/full_run
if [ -e "$RUN/$name/finished.txt" ]; then echo "already finished: $(cat "$RUN/$name/finished.txt")"; exit 0; fi
cd /home/sarun/osv5m/.claude/worktrees/geosae-summary/scripts/geosae_joint

# Photos are read in random order, which the shared filesystem should not have to serve. So copy the train tars (307 GB) to this node's disk.
[ "$head" = softmax ] && sleep 60  # so that two jobs starting together on one node don't both copy
LOCAL=/tmp/sarun_osv5m_full_$SLURM_JOB_ID
trap 'rm -rf "$LOCAL"' EXIT
mkdir -p "$LOCAL/train"
source full_copy.sh
copy_train_shards ~/orcd/scratch/osv5m-wds/train "$LOCAL"

module load miniforge/25.11.0-0; source ~/envs/osv5m/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
# Not `exec`: the trap has to run afterwards. Ten minutes are left for the last save and the cleanup.
python full_train.py --head "$head" --name "$name" --shards "$LOCAL/train" --stop_at $((SLURM_JOB_END_TIME - 600)) "$@"
