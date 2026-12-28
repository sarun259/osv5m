#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --gpus=l40s:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=01:00:00
#SBATCH --output=/home/sarun/orcd/scratch/osv5m-geosae/joint/finer_run/logs/%x-%j.log
#
set -euo pipefail
cd /home/sarun/osv5m/.claude/worktrees/geosae-summary/scripts/geosae_joint

if [ -n "${SMOKE_LOCAL:-}" ]; then LOCAL=$SMOKE_LOCAL  # tars that another job of ours already has on this node
else
# Photos are read in random order, so copy the train tars (307 GB) to this node's disk. See full_copy.sh.
sleep $((SLURM_JOB_ID % 4 * 20))  # so that two jobs starting together on one node don't both copy
LOCAL=/tmp/sarun_osv5m_full_$SLURM_JOB_ID
trap 'rm -rf "$LOCAL"' EXIT
mkdir -p "$LOCAL/train"
source full_copy.sh
copy_train_shards ~/orcd/scratch/osv5m-wds/train "$LOCAL"
fi

module load miniforge/25.11.0-0; source ~/envs/osv5m/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
# Needs "smoke_a" and "smoke_b" in finer_specs.json, both like finer_maps. Tests before the full run, on train photos only: a run killed at step 22 and started again gives the losses of an uninterrupted one, and the
# evaluation and report work on photos by the monitored contributors.
RUN=~/orcd/scratch/osv5m-geosae/joint/finer_run
short="--shards $LOCAL/train --steps 40 --stage1_steps 200 --save_every 15 --monitor_photos 512 --monitor_every 20 --log_every 5"
[ -e "$RUN/smoke_a/finished.txt" ] || python finer_train.py smoke_a $short
mkdir -p "$RUN/smoke_b"; cp "$RUN/smoke_a/stage1.pt" "$RUN/smoke_b/"  # the same start
python finer_train.py smoke_b $short --die_at 22 || echo "killed, as intended"
python finer_train.py smoke_b $short
python finer_evaluate.py score --photos monitor --out smoke --models smoke_a --shards "$LOCAL/train"
for end in parquet note.txt; do cp "$RUN/smoke/smoke_a.$end" "$RUN/smoke/finer_maps.$end"; cp "$RUN/smoke/smoke_a.$end" "$RUN/smoke/finer_softmax.$end"; done
python finer_evaluate.py report --photos monitor --out smoke
