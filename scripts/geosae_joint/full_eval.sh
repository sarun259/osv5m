#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gpus=l40s:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/home/sarun/orcd/scratch/osv5m-geosae/joint/full_run/logs/%x-%j.log
#
# sbatch --job-name=geofull_eval full_eval.sh <if_finished|always> <our model> [published]
# Scores the chosen half of the test photos, then writes FULL_RUN_RESULTS.md. if_finished: does nothing if our model is still training.
# A model that has already scored them is skipped, so this can be run again after a crash, or later for the baseline.

set -euo pipefail
when=$1; shift
RUN=~/orcd/scratch/osv5m-geosae/joint/full_run
if [ "$when" = if_finished ] && [ ! -e "$RUN/$1/finished.txt" ]; then echo "$1 has not finished training; nothing scored"; exit 0; fi
cd /home/sarun/osv5m/.claude/worktrees/geosae-summary/scripts/geosae_joint
module load miniforge/25.11.0-0; source ~/envs/osv5m/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
python full_evaluate.py score --photos test --models "$@"
python full_evaluate.py report --photos test
