#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --gpus=l40s:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=/home/sarun/orcd/scratch/osv5m-geosae/joint/finer_run/logs/%x-%j.log
#
# sbatch --job-name=finer_eval finer_eval.sh <if_finished|always> <run>
# Scores the chosen half of the test photos with one run, then writes FINER_RUN_RESULTS.md from every run scored so far.
# A run that has already scored them is skipped, so no model is scored twice.
set -euo pipefail
when=$1 name=$2
RUN=~/orcd/scratch/osv5m-geosae/joint/finer_run
if [ "$when" = if_finished ] && [ ! -e "$RUN/$name/finished.txt" ]; then echo "$name has not finished training; nothing scored"; exit 0; fi
cd /home/sarun/osv5m/.claude/worktrees/geosae-summary/scripts/geosae_joint
module load miniforge/25.11.0-0; source ~/envs/osv5m/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
python finer_evaluate.py score --photos test --models "$name"
python finer_evaluate.py report --photos test
