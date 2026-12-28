#!/bin/bash
# JOB=<slurm id> bash run.sh <log name> <script.py> [arguments]    Runs one script on an existing allocation, logging to osv5m-geosae/joint/logs/
set -euo pipefail
LOGS=~/orcd/scratch/osv5m-geosae/joint/logs; mkdir -p "$LOGS"
log=$1; shift
cd "$(dirname "$(readlink -f "$0")")"
exec srun -n1 --jobid="$JOB" --overlap --cpus-per-task="${CPUS:-6}" bash -lc '
module load miniforge/25.11.0-0; source ~/envs/osv5m/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
exec python "$@"' _ "$@" > "$LOGS/$log.log" 2>&1
