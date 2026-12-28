#!/bin/bash
# JOB=<slurm id> NEED=<MB> bash queue.sh <log name> <script.py> [arguments]    Like run.sh, but first waits for free GPU memory.
# The lock makes waiting jobs start one at a time, 60 s apart, so that each sees the memory the previous one took.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
exec 9> "/tmp/$USER-geosae-queue-$JOB.lock"
flock 9
until [ "$(srun -n1 --jobid="$JOB" --overlap nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -gt "$NEED" ]; do sleep 15; done
bash run.sh "$@" 9>&- & 
sleep 60
flock -u 9
wait $!
