#!/bin/bash
# JOB=<slurm id> bash final_more.sh <seed> ...    The final runs that also draw on the ~350,000 extra photos.
set -euo pipefail
export CPUS=5
for seed in "$@"; do
  bash run.sh "final_s${seed}m" run_joint.py --people --variants v_final.json --name "final_s${seed}m" --seeds "$seed" --only "softmax frozen, more" "maps frozen, more" "softmax tuned, more" "maps joint, more"
done
