#!/bin/bash
# JOB=<slurm id> bash final.sh <seed>    All final runs for one seed: frozen models first, then what starts from them.
set -euo pipefail
run() { bash run.sh "$1" run_joint.py --people --variants v_final.json --name "$1" --seeds "$seed" "${@:2}"; }
seed=$1; export CPUS=5
run "final_s${seed}f" --only "softmax frozen" "maps frozen" "maps frozen, no Bayes loss"
run "final_s${seed}t" --save_train --only "softmax tuned"
run "final_s${seed}j" --only "maps joint" "maps joint, no Bayes loss" "maps after softmax tuning"
