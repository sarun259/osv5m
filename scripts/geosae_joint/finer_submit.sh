#!/bin/bash
# bash finer_submit.sh       Submits the whole chain and prints the job ids, as full_submit.sh does: per model four training jobs, each continuing where
# the previous one stopped or returning at once, and evaluations that run one at a time. Needs finer_rules.json and FINER_PLAN.md.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
[ -s FINER_PLAN.md ] && grep -q '"finer_maps"' finer_rules.json && grep -q '"finer_softmax"' finer_rules.json
submit() { sbatch --parsable "$@"; }
declare -A first last
for name in finer_maps finer_softmax; do
    job=$(submit --job-name="$name" finer_train.sh "$name"); echo "$name: $job"; first[$name]=$job
    for _ in 1 2 3; do job=$(submit --job-name="$name" --dependency="afterany:$job" finer_train.sh "$name"); echo "$name, continue: $job"; done
    last[$name]=$job
done
evaluation() { submit --job-name=finer_eval "$@"; }
a=$(evaluation --dependency="afterany:${first[finer_maps]}" finer_eval.sh if_finished finer_maps); echo "evaluation of maps, if finished after one job: $a"
b=$(evaluation --dependency="afterany:${first[finer_softmax]},afterany:$a" finer_eval.sh if_finished finer_softmax); echo "evaluation of softmax, if finished after one job: $b"
c=$(evaluation --dependency="afterok:${last[finer_maps]},afterany:$a,afterany:$b" finer_eval.sh always finer_maps); echo "evaluation of maps after the last job: $c"
d=$(evaluation --dependency="afterok:${last[finer_softmax]},afterany:$b,afterany:$c" finer_eval.sh always finer_softmax); echo "evaluation of softmax after the last job: $d"
