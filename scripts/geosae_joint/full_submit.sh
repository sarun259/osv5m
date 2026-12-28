#!/bin/bash
# bash full_submit.sh        Submits the whole chain and prints the job ids. Each training job continues where the previous one stopped, and returns
# at once if training is finished.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
submit() { sbatch --parsable "$@"; }
declare -A first last
for head in maps softmax; do
    job=$(submit --job-name="geofull_$head" full_train.sh "$head"); echo "$head: $job"; first[$head]=$job
    for _ in 1 2 3; do job=$(submit --job-name="geofull_$head" --dependency="afterany:$job" full_train.sh "$head"); echo "$head, continue: $job"; done
    last[$head]=$job
done
bash full_submit_eval.sh "${first[maps]}" "${last[maps]}" "${first[softmax]}" "${last[softmax]}"
