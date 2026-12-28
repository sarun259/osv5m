#!/bin/bash
# bash full_submit_eval.sh <first maps job> <last maps job> <first softmax job> <last softmax job>
# Usually the first training job finishes everything. Then the first two evaluations run right after it, without waiting for the unneeded
# continuation jobs to get through the queue. The other two cover training that took several jobs, and do nothing if scoring is done.
# No two evaluations run at once, so no model is scored twice.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
submit() { sbatch --parsable --job-name=geofull_eval "$@"; }
a=$(submit --dependency="afterany:$1" full_eval.sh if_finished maps published); echo "evaluation, if finished after one job: $a"
b=$(submit --dependency="afterany:$3,afterany:$a" full_eval.sh if_finished softmax); echo "baseline, if finished after one job: $b"
c=$(submit --dependency="afterok:$2,afterany:$a,afterany:$b" full_eval.sh always maps published); echo "evaluation after the last job: $c"
d=$(submit --dependency="afterok:$4,afterany:$b,afterany:$c" full_eval.sh always softmax); echo "baseline after the last job: $d"
