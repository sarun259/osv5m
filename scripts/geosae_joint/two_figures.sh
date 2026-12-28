#!/bin/bash
# bash two_figures.sh [seed]: a short GPU job that draws the same 24 random feature numbers for 15 regions and for 2, without and with a cap
cd "$(dirname "$(readlink -f "$0")")"
seed=${1:-20}
sbatch --job-name=two_maps --time=00:15:00 --mem=24G --output="$HOME/orcd/scratch/osv5m-geosae/joint/two_regions/logs/%x-%j.log" --partition=mit_preemptable --requeue --gpus=1 --cpus-per-task=4 --wrap "
module load miniforge/25.11.0-0; source ~/envs/osv5m/bin/activate
python two_figure_maps.py r15 r2_cap2 --seed $seed --titles '15 regions, no size cap' '2 regions, at most 2 million km² each'
python two_figure_maps.py r15_cap1 r2 --seed $seed --titles '15 regions, at most 1 million km² each' '2 regions, no size cap'"
