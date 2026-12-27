#!/bin/bash
#SBATCH --job-name=osv5m-sae
#SBATCH --partition=mit_normal_gpu
#SBATCH --gpus=l40s:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=%x-%j.log
#
# Needs the merged encodings from scripts/encoding, plus this one-time setup on a node with internet access:
#   module load miniforge/25.11.0-0 && source ~/envs/osv5m/bin/activate
#   pip install -r scripts/sae/requirements.txt
#   curl -L -o ~/orcd/scratch/countries.geojson \
#     https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_admin_0_countries.geojson
#
# Then, from the repo root, with <features> <k> and optionally extra training options:
#   sbatch scripts/sae/run_sae.sh 8192 32
# Resubmit the same line to resume: a finished sae.pt is not trained again.

set -euo pipefail

NUM_FEATURES=$1
K=$2
shift 2

ENCODINGS_DIR=~/orcd/scratch/osv5m-encodings
SHARD_DIR=~/orcd/scratch/osv5m-wds/train
COUNTRIES=~/orcd/scratch/countries.geojson
SAE_DIR=~/orcd/scratch/osv5m-sae/features${NUM_FEATURES}_k${K}

module load miniforge/25.11.0-0  # the default module is now Python 3.14; the venv is 3.12
source ~/envs/osv5m/bin/activate
export HF_HUB_OFFLINE=1  # use the weights downloaded during the encoding setup

python scripts/sae/train_sae.py --encodings_dir "$ENCODINGS_DIR" --output_dir "$SAE_DIR" --num_features "$NUM_FEATURES" --k "$K" "$@"
python scripts/sae/evaluate_sae.py --encodings_dir "$ENCODINGS_DIR" --sae_dir "$SAE_DIR"
python scripts/sae/evaluate_cells.py --encodings_dir "$ENCODINGS_DIR" --sae_dir "$SAE_DIR"
python scripts/sae/plot_sae.py --encodings_dir "$ENCODINGS_DIR" --sae_dir "$SAE_DIR" --countries "$COUNTRIES" --shard_dir "$SHARD_DIR"
