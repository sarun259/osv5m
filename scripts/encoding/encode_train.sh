#!/bin/bash
#SBATCH --job-name=osv5m-encode
#SBATCH --partition=mit_normal_gpu
#SBATCH --gpus=l40s:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%j.log
#
# One-time setup, from the repo root on a node with internet access:
#   module load miniforge/25.11.0-0
#   python -m venv ~/envs/osv5m && source ~/envs/osv5m/bin/activate
#   pip install -r scripts/encoding/requirements.txt
#   hf download osv5m/baseline
#   hf download laion/CLIP-ViT-L-14-DataComp.XL-s13B-b90K pytorch_model.bin config.json
#   hf download osv5m/osv5m-wds --repo-type dataset --include "train/*.tar" --local-dir ~/orcd/scratch/osv5m-wds
#
# Then, from the repo root:
#   sbatch scripts/encoding/encode_train.sh --max_shards 10    # quick check on 100k images
#   sbatch scripts/encoding/encode_train.sh                    # everything; resubmit to resume

set -euo pipefail

SHARD_DIR=~/orcd/scratch/osv5m-wds/train
OUTPUT_DIR=~/orcd/scratch/osv5m-encodings

module load miniforge/25.11.0-0  # the default module is now Python 3.14; the venv is 3.12
source ~/envs/osv5m/bin/activate
export HF_HUB_OFFLINE=1  # use the weights downloaded during setup

python scripts/encoding/encode_train.py --shard_dir "$SHARD_DIR" --output_dir "$OUTPUT_DIR" "$@"
python scripts/encoding/evaluate_and_merge.py --output_dir "$OUTPUT_DIR" --merge
