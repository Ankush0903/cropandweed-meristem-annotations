#!/bin/bash
#SBATCH --job-name=p2pnet-audited-v2
#SBATCH --account=ceyang
#SBATCH --partition=msigpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch.global/desai211/meristem_rev/logs/%x-%j.out
# v2: only images with audited plants + half the patches contain an audited point (sparse labels collapsed v1).
# P2PNet on the audited stem points with other weeds ignored (co-author comment 1), then the same inference and
# scoring as the all-label P2PNet run. Checkpoints + W&B files -> scratch. Re-submit with --resume to continue.
set -eo pipefail
ROOT=/projects/standard/ceyang/shared/FastVLM_YOLOv7
S=/scratch.global/desai211/meristem_rev
source /users/9/desai211/miniconda3/etc/profile.d/conda.sh
conda activate yolo_florence
export WANDB_DIR=$S
cd $ROOT
nvidia-smi
python train_p2pnet_audited.py --out $S/p2pnet-audited-v2 --audited_images_only --pos_frac 0.5 --run_name p2pnet-audited-v2-train "$@"
python run_cnw_p2pnet.py --weights $S/p2pnet-audited-v2/best.pth --name p2pnet-audited-v2
python score_cnw_mde_gt.py --run p2pnet-audited-v2     # logs the scored run to W&B
