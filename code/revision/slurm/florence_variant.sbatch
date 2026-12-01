#!/bin/bash
#SBATCH --account=ceyang
#SBATCH --partition=msigpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/scratch.global/desai211/meristem_rev/logs/%x-%j.out
# Florence-2 fine-tuning variants for the co-author review (comments 21, 22): extra seeds of FT / FT-all and the
# label controls (offcentre, size, count). Same recipe as FT; only --labels / --seed change.
#   sbatch --job-name=<name> --time=HH:MM:SS slurm/florence_variant.sbatch <name> <labels> <seed>
# Checkpoint + W&B files -> scratch; predictions / scores -> results/cropandweed_meristem/<name>/ (no images).
set -eo pipefail
NAME=$1; LABELS=$2; SEED=$3
ROOT=/projects/standard/ceyang/shared/FastVLM_YOLOv7
S=/scratch.global/desai211/meristem_rev
source /users/9/desai211/miniconda3/etc/profile.d/conda.sh
conda activate yolo_florence
export TOKENIZERS_PARALLELISM=false WANDB_DIR=$S
nvidia-smi -L
cd $ROOT
python finetune_florence_meristem.py --labels $LABELS --seed $SEED --out $S/ckpt/$NAME --run_name $NAME-train
python run_cnw_meristem.py --florence $S/ckpt/$NAME/best --prompts "the apical meristem" \
    --context 0.2 --min_crop 64 --no_val --no_images --name $NAME
python score_cnw_mde_gt.py --run $NAME
