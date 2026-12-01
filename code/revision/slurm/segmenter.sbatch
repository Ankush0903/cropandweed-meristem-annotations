#!/bin/bash
#SBATCH --job-name=segformer
#SBATCH --account=ceyang
#SBATCH --partition=msigpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --output=/scratch.global/desai211/meristem_rev/logs/%x-%j.out
# Trained-segmenter mask-centroid baseline: SegFormer-B2 soil/crop/weed -> weed-pixel centroid in the YOLO box -> score.
set -eo pipefail
ROOT=/projects/standard/ceyang/shared/FastVLM_YOLOv7
S=/scratch.global/desai211/meristem_rev
source /users/9/desai211/miniconda3/etc/profile.d/conda.sh
conda activate yolo_florence
export WANDB_DIR=$S
nvidia-smi -L
cd $ROOT
python train_segmenter.py --name segformer-b2 --workers 12
python peng_comments/peng_helpers.py kp_run --kp_csv $S/segmenter/segformer-b2/preds.csv --name segformer-b2-centroid
python score_cnw_mde_gt.py --run segformer-b2-centroid
