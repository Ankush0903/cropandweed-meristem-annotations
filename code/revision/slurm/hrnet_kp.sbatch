#!/bin/bash
#SBATCH --job-name=hrnet-kp
#SBATCH --account=ceyang
#SBATCH --partition=msigpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch.global/desai211/meristem_rev/logs/%x-%j.out
# Heatmap keypoint baseline (HRNet-W32, audited labels, FT crops), three seeds; each: train -> predict -> score.
set -eo pipefail
ROOT=/projects/standard/ceyang/shared/FastVLM_YOLOv7
S=/scratch.global/desai211/meristem_rev
source /users/9/desai211/miniconda3/etc/profile.d/conda.sh
conda activate yolo_florence
export WANDB_DIR=$S
nvidia-smi -L
cd $ROOT
for SEED in 0 1 2; do
  N=hrnet-w32-s$SEED
  python heatmap_kp.py --seed $SEED --name $N
  python peng_comments/peng_helpers.py kp_run --kp_csv $S/hrnet/$N/preds.csv --name $N
  python score_cnw_mde_gt.py --run $N
done
