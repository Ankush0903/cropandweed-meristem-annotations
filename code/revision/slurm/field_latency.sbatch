#!/bin/bash
#SBATCH --job-name=field-latency
#SBATCH --account=ceyang
#SBATCH --partition=msigpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch.global/desai211/meristem_rev/logs/%x-%j.out
# 1) KP / FT-all (and larger KP if trained) on the 132 own-field weeds, GT boxes, no retraining.
# 2) Parameters + A100 latency of every compared model. Both log to W&B (YOLO-Florence-Inference).
#   sbatch slurm/field_latency.sbatch [extra-baselines-name]
set -eo pipefail
ROOT=/projects/standard/ceyang/shared/FastVLM_YOLOv7
S=/scratch.global/desai211/meristem_rev
NAME=${1:-extra-baselines}
source /users/9/desai211/miniconda3/etc/profile.d/conda.sh
conda activate yolo_florence
export WANDB_DIR=$S TOKENIZERS_PARALLELISM=false
cd $ROOT
nvidia-smi -L
KP="kp-yolov8n-pose=$ROOT/peng_comments/runs/pose/kp/weights/best.pt"
for m in m l; do
  w=$S/runs/pose/kp-yolov8$m-pose/weights/best.pt
  [ -f $w ] && KP="$KP kp-yolov8$m-pose=$w"
done
python eval_ownfield_extra.py --name $NAME --kp $KP
python bench_latency.py
