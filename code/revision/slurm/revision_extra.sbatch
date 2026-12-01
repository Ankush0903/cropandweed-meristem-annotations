#!/bin/bash
#SBATCH --job-name=revision-extra
#SBATCH --account=ceyang
#SBATCH --partition=msigpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch.global/desai211/meristem_rev/logs/%x-%j.out
# Remaining co-author comments: 32 latency of HRNet / SegFormer / Ma et al.; 26/34 HRNet on the own-field images
# (GT boxes); 33 WSD same-detector comparison (Florence-2 on the YOLOv7 boxes of the Liu et al. reimplementation).
# Each step runs on its own; all runs log to W&B.
ROOT=/projects/standard/ceyang/shared/FastVLM_YOLOv7
S=/scratch.global/desai211/meristem_rev
source /users/9/desai211/miniconda3/etc/profile.d/conda.sh
conda activate yolo_florence
export WANDB_DIR=$S TOKENIZERS_PARALLELISM=false
cd $ROOT
nvidia-smi

echo "== latency"; python -u bench_latency.py --extra_only || echo "STEP FAILED: latency"
echo "== field HRNet"; python -u eval_ownfield_extra.py --ftall '' --kp --name extra-hrnet \
    --hrnet hrnet-w32-s0=$S/hrnet/hrnet-w32-s0/best.pt hrnet-w32-s1=$S/hrnet/hrnet-w32-s1/best.pt \
            hrnet-w32-s2=$S/hrnet/hrnet-w32-s2/best.pt || echo "STEP FAILED: field HRNet"
echo "== WSD same detector"; python -u eval_wsd_liu.py --conf 0.15 --florence checkpoints/florence-meristem-wsd/best \
    --name wsd-liu-yolov7-stem-test10-samedet 2>&1 | grep --line-buffered -vE '^torch.Size|^y.view.shape' \
    || echo "STEP FAILED: WSD"
