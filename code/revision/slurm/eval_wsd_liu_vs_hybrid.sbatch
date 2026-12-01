#!/bin/bash
#SBATCH --job-name=wsd-liu-vs-hybrid
#SBATCH --account=ceyang
#SBATCH --partition=msigpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/projects/standard/ceyang/shared/FastVLM_YOLOv7/slurm/%x-%j.out

# Head-to-head on WSD test10: Liu et al. YOLOv7 + stem regression (retrained, best.pt) vs our hybrid
# (YOLOv8n WSD + WSD-fine-tuned Florence-2), each at conf 0.15 (paper) and 0.25 (our default).
source /users/9/desai211/miniconda3/etc/profile.d/conda.sh
conda activate yolo_florence
cd /projects/standard/ceyang/shared/FastVLM_YOLOv7
export TOKENIZERS_PARALLELISM=false
set -o pipefail  # a failing python step stops the chain even when piped through grep
W=yolo_training_runs/wsd-liu-yolov7-stem-1024/weights/best.pt
F="grep --line-buffered -vE ^torch.Size|^y.view.shape"

python -u eval_wsd_liu.py --weights $W --conf 0.15 --name wsd-liu-yolov7-stem-test10 2>&1 | $F &&
python -u eval_wsd_liu.py --weights $W --conf 0.25 --name wsd-liu-yolov7-stem-test10-conf025 2>&1 | $F &&
python -u eval_wsd.py --only_test10 --yolo yolo_training_runs/wsd-yolov8n-from-cnw-1024/weights/best.pt --imgsz 1024 \
    --conf 0.15 --florence checkpoints/florence-meristem-wsd/best --name wsd-hybrid-florencewsd-test10-conf015 &&
python compare_wsd_liu_vs_hybrid.py --pairs \
    wsd-liu-yolov7-stem-test10:wsd-hybrid-florencewsd-test10-conf015 \
    wsd-liu-yolov7-stem-test10-conf025:wsd-hybrid-florencewsd-test10
