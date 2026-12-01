#!/bin/bash
#SBATCH --job-name=wsd-liu-yolov7
#SBATCH --account=ceyang
#SBATCH --partition=msigpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/projects/standard/ceyang/shared/FastVLM_YOLOv7/slurm/%x-%j.out

# Liu et al. (AAAI 2025) YOLOv7 + stem regression, retrained with their train.py on our WSD seed-0 split
# (third_party/WeedStemDetection, utils/ reconstructed: RECONSTRUCTION.md). Paper: SGD lr 1e-3, 300 epochs.
# Resume after a time-out:  sbatch slurm/train_wsd_liu_yolov7.sbatch --resume <run>/weights/last.pt
source /users/9/desai211/miniconda3/etc/profile.d/conda.sh
conda activate yolo_florence
cd /projects/standard/ceyang/shared/FastVLM_YOLOv7/third_party/WeedStemDetection
nvidia-smi

ARGS=(--weights weights/yolov7_training.pt --cfg cfg/training/yolov7.yaml --data data/wsd_stem.yaml
      --hyp data/hyp.wsd.yaml --epochs 300 --batch-size 16 --img-size 1024 1024 --cache-images --workers 8
      --project /projects/standard/ceyang/shared/FastVLM_YOLOv7/yolo_training_runs
      --name wsd-liu-yolov7-stem-1024 --exist-ok)
[ "$1" == "--resume" ] && ARGS=(--resume "$2")
# IDetect prints tensor shapes on every inference forward; drop them from the log
python -u train.py "${ARGS[@]}" 2>&1 | grep --line-buffered -vE "^torch.Size|^y view shape"
exit ${PIPESTATUS[0]}
