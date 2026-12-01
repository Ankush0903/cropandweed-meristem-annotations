#!/bin/bash
#SBATCH --account=ceyang
#SBATCH --partition=msigpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch.global/desai211/meristem_rev/logs/%x-%j.out
# Ma et al. (2026) re-implementation: full-image YOLOv8n-pose + ExG-ExR channel + EPA loss (or --plain), then score.
#   sbatch --job-name=<name> slurm/ma_epa.sbatch <name> [--plain]
set -eo pipefail
NAME=$1; shift
ROOT=/projects/standard/ceyang/shared/FastVLM_YOLOv7
S=/scratch.global/desai211/meristem_rev
source /users/9/desai211/miniconda3/etc/profile.d/conda.sh
conda activate yolo_florence
export WANDB_DIR=$S PYTHONPATH=$ROOT
nvidia-smi -L
cd $S   # ultralytics downloads (AMP check) land on scratch
python $ROOT/ma_epa.py --name $NAME --workers 12 "$@"
cd $ROOT
python peng_comments/peng_helpers.py kp_run --kp_csv $S/ma_runs/$NAME/preds.csv --name $NAME
python score_cnw_mde_gt.py --run $NAME
