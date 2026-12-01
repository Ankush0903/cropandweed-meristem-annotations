#!/bin/bash
#SBATCH --account=ceyang
#SBATCH --partition=msigpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=10:00:00
#SBATCH --output=/scratch.global/desai211/meristem_rev/logs/%x-%j.out
# Keypoint (YOLO-pose) variants for the co-author review: larger models, extra seeds, all-label training.
# Same crops / jitter / 320 px / 100 epochs / patience 20 / selection rule as the original KP (peng_comments/run_kp.sh).
#   sbatch --job-name=<name> slurm/kp_variant.sbatch <name> <pose weights> <seed> <cleaned|all>
# Bulky outputs (crops, runs, W&B files) -> scratch; small result CSVs -> results/cropandweed_meristem/<name>/.
set -eo pipefail
NAME=$1; MODEL=$2; SEED=$3; LABELS=$4
ROOT=/projects/standard/ceyang/shared/FastVLM_YOLOv7
S=/scratch.global/desai211/meristem_rev
CNW_IMG=$ROOT/Dataset/cropandweed-dataset/data/images
TEST_IMG=$ROOT/Dataset/yolo_CropOrWeed2/images/test
source /users/9/desai211/miniconda3/etc/profile.d/conda.sh
conda activate yolo_florence
export WANDB_DIR=$S
nvidia-smi -L
cd $S

if [ "$LABELS" = "cleaned" ]; then
  DS=$ROOT/peng_comments/kp_ds          # the original KP crops (audited labels), read only
else
  DS=$S/kp_ds_all                        # all broadleaf stem labels >= 40 px (FT-all's training set)
  if [ ! -f $DS/kp.yaml ]; then
    python $ROOT/peng_comments/peng_helpers.py lists --out $S --prefix ftall --labels all
    python $ROOT/peng_comments/kp_baseline.py prep --csv $S/ftall_train.csv --images $CNW_IMG --out $DS --split train
    python $ROOT/peng_comments/kp_baseline.py prep --csv $S/ftall_val.csv --images $CNW_IMG --out $DS --split val
  fi
fi

python $ROOT/peng_comments/kp_baseline.py train --out $DS --model $S/$MODEL --seed $SEED \
    --run $NAME --name $NAME --wandb_project YOLO-Florence-Inference
mkdir -p $S/$NAME
python $ROOT/peng_comments/kp_baseline.py predict --weights $S/runs/pose/$NAME/weights/best.pt \
    --dets $ROOT/peng_comments/yolo_weed_dets_test.csv --images $TEST_IMG --outcsv $S/$NAME/kp_preds.csv
python $ROOT/peng_comments/peng_helpers.py kp_run --kp_csv $S/$NAME/kp_preds.csv --name $NAME
cd $ROOT && python score_cnw_mde_gt.py --run $NAME     # logs the scored run to W&B (YOLO-Florence-Inference)
