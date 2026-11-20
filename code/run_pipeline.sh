#!/bin/bash
# Full pipeline of the paper, in order. Needs a GPU (an NVIDIA A100 was used) and your own copy of CropAndWeed.
#   export CNW_ROOT=/path/to/cropandweed-dataset     # clone of github.com/cropandweed/cropandweed-dataset, data/ downloaded
#   export WORK_DIR=/path/for/outputs                # default: <repo>/work
#   bash run_pipeline.sh
# Add --no_wandb to the python calls if you do not use Weights & Biases.
set -e
cd "$(dirname "$0")"
export TOKENIZERS_PARALLELISM=false
W=${WORK_DIR:-$(cd .. && pwd)/work}

# 1) YOLO dataset (CropOrWeed2: Crop / Weed), split by recording session
#    -> must reproduce the image lists in data/splits/
python prepare_cropandweed_yolo.py

# 2) YOLOv8n detector, 1024 px
python train_yolo_cropandweed.py

# 3) zero-shot Florence-2: Z0 (tight crop) and Z1-Z3 (context crop, three prompts); match detections to CropAndWeed weeds
python run_cnw_meristem.py --prompts "the apical meristem of the weed" --context 0 --min_crop 0 --name apical-meristem
python run_cnw_meristem.py --name meristem-context
python score_cnw_mde.py --run "$W/results/meristem-context"

# 4) meristem ground truth: the released clicks, linked to the new detector's detections
#    (plants the retrained detector misses are reported and left out)
python attach_cropandweed.py sample --rematch meristem-context

# 5) FT: Florence-2 fine-tuned on the audited stem points (data/training_lists/audited_*.csv)
python finetune_florence_meristem.py
python run_cnw_meristem.py --florence "$W/checkpoints/florence-meristem/best" --prompts "the apical meristem" \
    --context 0.2 --min_crop 64 --no_val --name florence-finetuned

# 6) FT-all ablation: all broadleaf stem points (data/training_lists/all_stem_points_*.csv)
python finetune_florence_meristem.py --labels all --out "$W/checkpoints/florence-meristem-all"
python run_cnw_meristem.py --florence "$W/checkpoints/florence-meristem-all/best" --prompts "the apical meristem" \
    --context 0.2 --min_crop 64 --no_val --name florence-finetuned-all

# 7) KP ablation: YOLOv8n-pose on the audited labels and the same context crops
mkdir -p "$W/kp" && cd "$W/kp"
K=$OLDPWD
python "$K/ablation_helpers.py" lists --out . --prefix ft
python "$K/kp_baseline.py" prep --csv ft_train.csv --images "$CNW_ROOT/data/images" --out kp_ds --split train
python "$K/kp_baseline.py" prep --csv ft_val.csv --images "$CNW_ROOT/data/images" --out kp_ds --split val
python "$K/kp_baseline.py" train --out kp_ds
python "$K/ablation_helpers.py" dets --outcsv yolo_weed_dets_test.csv
python "$K/kp_baseline.py" predict --weights runs/pose/kp/weights/best.pt \
    --dets yolo_weed_dets_test.csv --images "$W/yolo_CropOrWeed2/images/test" --outcsv kp_preds.csv
python "$K/ablation_helpers.py" kp_run --kp_csv kp_preds.csv --name kp-yolov8n-pose
cd "$K"

# 8) score every run against the meristem clicks, ablation table, example figure
for r in apical-meristem meristem-context florence-finetuned florence-finetuned-all kp-yolov8n-pose; do
    [ "$r" = apical-meristem ] || python score_cnw_mde_gt.py --run "$r"
done
python ablation_helpers.py compare --outcsv "$W/results/table_ablations.csv"
python ablation_helpers.py eval95 --outcsv "$W/results/eval_95.csv"
python fig_examples.py --csv "$W/results/eval_95.csv" --images "$CNW_ROOT/data/images" --out "$W/results/fig_examples.png"
