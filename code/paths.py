"""Paths shared by all scripts. Override any of them with an environment variable.

CNW_ROOT  clone of https://github.com/cropandweed/cropandweed-dataset with its data/ downloaded
          (images in data/images/, annotations in data/bboxes/CropAndWeed/)
WORK_DIR  where generated files go: YOLO dataset, checkpoints, results, new click annotations
"""
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(REPO, 'data')  # released annotations, lists and predictions

CNW = os.environ.get('CNW_ROOT', os.path.join(REPO, 'cropandweed-dataset'))
WORK = os.environ.get('WORK_DIR', os.path.join(REPO, 'work'))

YOLO_DS = os.path.join(WORK, 'yolo_CropOrWeed2')         # prepare_cropandweed_yolo.py
YOLO_RUNS = os.path.join(WORK, 'yolo_training_runs')     # train_yolo_cropandweed.py
CKPT = os.path.join(WORK, 'checkpoints')                 # finetune_florence_meristem.py
RES = os.path.join(WORK, 'results')                      # run_cnw_meristem.py and the scorers
GT_DIR = os.environ.get('GT_DIR', os.path.join(WORK, 'ground_truth'))  # annotate_cnw_meristem.py
