"""
Re-attach CropAndWeed annotations (boxes, stem points, species) to the released identifiers, from YOUR OWN
copy of CropAndWeed. This repository does not redistribute any CropAndWeed data; it only stores
(image, plant_id) keys, where plant_id is the 0-based row index in data/bboxes/CropAndWeed/<image>.csv.

Sub-commands:
  sample  data/annotations/ -> $GT_DIR/sample.json + round1/ + round2/, the layout that
          annotate_cnw_meristem.py and score_cnw_mde_gt.py expect. The released det_id values index the
          detections of the paper's YOLOv8n (not released); with a retrained detector use --rematch <run>.
  lists   data/training_lists/<name>_<split>.csv -> CSV with image,left,top,right,bottom,stem_x,stem_y
          (the input format of `kp_baseline.py prep`)

Usage:
  export CNW_ROOT=/path/to/cropandweed-dataset
  python attach_cropandweed.py sample
  python attach_cropandweed.py lists --name audited --split train --out ft_train.csv
"""
import argparse
import csv
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd

from paths import CNW, DATA, GT_DIR

sys.path.insert(0, os.path.join(CNW, 'cnw'))


def cnw_rows(image):
    """All annotated plants of one CropAndWeed image: [(left, top, right, bottom, label_id, stem_x, stem_y)]."""
    path = os.path.join(CNW, 'data', 'bboxes', 'CropAndWeed', f'{os.path.splitext(image)[0]}.csv')
    if not os.path.exists(path):
        sys.exit(f'{path} not found - set CNW_ROOT to your CropAndWeed copy (with data/ downloaded)')
    return [tuple(map(float, r[:4])) + (int(r[4]), float(r[5]), float(r[6])) for r in csv.reader(open(path))]


def lookup(image, plant_id):
    l, t, r, b, lab, sx, sy = cnw_rows(image)[int(plant_id)]
    return dict(box=[l, t, r, b], cnw_label=lab, cnw_stem=[sx, sy], diag=float(np.hypot(r - l, b - t)))


def new_det_ids(run):
    """{(image, plant_id): det_id} of a retrained detector, via the IoU matching of score_cnw_mde.py."""
    from argparse import Namespace
    from annotate_cnw_meristem import build_pool
    pool, _ = build_pool(Namespace(run=run, min_diag=0))
    return {(p['image'], int(p['plant_id'])): p['det_id'] for p in pool}


def cmd_sample(a):
    from utilities.datasets import DATASETS
    design = json.load(open(os.path.join(DATA, 'annotations', 'sample_design.json')))
    remap = new_det_ids(a.rematch) if a.rematch else None
    plants, missed = [], 0
    for p in design['plants']:
        if remap is not None:
            k = (p['image'], int(p['plant_id']))
            if k not in remap:
                missed += 1
                continue
            p = {**p, 'det_id': remap[k]}
        q = lookup(p['image'], p['plant_id'])
        stem_off = np.hypot((q['box'][0] + q['box'][2]) / 2 - q['cnw_stem'][0], (q['box'][1] + q['box'][3]) / 2 - q['cnw_stem'][1])
        # consistency check: the released stratum labels must follow from your CropAndWeed copy
        assert p['stem_type'] == ('at_center' if stem_off <= 2 else 'placed'), (p, 'CropAndWeed version differs')
        plants.append(dict(image=p['image'], plant_id=str(p['plant_id']), box=q['box'], cnw_label=q['cnw_label'],
                           species=DATASETS['CropAndWeed'].get_label_name(q['cnw_label']), det_id=p['det_id'],
                           diag=q['diag'], cnw_stem=q['cnw_stem'], stem_type=p['stem_type'], size=p['size']))
    os.makedirs(GT_DIR, exist_ok=True)
    out = {'params': design['params'], 'size_cuts_px': design['size_cuts_box_diagonal_px'],
           'pool_size': design['population_size'], 'plants': plants}
    json.dump(out, open(os.path.join(GT_DIR, 'sample.json'), 'w'), indent=1)
    for r in ('round1', 'round2'):
        shutil.copytree(os.path.join(DATA, 'annotations', r), os.path.join(GT_DIR, r), dirs_exist_ok=True)
    print(f'{len(plants)} plants -> {GT_DIR}/sample.json (+ round1/, round2/)')
    if missed:
        print(f'WARNING: {missed} sampled plants are not matched by the retrained detector and were left out')


def cmd_lists(a):
    ids = pd.read_csv(os.path.join(DATA, 'training_lists', f'{a.name}_{a.split}.csv'))
    rows = []
    for image, g in ids.groupby('image', sort=False):
        cnw = cnw_rows(image)
        for pid in g.plant_id:
            l, t, r, b, _, sx, sy = cnw[pid]
            rows.append((image, l, t, r, b, sx, sy))
    pd.DataFrame(rows, columns=['image', 'left', 'top', 'right', 'bottom', 'stem_x', 'stem_y']).to_csv(a.out, index=False)
    print(f'{len(rows)} plants -> {a.out}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    sp = ap.add_subparsers(dest='cmd', required=True)
    s = sp.add_parser('sample')
    s.add_argument('--rematch', metavar='RUN', default=None,
                   help='retrained detector: take det_id from $WORK_DIR/results/RUN/mde/mde_per_weed.csv '
                        '(written by score_cnw_mde.py) instead of the released ids of the paper\'s detector')
    q = sp.add_parser('lists')
    q.add_argument('--name', choices=['audited', 'all_stem_points'], default='audited')
    q.add_argument('--split', choices=['train', 'val'], required=True)
    q.add_argument('--out', required=True)
    a = ap.parse_args()
    {'sample': cmd_sample, 'lists': cmd_lists}[a.cmd](a)
