#!/usr/bin/env python3
"""
peng_helpers.py - glue between Peng's scripts (kp_baseline.py, fig_examples.py) and this repo.

  lists    FT train/val lists (finetune_florence_meristem.load_plants) -> CSVs for `kp_baseline.py prep`
  dets     YOLO weed detections of the FT run -> CSV for `kp_baseline.py predict`
  kp_run   kp_preds.csv -> results/cropandweed_meristem/<name>/ in run_cnw_meristem format (P1 = KP),
           so score_cnw_mde_gt.py --run <name> scores it exactly like FT
  eval95   annotated plants of the FT run -> eval_95.csv for fig_examples.py
  compare  Table II rows: weighted mean [95% CI], median, <=10/<=20 px, nMDE, paired Wilcoxon p vs FT
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = '/projects/standard/ceyang/shared/FastVLM_YOLOv7'
RES = f'{ROOT}/results/cropandweed_meristem'
sys.path.insert(0, ROOT)


def cmd_lists(a):
    from finetune_florence_meristem import load_plants
    for split, n in (('train', None), ('val', a.val_max)):
        plants = load_plants(split, a.labels)[:n]
        rows = [(os.path.basename(p), *box, *stem) for p, box, stem in plants]
        out = f'{a.out}/{a.prefix}_{split}.csv'
        pd.DataFrame(rows, columns=['image', 'left', 'top', 'right', 'bottom', 'stem_x', 'stem_y']).to_csv(out, index=False)
        print(f'{len(rows)} {split} plants -> {out}')


def cmd_dets(a):
    p = pd.read_csv(f'{RES}/{a.run}/predictions.csv')
    p = p[p.cls == 'Weed'][['image', 'det_id', 'x1', 'y1', 'x2', 'y2']]
    p.to_csv(a.outcsv, index=False)
    print(f'{len(p)} weed detections -> {a.outcsv}')


def cmd_kp_run(a):
    k = pd.read_csv(a.kp_csv)
    p = pd.read_csv(f'{RES}/{a.run}/predictions.csv')[['image', 'det_id', 'cls', 'x1', 'y1', 'x2', 'y2',
                                                         'center_x', 'center_y']]
    p = p.merge(k[['image', 'det_id', 'kp_x', 'kp_y', 'kp_found']], on=['image', 'det_id'], how='left')
    found = p.kp_found == 1  # not found -> NaN, the scorer falls back to C_geo
    p['P1_found'] = p.kp_found
    p['P1_x'], p['P1_y'] = p.kp_x.where(found), p.kp_y.where(found)
    out = f'{RES}/{a.name}'
    os.makedirs(out, exist_ok=True)
    p.drop(columns=['kp_x', 'kp_y', 'kp_found']).to_csv(f'{out}/predictions.csv', index=False)
    weeds = p[p.cls == 'Weed']
    json.dump({'prompts': {'P1': 'KP: YOLOv8n-pose keypoint'},
               'detections/weed': len(weeds), 'P1/point_returned_rate': float(found[p.cls == 'Weed'].mean())},
              open(f'{out}/summary.json', 'w'), indent=2)
    print(f'{int(found.sum())}/{len(weeds)} weeds with a keypoint -> {out}/predictions.csv')


def cmd_eval95(a):
    from annotate_cnw_meristem import GT_DIR
    sample = pd.DataFrame(json.load(open(f'{GT_DIR}/sample.json'))['plants'])[['image', 'plant_id', 'det_id']]
    sample['plant_id'] = sample.plant_id.astype(int)
    d = pd.read_csv(f'{RES}/{a.run}/mde_gt/mde_gt_per_plant.csv').merge(sample, on=['image', 'plant_id'])
    p = pd.read_csv(f'{RES}/{a.run}/predictions.csv')[['image', 'det_id', 'x1', 'y1', 'x2', 'y2']]
    d = d.merge(p, on=['image', 'det_id'])
    d['ft_x'], d['ft_y'] = d.P1_x.fillna(d.cgeo_x), d.P1_y.fillna(d.cgeo_y)
    d = d.rename(columns={'CnW_x': 'stem_x', 'CnW_y': 'stem_y'})
    d[['image', 'x1', 'y1', 'x2', 'y2', 'gt_x', 'gt_y', 'ft_x', 'ft_y', 'stem_x', 'stem_y']].to_csv(a.outcsv, index=False)
    print(f'{len(d)} plants -> {a.outcsv}')


def cmd_compare(a):
    from scipy.stats import wilcoxon
    from score_cnw_mde_gt import weighted_stats
    key = ['image', 'plant_id']
    ft = pd.read_csv(f'{RES}/{a.ft}/mde_gt/mde_gt_per_plant.csv').set_index(key)
    weights = json.load(open(f'{RES}/{a.ft}/mde_gt/mde_gt_summary.json'))['stratum_weights']
    rows = []
    for label, run in [('C_geo', a.ft), ('FT', a.ft)] + [r.split('=') for r in a.runs]:
        run, col = run.split(':') if ':' in run else (run, 'P1')  # LABEL=run[:column], default column P1
        d = pd.read_csv(f'{RES}/{run}/mde_gt/mde_gt_per_plant.csv').set_index(key)
        col = 'cgeo' if label == 'C_geo' else col
        d = d.loc[ft.index]
        m, lo, hi = weighted_stats(d.reset_index(), f'{col}_err', weights, np.random.default_rng(0))
        nm, _, _ = weighted_stats(d.reset_index(), f'{col}_nerr', weights, np.random.default_rng(0))
        e = d[f'{col}_err']
        rows.append({'method': label, 'run': run, 'n': len(e), 'MDE_w': m, 'ci_lo': lo, 'ci_hi': hi,
                     'median': e.median(), 'le10': (e <= 10).mean(), 'le20': (e <= 20).mean(), 'nMDE_w': nm,
                     'p_vs_FT': np.nan if label == 'FT' else wilcoxon(e, ft.P1_err).pvalue,
                     'p_vs_Cgeo': np.nan if label == 'C_geo' else wilcoxon(e, ft.cgeo_err).pvalue})
    t = pd.DataFrame(rows)
    t.to_csv(a.outcsv, index=False, float_format='%.4g')
    with pd.option_context('display.width', 200, 'display.float_format', '{:.3g}'.format):
        print(t.to_string(index=False))
    print(f'\nSaved to {a.outcsv}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('lists'); p.add_argument('--out', default='.'); p.add_argument('--prefix', default='ft')
    p.add_argument('--labels', choices=['cleaned', 'all'], default='cleaned'); p.add_argument('--val_max', type=int, default=536)
    p = sp.add_parser('dets'); p.add_argument('--run', default='florence-finetuned'); p.add_argument('--outcsv', required=True)
    p = sp.add_parser('kp_run'); p.add_argument('--kp_csv', required=True); p.add_argument('--run', default='florence-finetuned')
    p.add_argument('--name', default='kp-yolov8n-pose')
    p = sp.add_parser('eval95'); p.add_argument('--run', default='florence-finetuned'); p.add_argument('--outcsv', required=True)
    p = sp.add_parser('compare'); p.add_argument('--ft', default='florence-finetuned')
    p.add_argument('--runs', nargs='+', default=['FT-all=florence-finetuned-all', 'KP=kp-yolov8n-pose'])
    p.add_argument('--outcsv', required=True)
    a = ap.parse_args()
    {'lists': cmd_lists, 'dets': cmd_dets, 'kp_run': cmd_kp_run, 'eval95': cmd_eval95, 'compare': cmd_compare}[a.cmd](a)
