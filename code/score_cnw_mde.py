"""
Meristem Deviation Error (MDE) for the CropAndWeed YOLO + Florence-2 run (run_cnw_meristem.py).

Ground truth: the human-annotated stem position of every weed in the CropAndWeed bbox CSVs
(Left, Top, Right, Bottom, Label ID, Stem X, Stem Y). Each YOLO weed detection is matched
one-to-one to a ground-truth weed (CropOrWeed2 'Weed') by greedy IoU >= --match_iou; unmatched
detections have no ground-truth point and are not scored.

MDE = Euclidean distance (px, native 1920x1088) between a method's point and the GT stem.
Methods: C_geo = YOLO box center (baseline) and one VLM point per prompt (P1, P2, ...).
Also reported: MDE normalised by the GT box diagonal, and MDE split by whether Florence grounded
a part of the weed or the whole weed.

Outputs in <run>/mde/: mde_per_weed.csv, mde_summary.json, mde_table.csv; logged to the run's W&B run.

Usage:
    python score_cnw_mde.py
    python score_cnw_mde.py --run $WORK_DIR/results/apical-meristem
"""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from paths import CNW, RES
sys.path.insert(0, f'{CNW}/cnw')
from utilities.datasets import DATASETS  # noqa: E402


def parse_arguments():
    parser = argparse.ArgumentParser(description='MDE of YOLO + Florence-2 meristem points vs CropAndWeed stems')
    parser.add_argument('--run', type=str, default=f'{RES}/meristem-context')
    parser.add_argument('--variant', type=str, default='CropOrWeed2')
    parser.add_argument('--match_iou', type=float, default=0.5)
    parser.add_argument('--wandb_project', type=str, default='YOLO-Florence-Inference')
    parser.add_argument('--no_wandb', action='store_true')
    return parser.parse_args()


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def gt_weeds(image, variant):
    """GT weed boxes + stem points of one image."""
    weed_id = next(k for k in variant.get_label_ids() if variant.get_label_name(k) == 'Weed')
    out = []
    with open(f'{CNW}/data/bboxes/CropAndWeed/{os.path.splitext(image)[0]}.csv', newline='') as f:
        for left, top, right, bottom, label, sx, sy in csv.reader(f):
            if variant.get_mapped_id(int(label)) == weed_id:
                out.append(([float(left), float(top), float(right), float(bottom)], float(sx), float(sy)))
    return out


def match(dets, gts, thr):
    """Greedy one-to-one matching by IoU -> {det_index: gt_index}."""
    pairs = sorted(((iou(d, g[0]), i, j) for i, d in enumerate(dets) for j, g in enumerate(gts)), reverse=True)
    used_d, used_g, out = set(), set(), {}
    for v, i, j in pairs:
        if v < thr:
            break
        if i not in used_d and j not in used_g:
            out[i] = j
            used_d.add(i)
            used_g.add(j)
    return out


def ci(values, rng):
    means = rng.choice(values, (5000, len(values))).mean(1)
    return np.percentile(means, [2.5, 97.5])


def main():
    args = parse_arguments()
    variant = DATASETS[args.variant]
    summary_in = json.load(open(f'{args.run}/summary.json'))
    prompts = summary_in.get('prompts') or {}
    pred = pd.read_csv(f'{args.run}/predictions.csv')
    if not prompts:  # first run: single prompt stored as vlm_x / vlm_y
        prompts = {'VLM': 'the apical meristem of the weed'}
        pred = pred.rename(columns={'vlm_x': 'VLM_x', 'vlm_y': 'VLM_y', 'vlm_box_area_frac': 'VLM_area_vs_box'})
    keys = list(prompts)
    weeds = pred[pred.cls == 'Weed']

    # match detections to GT weeds
    records, n_gt = [], 0
    for image, g in weeds.groupby('image'):
        gts = gt_weeds(image, variant)
        n_gt += len(gts)
        dets = g[['x1', 'y1', 'x2', 'y2']].values.tolist()
        for i, j in match(dets, gts, args.match_iou).items():
            row = g.iloc[i]
            box, sx, sy = gts[j]
            rec = dict(image=image, det_id=int(row.det_id), conf=row.conf, iou=round(iou(dets[i], box), 4),
                       gt_x1=box[0], gt_y1=box[1], gt_x2=box[2], gt_y2=box[3], gt_stem_x=sx, gt_stem_y=sy,
                       gt_diag=float(np.hypot(box[2] - box[0], box[3] - box[1])),
                       cgeo_x=row.center_x, cgeo_y=row.center_y)
            for k in keys:
                rec[f'{k}_x'], rec[f'{k}_y'] = row[f'{k}_x'], row[f'{k}_y']
                rec[f'{k}_area_vs_box'] = row.get(f'{k}_area_vs_box', np.nan)
            records.append(rec)
    # images where YOLO found no weed still contribute GT weeds (missed)
    for image in set(pred.image) - set(weeds.image):
        n_gt += len(gt_weeds(image, variant))
    d = pd.DataFrame(records)

    methods = {'cgeo': 'C_geo (YOLO box center, baseline)', **{k: f'{k}: "{p}"' for k, p in prompts.items()}}
    for m in methods:
        x = d.cgeo_x if m == 'cgeo' else d[f'{m}_x'].fillna(d.cgeo_x)  # no point -> fall back to C_geo
        y = d.cgeo_y if m == 'cgeo' else d[f'{m}_y'].fillna(d.cgeo_y)
        d[f'{m}_err'] = np.hypot(x - d.gt_stem_x, y - d.gt_stem_y)
        d[f'{m}_nerr'] = d[f'{m}_err'] / d.gt_diag

    rng = np.random.default_rng(0)
    table, summary = [], {'gt_weeds': n_gt, 'weed_detections': len(weeds), 'matched_weeds': len(d),
                          'match_iou': args.match_iou, 'prompts': prompts}
    for m, label in methods.items():
        e, ne = d[f'{m}_err'].values, d[f'{m}_nerr'].values
        lo, hi = ci(e, rng)
        r = {'method': label, 'n': len(e),
             'MDE_mean_px': e.mean(), 'MDE_sd_px': e.std(ddof=1), 'MDE_ci95_lo': lo, 'MDE_ci95_hi': hi,
             'MDE_median_px': np.median(e), 'MDE_mean_px_at_640w': e.mean() / 3,
             'nMDE_mean': ne.mean(), 'nMDE_median': np.median(ne),
             'within_10px': (e <= 10).mean(), 'within_20px': (e <= 20).mean(), 'within_50px': (e <= 50).mean(),
             'wilcoxon_p_vs_cgeo': np.nan if m == 'cgeo' else wilcoxon(e, d.cgeo_err).pvalue}
        if m != 'cgeo':
            part = d[f'{m}_area_vs_box'] <= 0.8  # Florence grounded a part of the weed, not all of it
            r.update({'part_grounded_rate': part.mean(),
                      'MDE_mean_px_part_grounded': d.loc[part, f'{m}_err'].mean(),
                      'cgeo_MDE_mean_px_same_weeds': d.loc[part, 'cgeo_err'].mean(),
                      'MDE_mean_px_whole_grounded': d.loc[~part, f'{m}_err'].mean()})
        table.append(r)
        for k, v in r.items():
            if k != 'method':
                summary[f'mde/{m}/{k}'] = float(v)

    out = f'{args.run}/mde'
    os.makedirs(out, exist_ok=True)
    d.to_csv(f'{out}/mde_per_weed.csv', index=False)
    t = pd.DataFrame(table)
    t.to_csv(f'{out}/mde_table.csv', index=False, float_format='%.4f')
    with open(f'{out}/mde_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print(f'GT weeds: {n_gt}  weed detections: {len(weeds)}  matched (IoU>={args.match_iou}): {len(d)}\n')
    cols = ['method', 'MDE_mean_px', 'MDE_ci95_lo', 'MDE_ci95_hi', 'MDE_median_px', 'nMDE_median',
            'within_10px', 'within_20px', 'wilcoxon_p_vs_cgeo', 'part_grounded_rate',
            'MDE_mean_px_part_grounded', 'cgeo_MDE_mean_px_same_weeds']
    with pd.option_context('display.width', 250, 'display.max_columns', 20, 'display.float_format', '{:.3g}'.format):
        print(t[[c for c in cols if c in t]].to_string(index=False))
    print(f'\nSaved to {out}')

    if not args.no_wandb:
        import wandb
        api = wandb.Api()
        name = os.path.basename(os.path.normpath(args.run))
        runs = api.runs(f'{api.default_entity}/{args.wandb_project}', filters={'display_name': name},
                        order='-created_at')
        kw = dict(id=runs[0].id, resume='must') if len(runs) else dict(name=name)
        run = wandb.init(project=args.wandb_project, job_type='mde', **kw)
        run.summary.update(summary)
        run.log({'mde_table': wandb.Table(dataframe=t), 'mde_per_weed': wandb.Table(dataframe=d)})
        run.finish()


if __name__ == '__main__':
    main()
