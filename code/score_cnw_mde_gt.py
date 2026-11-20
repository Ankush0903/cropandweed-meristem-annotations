"""
Meristem Deviation Error (MDE) on CropAndWeed broadleaf weeds against human meristem clicks
(annotate_cnw_meristem.py -> $GT_DIR/round1/).

Methods scored on the same YOLO weed detections:
  C_geo   YOLO box center (baseline)
  P0      Florence-2 on the tight YOLO crop, "the apical meristem of the weed" (run 'apical-meristem')
  P1..Pn  Florence-2 on the context crop, one per prompt (run 'meristem-context')
  CnW     CropAndWeed's own stem annotation (dataset label, not a method: shows how well it marks the meristem)

The sample is stratified 2 (CnW stem at box center / placed) x 3 (plant size) with equal quotas, so
population estimates weight each stratum by its share of the eligible pool; CIs use a stratified bootstrap.
Weeds marked "not visible" are excluded. MDE is in native pixels (1920x1088); nMDE = MDE / GT box diagonal.
If $GT_DIR/round2/ exists, click-to-click repeatability (the measurement floor) is reported too.

Outputs in $WORK_DIR/results/<run>/mde_gt/ and the run's W&B run.

Usage:
    python score_cnw_mde_gt.py [--no_wandb]
"""
import argparse
import glob
import json
import os
from argparse import Namespace
from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from annotate_cnw_meristem import GT_DIR, build_pool
from paths import RES


def parse_arguments():
    parser = argparse.ArgumentParser(description='MDE vs human meristem clicks on CropAndWeed')
    parser.add_argument('--run', type=str, default='meristem-context')
    parser.add_argument('--tight_run', type=str, default='apical-meristem', help='run without context (P0)')
    parser.add_argument('--round', type=int, default=1)
    parser.add_argument('--wandb_project', type=str, default='YOLO-Florence-Inference')
    parser.add_argument('--no_wandb', action='store_true')
    return parser.parse_args()


def load_clicks(round_no):
    clicks = {}
    for f in glob.glob(f'{GT_DIR}/round{round_no}/*.json'):
        d = json.load(open(f))
        for pid, v in d['plants'].items():
            clicks[(d['image'], pid)] = v
    return clicks


def weighted_stats(d, col, weights, rng, n_boot=5000):
    """Stratum-weighted mean with a stratified-bootstrap 95% CI."""
    groups = [(weights[s], g[col].values) for s, g in d.groupby('stratum') if s in weights]
    total = sum(w for w, _ in groups)
    mean = sum(w * v.mean() for w, v in groups) / total
    boots = np.zeros(n_boot)
    for w, v in groups:
        boots += w / total * rng.choice(v, (n_boot, len(v))).mean(1)
    return mean, *np.percentile(boots, [2.5, 97.5])


def main():
    args = parse_arguments()
    rng = np.random.default_rng(0)
    sample = json.load(open(f'{GT_DIR}/sample.json'))
    clicks = load_clicks(args.round)

    # population share of each stratum among all eligible weeds
    pool, _ = build_pool(Namespace(**sample['params']))
    pool_counts = Counter(f"{p['stem_type']}/{p['size']}" for p in pool)
    weights = {s: n / len(pool) for s, n in pool_counts.items()}

    summary_in = json.load(open(f'{RES}/{args.run}/summary.json'))
    prompts = summary_in['prompts']
    pred = pd.read_csv(f'{RES}/{args.run}/predictions.csv').set_index(['image', 'det_id'])
    tight_path = f'{RES}/{args.tight_run}/predictions.csv'
    tight = pd.read_csv(tight_path).set_index(['image', 'det_id']) if os.path.exists(tight_path) else None

    rows = []
    for p in sample['plants']:
        c = clicks.get((p['image'], p['plant_id']))
        det = pred.loc[(p['image'], p['det_id'])]
        r = dict(image=p['image'], plant_id=p['plant_id'], species=p['species'], stem_type=p['stem_type'],
                 size=p['size'], stratum=f"{p['stem_type']}/{p['size']}", diag=p['diag'],
                 visible=bool(c and c['visible']), gt_x=c and c['x'], gt_y=c and c['y'],
                 cgeo_x=det.center_x, cgeo_y=det.center_y, CnW_x=p['cnw_stem'][0], CnW_y=p['cnw_stem'][1])
        if tight is not None:
            t = tight.loc[(p['image'], p['det_id'])]
            assert np.allclose([t.x1, t.y1, t.x2, t.y2], [det.x1, det.y1, det.x2, det.y2]), 'runs differ'
            # the paper's tight run was made by an earlier run_cnw_meristem.py that wrote vlm_x/vlm_y;
            # rerunning the current script with --context 0 --min_crop 0 writes P1_x/P1_y
            r['P0_x'], r['P0_y'] = (t.vlm_x, t.vlm_y) if 'vlm_x' in t else (t.P1_x, t.P1_y)
        for k in prompts:
            r[f'{k}_x'], r[f'{k}_y'] = det[f'{k}_x'], det[f'{k}_y']
        rows.append(r)
    d = pd.DataFrame(rows)
    n_hidden = int((~d.visible).sum())
    d = d[d.visible].copy()

    methods = {'cgeo': 'C_geo: YOLO box center (baseline)'}
    if tight is not None:
        methods['P0'] = 'P0: Florence-2, tight crop, "the apical meristem of the weed"'
    methods.update({k: f'{k}: Florence-2, context crop, "{v}"' for k, v in prompts.items()})
    methods['CnW'] = 'CropAndWeed stem label (dataset annotation)'
    for m in methods:
        x = d[f'{m}_x'].fillna(d.cgeo_x) if m != 'cgeo' else d.cgeo_x  # no point -> fall back to C_geo
        y = d[f'{m}_y'].fillna(d.cgeo_y) if m != 'cgeo' else d.cgeo_y
        d[f'{m}_err'] = np.hypot(x - d.gt_x, y - d.gt_y)
        d[f'{m}_nerr'] = d[f'{m}_err'] / d.diag

    table, summary = [], {'n_annotated': len(d), 'n_not_visible': n_hidden, 'pool_size': len(pool),
                          'stratum_weights': weights, 'prompts': prompts}
    for m, label in methods.items():
        e = d[f'{m}_err']
        wmean, lo, hi = weighted_stats(d, f'{m}_err', weights, rng)
        nmean, nlo, nhi = weighted_stats(d, f'{m}_nerr', weights, rng)
        r = {'method': label, 'n': len(e),
             'MDE_px_weighted': wmean, 'ci95_lo': lo, 'ci95_hi': hi,
             'MDE_px_sample_mean': e.mean(), 'MDE_px_sd': e.std(ddof=1), 'MDE_px_median': e.median(),
             'nMDE_weighted': nmean, 'nMDE_ci95_lo': nlo, 'nMDE_ci95_hi': nhi, 'nMDE_median': d[f'{m}_nerr'].median(),
             'within_10px': (e <= 10).mean(), 'within_20px': (e <= 20).mean(), 'within_50px': (e <= 50).mean(),
             'wilcoxon_p_vs_cgeo': np.nan if m == 'cgeo' else wilcoxon(e, d.cgeo_err).pvalue}
        table.append(r)
        summary.update({f'mde_gt/{m}/{k}': float(v) for k, v in r.items() if k not in ('method',)})
    t = pd.DataFrame(table)

    # mean MDE per stratum (rows) x method (columns)
    strata = d.groupby('stratum').agg(n=('cgeo_err', 'size'), **{m: (f'{m}_err', 'mean') for m in methods})
    strata.insert(1, 'pool_share', [weights.get(s, np.nan) for s in strata.index])

    # repeatability floor (round 2 vs round 1)
    other = load_clicks(2 if args.round == 1 else 1)
    if other:
        rep = [np.hypot(c['x'] - other[k]['x'], c['y'] - other[k]['y']) for k, c in clicks.items()
               if c['visible'] and k in other and other[k]['visible']]
        summary.update({'floor/n': len(rep), 'floor/mean_px': float(np.mean(rep)), 'floor/median_px': float(np.median(rep))})

    out = f'{RES}/{args.run}/mde_gt'
    os.makedirs(out, exist_ok=True)
    d.to_csv(f'{out}/mde_gt_per_plant.csv', index=False)
    t.to_csv(f'{out}/mde_gt_table.csv', index=False, float_format='%.4f')
    strata.to_csv(f'{out}/mde_gt_strata.csv', float_format='%.4f')
    with open(f'{out}/mde_gt_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print(f'annotated weeds: {len(d)} visible, {n_hidden} not visible; pool {len(pool)} eligible weeds\n')
    cols = ['method', 'MDE_px_weighted', 'ci95_lo', 'ci95_hi', 'MDE_px_median', 'nMDE_weighted', 'nMDE_median',
            'within_20px', 'within_50px', 'wilcoxon_p_vs_cgeo']
    with pd.option_context('display.width', 250, 'display.max_columns', 20, 'display.max_colwidth', 70,
                           'display.float_format', '{:.3g}'.format):
        print(t[cols].to_string(index=False))
        print('\nmean MDE (px) per stratum:')
        print(strata.to_string())
    if other:
        print(f"\nrepeatability floor: median {summary['floor/median_px']:.1f} px (n={summary['floor/n']})")
    print(f'\nSaved to {out}')

    if not args.no_wandb:
        import wandb
        api = wandb.Api()
        runs = api.runs(f'{api.default_entity}/{args.wandb_project}', filters={'display_name': args.run},
                        order='-created_at')
        kw = dict(id=runs[0].id, resume='must') if len(runs) else dict(name=args.run)
        run = wandb.init(project=args.wandb_project, job_type='mde', **kw)
        run.summary.update(summary)
        run.log({'mde_gt_table': wandb.Table(dataframe=t),
                 'mde_gt_strata': wandb.Table(dataframe=strata.reset_index()),
                 'mde_gt_per_plant': wandb.Table(dataframe=d)})
        run.finish()


if __name__ == '__main__':
    main()
