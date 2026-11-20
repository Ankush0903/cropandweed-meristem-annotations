"""
Reproduce the paper's meristem-targeting statistics from the released files in data/ alone.

  - annotator repeatability (round 1 vs round 2)
  - MDE of every method against the round-1 meristem clicks: population-weighted mean with stratified-bootstrap
    95% CI, median, share within 10 / 20 px, paired Wilcoxon p vs C_geo and vs FT
  - mean / median MDE by plant size, hit rates within 1 / 2 mm at the nominal ~0.41 mm/px

With --with_cropandweed (needs CNW_ROOT, see attach_cropandweed.py) it also reports what needs CropAndWeed's own
annotations: nMDE (MDE / ground-truth box diagonal), the CropAndWeed stem point scored as a method, and the
stem-point audit (stem point vs annotated meristem per stratum).

The bootstrap draws follow score_cnw_mde_gt.py exactly (one generator seeded 0 per scored run, methods in the
same order), so the CIs match the paper to the printed precision.

Usage:
  python reproduce_tables.py
  CNW_ROOT=/path/to/cropandweed-dataset python reproduce_tables.py --with_cropandweed
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from paths import DATA

MM_PER_PX = 36 / 50 * 1100 / 1920  # 0.4125, nominal: 36 mm sensor, 50 mm lens, ~1.1 m height, 1920 px (not a calibration)
SIZES = ['small', 'medium', 'large']
LABELS = {'cgeo': 'C_geo (YOLOv8 box center)', 'Z0': 'Z0 zero-shot, tight crop', 'Z1': 'Z1 zero-shot "the apical meristem"',
          'Z2': 'Z2 zero-shot "the shoot tip"', 'Z3': 'Z3 zero-shot "the growing tip of the plant"',
          'FT': 'FT fine-tuned Florence-2', 'FT_all': 'FT-all (all stem points)', 'KP': 'KP YOLOv8n-pose (audited)',
          'CnW': 'CropAndWeed stem point'}
# methods in the order score_cnw_mde_gt.py scored them in each run (cgeo, P0, P1..Pn, CnW)
RUNS = [['cgeo', 'Z0', 'Z1', 'Z2', 'Z3', 'CnW'], ['cgeo', 'Z0', 'FT', 'CnW'],
        ['cgeo', 'Z0', 'FT_all', 'CnW'], ['cgeo', 'Z0', 'KP', 'CnW']]


def weighted_stats(d, col, weights, rng, n_boot=5000):
    """Stratum-weighted mean with a stratified-bootstrap 95% CI (identical to score_cnw_mde_gt.py)."""
    groups = [(weights[s], g[col].values) for s, g in d.groupby('stratum') if s in weights]
    total = sum(w for w, _ in groups)
    mean = sum(w * v.mean() for w, v in groups) / total
    boots = np.zeros(n_boot)
    for w, v in groups:
        boots += w / total * rng.choice(v, (n_boot, len(v))).mean(1)
    return mean, *np.percentile(boots, [2.5, 97.5])


def load(with_cnw):
    ann = pd.read_csv(f'{DATA}/annotations/meristem_annotations.csv')
    pts = pd.read_csv(f'{DATA}/predictions/target_points_sampled_plants.csv')
    design = json.load(open(f'{DATA}/annotations/sample_design.json'))
    counts = design['population_count_per_stratum']
    weights = {s: n / design['population_size'] for s, n in counts.items()}
    d = ann.merge(pts, on=['image', 'plant_id', 'det_id'])  # keeps the sample order (matters for the bootstrap)
    assert len(d) == len(ann) == 100
    if with_cnw:
        from attach_cropandweed import lookup
        q = [lookup(i, p) for i, p in zip(d.image, d.plant_id)]
        d['diag'] = [x['diag'] for x in q]
        d['CnW_x'], d['CnW_y'] = [x['cnw_stem'][0] for x in q], [x['cnw_stem'][1] for x in q]
    return d, weights


def repeatability(d):
    r = d[(d.r1_visible == 1) & (d.r2_visible == 1)]
    e = np.hypot(r.r1_x - r.r2_x, r.r1_y - r.r2_y)
    boot = np.median(np.random.default_rng(0).choice(e.values, (5000, len(e))), axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f'Visibility agreement: {(d.r1_visible == d.r2_visible).sum()}/{len(d)} plants; visible in both rounds: n = {len(e)}')
    print(f'Repeatability (round 1 vs round 2): median {e.median():.1f} px (bootstrap 95% CI of the median [{lo:.1f}, {hi:.1f}]), '
          f'mean {e.mean():.1f} px, IQR {e.quantile(.25):.1f}-{e.quantile(.75):.1f} px')
    print('  by size (mean / median, n): ' + ', '.join(
        f'{s} {e[r["size"] == s].mean():.1f} / {e[r["size"] == s].median():.1f} ({(r["size"] == s).sum()})' for s in SIZES))
    return e


def main():
    a = argparse.ArgumentParser(description='reproduce the paper tables from data/')
    a.add_argument('--with_cropandweed', action='store_true')
    args = a.parse_args()
    d, weights = load(args.with_cropandweed)
    print(f'Sampled plants: {len(d)}; meristem visible in round 1 (scored): {int(d.r1_visible.sum())}\n')
    repeatability(d)

    v = d[d.r1_visible == 1].copy()
    methods = [m for m in LABELS if m != 'CnW' or args.with_cropandweed]
    for m in methods:
        x, y = (v[f'{m}_x'], v[f'{m}_y']) if m == 'cgeo' else (v[f'{m}_x'].fillna(v.cgeo_x), v[f'{m}_y'].fillna(v.cgeo_y))
        v[f'{m}_err'] = np.hypot(x - v.r1_x, y - v.r1_y)  # no point returned -> falls back to C_geo
        v[f'{m}_nerr'] = v[f'{m}_err'] / v.diag if 'diag' in v else 0.0  # zeros only keep the bootstrap stream aligned

    stats = {}
    for run in RUNS:
        rng = np.random.default_rng(0)
        for m in run:
            if m == 'CnW' and not args.with_cropandweed:
                continue
            mean, lo, hi = weighted_stats(v, f'{m}_err', weights, rng)
            nmean, _, _ = weighted_stats(v, f'{m}_nerr', weights, rng)
            stats.setdefault(m, (mean, lo, hi, nmean))

    rows = []
    for m in methods:
        e = v[f'{m}_err']
        mean, lo, hi, nmean = stats[m]
        rows.append({'method': LABELS[m], 'mean MDE px [95% CI]': f'{mean:.1f} [{lo:.1f}, {hi:.1f}]',
                     'median px (~mm)': f'{e.median():.1f} ({e.median() * MM_PER_PX:.1f})',
                     '<=10 px': f'{(e <= 10).mean():.0%}', '<=20 px': f'{(e <= 20).mean():.0%}',
                     '<=1 mm': f'{(e * MM_PER_PX <= 1).mean():.0%}', '<=2 mm': f'{(e * MM_PER_PX <= 2).mean():.0%}',
                     **({'nMDE': f'{nmean:.3f}'} if args.with_cropandweed else {}),
                     'p vs C_geo': '' if m == 'cgeo' else f'{wilcoxon(e, v.cgeo_err).pvalue:.2g}',
                     'p vs FT': '' if m == 'FT' else f'{wilcoxon(e, v.FT_err).pvalue:.2g}'})
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 20)
    print(f'\nMDE against round-1 meristem clicks (n = {len(v)}; means population-weighted, shares unweighted)')
    print(pd.DataFrame(rows).to_string(index=False))

    print('\nMean / median MDE (px) by plant size (unweighted)')
    size = pd.DataFrame({s: {LABELS[m]: f'{v.loc[v["size"] == s, f"{m}_err"].mean():.1f} / '
                                       f'{v.loc[v["size"] == s, f"{m}_err"].median():.1f}' for m in methods} for s in SIZES})
    size.loc['n'] = [int((v['size'] == s).sum()) for s in SIZES]
    print(size.to_string())

    if args.with_cropandweed:
        print('\nStem-point audit: CropAndWeed stem point vs annotated meristem, mean / median px (n)')
        audit = pd.DataFrame({s: {t: (lambda g: f'{g.mean():.1f} / {g.median():.1f} ({len(g)})')(
            v.loc[(v['size'] == s) & (v.stem_type == t), 'CnW_err']) for t in ('placed', 'at_center')} for s in SIZES})
        print(audit.to_string())
        sub = v.loc[(v.stem_type == 'placed') & (v['size'] != 'large'), 'CnW_err']
        boot = np.random.default_rng(0).choice(sub.values, (5000, len(sub))).mean(1)
        print(f'placed stem points, small + medium: mean {sub.mean():.1f} px '
              f'[{np.percentile(boot, 2.5):.1f}, {np.percentile(boot, 97.5):.1f}], n = {len(sub)}')

    agg = json.load(open(f'{DATA}/predictions/test_split_aggregates.json'))
    print(f"\nShare of all {agg['weed_detections']} test-split weed detections grounded as the whole plant:")
    for k, x in agg['whole_plant_rate'].items():
        print(f'  {k}: {x:.1%}')


if __name__ == '__main__':
    main()
