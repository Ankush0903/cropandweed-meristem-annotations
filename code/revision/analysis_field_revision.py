"""
Own-field images, co-author comments 15/16 (reads results/ownfield/hybrid-cv-aug, writes results/revision/field_*):
  * detector (YOLOv8n trained on the augmented field folds, 'cva'): pooled and per-fold recall / precision on the
    132 scored weeds at the paper's matching rule (Hungarian, IoU >= 0.3) and at IoU >= 0.5 (same assignment);
  * all-weed success (missed weed = failure) at both IoU rules;
  * scene-level paired effect FT - box centre on GT boxes (px and % of box diagonal): scene-cluster bootstrap CI.
  python analysis_field_revision.py
"""
import json
import os

import numpy as np
import pandas as pd

ROOT = '/projects/standard/ceyang/shared/FastVLM_YOLOv7'
R = f'{ROOT}/results/ownfield/hybrid-cv-aug'
OUT = f'{ROOT}/results/revision'
rng = np.random.default_rng(0)


def scene_boot_mean(df, col, n=10000):
    g = df.groupby('scene')[col].agg(['sum', 'count'])
    idx = rng.integers(0, len(g), (n, len(g)))
    s, c = g['sum'].to_numpy()[idx].sum(1), g['count'].to_numpy()[idx].sum(1)
    return round(float(df[col].mean()), 2), np.percentile(s / c, [2.5, 97.5]).round(2).tolist()


def main():
    os.makedirs(OUT, exist_ok=True)
    w = pd.read_csv(R + '/per_weed.csv')
    det = pd.read_csv(R + '/detections.csv')
    det = det[det.yolo == 'cva']
    vis = w[w.visible == True].copy()  # noqa: E712
    out = {'n_weeds_scored': len(vis), 'n_weeds_boxed_all': len(w), 'n_scenes': int(vis.scene.nunique()),
           'n_detections': len(det)}
    for thr in (0.3, 0.5):
        hit_all = w.cva_iou >= thr
        hit = vis.cva_iou >= thr
        tp_all = int(hit_all.sum())  # one-to-one assignment, so matched GT boxes = true-positive detections
        per_fold = vis.assign(hit=hit).groupby('fold').agg(n=('hit', 'size'), found=('hit', 'sum'))
        per_fold['recall'] = (per_fold.found / per_fold.n).round(2)
        res = {'recall_scored_weeds': round(float(hit.mean()), 3), 'found': int(hit.sum()),
               'recall_all_boxed_weeds': round(float(hit_all.mean()), 3),
               'precision_vs_boxed_broadleaf': round(tp_all / len(det), 3),
               'per_fold_recall_scored': per_fold.to_dict('index')}
        for m in ('cgeo', 'ft'):
            pct = vis[f'cva_{m}_err'] / vis.diag * 100
            ok = hit & vis[f'cva_{m}_err'].notna()
            res[m] = {'median_pct_diag_found': round(float(pct[ok].median()), 2),
                      'median_px_found': round(float(vis.loc[ok, f'cva_{m}_err'].median()), 1),
                      'all_weeds_le5pct': round(float((ok & (pct <= 5)).mean() * 100), 1),
                      'all_weeds_le10pct': round(float((ok & (pct <= 10)).mean() * 100), 1)}
        out[f'iou_ge_{thr}'] = res
    vis['d_px'] = vis.oracle_ft_err - vis.oracle_cgeo_err
    vis['d_pct'] = (vis.oracle_ft_err - vis.oracle_cgeo_err) / vis.diag * 100
    out['oracle_ft_minus_cgeo_mean_px'] = scene_boot_mean(vis, 'd_px')
    out['oracle_ft_minus_cgeo_mean_pct_diag'] = scene_boot_mean(vis, 'd_pct')
    out['nMDE_aggregation'] = 'per weed: error / diagonal of that weed\'s GT box; medians and shares over weeds'
    json.dump(out, open(f'{OUT}/field_detection_and_effects.json', 'w'), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
