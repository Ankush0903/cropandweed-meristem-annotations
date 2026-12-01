"""
Confirmatory scoring of the held-out CropAndWeed sample, exactly as fixed in ground_truth/heldout/PROTOCOL.md
(co-author comments 19/37). Run ONLY after annotation is complete; nothing here may be tuned on its output.

  * Matching: YOLOv8n weed detections (the florence-finetuned run's predictions.csv, which covers every test image)
    to ground-truth CropOrWeed2 weed boxes in the same image, greedy by IoU >= 0.5 (one-to-one).
  * Visible plants: annotator 1 marks visible (and annotator 2, if round 2 exists). Primary ground truth: annotator 1;
    mean of both clicks as a sensitivity analysis.
  * Primary endpoint: on detected visible plants, mean MDE of FT minus C_geo (px); 95% CI from a session-cluster
    bootstrap; p from a session-level sign-flip test. Simple random sample -> unweighted (one stratum).
  * Secondary: median, <=10 / <=20 px, nMDE; FT vs every other method (same tests) with Holm correction;
    all-weed success (point <= 10 px, missed weed = failure).

  python score_heldout.py                    # -> results/heldout/
  python score_heldout.py --simulate         # code test with random in-box fake clicks -> scratchpad only
"""
import argparse
import csv
import json
import os

import numpy as np
import pandas as pd

import analysis_revision as AR
from annotate_cnw_meristem import CNW, DATASETS, GT_DIR

HO = f'{GT_DIR}/heldout'
ROOT = AR.ROOT
RES = AR.RES


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def match(sample):
    """plant -> YOLO det_id (or None) via greedy one-to-one IoU >= 0.5 over ALL GT weeds and weed dets of the image."""
    cow2 = DATASETS['CropOrWeed2']
    pred = pd.read_csv(f'{RES}/florence-finetuned/predictions.csv')
    pred = pred[pred.cls == 'Weed']
    out = {}
    for im in sorted({p['image'] for p in sample}):
        gts = [(str(i), tuple(map(float, row[:4]))) for i, row in
               enumerate(csv.reader(open(f'{CNW}/data/bboxes/CropAndWeed/{im[:-4]}.csv')))
               if cow2.mapping.get(int(row[4])) == 1]
        dets = [(int(r.det_id), (r.x1, r.y1, r.x2, r.y2)) for r in pred[pred.image == im].itertuples()]
        pairs = sorted(((iou(g, d), gi, di) for gi, g in gts for di, d in dets), reverse=True)
        used_g, used_d = set(), set()
        for s, gi, di in pairs:
            if s < 0.5:
                break
            if gi in used_g or di in used_d:
                continue
            used_g.add(gi); used_d.add(di)
            out[(im, gi)] = di
    return {(p['image'], str(p['plant_id'])): out.get((p['image'], str(p['plant_id']))) for p in sample}


def load_round(n, simulate, sample):
    if simulate:
        rng = np.random.default_rng(n)
        # random points inside each box: tests the code without revealing any method's held-out accuracy
        return {(p['image'], str(p['plant_id'])): {'x': rng.uniform(p['box'][0], p['box'][2]),
                                                   'y': rng.uniform(p['box'][1], p['box'][3]), 'visible': True}
                for p in sample}
    clicks = {}
    for f in os.listdir(f'{HO}/round{n}') if os.path.isdir(f'{HO}/round{n}') else []:
        d = json.load(open(f'{HO}/round{n}/{f}'))
        for pid, v in d['plants'].items():
            clicks[(d['image'], str(pid))] = v
    return clicks


def holm(ps):
    order = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--simulate', action='store_true')
    ap.add_argument('--out', default=f'{ROOT}/results/heldout')
    ap.add_argument('--primary_only', action='store_true',
                    help='score only the primary endpoint (C_geo and FT, both frozen in the original protocol)')
    a = ap.parse_args()
    if a.primary_only:
        a.out = f'{a.out}/primary'
    if a.simulate:
        a.out = '/tmp/claude-82069/-projects-standard-ceyang-shared-FastVLM-YOLOv7/8a5b0856-aa90-4acf-bac1-2b0dd32ac491/scratchpad/heldout_sim'
    sample = json.load(open(f'{HO}/sample.json'))['plants']
    r1, r2 = load_round(1, a.simulate, sample), load_round(2, a.simulate, sample)
    missing = [k for k in ((p['image'], str(p['plant_id'])) for p in sample) if k not in r1]
    if missing and not a.simulate:
        raise SystemExit(f'{len(missing)} of {len(sample)} plants have no round-1 click yet; finish annotation first.')
    dets = match(sample)

    # one row per sampled plant, with every method's point on its matched YOLO detection
    rows = []
    for p in sample:
        k = (p['image'], str(p['plant_id']))
        c1, c2 = r1.get(k, {}), r2.get(k)
        vis = bool(c1.get('visible')) and (c2 is None or bool(c2.get('visible')))
        rows.append(dict(image=p['image'], plant_id=k[1], det_id=dets[k], label=p['cnw_label'], box=p['box'],
                         diag=p['diag'], size=p['size'], stem_type=p['stem_type'], visible=vis,
                         gt_x=c1.get('x'), gt_y=c1.get('y'),
                         gt2_x=c2.get('x') if c2 else None, gt2_y=c2.get('y') if c2 else None,
                         cnw_x=p['cnw_stem'][0], cnw_y=p['cnw_stem'][1]))
    base = pd.DataFrame(rows)
    base['session'] = base.image.map(AR.session)
    base['stratum'] = 'all'
    det = base[base.det_id.notna() & base.visible].copy()
    det['det_id'] = det.det_id.astype(int)
    pred = pd.read_csv(f'{RES}/florence-finetuned/predictions.csv').set_index(['image', 'det_id'])
    yb = [pred.loc[(r.image, r.det_id)] for r in det.itertuples()]
    det['cgeo_x'], det['cgeo_y'] = [y.center_x for y in yb], [y.center_y for y in yb]
    det['ybox'] = [(y.x1, y.y1, y.x2, y.y2) for y in yb]
    methods = dict(AR.METHODS)
    methods.update({k: v for k, v in AR.OPTIONAL.items() if os.path.exists(f'{RES}/{v[0]}/predictions.csv')})
    methods = {k: v for k, v in methods.items() if v[0] not in ('apical-meristem', 'meristem-context', 'grounding-dino')
               or os.path.exists(f'{RES}/{v[0]}/predictions.csv')}
    # Addendum 5: a method with no target for any held-out image would silently become C_geo -> not scored
    # (Grounding DINO, which is not in the protocol, was only run on the exploratory images)
    sample_ims = {p['image'] for p in sample}
    for k, (run, col) in list(methods.items()):
        if col not in ('cgeo', 'CnW'):
            f = f'{RES}/{run}/predictions_heldout.csv'
            d = pd.read_csv(f if os.path.exists(f) else f'{RES}/{run}/predictions.csv')
            if not d.image.isin(sample_ims).any():
                print(f'not scored (no held-out predictions): {k}')
                del methods[k]
    if a.primary_only:
        methods = {k: methods[k] for k in ('C_geo', 'FT')}
    cache = {}
    for name, (run, col) in methods.items():
        if col == 'cgeo':
            det[f'{name}|x'], det[f'{name}|y'] = det.cgeo_x, det.cgeo_y
            continue
        if col == 'CnW':
            det[f'{name}|x'], det[f'{name}|y'] = det.cnw_x, det.cnw_y
            continue
        if run not in cache:  # P2PNet: per-plant targets for the held-out sample (p2pnet_heldout.py, Addendum 5)
            f = f'{RES}/{run}/predictions_heldout.csv'
            cache[run] = pd.read_csv(f if os.path.exists(f) else f'{RES}/{run}/predictions.csv'
                                     ).set_index(['image', 'det_id'])
        xs, ys = [], []
        for r in det.itertuples():
            row = cache[run].loc[(r.image, r.det_id)] if (r.image, r.det_id) in cache[run].index else {}
            x, y = (row.get(f'{col}_x', np.nan), row.get(f'{col}_y', np.nan)) if len(row) else (np.nan, np.nan)
            xs.append(r.cgeo_x if pd.isna(x) else x); ys.append(r.cgeo_y if pd.isna(y) else y)
        det[f'{name}|x'], det[f'{name}|y'] = xs, ys
    det = det.rename(columns={'det_id': 'det'})
    mnames = [] if a.primary_only else AR.mask_centroids(det)[0]
    names = list(methods) + mnames
    w = {'all': 1.0}
    os.makedirs(a.out, exist_ok=True)

    tab, err = AR.stats_table(det, names, w, ('gt_x', 'gt_y'))
    sec = tab.method != 'FT'
    if not a.primary_only:  # Holm is over the secondary comparisons only
        tab.loc[sec, 'p_signflip_holm'] = holm(tab.loc[sec, 'p_signflip_session'].to_numpy())
    tab.to_csv(f'{a.out}/detected_round1.csv', index=False)
    has2 = det.gt2_x.notna().all() and len(det)
    if has2:
        det['gtm_x'], det['gtm_y'] = (det.gt_x + det.gt2_x) / 2, (det.gt_y + det.gt2_y) / 2
        AR.stats_table(det, names, w, ('gtm_x', 'gtm_y'))[0].to_csv(f'{a.out}/detected_mean_of_annotators.csv',
                                                                     index=False)
        rep = np.hypot(det.gt_x - det.gt2_x, det.gt_y - det.gt2_y)
    vis = base[base.visible]
    allweed = {m: float(((err[m] <= 10).sum()) / len(vis)) for m in names}
    prim = tab[tab.method == 'C_geo'].iloc[0]
    summary = {
        'simulated_clicks': a.simulate,
        'n_sampled': len(base), 'n_visible': int(base.visible.sum()), 'n_visible_detected': len(det),
        'detection_recall_visible': round(len(det) / max(1, len(vis)), 3),
        'n_sessions_detected': int(det.session.nunique()),
        'primary_FT_minus_Cgeo_px': {'mean': round(float(prim.ft_minus_method_w), 2),
                                     'ci95_session': prim.ft_minus_ci_session,
                                     'p_signflip_session': prim.p_signflip_session},
        'all_weed_success_le10px': {m: round(v, 3) for m, v in allweed.items()},
        'inter_annotator_px': {'median': round(float(rep.median()), 2), 'mean': round(float(rep.mean()), 2),
                               'n': int(len(rep))} if has2 else 'round 2 not annotated',
    }
    json.dump(summary, open(f'{a.out}/summary.json', 'w'), indent=2, default=str)
    if a.simulate:
        print(f'simulation OK: {len(tab)} methods, {len(det)} detected plants -> {a.out} (results meaningless)')
        return
    pd.set_option('display.width', 220)
    print(tab[[c for c in ['method', 'n', 'mean_w', 'ci_session', 'median', 'le10', 'le20', 'nmde_w',
                           'ft_minus_method_w', 'ft_minus_ci_session', 'p_signflip_session', 'p_wilcoxon_vs_cgeo',
                           'p_signflip_holm'] if c in tab.columns]].to_string(index=False))
    print(json.dumps(summary, indent=1, default=str))


if __name__ == '__main__':
    main()
