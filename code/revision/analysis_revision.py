"""
CPU analyses for the co-author review of the CropAndWeed meristem paper. Reads the existing per-plant results
(results/cropandweed_meristem/<run>/mde_gt/) and NEVER overwrites them; everything goes to results/revision/.

  A  methods x {round-1 clicks, round-2 clicks, mean of both}: weighted mean (plant-level stratified bootstrap CI,
     as in the paper, and session-cluster bootstrap CI), median, <=10/20 px, Wilcoxon vs C_geo and vs FT,
     paired FT-minus-method difference in the weighted mean with a session-cluster bootstrap CI and a
     session-level sign-flip permutation p (the test that matches the weighted estimand).        [comments 8, 13]
  B  audit: placed small/medium stem points by subgroup with outliers, and sensitivity of the label rule to the
     centre-distance and size cut-offs (annotated plants = development data; training plants kept per rule). [14]
  C  detection flow for the flow diagram + all-weed vs detection-conditioned success.                      [6]
  D  detector precision / recall per class at the operating point (conf 0.25, IoU >= 0.5).                [17]
  E  output / fallback rates per method.                                                                  [18]
  F  mask-centroid baseline from CropAndWeed's semantic masks (YOLO box and GT box).                     [3, 5]

  python analysis_revision.py
"""
import csv
import glob
import json
import os
from collections import Counter

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import wilcoxon

from annotate_cnw_meristem import CNW, DATASETS, GT_DIR

ROOT = '/projects/standard/ceyang/shared/FastVLM_YOLOv7'
RES = f'{ROOT}/results/cropandweed_meristem'
OUT = f'{ROOT}/results/revision'
YOLO_DS = f'{ROOT}/Dataset/yolo_CropOrWeed2'
B = 5000
rng = np.random.default_rng(0)
session = lambda im: im.rsplit('-', 1)[0]  # noqa: E731

# method -> (run, column prefix in that run's mde_gt_per_plant.csv)
METHODS = {
    'C_geo': ('florence-finetuned', 'cgeo'),
    'Z0 Florence-2 zero-shot, tight': ('apical-meristem', 'vlm'),
    'Z1 Florence-2 zero-shot, "the apical meristem"': ('meristem-context', 'P1'),
    'Z2 Florence-2 zero-shot, "the shoot tip"': ('meristem-context', 'P2'),
    'Z3 Florence-2 zero-shot, "the growing tip of the plant"': ('meristem-context', 'P3'),
    'Grounding DINO, tight': ('grounding-dino', 'P2'),
    'Grounding DINO, context': ('grounding-dino', 'P1'),
    'P2PNet (all labels), YOLO box': ('p2pnet', 'P1'),
    'P2PNet (all labels), GT box': ('p2pnet', 'P2'),
    'FT-all': ('florence-finetuned-all', 'P1'),
    'KP YOLOv8n-pose': ('kp-yolov8n-pose', 'P1'),
    'FT': ('florence-finetuned', 'P1'),
    'CnW stem point (label)': ('florence-finetuned', 'CnW'),
}
# runs finished later by the GPU jobs are added automatically when their scored files exist
OPTIONAL = {
    'P2PNet (audited labels), YOLO box': ('p2pnet-audited', 'P1'),
    'P2PNet (audited labels), GT box': ('p2pnet-audited', 'P2'),
    'P2PNet (audited labels v2), YOLO box': ('p2pnet-audited-v2', 'P1'),
    'P2PNet (audited labels v2), GT box': ('p2pnet-audited-v2', 'P2'),
    'KP YOLOv8m-pose': ('kp-yolov8m-pose', 'P1'),
    'KP YOLOv8l-pose': ('kp-yolov8l-pose', 'P1'),
    'KP YOLOv8n-pose seed 1': ('kp-yolov8n-pose-s1', 'P1'),
    'KP YOLOv8n-pose seed 2': ('kp-yolov8n-pose-s2', 'P1'),
    'KP YOLOv8n-pose all labels': ('kp-yolov8n-pose-all', 'P1'),
    # second round of co-author work (2026-11-30): seeds, label controls, stronger baselines
    'FT seed 1': ('ft-s1', 'P1'),
    'FT seed 2': ('ft-s2', 'P1'),
    'FT-all seed 1': ('ftall-s1', 'P1'),
    'FT-all seed 2': ('ftall-s2', 'P1'),
    'FT control: off-centre only (any size)': ('ftctrl-offcentre', 'P1'),
    'FT control: size only (any stem)': ('ftctrl-size', 'P1'),
    'FT control: count-matched random labels': ('ftctrl-count', 'P1'),
    'HRNet-W32 heatmap seed 0': ('hrnet-w32-s0', 'P1'),
    'HRNet-W32 heatmap seed 1': ('hrnet-w32-s1', 'P1'),
    'HRNet-W32 heatmap seed 2': ('hrnet-w32-s2', 'P1'),
    'Mask centroid (SegFormer-B2, trained), YOLO box': ('segformer-b2-centroid', 'P1'),
    'Ma et al. 2026 (EPA, full image)': ('ma-epa', 'P1'),
    'Ma et al. 2026 baseline (YOLOv8n-pose, full image)': ('ma-plain', 'P1'),
}


def load_clicks(round_no):
    clicks = {}
    for f in glob.glob(f'{GT_DIR}/round{round_no}/*.json'):
        d = json.load(open(f))
        for pid, v in d['plants'].items():
            clicks[(d['image'], str(pid))] = v
    return clicks


def build_table():
    """One row per sampled plant (all 100), x/y of every method (no point -> C_geo, as the scorer does)."""
    sample = json.load(open(f'{GT_DIR}/sample.json'))
    base = pd.DataFrame([dict(image=p['image'], plant_id=str(p['plant_id']), det_id=p['det_id'],
                              stem_type=p['stem_type'], size=p['size'], diag=p['diag'], label=p['cnw_label'],
                              box=p['box'], cnw_x=p['cnw_stem'][0], cnw_y=p['cnw_stem'][1],
                              off=np.hypot((p['box'][0] + p['box'][2]) / 2 - p['cnw_stem'][0],
                                           (p['box'][1] + p['box'][3]) / 2 - p['cnw_stem'][1]))
                         for p in sample['plants']])
    base['stratum'] = base.stem_type + '/' + base['size']
    base['session'] = base.image.map(session)
    pred = pd.read_csv(f'{RES}/florence-finetuned/predictions.csv').set_index(['image', 'det_id'])
    yb = [pred.loc[(r.image, r.det_id)] for r in base.itertuples()]
    base['cgeo_x'], base['cgeo_y'] = [y.center_x for y in yb], [y.center_y for y in yb]
    base['ybox'] = [(y.x1, y.y1, y.x2, y.y2) for y in yb]
    methods = dict(METHODS)
    methods.update({k: v for k, v in OPTIONAL.items() if os.path.exists(f'{RES}/{v[0]}/mde_gt/mde_gt_per_plant.csv')})
    cache = {}
    for name, (run, col) in methods.items():
        if col == 'cgeo':
            base[f'{name}|x'], base[f'{name}|y'] = base.cgeo_x, base.cgeo_y
            continue
        if col == 'CnW':
            base[f'{name}|x'], base[f'{name}|y'] = base.cnw_x, base.cnw_y
            continue
        if run not in cache:
            cache[run] = pd.read_csv(f'{RES}/{run}/predictions.csv')
        pr = cache[run].set_index(['image', 'det_id'])
        xs, ys = [], []
        for r in base.itertuples():
            row = pr.loc[(r.image, r.det_id)]
            x, y = row.get(f'{col}_x', np.nan), row.get(f'{col}_y', np.nan)
            xs.append(r.cgeo_x if pd.isna(x) else x); ys.append(r.cgeo_y if pd.isna(y) else y)
        base[f'{name}|x'], base[f'{name}|y'] = xs, ys
    return base, list(methods)


def mask_centroids(base):
    """Centroid of the plant's semantic-mask pixels (its own CropAndWeed label) inside a box; none -> box centre."""
    out = {'Mask centroid (GT mask), YOLO box': [], 'Mask centroid (GT mask), GT box': []}
    labels_seen = Counter()
    for r in base.itertuples():
        m = np.array(Image.open(f'{CNW}/data/labelIds/CropAndWeed/{r.image[:-4]}.png'))
        labels_seen.update([int(r.label in np.unique(m))])
        for key, box in (('Mask centroid (GT mask), YOLO box', r.ybox), ('Mask centroid (GT mask), GT box', r.box)):
            l, t, rr, b = [int(round(v)) for v in box]
            sub = m[max(t, 0):b, max(l, 0):rr] == r.label
            ys, xs = np.nonzero(sub)
            out[key].append((xs.mean() + max(l, 0), ys.mean() + max(t, 0)) if len(xs)
                            else ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2))
    for k, v in out.items():
        base[f'{k}|x'], base[f'{k}|y'] = [p[0] for p in v], [p[1] for p in v]
    return list(out), dict(labels_seen)


# ---------- statistics ----------
def wmean_from(vals, strata, w):
    tot, acc = 0.0, 0.0
    for s, ws in w.items():
        v = vals[strata == s]
        if len(v):
            acc += ws * v.mean(); tot += ws
    return acc / tot


def plant_boot(vals, strata, w):
    groups = [(w[s], vals[strata == s]) for s in w if (strata == s).any()]
    tot = sum(g for g, _ in groups)
    boots = np.zeros(B)
    for ws, v in groups:
        boots += ws / tot * rng.choice(v, (B, len(v))).mean(1)
    return np.percentile(boots, [2.5, 97.5])


def session_boot_idx(sessions):
    """B resamples of plant indices, drawing whole sessions with replacement."""
    us = np.unique(sessions)
    members = [np.nonzero(sessions == s)[0] for s in us]
    draws = rng.integers(0, len(us), (B, len(us)))
    return [np.concatenate([members[j] for j in row]) for row in draws]


def signflip_p(diff, strata, sessions, w, n=20000):
    """Session-level sign-flip permutation test of the weighted mean difference (H0: symmetric about 0)."""
    obs = wmean_from(diff, strata, w)
    us = np.unique(sessions)
    sidx = np.searchsorted(us, sessions)
    flips = rng.choice([-1.0, 1.0], (n, len(us)))
    present = [s for s in w if (strata == s).any()]
    tot = sum(w[s] for s in present)
    M = np.stack([(strata == s) / (strata == s).sum() * w[s] / tot for s in present], 1).sum(1)  # per-plant weight
    stats = (flips[:, sidx] * diff[None]) @ M
    return float((np.abs(stats) >= abs(obs) - 1e-9).mean())


def stats_table(d, methods, w, gt):
    """d: visible plants; gt: (x col, y col)."""
    strata, sessions = d.stratum.to_numpy(), d.session.to_numpy()
    idx = session_boot_idx(sessions)
    err = {m: np.hypot(d[f'{m}|x'] - d[gt[0]], d[f'{m}|y'] - d[gt[1]]).to_numpy() for m in methods}
    wfun = lambda v, ii: wmean_from(v[ii], strata[ii], w)  # noqa: E731
    rows = []
    for m in methods:
        e = err[m]
        sb = np.array([wfun(e, ii) for ii in idx])
        r = {'method': m, 'n': len(e), 'mean_w': wmean_from(e, strata, w),
             'ci_plant': plant_boot(e, strata, w).round(1).tolist(),
             'ci_session': np.percentile(sb, [2.5, 97.5]).round(1).tolist(),
             'median': float(np.median(e)), 'le10': float((e <= 10).mean()), 'le20': float((e <= 20).mean()),
             'le10_w': wmean_from((e <= 10).astype(float), strata, w),
             'nmde_w': wmean_from(e / d.diag.to_numpy(), strata, w),
             'p_wilcoxon_vs_cgeo': np.nan if m == 'C_geo' else float(wilcoxon(e, err['C_geo']).pvalue)}
        if m != 'FT':
            diff = err['FT'] - e
            db = np.array([wfun(diff, ii) for ii in idx])
            r.update({'p_wilcoxon_vs_ft': float(wilcoxon(err['FT'], e).pvalue) if np.any(diff) else 1.0,
                      'ft_minus_method_w': wmean_from(diff, strata, w),
                      'ft_minus_ci_session': np.percentile(db, [2.5, 97.5]).round(1).tolist(),
                      'p_signflip_session': signflip_p(diff, strata, sessions, w),
                      'ft_closer_n': int((err['FT'] < e).sum())})
        rows.append(r)
    return pd.DataFrame(rows), err


def main():
    os.makedirs(OUT, exist_ok=True)
    base, methods = build_table()
    mnames, labels_seen = mask_centroids(base)
    methods += mnames
    w = json.load(open(f'{RES}/florence-finetuned/mde_gt/mde_gt_summary.json'))['stratum_weights']
    r1, r2 = load_clicks(1), load_clicks(2)
    key = list(zip(base.image, base.plant_id))
    base['vis1'] = [bool(r1.get(k, {}).get('visible')) for k in key]
    base['vis2'] = [bool(r2.get(k, {}).get('visible')) for k in key]
    for rn, c in (('1', r1), ('2', r2)):
        base[f'g{rn}x'] = [c[k]['x'] if c.get(k, {}).get('visible') else np.nan for k in key]
        base[f'g{rn}y'] = [c[k]['y'] if c.get(k, {}).get('visible') else np.nan for k in key]
    base['gmx'], base['gmy'] = (base.g1x + base.g2x) / 2, (base.g1y + base.g2y) / 2
    summary = {'n_sessions_visible_r1': int(base[base.vis1].session.nunique()), 'mask_label_present': labels_seen}

    # ---------- A ----------
    tables = {}
    for tag, sel, gt in (('round1', base.vis1, ('g1x', 'g1y')), ('round2', base.vis2, ('g2x', 'g2y')),
                         ('round1_on_both', base.vis1 & base.vis2, ('g1x', 'g1y')),
                         ('mean_of_rounds', base.vis1 & base.vis2, ('gmx', 'gmy'))):
        t, err = stats_table(base[sel].reset_index(drop=True), methods, w, gt)
        t.insert(0, 'ground_truth', tag)
        tables[tag] = t
        if tag == 'round1':
            per = base[sel].reset_index(drop=True)[['image', 'plant_id', 'session', 'stratum', 'diag']].copy()
            for m in methods:
                per[m] = err[m]
            per.to_csv(f'{OUT}/A_per_plant_errors_round1.csv', index=False)
    allt = pd.concat(tables.values())
    allt.to_csv(f'{OUT}/A_methods_by_ground_truth.csv', index=False, float_format='%.4g')

    # ---------- B ----------
    d1 = base[base.vis1].copy()
    d1['cnw_err'] = np.hypot(d1.cnw_x - d1.g1x, d1.cnw_y - d1.g1y)
    sub = d1[(d1.stem_type == 'placed') & d1['size'].isin(['small', 'medium'])]
    groups = {}
    for s, g in sub.groupby('size'):
        e = g.cnw_err.sort_values()
        groups[s] = {'n': len(e), 'mean': round(e.mean(), 2), 'median': round(e.median(), 2),
                     'iqr': [round(e.quantile(.25), 2), round(e.quantile(.75), 2)], 'max': round(e.max(), 1),
                     'n_gt10px': int((e > 10).sum()), 'values_sorted': e.round(1).tolist()}
    e = sub.cnw_err
    groups['small+medium'] = {'n': len(e), 'mean': round(e.mean(), 2), 'median': round(e.median(), 2),
                              'n_gt10px': int((e > 10).sum()),
                              'mean_without_gt10px': round(e[e <= 10].mean(), 2)}
    summary['B_audit_subgroups'] = groups
    # training plants retained per rule
    cow2, fine24 = DATASETS['CropOrWeed2'], DATASETS['Fine24']
    broadleaf = ({s for s, t in cow2.mapping.items() if cow2.get_label_name(t) == 'Weed'}
                 - {s for s, t in fine24.mapping.items() if fine24.get_label_name(t) == 'Grasses'})
    tr = []
    for fn in os.listdir(f'{YOLO_DS}/images/train'):
        for l, t, r, b, lab, sx, sy in csv.reader(open(f'{CNW}/data/bboxes/CropAndWeed/{fn[:-4]}.csv')):
            if int(lab) in broadleaf:
                l, t, r, b, sx, sy = map(float, (l, t, r, b, sx, sy))
                tr.append((np.hypot(r - l, b - t), np.hypot((l + r) / 2 - sx, (t + b) / 2 - sy)))
    tr = np.array(tr)
    sens = []
    for c in (1, 2, 3, 5, 8):
        for u in (72, 100, 120, 152, 200, np.inf):
            g = d1[(d1.off > c) & (d1.diag < u)]
            ntr = int(((tr[:, 0] >= 40) & (tr[:, 0] < u) & (tr[:, 1] > c)).sum())
            sens.append({'centre_cut_px': c, 'size_cut_px': u, 'n_annotated': len(g),
                         'mean_px': round(g.cnw_err.mean(), 2) if len(g) else np.nan,
                         'median_px': round(g.cnw_err.median(), 2) if len(g) else np.nan,
                         'share_gt10px': round((g.cnw_err > 10).mean(), 3) if len(g) else np.nan,
                         'n_training_plants': ntr})
    pd.DataFrame(sens).to_csv(f'{OUT}/B_audit_rule_sensitivity.csv', index=False)

    # ---------- C ----------
    test_imgs = sorted(os.listdir(f'{YOLO_DS}/images/test'))
    grass = {s for s, t in fine24.mapping.items() if fine24.get_label_name(t) == 'Grasses'}
    weed_ids = {s for s, t in cow2.mapping.items() if cow2.get_label_name(t) == 'Weed'}
    n_all = n_weed = n_broad = n_broad40 = n_grass = 0
    for fn in test_imgs:
        for l, t, r, b, lab, sx, sy in csv.reader(open(f'{CNW}/data/bboxes/CropAndWeed/{fn[:-4]}.csv')):
            lab = int(lab); n_all += 1
            if lab in weed_ids:
                n_weed += 1
                if lab in grass:
                    n_grass += 1
                else:
                    n_broad += 1
                    n_broad40 += np.hypot(float(r) - float(l), float(b) - float(t)) >= 40
    pred = pd.read_csv(f'{RES}/florence-finetuned/predictions.csv')
    n_det = int((pred.cls == 'Weed').sum())
    matched = pd.read_csv(f'{RES}/meristem-context/mde/mde_per_weed.csv')
    pool = json.load(open(f'{GT_DIR}/sample.json'))['pool_size']
    t1 = tables['round1'].set_index('method')
    flow = {'test_images': len(test_imgs), 'gt_plants_all': n_all, 'gt_weed_cow2': n_weed, 'gt_grass_weeds': n_grass,
            'gt_broadleaf': n_broad, 'gt_broadleaf_diag_ge40': int(n_broad40),
            'yolo_weed_detections_conf025': n_det, 'detections_matched_to_gt_weed_iou05': len(matched),
            'unmatched_weed_detections': n_det - len(matched),
            'matched_broadleaf_diag_ge40 (evaluation population)': pool,
            'recall_broadleaf_diag_ge40': round(pool / n_broad40, 3),
            'sampled': 100, 'hidden_meristem': int((~base.vis1).sum()), 'annotated_visible': int(base.vis1.sum())}
    for m in ('C_geo', 'FT', 'KP YOLOv8n-pose'):
        flow[f'{m}: weighted share <=10 px | detected'] = round(t1.loc[m, 'le10_w'], 3)
        flow[f'{m}: est. share <=10 px of all broadleaf >=40 px (recall x conditional)'] = round(
            t1.loc[m, 'le10_w'] * pool / n_broad40, 3)
    summary['C_flow'] = flow

    # ---------- D ----------
    names = {0: 'Crop', 1: 'Weed'}
    yaml = open(f'{YOLO_DS}/data.yaml').read() if os.path.exists(f'{YOLO_DS}/data.yaml') else ''
    summary['D_data_yaml_names'] = yaml[yaml.find('names'):][:80]
    det = {}
    for cls_id, cname in names.items():
        tp = fp = ngt = 0
        for fn in test_imgs:
            lab = f'{YOLO_DS}/labels/test/{fn[:-4]}.txt'
            g = [list(map(float, ln.split()[1:5])) for ln in open(lab) if int(ln.split()[0]) == cls_id] \
                if os.path.exists(lab) else []
            g = [((x - w_ / 2) * 1920, (y - h / 2) * 1088, (x + w_ / 2) * 1920, (y + h / 2) * 1088) for x, y, w_, h in g]
            p = pred[(pred.image == fn) & (pred.cls == cname)].sort_values('conf', ascending=False)
            used = set()
            for q in p.itertuples():
                best, bj = 0.5, None
                for j, gb in enumerate(g):
                    if j in used:
                        continue
                    ix = max(0, min(q.x2, gb[2]) - max(q.x1, gb[0])); iy = max(0, min(q.y2, gb[3]) - max(q.y1, gb[1]))
                    u = (q.x2 - q.x1) * (q.y2 - q.y1) + (gb[2] - gb[0]) * (gb[3] - gb[1]) - ix * iy
                    if u > 0 and ix * iy / u >= best:
                        best, bj = ix * iy / u, j
                if bj is None:
                    fp += 1
                else:
                    tp += 1; used.add(bj)
            ngt += len(g)
        det[cname] = {'precision': round(tp / max(tp + fp, 1), 3), 'recall': round(tp / max(ngt, 1), 3),
                      'tp': tp, 'fp': fp, 'n_gt': ngt}
    summary['D_detector_operating_point_conf025_iou05'] = det

    # ---------- E ----------
    rates = {}
    for run in ('apical-meristem', 'meristem-context', 'florence-finetuned', 'florence-finetuned-all',
                'kp-yolov8n-pose', 'grounding-dino', 'p2pnet', 'p2pnet-audited', 'kp-yolov8m-pose', 'kp-yolov8l-pose'):
        f = f'{RES}/{run}/summary.json'
        if os.path.exists(f):
            s = json.load(open(f))
            rates[run] = {k: v for k, v in s.items() if any(t in k for t in ('rate', 'found', 'points_in_box'))}
    summary['E_output_rates'] = rates

    json.dump(summary, open(f'{OUT}/summary.json', 'w'), indent=2, default=float)
    cols = ['ground_truth', 'method', 'n', 'mean_w', 'ci_plant', 'ci_session', 'median', 'le10', 'le20', 'nmde_w',
            'p_wilcoxon_vs_cgeo', 'p_wilcoxon_vs_ft', 'ft_minus_method_w', 'ft_minus_ci_session', 'p_signflip_session']
    with pd.option_context('display.width', 300, 'display.max_columns', 30, 'display.max_colwidth', 45,
                           'display.float_format', '{:.3g}'.format):
        for tag, t in tables.items():
            print(f'\n=== {tag} ===')
            print(t[[c for c in cols if c in t]].to_string(index=False))
    print(json.dumps({k: v for k, v in summary.items() if k != 'E_output_rates'}, indent=1, default=float))
    print(pd.DataFrame(sens).to_string(index=False))


if __name__ == '__main__':
    main()
