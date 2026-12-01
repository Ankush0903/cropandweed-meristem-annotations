"""Score the hybrid (YOLO + CropAndWeed-fine-tuned Florence-2) against the user's meristem clicks on the
own-field soybean/corn photos (ground_truth/ownfield, annotate_ownfield.py).

Settings, on every image not excluded in prepare_ownfield_yolo.py (weeds with a visible meristem click):
  oracle      GT weed boxes -> isolates meristem localisation.
              cgeo = box centre, ft = fine-tuned Florence-2 (checkpoints/florence-meristem/best),
              zs = untuned Florence-2-large-ft; same prompt / context crop as the paper.
  e2e_cnw     CropAndWeed YOLO (Weed class), never trained on these photos.
  e2e_cv      Cross-validated YOLO: each image is detected by the fold model that never saw it
              (train_ownfield_yolo_cv.py). Detections are matched to GT weeds (Hungarian, IoU >= --iou).
Florence returning nothing -> box centre (as in eval_wsd.py).

Extra per-fold models (augmentation study, augment_ownfield.py):
  --extra_yolo cva=<template with {k}>      e.g. YOLO trained on the augmented folds -> e2e_cva
  --extra_florence ofa=<template> ofn=...   Florence-2 fine-tuned per fold on the own-field photos
                                            (finetune_florence_ownfield_cv.py); scored on GT boxes and on
                                            every detector's boxes, each image with its own test-fold model.

Errors are reported in pixels at full resolution (4096 px wide photos, distance to camera varies, no GSD)
and as % of the GT box diagonal. The ~3-shot bursts are not independent, so CIs are a scene-cluster
bootstrap and the headline test is a Wilcoxon on per-scene mean differences (per-weed p is also given).

Output: results/ownfield/<name>/{per_weed.csv, detections.csv, summary.json, overlays/}
  python eval_ownfield.py
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment
from scipy.stats import wilcoxon
from ultralytics import YOLO

from eval_wsd import centre, iou_matrix
from eval_wsd import hybrid_points as florence_points  # Florence point per box, box centre if none
from run_cnw_meristem import ROOT, load_florence

GT = f'{ROOT}/ground_truth/ownfield'
DS = f'{ROOT}/Dataset/yolo_ownfield'
IMAGES = f'{ROOT}/Dataset/own_field_soy_corn/images'


def parse_arguments():
    p = argparse.ArgumentParser()
    p.add_argument('--cnw_yolo', default=f'{ROOT}/yolo_training_runs/cropandweed-CropOrWeed2-yolov8n-1024/weights/best.pt')
    p.add_argument('--cv_yolo', default=f'{ROOT}/yolo_training_runs/ownfield-yolov8n-from-cnw-fold{{k}}/weights/best.pt')
    p.add_argument('--imgsz', type=int, default=1024)
    p.add_argument('--conf', type=float, default=0.25)
    p.add_argument('--iou', type=float, default=0.3)
    p.add_argument('--florence', default=f'{ROOT}/checkpoints/florence-meristem/best')
    p.add_argument('--zeroshot', default='microsoft/Florence-2-large-ft')
    p.add_argument('--prompt', default='the apical meristem')
    p.add_argument('--context', type=float, default=0.2)
    p.add_argument('--min_crop', type=int, default=64)
    p.add_argument('--vlm_batch', type=int, default=16)
    p.add_argument('--boot', type=int, default=10000)
    p.add_argument('--name', default='hybrid-cv')
    p.add_argument('--limit', type=int, default=0, help='only the first N images (smoke test)')
    p.add_argument('--extra_yolo', nargs='*', default=[], help='tag=template ({k} = fold)')
    p.add_argument('--extra_florence', nargs='*', default=[], help='tag=template ({k} = fold)')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return p.parse_args()


def detect(yolo, pil, args, weed_only_cls=None):
    r = yolo.predict(pil, imgsz=args.imgsz, conf=args.conf, verbose=False, device=args.device)[0]
    boxes, cls, conf = r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy()
    keep = np.ones(len(cls), bool) if weed_only_cls is None else cls == weed_only_cls
    return [tuple(map(float, b)) for b in boxes[keep]], conf[keep].tolist()


def match(gboxes, dboxes, thr):
    if not gboxes or not dboxes:
        return {}
    iou = iou_matrix(gboxes, dboxes)
    gi, di = linear_sum_assignment(-iou)
    return {g: (d, float(iou[g, d])) for g, d in zip(gi, di) if iou[g, d] >= thr}


def cluster_boot(df, col, n, seed=0):
    """Mean of `col` with a 95% CI from resampling scenes (bursts) with replacement."""
    g = df.groupby('scene')[col].agg(['sum', 'count'])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), (n, len(g)))
    s, c = g['sum'].to_numpy()[idx].sum(1), g['count'].to_numpy()[idx].sum(1)
    return float(df[col].mean()), float(np.percentile(s / c, 2.5)), float(np.percentile(s / c, 97.5))


def compare(df, a, b, n_boot):
    """Method a vs baseline b on the same weeds."""
    d = df.dropna(subset=[a, b])
    if len(d) < 2:
        return {'n': len(d)}
    out = {'n_weeds': len(d), 'n_scenes': int(d.scene.nunique())}
    for m in (a, b):
        mean, lo, hi = cluster_boot(d, m, n_boot)
        out[m] = {'mean_px': round(mean, 1), 'ci95': [round(lo, 1), round(hi, 1)],
                  'median_px': round(float(d[m].median()), 1),
                  'mean_pct_diag': round(float((d[m] / d.diag * 100).mean()), 2),
                  'median_pct_diag': round(float((d[m] / d.diag * 100).median()), 2)}
    diff = d[a] - d[b]
    sc = d.assign(diff=diff).groupby('scene')['diff'].mean()
    out['closer_rate'] = round(float((d[a] < d[b]).mean()), 3)
    out['p_wilcoxon_weeds'] = float(wilcoxon(d[a], d[b]).pvalue) if (diff != 0).any() else 1.0
    out['p_wilcoxon_scenes'] = float(wilcoxon(sc).pvalue) if (sc != 0).any() else 1.0
    out['scenes_better'] = f'{int((sc < 0).sum())}/{len(sc)}'
    return out


def draw(pil, gt, rows, path):
    s = 1600 / pil.width
    im = pil.resize((1600, round(pil.height * s)))
    d = ImageDraw.Draw(im)
    dot = lambda x, y, c: d.ellipse([x * s - 8, y * s - 8, x * s + 8, y * s + 8], fill=c, outline=(0, 0, 0), width=2)
    for o in gt:
        d.rectangle([v * s for v in o['box']], outline=(255, 255, 255), width=3)
    for r in rows:
        if r.get('cv_box') is not None:
            d.rectangle([v * s for v in r['cv_box']], outline=(230, 40, 40), width=3)
        dot(r['gt_x'], r['gt_y'], (0, 220, 0))
        dot(r['oracle_cgeo_x'], r['oracle_cgeo_y'], (255, 220, 0))
        dot(r['oracle_ft_x'], r['oracle_ft_y'], (255, 0, 255))
    legend = [('GT box', (255, 255, 255)), ('CV-YOLO box', (230, 40, 40)), ('your click', (0, 220, 0)),
              ('box centre', (255, 220, 0)), ('Florence-2 FT', (255, 0, 255))]
    d.rectangle([6, 6, 230, 14 + 26 * len(legend)], fill=(255, 255, 255))
    for i, (t, c) in enumerate(legend):
        d.ellipse([14, 16 + 26 * i, 30, 32 + 26 * i], fill=c, outline=(0, 0, 0))
        d.text((38, 17 + 26 * i), t, fill=(0, 0, 0))
    im.save(path, quality=88)


def main():
    args = parse_arguments()
    out = f'{ROOT}/results/ownfield/{args.name}'
    os.makedirs(f'{out}/overlays', exist_ok=True)
    folds = json.load(open(f'{DS}/folds.json'))['images']
    if args.limit:
        folds = dict(sorted(folds.items())[:args.limit])

    ft_model, ft_proc = load_florence(args.florence, args.device)
    zs_model, zs_proc = load_florence(args.zeroshot, args.device)
    cnw = YOLO(args.cnw_yolo)
    cnw_weed = next(k for k, v in cnw.names.items() if v == 'Weed')
    fold_ids = sorted({v['fold'] for v in folds.values()})
    yolos = {'cv': {k: YOLO(args.cv_yolo.format(k=k)) for k in fold_ids}}
    for spec in args.extra_yolo:
        tag, tmpl = spec.split('=', 1)
        yolos[tag] = {k: YOLO(tmpl.format(k=k)) for k in fold_ids}
    flor = {}  # tag -> {fold: (model, processor)}
    for spec in args.extra_florence:
        tag, tmpl = spec.split('=', 1)
        flor[tag] = {k: load_florence(tmpl.format(k=k), args.device) for k in fold_ids}

    rows, det_rows = [], []
    for n_img, (name, info) in enumerate(sorted(folds.items())):
        pil = Image.open(f'{IMAGES}/{name}').convert('RGB')
        ann = json.load(open(f'{GT}/{name[:-4]}.json'))
        gt = [o for o in ann['objects'] if o['cls'] == 'Weed']
        gboxes = [tuple(o['box']) for o in gt]

        ft_pts, ft_found = florence_points(ft_model, ft_proc, pil, gboxes, args)
        zs_pts, zs_found = florence_points(zs_model, zs_proc, pil, gboxes, args)
        per = [dict(image=name, scene=info['scene'], fold=info['fold'], gt_id=i, visible=bool(o.get('meristem')),
                    gt_x=o['meristem']['x'] if o.get('meristem') else np.nan,
                    gt_y=o['meristem']['y'] if o.get('meristem') else np.nan,
                    diag=float(np.hypot(o['box'][2] - o['box'][0], o['box'][3] - o['box'][1])),
                    oracle_cgeo_x=centre(o['box'])[0], oracle_cgeo_y=centre(o['box'])[1],
                    oracle_ft_x=ft_pts[i][0], oracle_ft_y=ft_pts[i][1], oracle_ft_found=ft_found[i],
                    oracle_zs_x=zs_pts[i][0], oracle_zs_y=zs_pts[i][1], oracle_zs_found=zs_found[i])
               for i, o in enumerate(gt)]
        for tag, models in flor.items():
            pts, found = florence_points(*models[info['fold']], pil, gboxes, args)
            for r, p, f in zip(per, pts, found):
                r.update({f'oracle_{tag}_x': p[0], f'oracle_{tag}_y': p[1], f'oracle_{tag}_found': f})

        dets_cfg = [('cnw', cnw, cnw_weed)] + [(t, m[info['fold']], None) for t, m in yolos.items()]
        for tag, yolo, wcls in dets_cfg:
            dboxes, dconf = detect(yolo, pil, args, wcls)
            dpts, dfound = florence_points(ft_model, ft_proc, pil, dboxes, args)
            extra = {t: florence_points(*m[info['fold']], pil, dboxes, args)[0] for t, m in flor.items()}
            m = match(gboxes, dboxes, args.iou)
            matched = {d for d, _ in m.values()}
            for j, (b, c) in enumerate(zip(dboxes, dconf)):
                det_rows.append(dict(image=name, yolo=tag, det_id=j, conf=round(c, 4), x1=b[0], y1=b[1], x2=b[2],
                                     y2=b[3], matched=j in matched, ft_x=dpts[j][0], ft_y=dpts[j][1]))
            for g, r in enumerate(per):
                if g in m:
                    d, iou = m[g]
                    r.update({f'{tag}_iou': iou, f'{tag}_box': dboxes[d],
                              f'{tag}_cgeo_x': centre(dboxes[d])[0], f'{tag}_cgeo_y': centre(dboxes[d])[1],
                              f'{tag}_ft_x': dpts[d][0], f'{tag}_ft_y': dpts[d][1], f'{tag}_ft_found': dfound[d]})
                    for t, ep in extra.items():
                        r.update({f'{tag}_{t}_x': ep[d][0], f'{tag}_{t}_y': ep[d][1]})
                else:
                    r.update({f'{tag}_iou': np.nan, f'{tag}_box': None})
        rows += per
        draw(pil, gt, [r for r in per if r['visible']], f'{out}/overlays/{name}')
        print(f'[{n_img + 1}/{len(folds)}] {name} gt={len(gt)}', flush=True)

    df = pd.DataFrame(rows)
    det_tags = ['cnw'] + list(yolos)
    pres = ['oracle_cgeo', 'oracle_ft', 'oracle_zs'] + [f'oracle_{t}' for t in flor] + \
        [f'{d}_{m}' for d in det_tags for m in ['cgeo', 'ft'] + list(flor)]
    for pre in pres:
        for c in ('x', 'y'):  # absent when that YOLO matched no weed at all
            if f'{pre}_{c}' not in df:
                df[f'{pre}_{c}'] = np.nan
        df[f'{pre}_err'] = np.hypot(df[f'{pre}_x'] - df.gt_x, df[f'{pre}_y'] - df.gt_y)
    df.drop(columns=[f'{d}_box' for d in det_tags]).to_csv(f'{out}/per_weed.csv', index=False)
    dets = pd.DataFrame(det_rows)
    dets.to_csv(f'{out}/detections.csv', index=False)

    vis = df[df.visible].copy()
    summary = {'images': len(folds), 'gt_weeds': len(df), 'gt_weeds_with_meristem': len(vis),
               'scenes': int(df.scene.nunique()), 'args': vars(args)}
    for tag in det_tags:
        d = dets[dets.yolo == tag]
        summary[f'detection_{tag}'] = {'recall_all_weeds': round(float(df[f'{tag}_iou'].notna().mean()), 3),
                                       'recall_scored_weeds': round(float(vis[f'{tag}_iou'].notna().mean()), 3),
                                       'detections': len(d), 'matched_detections': int(d.matched.sum()),
                                       'precision_vs_broadleaf_gt': round(float(d.matched.mean()), 3) if len(d) else 0}
    summary['oracle_ft_vs_cgeo'] = compare(vis, 'oracle_ft_err', 'oracle_cgeo_err', args.boot)
    summary['oracle_zs_vs_cgeo'] = compare(vis, 'oracle_zs_err', 'oracle_cgeo_err', args.boot)
    summary['oracle_ft_point_rate'] = round(float(vis.oracle_ft_found.mean()), 3)
    for t in flor:
        summary[f'oracle_{t}_vs_cgeo'] = compare(vis, f'oracle_{t}_err', 'oracle_cgeo_err', args.boot)
        summary[f'oracle_{t}_vs_ft'] = compare(vis, f'oracle_{t}_err', 'oracle_ft_err', args.boot)
        summary[f'oracle_{t}_point_rate'] = round(float(vis[f'oracle_{t}_found'].mean()), 3)
    for tag in det_tags:
        summary[f'e2e_{tag}_ft_vs_cgeo'] = compare(vis, f'{tag}_ft_err', f'{tag}_cgeo_err', args.boot)
        for t in flor:
            summary[f'e2e_{tag}_{t}_vs_cgeo'] = compare(vis, f'{tag}_{t}_err', f'{tag}_cgeo_err', args.boot)
    json.dump(summary, open(f'{out}/summary.json', 'w'), indent=2, default=float)
    print(json.dumps({k: v for k, v in summary.items() if k != 'args'}, indent=2, default=float))
    print(f'Saved to {out}')


if __name__ == '__main__':
    main()
