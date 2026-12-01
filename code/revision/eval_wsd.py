"""
Zero-shot evaluation of our proposed hybrid model on the WeedStemDetection (WSD) dataset of
Liu et al., AAAI 2025 (arXiv:2502.06255).

Hybrid model (as in the paper, slurm/eval_florence_finetuned.sbatch + score_cnw_mde_gt.py):
  YOLOv8n trained on CropAndWeed (Crop/Weed, 1024)  ->  Weed boxes
  -> context crop (0.2, min 64 px) -> Florence-2-large-ft FINE-TUNED on CropAndWeed stems
     (checkpoints/florence-meristem/best), prompt "the apical meristem"
  -> stem point; if Florence returns none, fall back to the box centre (C_geo).
Neither model has seen WSD. WSD has no predefined split, so all labelled images are evaluated and a
seeded 10% subset ("test10", the paper's 80/10/10 ratio) is reported too.

Settings (weeds with a valid stem point, points_valid == 1):
  oracle  GT weed boxes fed to the Florence stage -> isolates stem localisation.
  e2e     full hybrid: our YOLO Weed detections matched to GT weeds (Hungarian, IoU >= --iou).
Baseline in both: C_geo = box centre.

Metrics: pixel error at 2048x2048 (mean / median / <= 5/10/20 px), plus the paper's metric as in their
test.py::calculate_mse: per image, each GT weed stem -> nearest predicted point, squared distance /
squared image diagonal, mean per image, then mean over images ("paper_*").

  python eval_wsd.py --name wsd-hybrid-zeroshot
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import linear_sum_assignment

from run_cnw_meristem import ROOT, context_crop, florence_grounding, load_florence, pick_point


def parse_arguments():
    p = argparse.ArgumentParser()
    p.add_argument('--wsd', default=f'{ROOT}/Dataset/WeedStemDetection/labelled')
    p.add_argument('--yolo', default=f'{ROOT}/yolo_training_runs/cropandweed-CropOrWeed2-yolov8n-1024/weights/best.pt')
    p.add_argument('--imgsz', type=int, default=2048)
    p.add_argument('--conf', type=float, default=0.25)
    p.add_argument('--iou', type=float, default=0.3, help='IoU for matching detections to GT boxes')
    p.add_argument('--florence', default=f'{ROOT}/checkpoints/florence-meristem/best')
    p.add_argument('--prompt', default='the apical meristem')
    p.add_argument('--context', type=float, default=0.2)
    p.add_argument('--min_crop', type=int, default=64)
    p.add_argument('--vlm_batch', type=int, default=32)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--only_test10', action='store_true', help='evaluate the held-out 10% test split only')
    p.add_argument('--name', default='wsd-hybrid-zeroshot')
    return p.parse_args()


def load_gt(wsd, stem, W, H):
    """labels/ (cls cx cy w h), points_labels/ (px py) and points_valid/ (0/1) align line by line."""
    rd = lambda d: [l.split() for l in open(f'{wsd}/{d}/{stem}.txt').read().splitlines() if l.strip()]
    boxes, pts, valid = rd('labels'), rd('points_labels'), rd('points_valid')
    assert len(boxes) == len(pts) == len(valid), stem
    out = []
    for (c, cx, cy, w, h), (px, py), (v,) in zip(boxes, pts, valid):
        cx, cy, w, h = float(cx) * W, float(cy) * H, float(w) * W, float(h) * H
        out.append(dict(cls=int(c), box=(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2),
                        sx=float(px) * W, sy=float(py) * H, valid=int(v)))
    return out


def iou_matrix(a, b):
    a, b = np.asarray(a, float)[:, None], np.asarray(b, float)[None]
    iw = np.clip(np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]), 0, None)
    ih = np.clip(np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]), 0, None)
    inter = iw * ih
    area = lambda x: (x[..., 2] - x[..., 0]) * (x[..., 3] - x[..., 1])
    return inter / (area(a) + area(b) - inter + 1e-9)


def centre(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def hybrid_points(model, processor, pil, boxes, args):
    """Fine-tuned Florence-2 stem point per box; box centre when Florence returns nothing."""
    if not boxes:
        return [], []
    W, H = pil.size
    wins = [context_crop(b, W, H, args.context, args.min_crop) for b in boxes]
    grounded = florence_grounding(model, processor, [pil.crop(w) for w in wins], args.prompt, args.vlm_batch)
    pts, found = [], []
    for g, w, b in zip(grounded, wins, boxes):
        p = pick_point(g, (w[0], w[1]), b)
        pts.append(p[:2] if p else centre(b))
        found.append(p is not None)
    return pts, found


def summarise(err):
    e = np.asarray(err, float)
    e = e[np.isfinite(e)]
    if not len(e):
        return {}
    return dict(n=int(len(e)), mean_px=round(float(e.mean()), 2), median_px=round(float(np.median(e)), 2),
                le5=round(float((e <= 5).mean()), 4), le10=round(float((e <= 10).mean()), 4),
                le20=round(float((e <= 20).mean()), 4))


def paper_dist(gt_xy, pred_xy, W, H):
    """Their calculate_mse(gt, pred): each GT stem -> nearest predicted point, sq dist / diag^2, mean."""
    if not len(gt_xy) or not len(pred_xy):
        return np.nan
    d2 = ((np.asarray(gt_xy)[:, None] - np.asarray(pred_xy)[None]) ** 2).sum(-1).min(1)
    return float(np.mean(d2 / (W ** 2 + H ** 2)))


def main():
    args = parse_arguments()
    out_dir = f'{ROOT}/results/wsd/{args.name}'
    os.makedirs(out_dir, exist_ok=True)
    stems = sorted(f[:-4] for f in os.listdir(f'{args.wsd}/images') if f.endswith('.bmp'))
    test10 = set(np.random.default_rng(args.seed).permutation(stems)[:round(0.1 * len(stems))])
    if args.only_test10:  # a YOLO trained on WSD (prepare_wsd_yolo.py) has seen every other image
        stems = sorted(test10)
    if args.limit:
        stems = stems[:args.limit]

    from ultralytics import YOLO
    yolo = YOLO(args.yolo)
    weed_id = next(k for k, v in yolo.names.items() if v.lower() == 'weed')
    model, processor = load_florence(args.florence, 'cuda')

    rows, img_rows = [], []
    t0 = time.time()
    for n, stem in enumerate(stems):
        pil = Image.open(f'{args.wsd}/images/{stem}.bmp').convert('RGB')
        W, H = pil.size
        gt = load_gt(args.wsd, stem, W, H)
        gw = [g for g in gt if g['cls'] == 0 and g['valid']]
        gboxes = [g['box'] for g in gw]
        crop_boxes = [g['box'] for g in gt if g['cls'] != 0]

        # oracle: GT weed boxes through the Florence stage of the hybrid
        o_pts, o_found = hybrid_points(model, processor, pil, gboxes, args)
        # e2e: full hybrid, YOLO weed detections
        r = yolo.predict(pil, imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
        db, dc = r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)
        wi = np.where(dc == weed_id)[0]
        dboxes = [tuple(db[i]) for i in wi]
        d_pts, d_found = hybrid_points(model, processor, pil, dboxes, args)

        match = {}
        if gboxes and dboxes:
            iou = iou_matrix(gboxes, dboxes)
            gi, di = linear_sum_assignment(-iou)
            match = {g: d for g, d in zip(gi, di) if iou[g, d] >= args.iou}

        for k, g in enumerate(gw):
            s = np.array([g['sx'], g['sy']])
            row = dict(image=stem, test10=stem in test10, gt_id=k, sx=g['sx'], sy=g['sy'],
                       box_w=g['box'][2] - g['box'][0], box_h=g['box'][3] - g['box'][1],
                       oracle_cgeo_err=float(np.hypot(*(np.array(centre(g['box'])) - s))),
                       oracle_hybrid_err=float(np.hypot(*(np.array(o_pts[k]) - s))),
                       oracle_florence_found=o_found[k], detected=k in match,
                       oracle_hx=float(o_pts[k][0]), oracle_hy=float(o_pts[k][1]), e2e_hx=np.nan, e2e_hy=np.nan,
                       e2e_cgeo_err=np.nan, e2e_hybrid_err=np.nan, e2e_florence_found=np.nan)
            if k in match:
                d = match[k]
                row.update(e2e_hx=float(d_pts[d][0]), e2e_hy=float(d_pts[d][1]),
                           e2e_cgeo_err=float(np.hypot(*(np.array(centre(dboxes[d])) - s))),
                           e2e_hybrid_err=float(np.hypot(*(np.array(d_pts[d]) - s))), e2e_florence_found=d_found[d])
            rows.append(row)

        # paper metric: predicted point set = every detection (crops keep their centre, weeds the hybrid point)
        gt_xy = [(g['sx'], g['sy']) for g in gw]
        all_c = [centre(b) for b in db]
        hyb = list(all_c)
        for j, i in enumerate(wi):
            hyb[i] = d_pts[j]
        fp = int((iou_matrix(dboxes, crop_boxes).max(1) >= args.iou).sum()) if dboxes and crop_boxes else 0
        img_rows.append(dict(image=stem, test10=stem in test10, n_gt_weeds=len(gw), n_dets=len(db),
                             n_weed_dets=len(wi), weed_dets_on_crops=fp,
                             paper_oracle_cgeo=paper_dist(gt_xy, [centre(b) for b in gboxes], W, H),
                             paper_oracle_hybrid=paper_dist(gt_xy, o_pts, W, H),
                             paper_e2e_cgeo=paper_dist(gt_xy, all_c, W, H),
                             paper_e2e_hybrid=paper_dist(gt_xy, hyb, W, H)))
        if n % 20 == 0:
            print(f'[{n + 1}/{len(stems)}] {stem} gt_weeds={len(gw)} weed_dets={len(wi)} '
                  f'{(time.time() - t0) / (n + 1):.1f}s/img', flush=True)

    df, di = pd.DataFrame(rows), pd.DataFrame(img_rows)
    df.to_csv(f'{out_dir}/per_weed.csv', index=False)
    di.to_csv(f'{out_dir}/per_image.csv', index=False)
    summary = {'args': vars(args), 'images': len(stems), 'test10_images': int(di.test10.sum())}
    for split in ['all', 'test10']:
        d = df[df.test10] if split == 'test10' else df
        dI = di[di.test10] if split == 'test10' else di
        s = {'gt_weeds': len(d), 'weed_recall': round(float(d.detected.mean()), 4),
             'florence_found_oracle': round(float(d.oracle_florence_found.mean()), 4),
             'weed_dets_on_crop_boxes': int(dI.weed_dets_on_crops.sum())}
        for col in ['oracle_cgeo_err', 'oracle_hybrid_err', 'e2e_cgeo_err', 'e2e_hybrid_err']:
            s[col] = summarise(d[col])
        for col in ['paper_oracle_cgeo', 'paper_oracle_hybrid', 'paper_e2e_cgeo', 'paper_e2e_hybrid']:
            v = dI[col].dropna()
            # the paper does not state the scale of "Dist"; rms_px_2048 converts it back to pixels
            s[col] = {'mean': float(v.mean()), 'x1e5': round(float(v.mean()) * 1e5, 4),
                      'x1e6': round(float(v.mean()) * 1e6, 4),
                      'rms_px_2048': round(float(np.sqrt(v.mean() * 2 * 2048 ** 2)), 2)}
        summary[split] = s
    json.dump(summary, open(f'{out_dir}/summary.json', 'w'), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
