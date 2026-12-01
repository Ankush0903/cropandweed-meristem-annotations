"""
Liu et al. (AAAI 2025, arXiv:2502.06255) YOLOv7 + stem regression on our WSD test10 split, scored exactly like
eval_wsd.py's e2e setting so it can be compared with our hybrid weed by weed.

Model: retrained with the authors' train.py on our seed-0 split (slurm/train_wsd_liu_yolov7.sbatch;
utils/ reconstructed, third_party/WeedStemDetection/RECONSTRUCTION.md). Inference as their detect.py:
letterbox to --imgsz, fused model, NMS (conf --conf, paper 0.15), stem = the detection's own stem channels.

Per GT weed with a valid stem (Hungarian IoU >= --iou to their Weed detections, as eval_wsd.py):
  e2e_hybrid_err = |their stem - GT stem|   (column name kept so analyse_wsd_offcentre.py works)
  e2e_cgeo_err   = |their box centre - GT stem|
  oracle_cgeo_err = |GT box centre - GT stem| (= stem offset; oracle columns are otherwise not applicable)
paper_* = their test.py Dist (nearest predicted stem of every detection, squared, / diag^2), at the same conf.

  python eval_wsd_liu.py --weights yolo_training_runs/wsd-liu-yolov7-stem-1024/weights/best.pt
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment

from eval_wsd import centre, iou_matrix, load_gt, paper_dist, summarise
from run_cnw_meristem import ROOT

REPO = f'{ROOT}/third_party/WeedStemDetection'
sys.path.insert(0, REPO)
import models.experimental as _exp  # noqa: E402
from models.experimental import attempt_load  # noqa: E402

# upstream attempt_download() lower-cases the path (FastVLM_YOLOv7 -> fastvlm_yolov7) and then tries to download
# it; our checkpoints are local, so skip it (attempt_load is otherwise unchanged)
_exp.attempt_download = lambda *a, **k: None
from utils.datasets import letterbox  # noqa: E402
from utils.general import non_max_suppression, scale_coords, scale_coords_points  # noqa: E402


def parse_arguments():
    p = argparse.ArgumentParser()
    p.add_argument('--wsd', default=f'{ROOT}/Dataset/WeedStemDetection/labelled')
    p.add_argument('--weights', default=f'{ROOT}/yolo_training_runs/wsd-liu-yolov7-stem-1024/weights/best.pt')
    p.add_argument('--imgsz', type=int, default=1024)
    p.add_argument('--conf', type=float, default=0.15, help='paper: 0.15')
    p.add_argument('--nms_iou', type=float, default=0.45, help='detect.py default')
    p.add_argument('--iou', type=float, default=0.3, help='IoU for matching detections to GT boxes (eval_wsd.py)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--limit', type=int, default=0, help='first N test images only (smoke test)')
    p.add_argument('--name', default='wsd-liu-yolov7-stem-test10')
    p.add_argument('--florence', default='', help='also run this Florence-2 checkpoint on the matched YOLOv7 boxes '
                                                   '(same-detector comparison, co-author comment 33)')
    return p.parse_args()


@torch.no_grad()
def predict(model, path, imgsz, conf, nms_iou, stride):
    im0 = cv2.imread(path)  # BGR, as their LoadImages
    img = letterbox(im0, imgsz, stride=stride, auto=False)[0]
    img = torch.from_numpy(np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1))).cuda().float()[None] / 255
    det = non_max_suppression(model(img)[0], conf, nms_iou)[0]
    det[:, :4] = scale_coords(img.shape[2:], det[:, :4], im0.shape).round()
    det[:, 6:8] = scale_coords_points(img.shape[2:], det[:, 6:8], im0.shape)
    return det.cpu().numpy(), im0.shape[1], im0.shape[0]


def main():
    args = parse_arguments()
    out_dir = f'{ROOT}/results/wsd/{args.name}'
    os.makedirs(out_dir, exist_ok=True)
    stems = sorted(f[:-4] for f in os.listdir(f'{args.wsd}/images') if f.endswith('.bmp'))
    test10 = sorted(np.random.default_rng(args.seed).permutation(stems)[:round(0.1 * len(stems))])
    if args.limit:
        test10 = test10[:args.limit]

    cwd = os.getcwd()
    os.chdir(REPO)  # the checkpoint pickles reference REPO's models/ package
    model = attempt_load(args.weights if os.path.isabs(args.weights) else f'{cwd}/{args.weights}', map_location='cuda')
    os.chdir(cwd)
    model.eval()
    stride = int(model.stride.max())
    names = model.module.names if hasattr(model, 'module') else model.names
    weed_id = next(k for k, v in enumerate(names) if v.lower() == 'weed')
    fl = None
    if args.florence:
        from eval_wsd import hybrid_points
        from run_cnw_meristem import load_florence
        fl = load_florence(args.florence, 'cuda')
        fargs = argparse.Namespace(prompt='the apical meristem', context=0.2, min_crop=64, vlm_batch=32)
        from PIL import Image

    rows, img_rows, t0 = [], [], time.time()
    for n, stem in enumerate(test10):
        det, W, H = predict(model, f'{args.wsd}/images/{stem}.bmp', args.imgsz, args.conf, args.nms_iou, stride)
        gt = load_gt(args.wsd, stem, W, H)
        gw = [g for g in gt if g['cls'] == 0 and g['valid']]
        gboxes = [g['box'] for g in gw]
        crop_boxes = [g['box'] for g in gt if g['cls'] != 0]
        wi = np.where(det[:, 5].astype(int) == weed_id)[0]
        dboxes = [tuple(det[i, :4]) for i in wi]
        dpts = [tuple(det[i, 6:8]) for i in wi]

        match = {}
        if gboxes and dboxes:
            iou = iou_matrix(gboxes, dboxes)
            gi, di = linear_sum_assignment(-iou)
            match = {g: d for g, d in zip(gi, di) if iou[g, d] >= args.iou}
        fpts = {}
        if fl is not None and match:
            pil = Image.open(f'{args.wsd}/images/{stem}.bmp').convert('RGB')
            ks = sorted(match)
            pts, _ = hybrid_points(*fl, pil, [dboxes[match[k]] for k in ks], fargs)
            fpts = dict(zip(ks, pts))
        for k, g in enumerate(gw):
            s = np.array([g['sx'], g['sy']])
            row = dict(image=stem, test10=True, gt_id=k, sx=g['sx'], sy=g['sy'],
                       box_w=g['box'][2] - g['box'][0], box_h=g['box'][3] - g['box'][1],
                       oracle_cgeo_err=float(np.hypot(*(np.array(centre(g['box'])) - s))),
                       oracle_hybrid_err=np.nan, detected=k in match, det_conf=np.nan,
                       e2e_hx=np.nan, e2e_hy=np.nan, e2e_cgeo_err=np.nan, e2e_hybrid_err=np.nan)
            if k in match:
                d = match[k]
                row.update(det_conf=float(det[wi[d], 4]), e2e_hx=float(dpts[d][0]), e2e_hy=float(dpts[d][1]),
                           e2e_cgeo_err=float(np.hypot(*(np.array(centre(dboxes[d])) - s))),
                           e2e_hybrid_err=float(np.hypot(*(np.array(dpts[d]) - s))))
                if k in fpts:  # Florence-2 on the same YOLOv7 box
                    row.update(e2e_fl_x=float(fpts[k][0]), e2e_fl_y=float(fpts[k][1]),
                               e2e_florence_err=float(np.hypot(*(np.array(fpts[k]) - s))))
            rows.append(row)

        gt_xy = [(g['sx'], g['sy']) for g in gw]
        fp = int((iou_matrix(dboxes, crop_boxes).max(1) >= args.iou).sum()) if dboxes and crop_boxes else 0
        img_rows.append(dict(image=stem, test10=True, n_gt_weeds=len(gw), n_dets=len(det), n_weed_dets=len(wi),
                             weed_dets_on_crops=fp,
                             paper_e2e_cgeo=paper_dist(gt_xy, [centre(b) for b in det[:, :4]], W, H),
                             paper_e2e_hybrid=paper_dist(gt_xy, [tuple(p) for p in det[:, 6:8]], W, H)))
        if n % 20 == 0:
            print(f'[{n + 1}/{len(test10)}] {stem} gt_weeds={len(gw)} weed_dets={len(wi)} '
                  f'{(time.time() - t0) / (n + 1):.2f}s/img', flush=True)

    df, dI = pd.DataFrame(rows), pd.DataFrame(img_rows)
    df.to_csv(f'{out_dir}/per_weed.csv', index=False)
    dI.to_csv(f'{out_dir}/per_image.csv', index=False)
    s = {'gt_weeds': len(df), 'weed_recall': round(float(df.detected.mean()), 4),
         'weed_dets_on_crop_boxes': int(dI.weed_dets_on_crops.sum()),
         'e2e_cgeo_err': summarise(df.e2e_cgeo_err), 'e2e_hybrid_err': summarise(df.e2e_hybrid_err)}
    if 'e2e_florence_err' in df:
        from scipy.stats import wilcoxon
        b = df.dropna(subset=['e2e_florence_err', 'e2e_hybrid_err'])
        s['same_detector_yolov7'] = {
            'n': len(b), 'liu_stem': summarise(b.e2e_hybrid_err), 'box_centre': summarise(b.e2e_cgeo_err),
            'florence_on_yolov7_box': summarise(b.e2e_florence_err),
            'p_florence_vs_liu': float(wilcoxon(b.e2e_florence_err, b.e2e_hybrid_err).pvalue),
            'p_florence_vs_centre': float(wilcoxon(b.e2e_florence_err, b.e2e_cgeo_err).pvalue),
            'florence_closer_than_liu': round(float((b.e2e_florence_err < b.e2e_hybrid_err).mean()), 3)}
    for col in ['paper_e2e_cgeo', 'paper_e2e_hybrid']:
        v = dI[col].dropna()
        s[col] = {'mean': float(v.mean()), 'x1e5': round(float(v.mean()) * 1e5, 4),
                  'x1e6': round(float(v.mean()) * 1e6, 4), 'rms_px_2048': round(float(np.sqrt(v.mean() * 2 * 2048 ** 2)), 2)}
    summary = {'args': vars(args), 'images': len(test10), 'test10': s}
    json.dump(summary, open(f'{out_dir}/summary.json', 'w'), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
