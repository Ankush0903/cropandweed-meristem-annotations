"""
Extra point models on the own-field soybean/corn photos, on the GROUND-TRUTH weed boxes, never retrained on them
(co-author comments 15/16: is the field transfer specific to FT?).

  ft-all      Florence-2 fine-tuned on all broadleaf CnW stem points (checkpoints/florence-meristem-all/best)
  kp-*        YOLO-pose keypoint models trained on the audited CnW labels (peng_comments/kp_baseline.py),
              same context crop (0.2, min 64 px) and box-overlap rule as on CropAndWeed; no keypoint -> box centre.
FT and the box centre are taken from results/ownfield/hybrid-cv-aug/per_weed.csv (same weeds, same boxes), and
every model is compared with both using eval_ownfield.compare (scene-cluster bootstrap, Wilcoxon on scene means).

  python eval_ownfield_extra.py --kp kp-yolov8n-pose=peng_comments/runs/pose/kp/weights/best.pt
Output: results/ownfield/extra-baselines/{per_weed.csv, summary.json}; W&B run 'ownfield-extra-baselines'.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image

from eval_ownfield import DS, GT, IMAGES, compare
from eval_ownfield import florence_points
from run_cnw_meristem import ROOT, context_crop, load_florence

BASE = f'{ROOT}/results/ownfield/hybrid-cv-aug/per_weed.csv'


def kp_points(model, pil, boxes, imgsz=320):
    """Keypoint of the pose detection that best overlaps the box (as kp_baseline.py predict); else box centre."""
    W, H = pil.size
    pts, found = [], []
    for b in boxes:
        x0, y0, x1, y1 = context_crop(b, W, H, 0.2, 64)
        res = model.predict(pil.crop((round(x0), round(y0), round(x1), round(y1))), imgsz=imgsz, conf=0.01,
                            verbose=False)[0]
        local = (b[0] - x0, b[1] - y0, b[2] - x0, b[3] - y0)
        best, p = 0, None
        if res.boxes is not None and len(res.boxes):
            for bb, kp in zip(res.boxes.xyxy.tolist(), res.keypoints.xy.tolist()):
                ix = max(0, min(bb[2], local[2]) - max(bb[0], local[0]))
                iy = max(0, min(bb[3], local[3]) - max(bb[1], local[1]))
                u = (bb[2] - bb[0]) * (bb[3] - bb[1]) + (local[2] - local[0]) * (local[3] - local[1]) - ix * iy
                s = ix * iy / u if u > 0 else 0
                if s > best:
                    best, p = s, (kp[0][0] + round(x0), kp[0][1] + round(y0))
        pts.append(p if p else ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2))
        found.append(p is not None)
    return pts, found


@torch.no_grad()
def hrnet_points(model, pil, boxes):
    """HRNet-W32 heatmap keypoint (heatmap_kp.py) on the same context crop as FT; always returns a point."""
    from heatmap_kp import crop_input, decode, to_image, to_tensor
    xs, metas = [], []
    for b in boxes:
        crop, (ox, oy, kx, ky) = crop_input(pil, b)
        xs.append(to_tensor(crop)); metas.append([0, 0, ox, oy, kx, ky])
    hm = model(torch.stack(xs).cuda()).float()
    pts = to_image(decode(hm).cpu(), torch.tensor(metas, dtype=torch.float32)).tolist()
    return [tuple(p) for p in pts], [True] * len(pts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ftall', default=f'{ROOT}/checkpoints/florence-meristem-all/best')
    ap.add_argument('--kp', nargs='*', default=[f'kp-yolov8n-pose={ROOT}/peng_comments/runs/pose/kp/weights/best.pt'],
                    help='name=weights')
    ap.add_argument('--hrnet', nargs='*', default=[], help='name=best.pt of heatmap_kp.py (co-author comments 26/34)')
    ap.add_argument('--name', default='extra-baselines')
    ap.add_argument('--boot', type=int, default=10000)
    ap.add_argument('--no_wandb', action='store_true')
    a = ap.parse_args()
    fargs = argparse.Namespace(prompt='the apical meristem', context=0.2, min_crop=64, vlm_batch=16)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    from ultralytics import YOLO
    kps = {n: YOLO(p if os.path.isabs(p) else f'{ROOT}/{p}') for n, p in (s.split('=', 1) for s in a.kp)}
    ftall = load_florence(a.ftall, device) if a.ftall else None
    hrs = {}
    if a.hrnet:
        from heatmap_kp import HRNetHeatmap
        for n, p in (s.split('=', 1) for s in a.hrnet):
            m = HRNetHeatmap(pretrained=False).cuda().eval()
            m.load_state_dict(torch.load(p, map_location='cuda'))
            hrs[n] = m

    folds = json.load(open(f'{DS}/folds.json'))['images']
    rows = []
    for name in sorted(folds):
        pil = Image.open(f'{IMAGES}/{name}').convert('RGB')
        gt = [o for o in json.load(open(f'{GT}/{name[:-4]}.json'))['objects'] if o['cls'] == 'Weed']
        boxes = [tuple(o['box']) for o in gt]
        if not boxes:
            continue
        per = [dict(image=name, gt_id=i) for i in range(len(boxes))]
        if ftall:
            p, f = florence_points(*ftall, pil, boxes, fargs)
            for r, q, ff in zip(per, p, f):
                r.update({'oracle_ftall_x': q[0], 'oracle_ftall_y': q[1], 'oracle_ftall_found': ff})
        for n, m in list(kps.items()) + list(hrs.items()):
            p, f = (hrnet_points if n in hrs else kp_points)(m, pil, boxes)
            for r, q, ff in zip(per, p, f):
                r.update({f'oracle_{n}_x': q[0], f'oracle_{n}_y': q[1], f'oracle_{n}_found': ff})
        rows += per
        print(name, len(boxes), flush=True)

    base = pd.read_csv(BASE)
    d = base.merge(pd.DataFrame(rows), on=['image', 'gt_id'], how='left')
    vis = d[d.visible == True].copy()  # noqa: E712
    tags = (['ftall'] if ftall else []) + list(kps) + list(hrs)
    summary = {'n_weeds': len(vis), 'n_scenes': int(vis.scene.nunique())}
    for t in tags:
        vis[f'oracle_{t}_err'] = np.hypot(vis[f'oracle_{t}_x'] - vis.gt_x, vis[f'oracle_{t}_y'] - vis.gt_y)
        pct = vis[f'oracle_{t}_err'] / vis.diag * 100
        summary[t] = {'point_rate': round(float(vis[f'oracle_{t}_found'].mean()), 3),
                      'median_pct_diag': round(float(pct.median()), 2),
                      'le5pct': round(float((pct <= 5).mean() * 100), 1),
                      'le10pct': round(float((pct <= 10).mean() * 100), 1),
                      'gt20pct': round(float((pct > 20).mean() * 100), 1),
                      'vs_cgeo': compare(vis, f'oracle_{t}_err', 'oracle_cgeo_err', a.boot),
                      'vs_ft': compare(vis, f'oracle_{t}_err', 'oracle_ft_err', a.boot)}
    out = f'{ROOT}/results/ownfield/{a.name}'
    os.makedirs(out, exist_ok=True)
    vis.to_csv(f'{out}/per_weed.csv', index=False)
    json.dump(summary, open(f'{out}/summary.json', 'w'), indent=2)
    print(json.dumps(summary, indent=2))

    if not a.no_wandb:
        import wandb
        run = wandb.init(project='YOLO-Florence-Inference', name=f'ownfield-{a.name}', job_type='eval',
                         config=vars(a))
        run.summary.update({f'{t}/{k}': v for t in tags for k, v in summary[t].items() if not isinstance(v, dict)})
        run.log({'per_weed': wandb.Table(dataframe=vis)})
        run.finish()


if __name__ == '__main__':
    main()
