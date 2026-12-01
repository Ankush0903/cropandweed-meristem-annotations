"""
Run the CropAndWeed-trained P2PNet (train_p2pnet_cnw.py) on the full test images and turn its points into one
target per human-clicked weed, so score_cnw_mde_gt.py scores it exactly like the hybrid (YOLO + Florence-2).

P2PNet has no boxes, so a point has to be assigned to a plant. Two settings:
  P1  in YOLO box: highest-scoring P2PNet point inside the same YOLO weed box the hybrid uses
      (boxes copied from results/.../florence-finetuned). Isolates the point stage: P2PNet vs Florence-2.
  P2  in GT box:   highest-scoring P2PNet point inside the plant's CropAndWeed box. No YOLO at all
      (detector-free P2PNet, with the plant identity given by the annotation).
Only points with score > --thr (0.5, P2PNet's default) count. No point in the box -> no target; the scorer then
falls back to C_geo, as for the VLM rows, and found rates are reported.

Also writes P2PNet's own localisation on the whole test split (P/R/F1 at 5/10/20 px vs CnW weed stems,
one-to-one matching), and GPU latency per 1920x1088 image.

  python run_cnw_p2pnet.py && python score_cnw_mde_gt.py --run p2pnet
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image

from annotate_cnw_meristem import GT_DIR
from train_p2pnet_cnw import ROOT, YOLO_DS, build_model, match_prf, pad16, predict, to_tensor, weed_points

RES = f'{ROOT}/results/cropandweed_meristem'
SETTINGS = {'P1': 'P2PNet: highest-score point in YOLO box', 'P2': 'P2PNet: highest-score point in GT box (no YOLO)'}


def parse_arguments():
    p = argparse.ArgumentParser()
    p.add_argument('--weights', default=f'{ROOT}/checkpoints/p2pnet-cnw/best.pth')
    p.add_argument('--boxes_run', default='florence-finetuned', help='run whose YOLO weed boxes are reused')
    p.add_argument('--thr', type=float, default=0.5)
    p.add_argument('--name', default='p2pnet')
    return p.parse_args()


def best_in_box(pts, scores, box):
    x1, y1, x2, y2 = box
    inside = (pts[:, 0] >= x1) & (pts[:, 0] <= x2) & (pts[:, 1] >= y1) & (pts[:, 1] <= y2)
    if not inside.any():
        return np.nan, np.nan, np.nan, 0
    j = np.flatnonzero(inside)[np.argmax(scores[inside])]
    return float(pts[j, 0]), float(pts[j, 1]), float(scores[j]), int(inside.sum())


def main():
    args = parse_arguments()
    ck = torch.load(args.weights, map_location='cpu')
    model = build_model(pretrained=False).cuda().eval()
    model.load_state_dict(ck['model'])

    images = sorted(os.listdir(f'{YOLO_DS}/images/test'))
    all_pts, det, times = [], {}, []
    for k, f in enumerate(images):
        x = pad16(to_tensor(Image.open(f'{YOLO_DS}/images/test/{f}').convert('RGB')))[None]
        torch.cuda.synchronize(); t0 = time.perf_counter()
        pts, sc = predict(model, x, args.thr)
        torch.cuda.synchronize(); times.append(time.perf_counter() - t0)
        all_pts += [(f, round(float(a), 2), round(float(b), 2), round(float(s), 4)) for (a, b), s in zip(pts, sc)]
        gt = np.array([w[:2] for w in weed_points(f)], np.float32).reshape(-1, 2)
        for r in (5, 10, 20):
            det[r] = det.get(r, np.zeros(3)) + match_prf(pts, gt, r)
        det.setdefault('abs_count_err', []).append(abs(len(pts) - len(gt)))
        if k % 100 == 0:
            print(f'{k}/{len(images)} {f}: {len(pts)} points, {len(gt)} weeds', flush=True)
    pts_df = pd.DataFrame(all_pts, columns=['image', 'x', 'y', 'score'])

    boxes = pd.read_csv(f'{RES}/{args.boxes_run}/predictions.csv')
    sample = json.load(open(f'{GT_DIR}/sample.json'))['plants']
    rows = []
    for p in sample:
        d = boxes[(boxes.image == p['image']) & (boxes.det_id == p['det_id'])].iloc[0]
        row = d[['image', 'det_id', 'cls', 'conf', 'x1', 'y1', 'x2', 'y2', 'center_x', 'center_y']].to_dict()
        g = pts_df[pts_df.image == p['image']]
        P, S = g[['x', 'y']].values, g.score.values
        for key, box in (('P1', (d.x1, d.y1, d.x2, d.y2)), ('P2', p['box'])):
            x, y, s, n_in = best_in_box(P, S, box)
            row.update({f'{key}_found': int(n_in > 0), f'{key}_x': x, f'{key}_y': y, f'{key}_score': s,
                        f'{key}_n_in_box': n_in})
        rows.append(row)
    df = pd.DataFrame(rows)

    out = f'{RES}/{args.name}'
    os.makedirs(out, exist_ok=True)
    df.to_csv(f'{out}/predictions.csv', index=False)
    pts_df.to_csv(f'{out}/test_points.csv', index=False)
    summary = {'prompts': SETTINGS, 'weights': args.weights, 'checkpoint_epoch': ck.get('epoch'),
               'checkpoint_val': ck.get('val'), 'boxes_run': args.boxes_run, 'thr': args.thr,
               'plants': len(df), 'test_images': len(images),
               'latency_ms_median': 1000 * float(np.median(times[5:])),
               'test/count_mae': float(np.mean(det.pop('abs_count_err')))}
    for r, (tp, npred, ngt) in det.items():
        pr, rc = tp / max(npred, 1), tp / max(ngt, 1)
        summary.update({f'test/P@{r}': pr, f'test/R@{r}': rc, f'test/F1@{r}': 2 * pr * rc / max(pr + rc, 1e-9)})
    for k in SETTINGS:
        summary[f'{k}/found_rate'] = float(df[f'{k}_found'].mean())
        summary[f'{k}/mean_points_in_box'] = float(df[f'{k}_n_in_box'].mean())
        summary[f'{k}/median_center_dist_px'] = float(np.nanmedian(np.hypot(df[f'{k}_x'] - df.center_x,
                                                                             df[f'{k}_y'] - df.center_y)))
    json.dump(summary, open(f'{out}/summary.json', 'w'), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
