"""
P2PNet targets for the held-out sample, from the frozen points each P2PNet run saved for ALL test images when it
finished (results/.../<run>/test_points.csv, written before held-out annotation began). run_cnw_p2pnet.py only turned
those points into per-plant targets for the 95 exploratory plants, so the held-out scorer had nothing for P2PNet and
fell back to C_geo. Same assignment rule as run_cnw_p2pnet.py:
  P1  highest-scoring point (> 0.5, already applied) inside the YOLO weed box
  P2  highest-scoring point inside the plant's CropAndWeed box (the GT box of the plant this detection is matched to)
No model is run and no held-out click is read.  ->  <run>/predictions_heldout.csv
  python p2pnet_heldout.py
"""
import json

import numpy as np
import pandas as pd

from run_cnw_p2pnet import RES, best_in_box
from score_heldout import HO, match

RUNS = ('p2pnet', 'p2pnet-audited-v2')


def main():
    sample = json.load(open(f'{HO}/sample.json'))['plants']
    ims = {p['image'] for p in sample}
    gtbox = {}
    for (im, pid), d in match(sample).items():
        if d is not None:
            gtbox[(im, d)] = next(p['box'] for p in sample if p['image'] == im and str(p['plant_id']) == pid)
    boxes = pd.read_csv(f'{RES}/florence-finetuned/predictions.csv')
    boxes = boxes[(boxes.cls == 'Weed') & boxes.image.isin(ims)]
    for run in RUNS:
        pts = pd.read_csv(f'{RES}/{run}/test_points.csv')
        rows = []
        for d in boxes.itertuples():
            g = pts[pts.image == d.image]
            P, S = g[['x', 'y']].values, g.score.values
            row = dict(image=d.image, det_id=d.det_id, cls=d.cls, conf=d.conf, x1=d.x1, y1=d.y1, x2=d.x2, y2=d.y2,
                       center_x=d.center_x, center_y=d.center_y)
            for key, box in (('P1', (d.x1, d.y1, d.x2, d.y2)), ('P2', gtbox.get((d.image, d.det_id)))):
                x, y, s, n = best_in_box(P, S, box) if box is not None else (np.nan, np.nan, np.nan, 0)
                row.update({f'{key}_found': int(n > 0), f'{key}_x': x, f'{key}_y': y, f'{key}_score': s,
                            f'{key}_n_in_box': n})
            rows.append(row)
        df = pd.DataFrame(rows)
        df.to_csv(f'{RES}/{run}/predictions_heldout.csv', index=False)
        print(run, len(df), 'detections; P1 found', round(df.P1_found.mean(), 3),
              '; P2 found (matched plants)', int(df.P2_found.sum()), '/', len(gtbox))


if __name__ == '__main__':
    main()
