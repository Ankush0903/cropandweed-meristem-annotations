"""
Co-author comment 29: repeat the stem-point audit (Table 4) on the held-out sample. Distance between the CropAndWeed
stem point and the annotated meristem (round 1) per stratum, on plants visible in both rounds (no detector needed).
Post hoc and descriptive: not part of the held-out protocol; no model is involved.
  python heldout_stem_audit.py   -> results/heldout/stem_audit.csv
"""
import json
import os

import numpy as np
import pandas as pd

from score_heldout import HO, ROOT, load_round


def boot_ci(x, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    m = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return [round(float(np.percentile(m, 2.5)), 1), round(float(np.percentile(m, 97.5)), 1)]


def main():
    sample = json.load(open(f'{HO}/sample.json'))['plants']
    r1, r2 = load_round(1, False, sample), load_round(2, False, sample)
    rows = []
    for p in sample:
        k = (p['image'], str(p['plant_id']))
        if not (r1[k].get('visible') and r2.get(k, {}).get('visible')):
            continue
        l, t, r, b = p['box']; sx, sy = p['cnw_stem']
        rows.append(dict(size=('small' if p['diag'] < 72 else 'medium' if p['diag'] < 152 else 'large'),
                         stem=('placed' if np.hypot((l + r) / 2 - sx, (t + b) / 2 - sy) > 2 else 'default'),
                         d=float(np.hypot(sx - r1[k]['x'], sy - r1[k]['y']))))
    d = pd.DataFrame(rows)
    out = []
    for (st, sz), g in d.groupby(['stem', 'size']):
        out.append(dict(stem=st, size=sz, n=len(g), mean=round(g.d.mean(), 1), median=round(g.d.median(), 1)))
    for st in ('placed', 'default'):
        g = d[(d.stem == st) & (d['size'] != 'large')]
        out.append(dict(stem=st, size='small+medium', n=len(g), mean=round(g.d.mean(), 1),
                        median=round(g.d.median(), 1), ci95=boot_ci(g.d.to_numpy()),
                        max=round(g.d.max(), 1), n_gt10=int((g.d > 10).sum())))
    o = pd.DataFrame(out)
    o.to_csv(f'{ROOT}/results/heldout/stem_audit.csv', index=False)
    print(o.to_string(index=False))


if __name__ == '__main__':
    main()
