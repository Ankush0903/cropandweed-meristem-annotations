#!/usr/bin/env python3
"""
fig_examples.py - the "Example predictions" figure of the paper.

Input CSV, one row per annotated test plant (you already have all of these columns
from the MDE evaluation):
    image, x1, y1, x2, y2, gt_x, gt_y, ft_x, ft_y, stem_x, stem_y
(x1..y2 = YOLO weed box; gt = meristem click; ft = fine-tuned Florence-2; stem = CropAndWeed stem point)

By default it picks 4 plants: one small, two medium/large, one large, each the plant whose
FT error is closest to the median of its size group, so the figure is typical rather than
cherry-picked. Use --rows 3,17,42,80 to choose rows yourself (0-based).

    python ablation_helpers.py eval95 --outcsv eval_95.csv
    python fig_examples.py --csv eval_95.csv --images $CNW_ROOT/data/images --out fig_examples.png
"""
import argparse
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

C_YOLO, C_FT = "#E0622A", "#0F927C"


def pick(df, n):
    df = df.assign(diag=((df.x2 - df.x1) ** 2 + (df.y2 - df.y1) ** 2) ** 0.5)
    df = df.assign(ft_err=((df.ft_x - df.gt_x) ** 2 + (df.ft_y - df.gt_y) ** 2) ** 0.5)
    groups = [df[df.diag < 72], df[(df.diag >= 72) & (df.diag < 152)], df[df.diag >= 152]]
    plan = {3: [0, 1, 2], 4: [0, 1, 2, 2]}.get(n, [i * 3 // n for i in range(n)])
    out, used = [], set()
    for g in plan:
        d = groups[g].drop(index=list(used), errors="ignore")
        if d.empty:
            continue
        i = (d.ft_err - d.ft_err.median()).abs().sort_values().index[0]
        used.add(i); out.append(i)
    return df.loc[out]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True); ap.add_argument("--images", required=True)
    ap.add_argument("--out", default="fig_examples.png"); ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--rows", default=None); ap.add_argument("--margin", type=float, default=0.35)
    a = ap.parse_args()
    df = pd.read_csv(a.csv)
    sel = df.iloc[[int(x) for x in a.rows.split(",")]] if a.rows else pick(df, a.n)

    plt.rcParams.update({"font.family": "serif", "font.size": 7})
    fig, axes = plt.subplots(1, len(sel), figsize=(3.45, 3.45 / len(sel) + 0.35))
    axes = [axes] if len(sel) == 1 else axes
    for ax, (_, r) in zip(axes, sel.iterrows()):
        import os
        im = Image.open(os.path.join(a.images, r.image)).convert("RGB")
        bw, bh = r.x2 - r.x1, r.y2 - r.y1
        s = max(bw, bh) * (1 + 2 * a.margin)
        cx, cy = (r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2
        x0, y0 = max(0, cx - s / 2), max(0, cy - s / 2)
        x1, y1 = min(im.width, x0 + s), min(im.height, y0 + s)
        ax.imshow(im.crop((int(x0), int(y0), int(x1), int(y1))), extent=(int(x0), int(x1), int(y1), int(y0)))
        ax.add_patch(plt.Rectangle((r.x1, r.y1), bw, bh, fill=False, ec=C_YOLO, lw=0.9))
        ms = 5
        ax.plot(cx, cy, "o", mfc="none", mec=C_YOLO, mew=1.3, ms=ms)
        if not (pd.isna(r.stem_x) or pd.isna(r.stem_y)):
            ax.plot(r.stem_x, r.stem_y, "s", mfc="white", mec="black", mew=0.6, ms=ms - 1.5)
        ax.plot(r.ft_x, r.ft_y, "D", mfc=C_FT, mec="white", mew=0.6, ms=ms - 0.5)
        ax.plot(r.gt_x, r.gt_y, "+", color="black", mew=1.3, ms=ms + 2)
        e_c = math.hypot(cx - r.gt_x, cy - r.gt_y); e_f = math.hypot(r.ft_x - r.gt_x, r.ft_y - r.gt_y)
        ax.set_title(f"$C_{{geo}}$ {e_c:.0f} px  FT {e_f:.0f} px", fontsize=6, pad=2)
        ax.set_xlim(x0, x1); ax.set_ylim(y1, y0); ax.set_axis_off()
    fig.tight_layout(pad=0.2, w_pad=0.3)
    fig.savefig(a.out, dpi=600, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(a.out.rsplit(".", 1)[0] + ".pdf", bbox_inches="tight", pad_inches=0.02)
    print("wrote", a.out, "rows:", list(sel.index))


if __name__ == "__main__":
    main()
