#!/usr/bin/env python3
"""
kp_baseline.py - the "KP" ablation: a YOLOv8n-pose keypoint model trained on the
SAME cleaned stem points and the SAME context crops as the fine-tuned Florence-2 (FT).

Three sub-commands:

  1) prep    build a YOLO-pose crop dataset from your FT training/validation lists
  2) train   fine-tune yolov8n-pose.pt on it
  3) predict run it on your YOLO weed detections and write one target per detection

Input CSV for `prep` (one row per training plant, i.e. exactly the list you used for FT):
    image, left, top, right, bottom, stem_x, stem_y
  -> make one for train and one for val. If you only have stems.csv from cnw_to_yolo.py,
     filter it first with --broadleaf_ids and --mode cleaned (see below).

Input CSV for `predict` (YOLO weed detections on the test images):
    image, x1, y1, x2, y2          (extra columns are kept)
Output: same rows + cgeo_x, cgeo_y, kp_x, kp_y, kp_found
  -> feed kp_x / kp_y into the same MDE evaluation you used for FT.

IMPORTANT: crop() below must match the crop you used for FT (kappa=0.2, s_min=64, shift
inside the image). If your FT code crops differently, paste your function in here.

Usage
-----
  pip install ultralytics
  python kp_baseline.py prep  --csv ft_train.csv --images data/images --out kp_ds --split train
  python kp_baseline.py prep  --csv ft_val.csv   --images data/images --out kp_ds --split val
  python kp_baseline.py train --out kp_ds --epochs 100
  python kp_baseline.py predict --weights runs/pose/kp/weights/best.pt \
        --dets yolo_weed_dets_test.csv --images data/images --outcsv kp_preds.csv

Optional helper (build the FT-style list from cnw_to_yolo's stems.csv):
  python kp_baseline.py filter --stems stems.csv --images_list train_images.txt \
        --broadleaf_ids 1,2,3 --mode cleaned --outcsv ft_train.csv
  --mode cleaned : stem point >2 px from box center AND box diagonal 40-152 px  (FT labels)
  --mode all     : every broadleaf stem point with box diagonal >= 40 px       (FT-all labels)
"""
import argparse
import csv
import math
import os
import random

from PIL import Image

KAPPA, S_MIN, JITTER = 0.2, 64, 0.10


def crop_window(box, W, H, kappa=KAPPA, s_min=S_MIN):
    # the FT crop itself (run_cnw_meristem.context_crop): same math, integer-rounded window
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from run_cnw_meristem import context_crop
    return context_crop(box, W, H, kappa, s_min)


def jitter(box, frac=JITTER):
    l, t, r, b = box
    bw, bh = r - l, b - t
    return (l + random.uniform(-frac, frac) * bw, t + random.uniform(-frac, frac) * bh,
            r + random.uniform(-frac, frac) * bw, b + random.uniform(-frac, frac) * bh)


def index_images(root):
    idx = {}
    for d, _, fs in os.walk(root):
        for f in fs:
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                idx[f] = os.path.join(d, f)
                idx[os.path.splitext(f)[0]] = os.path.join(d, f)
    return idx


def cmd_filter(a):
    keep_imgs = None
    if a.images_list:
        keep_imgs = {os.path.splitext(l.strip())[0] for l in open(a.images_list) if l.strip()}
    ids = {int(x) for x in a.broadleaf_ids.split(",")}
    n = 0
    with open(a.stems) as f, open(a.outcsv, "w", newline="") as g:
        w = csv.writer(g)
        w.writerow(["image", "left", "top", "right", "bottom", "stem_x", "stem_y"])
        for r in csv.DictReader(f):
            if int(r["label_id"]) not in ids or r["stem_x"] == "":
                continue
            if keep_imgs is not None and os.path.splitext(r["image"])[0] not in keep_imgs:
                continue
            l, t, rr, b = (float(r[k]) for k in ("left", "top", "right", "bottom"))
            sx, sy = float(r["stem_x"]), float(r["stem_y"])
            diag = math.hypot(rr - l, b - t)
            if diag < 40:
                continue
            if a.mode == "cleaned":
                if diag >= 152 or math.hypot(sx - (l + rr) / 2, sy - (t + b) / 2) <= 2:
                    continue
            w.writerow([r["image"], l, t, rr, b, sx, sy]); n += 1
    print(f"{n} plants -> {a.outcsv}")


def cmd_prep(a):
    random.seed(0)
    imgs = index_images(a.images)
    di, dl = (os.path.join(a.out, s, a.split) for s in ("images", "labels"))
    os.makedirs(di, exist_ok=True); os.makedirs(dl, exist_ok=True)
    cache, n = {}, 0
    rows = list(csv.DictReader(open(a.csv)))
    for k, r in enumerate(rows):
        p = imgs.get(r["image"]) or imgs.get(os.path.splitext(r["image"])[0])
        if p is None:
            continue
        if p not in cache:
            cache.clear(); cache[p] = Image.open(p).convert("RGB")
        im = cache[p]; W, H = im.size
        box = tuple(float(r[c]) for c in ("left", "top", "right", "bottom"))
        sx, sy = float(r["stem_x"]), float(r["stem_y"])
        for c in range(a.copies if a.split == "train" else 1):
            jb = jitter(box) if a.split == "train" else box
            x0, y0, x1, y1 = crop_window(jb, W, H)
            cw, ch = x1 - x0, y1 - y0
            if not (x0 <= sx <= x1 and y0 <= sy <= y1):
                continue
            # object box = true plant box, clipped to the crop
            bl, bt = max(box[0], x0) - x0, max(box[1], y0) - y0
            br, bb = min(box[2], x1) - x0, min(box[3], y1) - y0
            name = f"{os.path.splitext(os.path.basename(p))[0]}_{k}_{c}"
            im.crop((round(x0), round(y0), round(x1), round(y1))).save(os.path.join(di, name + ".jpg"), quality=95)
            with open(os.path.join(dl, name + ".txt"), "w") as f:
                f.write(f"0 {(bl+br)/2/cw:.6f} {(bt+bb)/2/ch:.6f} {(br-bl)/cw:.6f} {(bb-bt)/ch:.6f} "
                        f"{(sx-x0)/cw:.6f} {(sy-y0)/ch:.6f} 2\n")
            n += 1
    with open(os.path.join(a.out, "kp.yaml"), "w") as f:
        f.write(f"path: {os.path.abspath(a.out)}\ntrain: images/train\nval: images/val\n"
                "kpt_shape: [1, 3]\nflip_idx: [0]\nnames:\n  0: weed\n")
    print(f"{n} crops -> {di}")


def cmd_train(a):
    from ultralytics import YOLO
    m = YOLO(a.model)                       # COCO-pose pretrained (default yolov8n-pose.pt = original KP)
    if a.wandb_project:                     # ultralytics' W&B callback logs into an already-open run
        import wandb
        wandb.init(project=a.wandb_project, name=f"{a.name}-train", job_type="finetune", config=vars(a))
    m.train(data=os.path.join(a.out, "kp.yaml"), imgsz=a.imgsz, epochs=a.epochs,
            patience=a.patience, batch=a.batch, fliplr=0.5, mosaic=0.0, seed=a.seed,
            project="runs/pose", name=a.run, exist_ok=True)


def iou(p, q):
    ix = max(0, min(p[2], q[2]) - max(p[0], q[0])); iy = max(0, min(p[3], q[3]) - max(p[1], q[1]))
    u = (p[2]-p[0])*(p[3]-p[1]) + (q[2]-q[0])*(q[3]-q[1]) - ix*iy
    return ix*iy / u if u > 0 else 0


def cmd_predict(a):
    from ultralytics import YOLO
    m = YOLO(a.weights)
    imgs = index_images(a.images)
    rows = list(csv.DictReader(open(a.dets)))
    out_f = list(rows[0].keys()) + ["cgeo_x", "cgeo_y", "kp_x", "kp_y", "kp_found"]
    cache = {}
    with open(a.outcsv, "w", newline="") as g:
        w = csv.DictWriter(g, fieldnames=out_f); w.writeheader()
        for r in rows:
            p = imgs.get(r["image"]) or imgs.get(os.path.splitext(r["image"])[0])
            if p not in cache:
                cache.clear(); cache[p] = Image.open(p).convert("RGB")
            im = cache[p]; W, H = im.size
            box = tuple(float(r[c]) for c in ("x1", "y1", "x2", "y2"))
            cx, cy = (box[0]+box[2])/2, (box[1]+box[3])/2
            x0, y0, x1, y1 = crop_window(box, W, H)
            res = m.predict(im.crop((round(x0), round(y0), round(x1), round(y1))),
                            imgsz=a.imgsz, conf=0.01, verbose=False)[0]
            local = (box[0]-x0, box[1]-y0, box[2]-x0, box[3]-y0)
            best, kx, ky = 0, None, None
            if res.boxes is not None and len(res.boxes):
                for bb, kp in zip(res.boxes.xyxy.tolist(), res.keypoints.xy.tolist()):
                    s = iou(bb, local)
                    if s > best:
                        best, kx, ky = s, kp[0][0] + round(x0), kp[0][1] + round(y0)
            found = kx is not None
            r.update(cgeo_x=f"{cx:.2f}", cgeo_y=f"{cy:.2f}",
                     kp_x=f"{kx if found else cx:.2f}", kp_y=f"{ky if found else cy:.2f}",
                     kp_found=int(found))
            w.writerow(r)
    print(f"wrote {a.outcsv}  (kp_found=0 rows fall back to the box center; report how many)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("filter"); f.add_argument("--stems", required=True); f.add_argument("--images_list")
    f.add_argument("--broadleaf_ids", required=True); f.add_argument("--mode", choices=["cleaned", "all"], default="cleaned")
    f.add_argument("--outcsv", required=True)
    p = sp.add_parser("prep"); p.add_argument("--csv", required=True); p.add_argument("--images", required=True)
    p.add_argument("--out", required=True); p.add_argument("--split", choices=["train", "val"], required=True)
    p.add_argument("--copies", type=int, default=4, help="jittered copies per training plant")
    t = sp.add_parser("train"); t.add_argument("--out", required=True); t.add_argument("--epochs", type=int, default=100)
    t.add_argument("--patience", type=int, default=20); t.add_argument("--imgsz", type=int, default=320)
    t.add_argument("--batch", type=int, default=64); t.add_argument("--wandb_project", default=None)
    t.add_argument("--model", default="yolov8n-pose.pt"); t.add_argument("--seed", type=int, default=0)
    t.add_argument("--run", default="kp", help="output dir runs/pose/<run>")
    t.add_argument("--name", default="kp-yolov8n-pose", help="W&B run name prefix")
    q = sp.add_parser("predict"); q.add_argument("--weights", required=True); q.add_argument("--dets", required=True)
    q.add_argument("--images", required=True); q.add_argument("--outcsv", required=True)
    q.add_argument("--imgsz", type=int, default=320)
    a = ap.parse_args()
    {"filter": cmd_filter, "prep": cmd_prep, "train": cmd_train, "predict": cmd_predict}[a.cmd](a)
