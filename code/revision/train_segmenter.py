"""
Trained-segmenter mask-centroid baseline (co-author comment 36): SegFormer-B2 (ImageNet-pretrained MiT-B2, HF) trained
for soil / crop / weed semantic segmentation on CropAndWeed (labelIds/CropAndWeed mapped with the CropOrWeed2
scheme; unmapped labels ignored) on the YOLO train split, checkpoint chosen by weed IoU on the val split.
Target for each YOLO weed detection: centroid of the predicted weed pixels inside the box (the same rule as the
oracle 'Mask centroid (GT mask)' row in analysis_revision.py); no weed pixel -> box centre (C_geo).

  python train_segmenter.py --name segformer-b2      # train, predict test masks, write <out>/preds.csv
then  python peng_comments/peng_helpers.py kp_run --kp_csv <out>/preds.csv --name segformer-b2-centroid
      python score_cnw_mde_gt.py --run segformer-b2-centroid
"""
import argparse
import csv
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import SegformerForSemanticSegmentation

ROOT = '/projects/standard/ceyang/shared/FastVLM_YOLOv7'
CNW = f'{ROOT}/Dataset/cropandweed-dataset'
sys.path.insert(0, f'{CNW}/cnw')
from utilities.datasets import DATASETS  # noqa: E402

IGNORE = 255
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def build_lut():
    """CropAndWeed label id -> 0 soil, 1 crop, 2 weed, 255 ignore (labels CropOrWeed2 leaves out)."""
    lut = np.full(256, IGNORE, np.uint8)
    lut[0] = 0
    for s, t in DATASETS['CropOrWeed2'].mapping.items():
        if t in (0, 1):
            lut[s] = t + 1
    return lut


LUT = build_lut()


def split(name):
    return sorted(os.listdir(f'{ROOT}/Dataset/yolo_CropOrWeed2/images/{name}'))


def load(name):
    img = np.asarray(Image.open(f'{CNW}/data/images/{name}').convert('RGB'), np.float32) / 255.
    lab = LUT[np.array(Image.open(f'{CNW}/data/labelIds/CropAndWeed/{name[:-4]}.png'))]
    return img, lab


def norm(img):
    return torch.from_numpy(((img - MEAN) / STD).transpose(2, 0, 1).copy())


class Tiles(Dataset):
    def __init__(self, names, size):
        self.names, self.size = names, size

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        img, lab = load(self.names[i])
        H, W = lab.shape
        s = self.size
        y0, x0 = random.randint(0, H - s), random.randint(0, W - s)
        img, lab = img[y0:y0 + s, x0:x0 + s], lab[y0:y0 + s, x0:x0 + s]
        if random.random() < 0.5:
            img, lab = img[:, ::-1], lab[:, ::-1]
        if random.random() < 0.5:
            img, lab = img[::-1], lab[::-1]
        img = np.clip(img * random.uniform(0.8, 1.2) + random.uniform(-0.08, 0.08), 0, 1)
        return norm(img), torch.from_numpy(lab.astype(np.int64).copy())


class Full(Dataset):
    def __init__(self, names, labels=True):
        self.names, self.labels = names, labels

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        img, lab = load(self.names[i])
        return norm(img), torch.from_numpy(lab.astype(np.int64)), self.names[i]


@torch.no_grad()
def infer(model, x):
    """Full-resolution class map for a (B,3,H,W) batch; H, W padded to a multiple of 32."""
    H, W = x.shape[-2:]
    ph, pw = (32 - H % 32) % 32, (32 - W % 32) % 32
    xp = F.pad(x, (0, pw, 0, ph))
    with torch.autocast('cuda', dtype=torch.bfloat16):
        lg = model(pixel_values=xp).logits.float()
    return F.interpolate(lg, size=xp.shape[-2:], mode='bilinear', align_corners=False)[..., :H, :W].argmax(1)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    inter, union = np.zeros(3), np.zeros(3)
    for x, y, _ in loader:
        p, y = infer(model, x.cuda()), y.cuda()
        ok = y != IGNORE
        for c in range(3):
            pc, yc = (p == c) & ok, (y == c) & ok
            inter[c] += (pc & yc).sum().item(); union[c] += (pc | yc).sum().item()
    model.train()
    iou = inter / np.maximum(union, 1)
    return {'val/iou_soil': iou[0], 'val/iou_crop': iou[1], 'val/iou_weed': iou[2], 'val/miou': iou.mean()}


@torch.no_grad()
def predict(model, dets_csv, out_csv):
    model.eval()
    rows = list(csv.DictReader(open(dets_csv)))
    by_img = {}
    for r in rows:
        by_img.setdefault(r['image'], []).append(r)
    n_found = 0
    with open(out_csv, 'w', newline='') as g:
        w = csv.DictWriter(g, fieldnames=list(rows[0].keys()) + ['cgeo_x', 'cgeo_y', 'kp_x', 'kp_y', 'kp_found',
                                                                 'weed_px_in_box'])
        w.writeheader()
        for name, rs in by_img.items():
            img = np.asarray(Image.open(f'{CNW}/data/images/{name}').convert('RGB'), np.float32) / 255.
            m = infer(model, norm(img)[None].cuda())[0].cpu().numpy()
            for r in rs:
                b = [float(r[k]) for k in ('x1', 'y1', 'x2', 'y2')]
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                l, t, rr, bb = [int(round(v)) for v in b]
                ys, xs = np.nonzero(m[max(t, 0):bb, max(l, 0):rr] == 2)
                found = len(xs) > 0
                n_found += found
                r.update(cgeo_x=f'{cx:.2f}', cgeo_y=f'{cy:.2f}',
                         kp_x=f'{xs.mean() + max(l, 0) if found else cx:.2f}',
                         kp_y=f'{ys.mean() + max(t, 0) if found else cy:.2f}', kp_found=int(found),
                         weed_px_in_box=len(xs))
                w.writerow(r)
    print(f'{n_found}/{len(rows)} detections with predicted weed pixels -> {out_csv}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', default='segformer-b2')
    ap.add_argument('--backbone', default='nvidia/mit-b2')
    ap.add_argument('--out', default='/scratch.global/desai211/meristem_rev/segmenter')
    ap.add_argument('--dets', default=f'{ROOT}/peng_comments/yolo_weed_dets_test.csv')
    ap.add_argument('--size', type=int, default=768, help='training tile side (px, full resolution)')
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--lr', type=float, default=6e-5)
    ap.add_argument('--weed_weight', type=float, default=2.0, help='class weight for crop and weed vs soil')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--wandb_project', default='YOLO-Florence-Inference')
    ap.add_argument('--no_wandb', action='store_true')
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    out = f'{a.out}/{a.name}'
    os.makedirs(out, exist_ok=True)
    tr, va = split('train'), split('val')
    print(f'train {len(tr)} images, val {len(va)} images', flush=True)
    tl = DataLoader(Tiles(tr, a.size), a.batch, shuffle=True, num_workers=a.workers, drop_last=True,
                    persistent_workers=True, pin_memory=True)
    vl = DataLoader(Full(va), 4, num_workers=a.workers)
    model = SegformerForSemanticSegmentation.from_pretrained(
        a.backbone, num_labels=3, id2label={0: 'soil', 1: 'crop', 2: 'weed'},
        label2id={'soil': 0, 'crop': 1, 'weed': 2}).cuda()
    opt = torch.optim.AdamW([{'params': model.segformer.parameters(), 'lr': a.lr},
                             {'params': model.decode_head.parameters(), 'lr': a.lr * 10}], weight_decay=0.01)
    total = a.epochs * len(tl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 500) * (1 - s / total) ** 1.0)
    cw = torch.tensor([1.0, a.weed_weight, a.weed_weight]).cuda()
    run = None
    if not a.no_wandb:
        import wandb
        run = wandb.init(project=a.wandb_project, name=f'{a.name}-train', job_type='train',
                         config={**vars(a), 'n_train': len(tr), 'n_val': len(va)})
    best = -1.0
    for ep in range(1, a.epochs + 1):
        t0, tot = time.time(), 0.0
        for x, y in tl:
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                lg = model(pixel_values=x).logits
            lg = F.interpolate(lg.float(), size=y.shape[-2:], mode='bilinear', align_corners=False)
            loss = F.cross_entropy(lg, y, weight=cw, ignore_index=IGNORE)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
            tot += loss.item()
        m = {'epoch': ep, 'train/loss': tot / len(tl), 'epoch_time_s': time.time() - t0}
        if ep % 2 == 0 or ep == a.epochs:
            m.update(evaluate(model, vl))
            if m['val/iou_weed'] > best:
                best = m['val/iou_weed']
                model.save_pretrained(f'{out}/best')
            m['val/best_iou_weed'] = best
        print(m, flush=True)
        if run:
            run.log(m)
    model = SegformerForSemanticSegmentation.from_pretrained(f'{out}/best').cuda()
    predict(model, a.dets, f'{out}/preds.csv')
    if run:
        run.summary['best_val_iou_weed'] = best
        run.finish()


if __name__ == '__main__':
    main()
