"""
Heatmap keypoint baseline (co-author comments 31/32): top-down HRNet-W32 (ImageNet-pretrained, timm) trained on the
SAME audited stem points and the SAME context crops (kappa 0.2, s_min 64, 10 % box jitter) as FT and KP.

Head: HRNetV2-style - the four branch outputs (stride 4..32) are upsampled to stride 4, concatenated, and mapped to
one heatmap (64 x 64 for a 256 x 256 input). Target: Gaussian (sigma 2 heatmap px) at the stem point; loss: MSE.
Decoding: argmax plus the usual quarter-pixel shift toward the higher neighbour. Checkpoint chosen by mean pixel error
on the validation plants (peng_comments/ft_val.csv); the 95 test plants are never seen.

  python heatmap_kp.py --seed 0 --name hrnet-w32-s0        # train + predict on the YOLO test detections
then  python peng_comments/peng_helpers.py kp_run --kp_csv <out>/preds.csv --name hrnet-w32-s0
      python score_cnw_mde_gt.py --run hrnet-w32-s0
"""
import argparse
import csv
import math
import os
import random
import time

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageEnhance
from torch.utils.data import DataLoader, Dataset

from run_cnw_meristem import context_crop

ROOT = '/projects/standard/ceyang/shared/FastVLM_YOLOv7'
IMG = f'{ROOT}/Dataset/cropandweed-dataset/data/images'
PC = f'{ROOT}/peng_comments'
IN, HM, SIGMA = 256, 64, 2.0
AMP = False  # bf16 backward of the bilinear upsampling is ~14x slower than fp32 on A100 (benchmarked)
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True


def read_plants(path):
    return [(r['image'], tuple(float(r[k]) for k in ('left', 'top', 'right', 'bottom')),
             (float(r['stem_x']), float(r['stem_y']))) for r in csv.DictReader(open(path))]


def jitter(box, f=0.1):
    l, t, r, b = box
    w, h = r - l, b - t
    return (l + random.uniform(-f, f) * w, t + random.uniform(-f, f) * h,
            r + random.uniform(-f, f) * w, b + random.uniform(-f, f) * h)


def to_tensor(im):
    x = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.).permute(2, 0, 1)
    return (x - torch.tensor([0.485, 0.456, 0.406])[:, None, None]) / torch.tensor([0.229, 0.224, 0.225])[:, None, None]


def crop_input(img, box):
    W, H = img.size
    x1, y1, x2, y2 = context_crop(box, W, H, 0.2, 64)
    return img.crop((x1, y1, x2, y2)).resize((IN, IN), Image.BILINEAR), (x1, y1, (x2 - x1) / IN, (y2 - y1) / IN)


def build_cache(plants):
    """Decode each image once and keep, per plant, a region around its box that contains every jittered context
    window (margin max(0.5 * box side, 64 px)); the crop itself is still computed in full-image coordinates."""
    by = {}
    for i, (name, _, _) in enumerate(plants):
        by.setdefault(name, []).append(i)
    cache = [None] * len(plants)
    for name, idx in by.items():
        img = Image.open(f'{IMG}/{name}').convert('RGB')
        W, H = img.size
        for i in idx:
            l, t, r, b = plants[i][1]
            m = max(0.5 * max(r - l, b - t), 64)
            reg = (max(0, int(l - m)), max(0, int(t - m)), min(W, int(r + m) + 1), min(H, int(b + m) + 1))
            cache[i] = (np.asarray(img.crop(reg)), reg[0], reg[1], W, H)
    return cache


class Crops(Dataset):
    def __init__(self, plants, train):
        self.plants, self.train = plants, train
        self.cache = build_cache(plants)
        yy, xx = np.mgrid[0:HM, 0:HM]
        self.grid = (xx.astype(np.float32), yy.astype(np.float32))

    def __len__(self):
        return len(self.plants)

    def __getitem__(self, i):
        name, box, (sx, sy) = self.plants[i]
        arr, rx, ry, W, H = self.cache[i]
        x1, y1, x2, y2 = context_crop(jitter(box) if self.train else box, W, H, 0.2, 64)
        crop = Image.fromarray(arr).crop((x1 - rx, y1 - ry, x2 - rx, y2 - ry)).resize((IN, IN), Image.BILINEAR)
        ox, oy, kx, ky = x1, y1, (x2 - x1) / IN, (y2 - y1) / IN
        px, py = (sx - ox) / kx, (sy - oy) / ky  # stem in input pixels
        if self.train:
            if random.random() < 0.5:
                crop, px = crop.transpose(Image.FLIP_LEFT_RIGHT), IN - px
            if random.random() < 0.5:
                crop, py = crop.transpose(Image.FLIP_TOP_BOTTOM), IN - py
            crop = ImageEnhance.Brightness(crop).enhance(random.uniform(0.8, 1.2))
            crop = ImageEnhance.Contrast(crop).enhance(random.uniform(0.8, 1.2))
        hx, hy = px * HM / IN - 0.5, py * HM / IN - 0.5  # heatmap-pixel centre convention
        hm = np.exp(-((self.grid[0] - hx) ** 2 + (self.grid[1] - hy) ** 2) / (2 * SIGMA ** 2))
        return to_tensor(crop), torch.from_numpy(hm[None].astype(np.float32)), torch.tensor([sx, sy, ox, oy, kx, ky])


class HRNetHeatmap(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.backbone = timm.create_model('hrnet_w32.ms_in1k', pretrained=pretrained, features_only=True,
                                          out_indices=(1, 2, 3, 4))
        c = sum(self.backbone.feature_info.channels())
        self.head = nn.Sequential(nn.Conv2d(c, 256, 3, padding=1, bias=False), nn.BatchNorm2d(256), nn.ReLU(True),
                                  nn.Conv2d(256, 1, 1))

    def forward(self, x):
        f = self.backbone(x)
        s = f[0].shape[-2:]
        return self.head(torch.cat([f[0]] + [F.interpolate(t, size=s, mode='bilinear', align_corners=False)
                                            for t in f[1:]], 1))


def decode(hm):
    """(B,1,h,w) heatmaps -> (B,2) points in input pixels (argmax + quarter shift toward the higher neighbour)."""
    B, _, h, w = hm.shape
    flat = hm.view(B, -1)
    idx = flat.argmax(1)
    y, x = (idx // w).float(), (idx % w).float()
    hm2 = hm[:, 0]
    xi, yi = (idx % w), (idx // w)
    b = torch.arange(B, device=hm.device)
    dx = torch.sign(hm2[b, yi, (xi + 1).clamp(max=w - 1)] - hm2[b, yi, (xi - 1).clamp(min=0)]) * 0.25
    dy = torch.sign(hm2[b, (yi + 1).clamp(max=h - 1), xi] - hm2[b, (yi - 1).clamp(min=0), xi]) * 0.25
    return torch.stack([(x + dx + 0.5) * IN / w, (y + dy + 0.5) * IN / h], 1)


def to_image(pts, meta):
    return torch.stack([meta[:, 2] + pts[:, 0] * meta[:, 4], meta[:, 3] + pts[:, 1] * meta[:, 5]], 1)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    errs = []
    for x, _, meta in loader:
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=AMP):
            hm = model(x.cuda(non_blocking=True)).float()
        p = to_image(decode(hm).cpu(), meta)
        errs.append(torch.hypot(p[:, 0] - meta[:, 0], p[:, 1] - meta[:, 1]))
    model.train()
    e = torch.cat(errs).numpy()
    return {'val/mde_mean_px': float(e.mean()), 'val/mde_median_px': float(np.median(e))}


@torch.no_grad()
def predict(model, dets_csv, out_csv):
    model.eval()
    rows = list(csv.DictReader(open(dets_csv)))
    cache = {}
    with open(out_csv, 'w', newline='') as g:
        w = csv.DictWriter(g, fieldnames=list(rows[0].keys()) + ['cgeo_x', 'cgeo_y', 'kp_x', 'kp_y', 'kp_found'])
        w.writeheader()
        for i in range(0, len(rows), 64):
            chunk, xs, metas = rows[i:i + 64], [], []
            for r in chunk:
                if r['image'] not in cache:
                    cache.clear(); cache[r['image']] = Image.open(f'{IMG}/{r["image"]}').convert('RGB')
                box = tuple(float(r[k]) for k in ('x1', 'y1', 'x2', 'y2'))
                crop, (ox, oy, kx, ky) = crop_input(cache[r['image']], box)
                xs.append(to_tensor(crop)); metas.append([0, 0, ox, oy, kx, ky])
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=AMP):
                hm = model(torch.stack(xs).cuda()).float()
            pts = to_image(decode(hm).cpu(), torch.tensor(metas, dtype=torch.float32))
            for r, (px, py) in zip(chunk, pts.tolist()):
                b = [float(r[k]) for k in ('x1', 'y1', 'x2', 'y2')]
                r.update(cgeo_x=f'{(b[0] + b[2]) / 2:.2f}', cgeo_y=f'{(b[1] + b[3]) / 2:.2f}',
                         kp_x=f'{px:.2f}', kp_y=f'{py:.2f}', kp_found=1)
                w.writerow(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', default='hrnet-w32-s0')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--train_csv', default=f'{PC}/ft_train.csv')
    ap.add_argument('--val_csv', default=f'{PC}/ft_val.csv')
    ap.add_argument('--dets', default=f'{PC}/yolo_weed_dets_test.csv')
    ap.add_argument('--out', default='/scratch.global/desai211/meristem_rev/hrnet')
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--wandb_project', default='YOLO-Florence-Inference')
    ap.add_argument('--no_wandb', action='store_true')
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    torch.set_num_threads(4)
    out = f'{a.out}/{a.name}'
    os.makedirs(out, exist_ok=True)
    tr, va = read_plants(a.train_csv), read_plants(a.val_csv)
    print(f'train {len(tr)} plants, val {len(va)} plants', flush=True)
    t0 = time.time()
    tl = DataLoader(Crops(tr, True), a.batch, shuffle=True, num_workers=a.workers, drop_last=True,
                    persistent_workers=True, pin_memory=True, worker_init_fn=lambda _: torch.set_num_threads(1))
    vl = DataLoader(Crops(va, False), 64, num_workers=a.workers, worker_init_fn=lambda _: torch.set_num_threads(1))
    print(f'crop cache built in {time.time() - t0:.0f} s', flush=True)
    model = HRNetHeatmap().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    total = a.epochs * len(tl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 300) * 0.5 * (1 + math.cos(math.pi * s / total)))
    run = None
    if not a.no_wandb:
        import wandb
        run = wandb.init(project=a.wandb_project, name=f'{a.name}-train', job_type='train',
                         config={**vars(a), 'n_train': len(tr), 'n_val': len(va), 'model': 'hrnet_w32.ms_in1k'})
    best = float('inf')
    for ep in range(1, a.epochs + 1):
        t0, tot = time.time(), 0.0
        for x, y, _ in tl:
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=AMP):
                loss = F.mse_loss(model(x.cuda(non_blocking=True)).float(), y.cuda(non_blocking=True)) * 1000
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
            tot += loss.item()
        m = {'epoch': ep, 'train/loss': tot / len(tl), 'lr': sched.get_last_lr()[0], 'epoch_time_s': time.time() - t0,
             **evaluate(model, vl)}
        if m['val/mde_mean_px'] < best:
            best = m['val/mde_mean_px']
            torch.save(model.state_dict(), f'{out}/best.pt')
        m['val/best_mean_px'] = best
        print(m, flush=True)
        if run:
            run.log(m)
    model.load_state_dict(torch.load(f'{out}/best.pt', map_location='cuda'))
    predict(model, a.dets, f'{out}/preds.csv')
    print(f'best val mean {best:.2f} px -> {out}/best.pt; predictions {out}/preds.csv', flush=True)
    if run:
        run.summary['best_val_mde_mean_px'] = best
        run.finish()


if __name__ == '__main__':
    main()
