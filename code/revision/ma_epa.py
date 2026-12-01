"""
Re-implementation of Ma et al. (2026, Sci. Rep. 16:4994) "Plant growth point localization via epoch-based prior
annealing" (no public code) for co-author comment 31.

As in the paper: YOLOv8n-pose (COCO-pretrained) on FULL CropAndWeed images, two classes (crop / weed) with the CnW
stem point as the single keypoint; imgsz 640, 150 epochs, batch 32, lr0 0.01, lrf 0.01 (SGD); ExG-ExR as a fourth
input channel (r,g,b chromaticities, ExG-ExR = 3g - 2.4r - b, grey-level stretched per image); keypoint loss
weighted by W = 1 + alpha * P * S with the prior factor P = 1 - sigmoid(ExG-ExR(pred point)/255 - 0.5) and the
schedule factor S = 0 for epoch <= 3, else 1 / (1 + exp(beta * (epoch - T/2))); alpha 0.06, T 70, beta 0.2
(their best setting).
Choices the paper leaves open (stated in the revision): the 4th channel is computed inside the network from the
(augmented) RGB input, its first-layer weights start at zero; P is read (bilinear) at the predicted keypoint;
splits are our session-level YOLO train / val (not a random 8:2), so the 95 test plants are never seen.
--plain trains the same full-image YOLOv8n-pose without the ExG-ExR channel and EPA (their baseline).

Evaluation like KP: for each YOLOv8n weed detection, the keypoint of the predicted instance with the highest box IoU
(conf >= 0.01); none -> box centre.
  python ma_epa.py --name ma-epa            # build dataset, train, predict -> <out>/preds.csv
"""
import argparse
import csv
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = '/projects/standard/ceyang/shared/FastVLM_YOLOv7'
CNW = f'{ROOT}/Dataset/cropandweed-dataset'
S_DIR = '/scratch.global/desai211/meristem_rev'
EPA = {'alpha': 0.06, 'T': 70, 'beta': 0.2, 'epoch': 0, 'on': True}


def exg_exr(x):
    """x: (B,3,H,W) RGB in [0,1] -> (B,1,H,W) ExG-ExR stretched to [0,1] per image."""
    x = x.float()
    s = x.sum(1, keepdim=True) + 1e-6
    r, g, b = x[:, 0:1] / s, x[:, 1:2] / s, x[:, 2:3] / s
    e = 3 * g - 2.4 * r - b
    lo = e.amin((2, 3), keepdim=True)
    hi = e.amax((2, 3), keepdim=True)
    return (e - lo) / (hi - lo + 1e-6)


class ExGConv(nn.Module):
    """First convolution with ExG-ExR appended as a 4th input channel (weights for it start at 0)."""

    def __init__(self, conv):
        super().__init__()
        self.conv = nn.Conv2d(4, conv.out_channels, conv.kernel_size, conv.stride, conv.padding,
                              conv.dilation, conv.groups, conv.bias is not None)
        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.weight[:, :3] = conv.weight
            if conv.bias is not None:
                self.conv.bias.copy_(conv.bias)

    def forward(self, x):
        return self.conv(torch.cat([x, exg_exr(x).to(x.dtype)], 1))


def schedule(epoch):
    return 0.0 if epoch <= 3 else 1.0 / (1.0 + math.exp(EPA['beta'] * (epoch - EPA['T'] / 2)))


from ultralytics.utils.loss import v8PoseLoss  # noqa: E402
from ultralytics.utils.ops import xyxy2xywh  # noqa: E402


if True:  # module-level class (picklable inside the saved checkpoint as ma_epa.EPAPoseLoss)
    class EPAPoseLoss(v8PoseLoss):
        def __call__(self, preds, batch):
            self._exg = exg_exr(batch['img']) * 255 if EPA['on'] else None  # (B,1,H,W), 0..255
            try:
                return super().__call__(preds, batch)
            finally:
                self._exg = None  # never kept on the model (it is saved inside checkpoints)

        def calculate_keypoints_loss(self, masks, target_gt_idx, keypoints, batch_idx, stride_tensor, target_bboxes,
                                     pred_kpts):
            batch_idx = batch_idx.flatten()
            batch_size = len(masks)
            max_kpts = torch.unique(batch_idx, return_counts=True)[1].max()
            batched = torch.zeros((batch_size, max_kpts, keypoints.shape[1], keypoints.shape[2]),
                                  device=keypoints.device)
            for i in range(batch_size):
                k = keypoints[batch_idx == i]
                batched[i, : k.shape[0]] = k
            sel = batched.gather(1, target_gt_idx.unsqueeze(-1).unsqueeze(-1).expand(
                -1, -1, keypoints.shape[1], keypoints.shape[2]))
            sel /= stride_tensor.view(1, -1, 1, 1)
            kpts_loss, kpts_obj_loss = 0, 0
            if masks.any():
                gt_kpt = sel[masks]
                area = xyxy2xywh(target_bboxes[masks])[:, 2:].prod(1, keepdim=True)
                pred_kpt = pred_kpts[masks]
                kpt_mask = gt_kpt[..., 2] != 0 if gt_kpt.shape[-1] == 3 else torch.full_like(gt_kpt[..., 0], True)
                d = (pred_kpt[..., 0] - gt_kpt[..., 0]).pow(2) + (pred_kpt[..., 1] - gt_kpt[..., 1]).pow(2)
                factor = kpt_mask.shape[1] / (torch.sum(kpt_mask != 0, dim=1) + 1e-9)
                e = d / ((2 * self.keypoint_loss.sigmas).pow(2) * (area + 1e-9) * 2)
                w = torch.ones_like(d)
                S = schedule(EPA['epoch'])
                if self._exg is not None and S > 0:
                    B, _, H, W = self._exg.shape
                    bi = torch.arange(batch_size, device=masks.device)[:, None].expand_as(masks)[masks]
                    st = stride_tensor.view(1, -1).expand_as(masks)[masks]
                    px = (pred_kpt[..., 0].detach() * st[:, None]).clamp(0, W - 1)
                    py = (pred_kpt[..., 1].detach() * st[:, None]).clamp(0, H - 1)
                    x0, y0 = px.floor().long().clamp(0, W - 2), py.floor().long().clamp(0, H - 2)
                    fx, fy = px - x0, py - y0
                    im = self._exg[:, 0].float()
                    bk = bi[:, None].expand_as(x0)
                    val = (im[bk, y0, x0] * (1 - fx) * (1 - fy) + im[bk, y0, x0 + 1] * fx * (1 - fy)
                           + im[bk, y0 + 1, x0] * (1 - fx) * fy + im[bk, y0 + 1, x0 + 1] * fx * fy)  # bilinear
                    P = 1 - torch.sigmoid(val / 255 - 0.5)
                    w = 1 + EPA['alpha'] * P * S
                kpts_loss = (factor.view(-1, 1) * ((1 - torch.exp(-e)) * kpt_mask * w)).mean()
                if pred_kpt.shape[-1] == 3:
                    kpts_obj_loss = self.bce_pose(pred_kpt[..., 2], kpt_mask.float())
            return kpts_loss, kpts_obj_loss


def build_dataset(out):
    """Full images (symlinks) + YOLO-pose labels: crop/weed boxes with the CnW stem point as keypoint."""
    sys.path.insert(0, f'{CNW}/cnw')
    from utilities.datasets import DATASETS
    cow2 = DATASETS['CropOrWeed2']
    n = {}
    for split in ('train', 'val'):
        os.makedirs(f'{out}/images/{split}', exist_ok=True)
        os.makedirs(f'{out}/labels/{split}', exist_ok=True)
        n[split] = 0
        for fn in sorted(os.listdir(f'{ROOT}/Dataset/yolo_CropOrWeed2/images/{split}')):
            dst = f'{out}/images/{split}/{fn}'
            if not os.path.lexists(dst):
                os.symlink(f'{CNW}/data/images/{fn}', dst)
            lines = []
            for l, t, r, b, lab, sx, sy in csv.reader(open(f'{CNW}/data/bboxes/CropAndWeed/{fn[:-4]}.csv')):
                l, t, r, b, sx, sy = map(float, (l, t, r, b, sx, sy))
                c = cow2.mapping.get(int(lab))
                if c not in (0, 1):
                    continue
                Wi, Hi = 1920.0, 1088.0
                vis = 2 if 0 <= sx < Wi and 0 <= sy < Hi else 0
                lines.append(f'{c} {(l + r) / 2 / Wi:.6f} {(t + b) / 2 / Hi:.6f} {(r - l) / Wi:.6f} {(b - t) / Hi:.6f} '
                             f'{min(max(sx / Wi, 0), 1):.6f} {min(max(sy / Hi, 0), 1):.6f} {vis}')
                n[split] += 1
            open(f'{out}/labels/{split}/{fn[:-4]}.txt', 'w').write('\n'.join(lines) + ('\n' if lines else ''))
    open(f'{out}/data.yaml', 'w').write(f'path: {out}\ntrain: images/train\nval: images/val\n'
                                         f'kpt_shape: [1, 3]\nflip_idx: [0]\nnames:\n  0: crop\n  1: weed\n')
    print('instances', n, flush=True)


def fuse_first_layer(weights, out):
    """Fold the BatchNorm of layer 0 into ExGConv (Ultralytics' own fuse() does not know ExGConv) and save a copy
    whose layer 0 has no 'bn', so AutoBackend's fuse() skips it."""
    ck = torch.load(weights, map_location='cpu')
    for key in ('model', 'ema'):
        m = ck.get(key)
        if m is None or not isinstance(m.model[0].conv, ExGConv) or not hasattr(m.model[0], 'bn'):
            continue
        layer = m.model[0]
        conv, bn = layer.conv.conv, layer.bn
        w, b = conv.weight.float(), (conv.bias.float() if conv.bias is not None else torch.zeros(conv.out_channels))
        scale = bn.weight.float() / torch.sqrt(bn.running_var.float() + bn.eps)
        fused = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride, conv.padding,
                          conv.dilation, conv.groups, True)
        fused.weight.data = (w * scale[:, None, None, None]).to(conv.weight.dtype)
        fused.bias.data = (b * scale + bn.bias.float() - bn.running_mean.float() * scale).to(conv.weight.dtype)
        layer.conv.conv = fused
        delattr(layer, 'bn')
        layer.forward = layer.forward_fuse
    torch.save(ck, out)
    return out


def iou(p, q):
    ix = max(0, min(p[2], q[2]) - max(p[0], q[0])); iy = max(0, min(p[3], q[3]) - max(p[1], q[1]))
    inter = ix * iy
    return inter / ((p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - inter + 1e-9)


def predict(weights, dets_csv, out_csv, imgsz):
    from ultralytics import YOLO
    m = YOLO(weights)
    rows = list(csv.DictReader(open(dets_csv)))
    by = {}
    for r in rows:
        by.setdefault(r['image'], []).append(r)
    nf = 0
    with open(out_csv, 'w', newline='') as g:
        w = csv.DictWriter(g, fieldnames=list(rows[0].keys()) + ['cgeo_x', 'cgeo_y', 'kp_x', 'kp_y', 'kp_found',
                                                                 'match_iou', 'match_cls'])
        w.writeheader()
        for name, rs in by.items():
            res = m.predict(f'{CNW}/data/images/{name}', imgsz=imgsz, conf=0.01, verbose=False)[0]
            bxs = res.boxes.xyxy.tolist() if res.boxes is not None else []
            kps = res.keypoints.xy.tolist() if len(bxs) else []
            cls = res.boxes.cls.tolist() if len(bxs) else []
            for r in rs:
                b = [float(r[k]) for k in ('x1', 'y1', 'x2', 'y2')]
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                best, j = 0.0, None
                for i, bb in enumerate(bxs):
                    s = iou(bb, b)
                    if s > best:
                        best, j = s, i
                found = j is not None
                nf += found
                r.update(cgeo_x=f'{cx:.2f}', cgeo_y=f'{cy:.2f}',
                         kp_x=f'{kps[j][0][0] if found else cx:.2f}', kp_y=f'{kps[j][0][1] if found else cy:.2f}',
                         kp_found=int(found), match_iou=f'{best:.3f}', match_cls=int(cls[j]) if found else '')
                w.writerow(r)
    print(f'{nf}/{len(rows)} detections matched -> {out_csv}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', default='ma-epa')
    ap.add_argument('--plain', action='store_true', help='no ExG-ExR channel, no EPA (their YOLOv8n-pose baseline)')
    ap.add_argument('--epochs', type=int, default=150)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--dets', default=f'{ROOT}/peng_comments/yolo_weed_dets_test.csv')
    ap.add_argument('--wandb_project', default='YOLO-Florence-Inference')
    ap.add_argument('--predict_only', action='store_true', help='skip training; fuse layer 0 and predict')
    a = ap.parse_args()
    proj = f'{S_DIR}/ma_runs'
    if a.predict_only:
        import wandb
        run = wandb.init(project=a.wandb_project, name=f'{a.name}-predict', job_type='inference', config=vars(a))
        w = f'{proj}/{a.name}/weights/best.pt'
        if not a.plain:
            w = fuse_first_layer(w, f'{proj}/{a.name}/weights/best_fused.pt')
        predict(w, a.dets, f'{proj}/{a.name}/preds.csv', a.imgsz)
        run.finish()
        return
    ds = f'{S_DIR}/ma_ds'
    if not os.path.exists(f'{ds}/data.yaml'):
        build_dataset(ds)
    from ultralytics.models.yolo.pose import PoseTrainer
    from ultralytics.nn import tasks

    EPA['on'] = not a.plain
    if not a.plain:
        tasks.PoseModel.init_criterion = lambda self: EPAPoseLoss(self)

        class EPATrainer(PoseTrainer):
            def get_model(self, cfg=None, weights=None, verbose=True):
                model = super().get_model(cfg, weights, verbose)
                model.model[0].conv = ExGConv(model.model[0].conv)
                return model
    else:
        EPATrainer = PoseTrainer

    import wandb
    wandb.init(project=a.wandb_project, name=f'{a.name}-train', job_type='finetune',
               config={**vars(a), **({} if a.plain else {k: EPA[k] for k in ('alpha', 'T', 'beta')})})
    args = dict(model=f'{ROOT}/peng_comments/yolov8n-pose.pt', data=f'{ds}/data.yaml', imgsz=a.imgsz,
                epochs=a.epochs, batch=a.batch, lr0=0.01, lrf=0.01, optimizer='SGD', seed=a.seed,
                workers=a.workers, project=proj, name=a.name, exist_ok=True)
    tr = EPATrainer(overrides=args)

    def set_epoch(trainer):
        EPA['epoch'] = trainer.epoch + 1
        wandb.log({'epa/S': schedule(EPA['epoch']) if EPA['on'] else 0.0, 'epa/epoch': EPA['epoch']}, commit=False)

    tr.add_callback('on_train_epoch_start', set_epoch)
    tr.train()
    best = f'{proj}/{a.name}/weights/best.pt'
    if not a.plain:
        best = fuse_first_layer(best, f'{proj}/{a.name}/weights/best_fused.pt')
    predict(best, a.dets, f'{proj}/{a.name}/preds.csv', a.imgsz)


if __name__ == '__main__':
    import ma_epa  # run from the importable module so pickled ExGConv is ma_epa.ExGConv, not __main__.ExGConv
    ma_epa.main()
