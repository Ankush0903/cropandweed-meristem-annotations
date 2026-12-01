"""
P2PNet on the AUDITED CropAndWeed stem points (co-author comment 1: matched supervision with FT/KP).

Same model, matcher, losses, patches, augmentation, schedule and seed as train_p2pnet_cnw.py (the all-label run),
with two changes:
  * targets = only the audited plants (FT's rule: broadleaf weed, 40 <= box diagonal < 152 px, CnW stem point
    > 2 px from its box center);
  * every other CropOrWeed2 'Weed' plant (default stems, large plants, grasses) is an IGNORE region: an unmatched
    proposal whose predicted point lies inside such a box gets no classification loss, so the network is not
    taught that those weeds are background. Crops stay background, as in the all-label run.
Checkpoint = best val F1@10 against audited val points, with predictions inside ignore boxes dropped
(unless within 10 px of an audited point). Training is logged to W&B (run 'p2pnet-audited-train').

  python train_p2pnet_audited.py --out /scratch.global/$USER/meristem_rev/p2pnet-audited
  python run_cnw_p2pnet.py --weights <out>/best.pth --name p2pnet-audited
"""
import json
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

from train_p2pnet_cnw import (DATASETS, YOLO_DS, build_criterion, build_model, match_prf, pad16,
                              parse_arguments as base_args, predict, to_tensor, weed_points)


def broadleaf_ids():
    cow2, fine24 = DATASETS['CropOrWeed2'], DATASETS['Fine24']
    return ({s for s, t in cow2.mapping.items() if cow2.get_label_name(t) == 'Weed'}
            - {s for s, t in fine24.mapping.items() if fine24.get_label_name(t) == 'Grasses'})


def split_plants(image_name, broadleaf):
    """-> (audited stem points Nx2, ignore boxes Mx4) for one image."""
    pts, ign = [], []
    for sx, sy, l, t, r, b, lab in weed_points(image_name):
        diag = math.hypot(r - l, b - t)
        audited = (lab in broadleaf and 40 <= diag < 152
                   and math.hypot((l + r) / 2 - sx, (t + b) / 2 - sy) > 2)
        (pts.append((sx, sy)) if audited else ign.append((l, t, r, b)))
    return np.array(pts, np.float32).reshape(-1, 2), np.array(ign, np.float32).reshape(-1, 4)


class AuditedPoints(Dataset):
    def __init__(self, split, args, train):
        self.images = sorted(os.listdir(f'{YOLO_DS}/images/{split}'))
        self.split, self.args, self.train = split, args, train
        bl = broadleaf_ids()
        data = [split_plants(f, bl) for f in self.images]
        self.points, self.ignore = [d[0] for d in data], [d[1] for d in data]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        img = to_tensor(Image.open(f'{YOLO_DS}/images/{self.split}/{self.images[i]}').convert('RGB'))
        pts, ign = self.points[i].copy(), self.ignore[i].copy()
        if not self.train:
            return pad16(img)[None], [torch.from_numpy(pts)], [torch.from_numpy(ign)], self.images[i]
        a = self.args
        s = random.uniform(*a.scale)
        if abs(s - 1) > 1e-3:
            img = F.interpolate(img[None], scale_factor=s, mode='bilinear', align_corners=False,
                                recompute_scale_factor=False)[0]
            pts, ign = pts * s, ign * s
        H, W = img.shape[1:]
        P = a.patch
        crops, targets, ignores = [], [], []
        for _ in range(a.num_patch):
            y0, x0 = random.randint(0, H - P), random.randint(0, W - P)
            if len(pts) and random.random() < getattr(a, 'pos_frac', 0.0):  # patch that contains an audited point
                px, py = pts[random.randrange(len(pts))]
                lx = min(max(0, int(px) - P + 1), W - P); ly = min(max(0, int(py) - P + 1), H - P)
                x0 = random.randint(lx, max(lx, min(W - P, int(px))))
                y0 = random.randint(ly, max(ly, min(H - P, int(py))))
            c = img[:, y0:y0 + P, x0:x0 + P]
            keep = (pts[:, 0] >= x0) & (pts[:, 0] < x0 + P) & (pts[:, 1] >= y0) & (pts[:, 1] < y0 + P)
            q = pts[keep] - (x0, y0)
            g = ign - np.array((x0, y0, x0, y0), np.float32)
            g = g[(g[:, 2] > 0) & (g[:, 0] < P) & (g[:, 3] > 0) & (g[:, 1] < P)].clip(0, P)
            if random.random() < 0.5:
                c, q[:, 0] = c.flip(2), P - q[:, 0]
                g[:, [0, 2]] = P - g[:, [2, 0]]
            if random.random() < 0.5:  # top-down imagery: vertical flips are valid too
                c, q[:, 1] = c.flip(1), P - q[:, 1]
                g[:, [1, 3]] = P - g[:, [3, 1]]
            crops.append(c)
            targets.append(torch.from_numpy(np.ascontiguousarray(q)))
            ignores.append(torch.from_numpy(np.ascontiguousarray(g)))
        return torch.stack(crops), targets, ignores, self.images[i]


def collate(batch):
    imgs = torch.cat([b[0] for b in batch])
    targets = [{'point': p.float(), 'labels': torch.ones(len(p), dtype=torch.long)} for b in batch for p in b[1]]
    ignores = [g.float() for b in batch for g in b[2]]
    return imgs, targets, ignores, [b[3] for b in batch]


def inside_any(points, boxes):
    """points Nx2, boxes Mx4 -> bool N."""
    if len(boxes) == 0:
        return torch.zeros(len(points), dtype=torch.bool, device=points.device)
    x, y = points[:, None, 0], points[:, None, 1]
    return ((x >= boxes[None, :, 0]) & (x <= boxes[None, :, 2]) &
            (y >= boxes[None, :, 1]) & (y <= boxes[None, :, 3])).any(1)


def ignore_loss(criterion, out, targets, ignores):
    """P2PNet loss terms with unmatched proposals inside ignore boxes dropped from L_cls.
    Without ignore boxes this equals the official SetCriterion_Crowd loss (weighted-mean CE + summed MSE / N)."""
    logits, points = out['pred_logits'], out['pred_points']
    B, N = logits.shape[:2]
    npts = sum(len(t['point']) for t in targets)
    if npts:
        indices = criterion.matcher({'pred_logits': logits, 'pred_points': points}, targets)
    else:  # the official matcher cannot reshape an empty cost matrix
        e = torch.empty(0, dtype=torch.int64)
        indices = [(e, e)] * B
    target_classes = torch.zeros(B, N, dtype=torch.int64, device=logits.device)
    mask = torch.ones(B, N, device=logits.device)
    for b, (src, _) in enumerate(indices):
        mask[b, inside_any(points[b].detach(), ignores[b].to(logits.device))] = 0
        src = src.to(logits.device)
        target_classes[b, src] = 1
        mask[b, src] = 1  # matched proposals are always trained
    ce = F.cross_entropy(logits.transpose(1, 2), target_classes, criterion.empty_weight, reduction='none')
    w = criterion.empty_weight[target_classes] * mask
    loss_ce = (ce * mask).sum() / w.sum().clamp(min=1e-6)
    loss_point = (criterion.loss_points(out, targets, indices, float(npts))['loss_point'] if npts
                  else points.sum() * 0)
    return {'loss_ce': loss_ce, 'loss_point': loss_point}


def evaluate(model, loader, thr, radii=(5, 10, 20)):
    model.eval()
    acc = {r: np.zeros(3) for r in radii}
    for img, targets, ignores, _ in loader:
        p, _ = predict(model, img, thr)
        g, ign = targets[0]['point'].numpy(), ignores[0].numpy()
        if len(p) and len(ign):
            inside = ((p[:, None, 0] >= ign[None, :, 0]) & (p[:, None, 0] <= ign[None, :, 2]) &
                      (p[:, None, 1] >= ign[None, :, 1]) & (p[:, None, 1] <= ign[None, :, 3])).any(1)
            near = ((np.linalg.norm(p[:, None] - g[None], axis=2) <= 10).any(1) if len(g)
                    else np.zeros(len(p), bool))
            p = p[~inside | near]
        for r in radii:
            acc[r] += match_prf(p, g, r)
    res = {}
    for r, (tp, npred, ngt) in acc.items():
        prec, rec = tp / max(npred, 1), tp / max(ngt, 1)
        res.update({f'P@{r}': prec, f'R@{r}': rec, f'F1@{r}': 2 * prec * rec / max(prec + rec, 1e-9)})
    return res


def main():
    import argparse
    ex = argparse.ArgumentParser(add_help=False)
    ex.add_argument('--audited_images_only', action='store_true',
                    help='train only on images with >= 1 audited plant (the 1,304 images FT/KP crops come from)')
    ex.add_argument('--pos_frac', type=float, default=0.0,
                    help='fraction of training patches placed so that they contain a random audited point')
    ex.add_argument('--run_name', default='p2pnet-audited-train')
    extra, rest = ex.parse_known_args()
    sys.argv = sys.argv[:1] + rest
    if '--out' not in sys.argv:
        sys.argv += ['--out', f'/scratch.global/{os.environ["USER"]}/meristem_rev/p2pnet-audited']
    args = base_args()
    args.audited_images_only, args.pos_frac, args.run_name = extra.audited_images_only, extra.pos_frac, extra.run_name
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    model = build_model().cuda()
    criterion = build_criterion(args).cuda()
    params = [{'params': [p for n, p in model.named_parameters() if 'backbone' not in n]},
              {'params': [p for n, p in model.named_parameters() if 'backbone' in n], 'lr': args.lr_backbone}]
    opt = torch.optim.Adam(params, lr=args.lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, args.lr_drop)

    train_ds, val_ds = AuditedPoints('train', args, True), AuditedPoints('val', args, False)
    if args.audited_images_only:
        keep = [i for i, p in enumerate(train_ds.points) if len(p)]
        train_ds.images = [train_ds.images[i] for i in keep]
        train_ds.points = [train_ds.points[i] for i in keep]
        train_ds.ignore = [train_ds.ignore[i] for i in keep]
    print(f'train {len(train_ds)} images / {sum(map(len, train_ds.points))} audited points / '
          f'{sum(map(len, train_ds.ignore))} ignore boxes; val {len(val_ds)} images / '
          f'{sum(map(len, val_ds.points))} audited points', flush=True)
    train_dl = DataLoader(train_ds, args.batch, shuffle=True, drop_last=True, num_workers=args.workers,
                          collate_fn=collate, persistent_workers=True)
    val_dl = DataLoader(val_ds, 1, num_workers=4, collate_fn=collate)

    start, best, history = 0, -1.0, []
    if args.resume and os.path.exists(f'{args.out}/latest.pth'):
        ck = torch.load(f'{args.out}/latest.pth', map_location='cpu')
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer']); sched.load_state_dict(ck['sched'])
        start, best, history = ck['epoch'] + 1, ck['best'], ck['history']
        print(f'resumed at epoch {start}, best {args.select} {best:.4f}')

    run = None
    if not args.no_wandb:
        import wandb
        run = wandb.init(project=args.wandb_project, name=args.run_name, job_type='finetune',
                         config=vars(args), resume='allow', id=json.load(open(f'{args.out}/wandb_id.json'))
                         if args.resume and os.path.exists(f'{args.out}/wandb_id.json') else None)
        json.dump(run.id, open(f'{args.out}/wandb_id.json', 'w'))

    for epoch in range(start, args.epochs):
        model.train(); criterion.train()
        t0, sums, n = time.time(), {'loss': 0., 'loss_ce': 0., 'loss_point': 0.}, 0
        for it, (imgs, targets, ignores, _) in enumerate(train_dl):
            imgs = imgs.cuda(non_blocking=True)
            targets = [{k: v.cuda() for k, v in t.items()} for t in targets]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = model(imgs)
            out = {k: v.float() for k, v in out.items()}
            ld = ignore_loss(criterion, out, targets, ignores)
            loss = sum(ld[k] * criterion.weight_dict[k] for k in ld)
            if not math.isfinite(loss.item()):
                sys.exit(f'non-finite loss {ld}')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_max_norm)
            opt.step()
            sums['loss'] += loss.item(); sums['loss_ce'] += ld['loss_ce'].item()
            sums['loss_point'] += ld['loss_point'].item(); n += 1
            if it % 200 == 0:
                print(f'  ep {epoch} it {it}/{len(train_dl)} loss {loss.item():.4f}', flush=True)
        sched.step()
        log = {f'train/{k}': v / max(n, 1) for k, v in sums.items()}
        log.update(epoch=epoch, lr=opt.param_groups[0]['lr'], epoch_time_s=time.time() - t0)
        if (epoch + 1) % args.eval_every == 0 or epoch + 1 == args.epochs:
            res = evaluate(model, val_dl, args.thr)
            log.update({f'val/{k}': v for k, v in res.items()})
            if res[args.select] > best:
                best = res[args.select]
                torch.save({'model': model.state_dict(), 'epoch': epoch, 'val': res, 'args': vars(args)},
                           f'{args.out}/best.pth')
                log['val/best'] = best
        history.append(log)
        print(json.dumps(log), flush=True)
        if run:
            run.log(log)
        torch.save({'model': model.state_dict(), 'optimizer': opt.state_dict(), 'sched': sched.state_dict(),
                    'epoch': epoch, 'best': best, 'history': history}, f'{args.out}/latest.pth')

    json.dump(history, open(f'{args.out}/history.json', 'w'), indent=1)
    print(f'best val {args.select} = {best:.4f} -> {args.out}/best.pth')
    if run:
        run.summary['val/best'] = best
        run.finish()


if __name__ == '__main__':
    main()
