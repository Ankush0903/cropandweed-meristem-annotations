"""
Train P2PNet (Song et al., ICCV 2021, "Rethinking Counting and Localization in Crowds: A Purely Point-Based
Framework"; official code in third_party/CrowdCounting-P2PNet, unmodified) on CropAndWeed weed stem points.

P2PNet is a detector-free point localiser: a VGG16-BN + FPN net that places 4 anchor points per 8x8 cell and
regresses each to a target point, with one-to-one Hungarian matching. Here it replaces the whole hybrid
(YOLO box -> Florence-2 point) with a single network that outputs weed points on the full image.

Targets: the CropAndWeed stem point of every plant that CropOrWeed2 maps to "Weed" (the class the YOLO detector
is trained on), one class. Images are used at native resolution (1920x1088, ~0.41 mm/px); training samples are
random 512 px patches with flips. Train/val = the YOLO session split, so the human-clicked test plants are never
seen. The checkpoint with the best val point-F1 at 10 px (Hungarian, vs CnW stems) is kept.

Differences from the official train.py, all to follow the paper rather than the released code:
  * the point loss is actually used: the released code weights 'loss_points' but the criterion returns
    'loss_point', so its total loss is classification only. Here L = L_cls + 2e-4 * L_loc as in the paper.
  * ImageNet VGG16-BN weights come from torchvision (same file the repo expects, vgg16_bn-6c64b313.pth).
  * bf16 autocast for the network, losses and matching in fp32.

Usage:
    python train_p2pnet_cnw.py                 # -> checkpoints/p2pnet-cnw/{best,latest}.pth
    python run_cnw_p2pnet.py && python score_cnw_mde_gt.py --run p2pnet
"""
import argparse
import csv
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torchvision
from PIL import Image
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader, Dataset

ROOT = '/projects/standard/ceyang/shared/FastVLM_YOLOv7'
CNW = f'{ROOT}/Dataset/cropandweed-dataset'
YOLO_DS = f'{ROOT}/Dataset/yolo_CropOrWeed2'
P2P_REPO = f'{ROOT}/third_party/CrowdCounting-P2PNet'
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

sys.path.insert(0, f'{CNW}/cnw')
from utilities.datasets import DATASETS  # noqa: E402


def import_p2pnet():
    """Import the official model code. Its util/misc.py does float(torchvision.__version__[:3]) < 0.7, which
    reads '0.18' as 0.1 and then imports ops removed from torchvision; hide the version during the import."""
    sys.path.insert(0, P2P_REPO)
    real = torchvision.__version__
    torchvision.__version__ = '1.0'
    try:
        from models.backbone import BackboneBase_VGG
        from models.matcher import HungarianMatcher_Crowd
        from models.p2pnet import P2PNet, SetCriterion_Crowd
    finally:
        torchvision.__version__ = real
    return BackboneBase_VGG, HungarianMatcher_Crowd, P2PNet, SetCriterion_Crowd


def build_model(pretrained=True, row=2, line=2):
    BackboneBase_VGG, _, P2PNet, _ = import_p2pnet()
    vgg = torchvision.models.vgg16_bn(weights='IMAGENET1K_V1' if pretrained else None)
    return P2PNet(BackboneBase_VGG(vgg, 256, 'vgg16_bn', True), row, line)


def build_criterion(args):
    _, HungarianMatcher_Crowd, _, SetCriterion_Crowd = import_p2pnet()
    matcher = HungarianMatcher_Crowd(cost_class=args.set_cost_class, cost_point=args.set_cost_point)
    criterion = SetCriterion_Crowd(1, matcher, {'loss_ce': 1, 'loss_point': args.point_loss_coef},
                                   args.eos_coef, ['labels', 'points'])
    return criterion


def weed_points(image_name):
    """CnW stem points of all CropOrWeed2 'Weed' plants in one image, plus their boxes and source labels."""
    cow2 = DATASETS['CropOrWeed2']
    out = []
    for l, t, r, b, lab, sx, sy in csv.reader(open(f'{CNW}/data/bboxes/CropAndWeed/{image_name[:-4]}.csv')):
        m = cow2.get_mapped_id(int(lab))
        if m is not None and cow2.get_label_name(m) == 'Weed':
            out.append((float(sx), float(sy), float(l), float(t), float(r), float(b), int(lab)))
    return out


def to_tensor(pil):
    x = torchvision.transforms.functional.to_tensor(pil)
    return torchvision.transforms.functional.normalize(x, MEAN, STD)


def pad16(x):
    """Pad a CHW tensor so H and W are multiples of 16 (the FPN needs it)."""
    h, w = x.shape[1:]
    return torch.nn.functional.pad(x, (0, (-w) % 16, 0, (-h) % 16))


class CnWPoints(Dataset):
    def __init__(self, split, args, train):
        self.images = sorted(os.listdir(f'{YOLO_DS}/images/{split}'))
        self.split, self.args, self.train = split, args, train
        self.points = [np.array([p[:2] for p in weed_points(f)], np.float32).reshape(-1, 2) for f in self.images]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        img = to_tensor(Image.open(f'{YOLO_DS}/images/{self.split}/{self.images[i]}').convert('RGB'))
        pts = self.points[i].copy()
        if not self.train:
            return pad16(img)[None], [torch.from_numpy(pts)], self.images[i]
        a = self.args
        s = random.uniform(*a.scale)
        if abs(s - 1) > 1e-3:
            img = torch.nn.functional.interpolate(img[None], scale_factor=s, mode='bilinear',
                                                  align_corners=False, recompute_scale_factor=False)[0]
            pts = pts * s
        H, W = img.shape[1:]
        P = a.patch
        crops, targets = [], []
        for _ in range(a.num_patch):
            y0, x0 = random.randint(0, H - P), random.randint(0, W - P)
            c = img[:, y0:y0 + P, x0:x0 + P]
            keep = (pts[:, 0] >= x0) & (pts[:, 0] < x0 + P) & (pts[:, 1] >= y0) & (pts[:, 1] < y0 + P)
            q = pts[keep] - (x0, y0)
            if random.random() < 0.5:
                c, q[:, 0] = c.flip(2), P - q[:, 0]
            if random.random() < 0.5:  # top-down imagery: vertical flips are valid too
                c, q[:, 1] = c.flip(1), P - q[:, 1]
            crops.append(c)
            targets.append(torch.from_numpy(np.ascontiguousarray(q)))
        return torch.stack(crops), targets, self.images[i]


def collate(batch):
    imgs = torch.cat([b[0] for b in batch])
    targets = [{'point': p.float(), 'labels': torch.ones(len(p), dtype=torch.long)} for b in batch for p in b[1]]
    return imgs, targets, [b[2] for b in batch]


@torch.no_grad()
def predict(model, img, thr):
    """img: 1x3xHxW normalised -> (points Nx2, scores N) above thr, in input pixels."""
    with torch.autocast('cuda', dtype=torch.bfloat16):
        out = model(img.cuda())
    scores = out['pred_logits'].float().softmax(-1)[0, :, 1]
    pts = out['pred_points'].float()[0]
    keep = scores > thr
    return pts[keep].cpu().numpy(), scores[keep].cpu().numpy()


def match_prf(pred, gt, radius):
    """One-to-one (Hungarian) matching within `radius` px -> (tp, n_pred, n_gt)."""
    if len(pred) == 0 or len(gt) == 0:
        return 0, len(pred), len(gt)
    d = np.linalg.norm(pred[:, None] - gt[None], axis=2)
    r, c = linear_sum_assignment(np.where(d <= radius, d, 1e6))
    return int((d[r, c] <= radius).sum()), len(pred), len(gt)


def evaluate(model, loader, thr, radii=(5, 10, 20)):
    model.eval()
    acc = {r: np.zeros(3) for r in radii}
    abs_err = []
    for img, targets, _ in loader:
        p, _ = predict(model, img, thr)
        g = targets[0]['point'].numpy()
        abs_err.append(abs(len(p) - len(g)))
        for r in radii:
            acc[r] += match_prf(p, g, r)
    res = {'count_mae': float(np.mean(abs_err))}
    for r, (tp, npred, ngt) in acc.items():
        prec, rec = tp / max(npred, 1), tp / max(ngt, 1)
        res.update({f'P@{r}': prec, f'R@{r}': rec, f'F1@{r}': 2 * prec * rec / max(prec + rec, 1e-9)})
    return res


def parse_arguments():
    p = argparse.ArgumentParser(description='train P2PNet on CropAndWeed weed stem points')
    p.add_argument('--out', default=f'{ROOT}/checkpoints/p2pnet-cnw')
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--lr_drop', type=int, default=30, help='epoch at which lr is divided by 10')
    p.add_argument('--batch', type=int, default=4, help='images per step (each gives --num_patch patches)')
    p.add_argument('--num_patch', type=int, default=4)
    p.add_argument('--patch', type=int, default=512)
    p.add_argument('--scale', type=float, nargs=2, default=(0.8, 1.2))
    # P2PNet paper / official defaults
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--lr_backbone', type=float, default=1e-5)
    p.add_argument('--clip_max_norm', type=float, default=0.1)
    p.add_argument('--set_cost_class', type=float, default=1)
    p.add_argument('--set_cost_point', type=float, default=0.05)
    p.add_argument('--point_loss_coef', type=float, default=2e-4)
    p.add_argument('--eos_coef', type=float, default=0.5)
    p.add_argument('--thr', type=float, default=0.5, help='score threshold for a predicted point')
    p.add_argument('--eval_every', type=int, default=2)
    p.add_argument('--select', default='F1@10', help='val metric that picks the best checkpoint')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--resume', action='store_true', help='continue from <out>/latest.pth')
    p.add_argument('--wandb_project', default='YOLO-Florence-Inference')
    p.add_argument('--no_wandb', action='store_true')
    return p.parse_args()


def main():
    args = parse_arguments()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    model = build_model().cuda()
    criterion = build_criterion(args).cuda()
    params = [{'params': [p for n, p in model.named_parameters() if 'backbone' not in n]},
              {'params': [p for n, p in model.named_parameters() if 'backbone' in n], 'lr': args.lr_backbone}]
    opt = torch.optim.Adam(params, lr=args.lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, args.lr_drop)

    train_ds, val_ds = CnWPoints('train', args, True), CnWPoints('val', args, False)
    print(f'train {len(train_ds)} images / {sum(map(len, train_ds.points))} weed points; '
          f'val {len(val_ds)} / {sum(map(len, val_ds.points))}', flush=True)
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
        run = wandb.init(project=args.wandb_project, name='p2pnet-cnw-train', job_type='finetune',
                         config=vars(args), resume='allow', id=json.load(open(f'{args.out}/wandb_id.json'))
                         if args.resume and os.path.exists(f'{args.out}/wandb_id.json') else None)
        json.dump(run.id, open(f'{args.out}/wandb_id.json', 'w'))

    for epoch in range(start, args.epochs):
        model.train(); criterion.train()
        t0, sums, n = time.time(), {'loss': 0., 'loss_ce': 0., 'loss_point': 0.}, 0
        for it, (imgs, targets, _) in enumerate(train_dl):
            imgs = imgs.cuda(non_blocking=True)
            targets = [{k: v.cuda() for k, v in t.items()} for t in targets]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = model(imgs)
            out = {k: v.float() for k, v in out.items()}
            if sum(len(t['point']) for t in targets):
                ld = criterion(out, targets)
            else:  # no weed in any patch: the official matcher cannot reshape an empty cost matrix
                bg = torch.zeros(out['pred_logits'].shape[:2], dtype=torch.long, device=imgs.device)
                ld = {'loss_ce': torch.nn.functional.cross_entropy(out['pred_logits'].transpose(1, 2), bg,
                                                                   criterion.empty_weight),
                      'loss_point': out['pred_points'].sum() * 0}
            ld = {k: ld[k] for k in criterion.weight_dict}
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
