"""
Fine-tune Florence-2 to localise the apical meristem of broadleaf weeds.

Training labels: CropAndWeed stem points, restricted to the subset validated against human clicks
(score_cnw_mde_gt.py): broadleaf weeds whose stem is placed away from the box center (> 2 px; at-center
stems are defaults) and that are small/medium (40 <= box diagonal < 152 px; on large plants the label is
not the meristem). Train/val come from the YOLO session split; the human-clicked test plants are never seen.

Each sample is a context crop (run_cnw_meristem.context_crop) around a jittered GT box, so training
crops look like crops around YOLO boxes at inference. Target = Florence's own phrase-grounding output,
a small box centred on the stem: "the apical meristem<loc_x1><loc_y1><loc_x2><loc_y2>". The model
therefore drops straight into run_cnw_meristem.py (--florence <checkpoint>).

Usage:
    python finetune_florence_meristem.py                       # train, saves best checkpoint by val MDE
    python run_cnw_meristem.py --florence checkpoints/florence-meristem/best \
        --prompts "the apical meristem" --context 0.2 --min_crop 64 --no_val --name florence-finetuned
"""
import argparse
import csv
import os
import random
import sys

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from run_cnw_meristem import TASK, context_crop, load_florence

ROOT = '/projects/standard/ceyang/shared/FastVLM_YOLOv7'
CNW = f'{ROOT}/Dataset/cropandweed-dataset'
sys.path.insert(0, f'{CNW}/cnw')
from utilities.datasets import DATASETS  # noqa: E402

PHRASE = 'the apical meristem'


def parse_arguments():
    parser = argparse.ArgumentParser(description='fine-tune Florence-2 on CropAndWeed meristem points')
    parser.add_argument('--florence', type=str, default='microsoft/Florence-2-large-ft')
    parser.add_argument('--out', type=str, default=f'{ROOT}/checkpoints/florence-meristem')
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--batch', type=int, default=4, help='crops per forward pass (GPU memory)')
    parser.add_argument('--accum', type=int, default=4, help='gradient accumulation; effective batch = batch*accum')
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--context', type=float, default=0.2, help='must match run_cnw_meristem.py at inference')
    parser.add_argument('--min_crop', type=int, default=64, help='must match run_cnw_meristem.py at inference')
    parser.add_argument('--jitter', type=float, default=0.1, help='random box-edge shift, fraction of box size')
    parser.add_argument('--target_frac', type=float, default=0.04, help='target box side, fraction of crop')
    parser.add_argument('--freeze_vision', action='store_true', help='train only the language model')
    parser.add_argument('--labels', choices=['cleaned', 'all', 'offcentre', 'size', 'count'], default='cleaned',
                        help="'all' = every broadleaf stem with box diagonal >= 40 px (FT-all ablation); "
                             "label controls: 'offcentre' = stem > 2 px from box centre, any size >= 40 px; "
                             "'size' = 40 <= diagonal < 152 px, any stem; 'count' = random subset of 'all' with "
                             "as many training plants as 'cleaned'")
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--run_name', type=str, default=None, help='W&B run name')
    parser.add_argument('--val_max', type=int, default=536)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--wandb_project', type=str, default='YOLO-Florence-Inference')
    parser.add_argument('--no_wandb', action='store_true')
    return parser.parse_args()


def load_plants(split, labels='cleaned'):
    """Validated-label broadleaf weeds of one YOLO split: (image path, GT box, stem point).
    labels='all' keeps every broadleaf stem with box diagonal >= 40 px (no center / size cleaning)."""
    cow2, fine24 = DATASETS['CropOrWeed2'], DATASETS['Fine24']
    broadleaf = ({s for s, t in cow2.mapping.items() if cow2.get_label_name(t) == 'Weed'}
                 - {s for s, t in fine24.mapping.items() if fine24.get_label_name(t) == 'Grasses'})
    plants = []
    for fn in sorted(os.listdir(f'{ROOT}/Dataset/yolo_CropOrWeed2/images/{split}')):
        for l, t, r, b, lab, sx, sy in csv.reader(open(f'{CNW}/data/bboxes/CropAndWeed/{fn[:-4]}.csv')):
            l, t, r, b, sx, sy = map(float, (l, t, r, b, sx, sy))
            diag = np.hypot(r - l, b - t)
            off = np.hypot((l + r) / 2 - sx, (t + b) / 2 - sy) > 2
            keep = {'all': True, 'count': True, 'offcentre': off, 'size': diag < 152,
                    'cleaned': diag < 152 and off}[labels]
            if int(lab) in broadleaf and diag >= 40 and keep:
                plants.append((f'{CNW}/data/images/{fn}', (l, t, r, b), (sx, sy)))
    return plants


class MeristemCrops(Dataset):
    def __init__(self, plants, args, train):
        self.plants, self.args, self.train = plants, args, train

    def __len__(self):
        return len(self.plants)

    def __getitem__(self, i):
        path, (l, t, r, b), (sx, sy) = self.plants[i]
        img = Image.open(path).convert('RGB')
        W, H = img.size
        if self.train:  # imitate YOLO box error
            w, h, j = r - l, b - t, self.args.jitter
            l, r = l + random.uniform(-j, j) * w, r + random.uniform(-j, j) * w
            t, b = t + random.uniform(-j, j) * h, b + random.uniform(-j, j) * h
        x1, y1, x2, y2 = context_crop((l, t, r, b), W, H, self.args.context, self.args.min_crop)
        crop = img.crop((x1, y1, x2, y2))
        cw, ch = crop.size
        px, py = (sx - x1) / cw, (sy - y1) / ch  # stem in [0, 1] crop coordinates
        if self.train and random.random() < 0.5:  # horizontal flip
            crop, px = crop.transpose(Image.FLIP_LEFT_RIGHT), 1 - px
        half = self.args.target_frac / 2
        loc = [min(999, max(0, int(v * 1000))) for v in (px - half, py - half, px + half, py + half)]
        target = PHRASE + ''.join(f'<loc_{v}>' for v in loc)
        return crop, target, (x1, y1), (sx, sy)


def collate(batch):
    return tuple(zip(*batch))


def evaluate(model, processor, loader):
    """Mean / median pixel distance between predicted point and stem on the val split."""
    model.eval()
    errs, missed = [], 0
    with torch.no_grad():
        for crops, _, origins, stems in loader:
            inputs = processor(text=[TASK + PHRASE] * len(crops), images=list(crops), return_tensors='pt')
            ids = model.generate(input_ids=inputs['input_ids'].to(model.device),
                                 pixel_values=inputs['pixel_values'].to(model.device, model.dtype),
                                 max_new_tokens=32, num_beams=3)
            for text, crop, (ox, oy), (sx, sy) in zip(processor.batch_decode(ids, skip_special_tokens=False),
                                                     crops, origins, stems):
                boxes = processor.post_process_generation(text.replace('<pad>', ''), task=TASK,
                                                          image_size=crop.size)[TASK]['bboxes']
                if not boxes:
                    missed += 1
                    continue
                gx1, gy1, gx2, gy2 = boxes[0]
                errs.append(np.hypot(ox + (gx1 + gx2) / 2 - sx, oy + (gy1 + gy2) / 2 - sy))
    model.train()
    errs = np.array(errs)
    return {'val/mde_mean_px': float(errs.mean()) if len(errs) else float('inf'),
            'val/mde_median_px': float(np.median(errs)) if len(errs) else float('inf'),
            'val/no_point_rate': missed / (missed + len(errs))}


def main():
    args = parse_arguments()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    train_plants, val_plants = load_plants('train', args.labels), load_plants('val', args.labels)[:args.val_max]
    if args.labels == 'count':  # same number of training plants as the audited set, drawn from all labels
        n = len(load_plants('train', 'cleaned'))
        train_plants = random.Random(1000 + args.seed).sample(train_plants, n)
    print(f'train {len(train_plants)} plants, val {len(val_plants)} plants')

    model, processor = load_florence(args.florence, 'cuda')
    model = model.float()  # fp32 master weights; bf16 autocast below
    if args.freeze_vision:
        for p in model.vision_tower.parameters():
            p.requires_grad = False

    train_loader = DataLoader(MeristemCrops(train_plants, args, True), batch_size=args.batch, shuffle=True,
                              num_workers=args.workers, collate_fn=collate, drop_last=True, persistent_workers=True)
    val_loader = DataLoader(MeristemCrops(val_plants, args, False), batch_size=32, num_workers=args.workers,
                            collate_fn=collate)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    total = args.epochs * (len(train_loader) // args.accum)  # optimizer steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / 200) * max(0.0, 1 - s / total))

    run = None
    if not args.no_wandb:
        import wandb
        name = args.run_name or 'florence-meristem-finetune' + ('-all' if args.labels == 'all' else '')
        run = wandb.init(project=args.wandb_project, name=name, job_type='finetune',
                         config={**vars(args), 'n_train': len(train_plants), 'n_val': len(val_plants)})

    pad = processor.tokenizer.pad_token_id
    best = float('inf')
    metrics = evaluate(model, processor, val_loader)
    print('epoch 0 (zero-shot)', metrics, flush=True)
    if run:
        run.log({'epoch': 0, **metrics})
    step = 0
    torch.cuda.empty_cache()
    for epoch in range(1, args.epochs + 1):
        for k, (crops, targets, _, _) in enumerate(train_loader):
            inputs = processor(text=[TASK + PHRASE] * len(crops), images=list(crops), return_tensors='pt')
            labels = processor.tokenizer(list(targets), return_tensors='pt', padding=True,
                                         return_token_type_ids=False).input_ids
            labels[labels == pad] = -100
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = model(input_ids=inputs['input_ids'].cuda(), pixel_values=inputs['pixel_values'].cuda(),
                             labels=labels.cuda()).loss
            (loss / args.accum).backward()
            if (k + 1) % args.accum:
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 50 == 0:
                print(f'epoch {epoch} step {step}/{total} loss {loss.item():.4f}', flush=True)
                if run:
                    run.log({'train/loss': loss.item(), 'lr': sched.get_last_lr()[0], 'step': step})
        opt.zero_grad(set_to_none=True)  # drop a partial accumulation at the epoch end
        metrics = evaluate(model, processor, val_loader)
        torch.cuda.empty_cache()
        print(f'epoch {epoch}', metrics, flush=True)
        if run:
            run.log({'epoch': epoch, **metrics})
        os.makedirs(args.out, exist_ok=True)
        if metrics['val/mde_mean_px'] < best:
            best = metrics['val/mde_mean_px']
            model.save_pretrained(f'{args.out}/best')
            processor.save_pretrained(f'{args.out}/best')
            print(f'  saved best -> {args.out}/best', flush=True)
    if run:
        run.summary['best_val_mde_mean_px'] = best
        run.finish()


if __name__ == '__main__':
    main()
