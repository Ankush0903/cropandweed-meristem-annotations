"""
New held-out meristem sample for the confirmatory CropAndWeed test (co-author comments 6, 9, 10).

Pool: EVERY ground-truth broadleaf weed (CropOrWeed2 'Weed' minus grasses, box diagonal >= 40 px) in the test-split
recording sessions that contributed no plant to the original 100-plant sample. No model output is used to draw it,
so missed weeds stay in the sample and count as failures (all-weed estimate) and the detection-conditioned estimate
is the subset matched by YOLO (IoU >= 0.5). Simple random sample, at most 2 plants per image, fixed seed.
Stem type and size are stored for reporting only; the click tool shows only the box and the species.

Writes ground_truth/heldout/sample.json (refuses to overwrite) and ground_truth/heldout/PROTOCOL.md.
Annotate:  python annotate_cnw_meristem.py --gt_dir ground_truth/heldout --round 1 --port 8768
"""
import argparse
import csv
import hashlib
import json
import os
import random
from collections import defaultdict
from datetime import date

import numpy as np

from annotate_cnw_meristem import CNW, DATASETS, GT_DIR

ROOT = '/projects/standard/ceyang/shared/FastVLM_YOLOv7'
OUT = f'{GT_DIR}/heldout'
session = lambda im: im.rsplit('-', 1)[0]  # noqa: E731


def sha256(path, limit=None):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=120)
    ap.add_argument('--max_per_image', type=int, default=2)
    ap.add_argument('--seed', type=int, default=2026)
    a = ap.parse_args()
    if os.path.exists(f'{OUT}/sample.json'):
        raise SystemExit(f'{OUT}/sample.json exists; the held-out sample is drawn once and never redrawn.')

    old = json.load(open(f'{GT_DIR}/sample.json'))['plants']
    used = {session(p['image']) for p in old}
    test = sorted(os.listdir(f'{ROOT}/Dataset/yolo_CropOrWeed2/images/test'))
    imgs = [i for i in test if session(i) not in used]
    cow2, fine24, cnw = DATASETS['CropOrWeed2'], DATASETS['Fine24'], DATASETS['CropAndWeed']
    broadleaf = ({s for s, t in cow2.mapping.items() if cow2.get_label_name(t) == 'Weed'}
                 - {s for s, t in fine24.mapping.items() if fine24.get_label_name(t) == 'Grasses'})
    pool = []
    for im in imgs:
        for pid, (l, t, r, b, lab, sx, sy) in enumerate(csv.reader(open(f'{CNW}/data/bboxes/CropAndWeed/{im[:-4]}.csv'))):
            l, t, r, b, sx, sy = map(float, (l, t, r, b, sx, sy))
            diag = float(np.hypot(r - l, b - t))
            if int(lab) in broadleaf and diag >= 40:
                off = float(np.hypot((l + r) / 2 - sx, (t + b) / 2 - sy))
                pool.append(dict(image=im, plant_id=str(pid), box=[l, t, r, b], cnw_label=int(lab),
                                 species=cnw.get_label_name(int(lab)), diag=diag, cnw_stem=[sx, sy],
                                 stem_type='at_center' if off <= 2 else 'placed',
                                 size='small' if diag < 72 else 'medium' if diag < 152 else 'large'))
    rng = random.Random(a.seed)
    order = pool[:]
    rng.shuffle(order)
    per_image, chosen = defaultdict(int), []
    for p in order:
        if len(chosen) == a.n:
            break
        if per_image[p['image']] < a.max_per_image:
            chosen.append(p); per_image[p['image']] += 1
    os.makedirs(OUT, exist_ok=True)
    sample = {'params': vars(a), 'pool_size': len(pool), 'pool_images': len(imgs),
              'pool_sessions': len({session(i) for i in imgs}), 'excluded_sessions': sorted(used),
              'drawn_on': str(date.today()), 'plants': chosen}
    json.dump(sample, open(f'{OUT}/sample.json', 'w'), indent=1)

    ck = {
        'YOLOv8n detector': f'{ROOT}/yolo_training_runs/cropandweed-CropOrWeed2-yolov8n-1024/weights/best.pt',
        'FT (Florence-2, audited labels)': f'{ROOT}/checkpoints/florence-meristem/best/model.safetensors',
        'FT-all (Florence-2, all labels)': f'{ROOT}/checkpoints/florence-meristem-all/best/model.safetensors',
        'KP (YOLOv8n-pose, audited labels)': f'{ROOT}/peng_comments/runs/pose/kp/weights/best.pt',
        'P2PNet (all labels)': f'{ROOT}/checkpoints/p2pnet-cnw/best.pth',
    }
    hashes = {k: (sha256(v) if os.path.exists(v) else 'MISSING ' + v) for k, v in ck.items()}
    sizes = {s: sum(p['size'] == s for p in chosen) for s in ('small', 'medium', 'large')}
    proto = f"""# Frozen protocol: held-out CropAndWeed meristem test

Fixed on {date.today()} BEFORE any plant of this sample was annotated or any model was run on it.
Nothing below may be changed after annotation starts. Commit this file and sample.json (e.g. to the public
annotation repository) before annotating, so the date is verifiable.

## Sample
- Pool: all ground-truth broadleaf weeds (CropOrWeed2 *Weed* minus grasses, GT box diagonal >= 40 px) in the
  {sample['pool_sessions']} test-split sessions ({len(imgs)} images) that contributed no plant to the original
  100-plant exploratory sample. Pool size {len(pool)} weeds.
- Simple random sample of {len(chosen)} weeds (seed {a.seed}, at most {a.max_per_image} per image), drawn without any
  model output. Sizes: {sizes} (cuts 72 / 152 px, reporting only).

## Annotation
- Same written protocol and blind click tool as the exploratory sample: dicots, the point where the youngest leaves
  emerge seen from above; several shoots -> the main one; not visible -> marked hidden and excluded.
  `python annotate_cnw_meristem.py --gt_dir ground_truth/heldout --round 1`
- A second, independent annotator (weed-science training preferred) clicks the same plants as round 2, blind to
  round 1. Adjudication rule, fixed now: a plant is scored only if both mark it visible; the primary ground truth
  is annotator 1; the mean of both clicks is a sensitivity analysis; no click is edited after seeing any output.

## Methods (frozen; no retraining, no threshold or crop change)
- Label rule for FT: placed stem points (> 2 px from box centre) of broadleaf weeds with 40 <= diagonal < 152 px.
- Pipeline: YOLOv8n (conf 0.25, imgsz 1024), context crop kappa 0.2, s_min 64, prompt "the apical meristem",
  beam 3, first box inside the YOLO box else the first box; no box -> box centre.
- Compared: C_geo, FT, FT-all, KP (YOLOv8n-pose), the larger KP and audited-label P2PNet models at the checkpoints
  selected on the validation split, P2PNet (all labels), mask centroid. Weights (sha256):
""" + ''.join(f'  - {k}: `{v}`\n' for k, v in hashes.items()) + """
## Analysis (fixed now)
- Matching: YOLO weed detection to GT weed by greedy IoU >= 0.5.
- Primary endpoint: on detected, visible plants, mean MDE of FT minus C_geo (px); 95% CI from a bootstrap that
  resamples recording sessions; p from a session-level sign-flip permutation test. The sample is self-weighting
  (simple random), so no stratum weights.
- Secondary: median MDE, share <= 10 px and <= 20 px, nMDE; all-weed success (point <= 10 px, missed weeds =
  failures); FT vs each other method with the same tests; Holm correction over the secondary comparisons.
- Script: analysis_revision.py logic applied to this sample (to be added as a held-out mode before scoring).
"""
    open(f'{OUT}/PROTOCOL.md', 'w').write(proto)
    print(f'pool {len(pool)} weeds in {len(imgs)} images / {sample["pool_sessions"]} sessions; drew {len(chosen)}; '
          f'sizes {sizes}; stem types {dict((s, sum(p["stem_type"] == s for p in chosen)) for s in ("placed", "at_center"))}')
    print(f'-> {OUT}/sample.json, {OUT}/PROTOCOL.md')


if __name__ == '__main__':
    main()
