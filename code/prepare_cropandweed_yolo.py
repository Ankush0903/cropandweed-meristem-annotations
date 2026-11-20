"""
Convert the CropAndWeed dataset into an Ultralytics YOLO dataset for one of its
pre-defined class variants (default: CropOrWeed2 -> Crop / Weed).

Boxes are mapped straight from the original CropAndWeed CSVs with the label mapping
in cnw/utilities/datasets.py, so map_dataset.py does not need to be run first.
Boxes whose label is not part of the variant (label 255 "Vegetation", excluded or
ambiguous species) are dropped, matching the dataset's own training-set convention.

The train/val/test split is made per recording session (e.g. "ave-0035"), so
near-duplicate frames from one session never end up in two splits.

Images are symlinked, not copied.

Usage:
    python prepare_cropandweed_yolo.py
    python prepare_cropandweed_yolo.py --variant Maize2 --out work/yolo_Maize2
"""
import argparse
import csv
import os
import random
import sys
from collections import defaultdict

import yaml
from PIL import Image

from paths import CNW as CNW_ROOT, WORK

sys.path.insert(0, os.path.join(CNW_ROOT, 'cnw'))
from utilities.datasets import DATASETS  # noqa: E402


def parse_arguments():
    parser = argparse.ArgumentParser(description='convert CropAndWeed to YOLO format')
    parser.add_argument('--data_root', type=str, default=os.path.join(CNW_ROOT, 'data'))
    parser.add_argument('--variant', type=str, default='CropOrWeed2', choices=sorted(DATASETS))
    parser.add_argument('--out', type=str, default=None,
                        help='output directory (default: $WORK_DIR/yolo_<variant>)')
    parser.add_argument('--val_frac', type=float, default=0.1)
    parser.add_argument('--test_frac', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=0)
    return parser.parse_args()


def split_sessions(image_names, val_frac, test_frac, seed):
    """Assign whole recording sessions to splits, separately for the ave and vwg sets."""
    sessions = defaultdict(list)
    for name in image_names:
        sessions[name[:8]].append(name)  # "ave-0035-0001" -> "ave-0035"

    rng = random.Random(seed)
    split_of = {}
    for prefix in ('ave', 'vwg'):
        keys = sorted(k for k in sessions if k.startswith(prefix))
        rng.shuffle(keys)
        n_total = sum(len(sessions[k]) for k in keys)
        count = 0
        for k in keys:
            frac = count / max(n_total, 1)
            split_of[k] = 'test' if frac < test_frac else 'val' if frac < test_frac + val_frac else 'train'
            count += len(sessions[k])
    return {name: split_of[name[:8]] for name in image_names}


def convert(args):
    variant = DATASETS[args.variant]
    class_names = [variant.get_label_name(i) for i in sorted(variant.get_label_ids())]
    out = args.out or os.path.join(WORK, f'yolo_{args.variant}')

    bbox_dir = os.path.join(args.data_root, 'bboxes', 'CropAndWeed')
    image_dir = os.path.join(args.data_root, 'images')

    # Map every annotated image; keep only images with at least one box in this variant
    labels = {}
    n_dropped = 0
    for file_name in sorted(os.listdir(bbox_dir)):
        stem = os.path.splitext(file_name)[0]
        rows = []
        with open(os.path.join(bbox_dir, file_name), newline='', encoding='utf-8') as f:
            for left, top, right, bottom, label_id, *_ in csv.reader(f):
                mapped = variant.get_mapped_id(int(label_id))
                if mapped is None:
                    n_dropped += 1
                    continue
                rows.append((mapped, int(left), int(top), int(right), int(bottom)))
        if rows:
            labels[stem] = rows

    splits = split_sessions(list(labels), args.val_frac, args.test_frac, args.seed)

    for split in ('train', 'val', 'test'):
        os.makedirs(os.path.join(out, 'images', split), exist_ok=True)
        os.makedirs(os.path.join(out, 'labels', split), exist_ok=True)

    counts = defaultdict(lambda: defaultdict(int))
    n_skipped = 0
    for stem, rows in labels.items():
        split = splits[stem]
        src = os.path.join(image_dir, f'{stem}.jpg')
        if not os.path.exists(src):
            n_skipped += 1
            continue
        with Image.open(src) as im:
            w, h = im.size

        lines = []
        for cls, left, top, right, bottom in rows:
            left, right = max(0, min(left, right)), min(w, max(left, right))
            top, bottom = max(0, min(top, bottom)), min(h, max(top, bottom))
            if right - left < 1 or bottom - top < 1:
                continue
            lines.append(f'{cls} {(left + right) / 2 / w:.6f} {(top + bottom) / 2 / h:.6f} '
                         f'{(right - left) / w:.6f} {(bottom - top) / h:.6f}')
            counts[split][class_names[cls]] += 1
        counts[split]['_images'] += 1

        with open(os.path.join(out, 'labels', split, f'{stem}.txt'), 'w') as f:
            f.write('\n'.join(lines) + '\n')
        dst = os.path.join(out, 'images', split, f'{stem}.jpg')
        if not os.path.lexists(dst):
            os.symlink(src, dst)

    with open(os.path.join(out, 'data.yaml'), 'w') as f:
        yaml.safe_dump({'path': out, 'train': 'images/train', 'val': 'images/val', 'test': 'images/test',
                        'nc': len(class_names), 'names': class_names}, f, sort_keys=False)

    print(f'variant: {args.variant}  classes: {class_names}')
    print(f'boxes dropped (not in variant): {n_dropped}  images missing on disk: {n_skipped}')
    for split in ('train', 'val', 'test'):
        c = counts[split]
        print(f'{split:5s}: {c["_images"]:5d} images  ' + '  '.join(f'{n}: {c[n]}' for n in class_names))
    print(f'wrote {os.path.join(out, "data.yaml")}')


if __name__ == '__main__':
    convert(parse_arguments())
