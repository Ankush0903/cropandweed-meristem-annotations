"""
Grounding DINO (zero-shot, IDEA-Research/grounding-dino-base) as a VLM baseline for the meristem point on
CropAndWeed, scored by score_cnw_mde_gt.py against the same human meristem clicks as the paper.

Same YOLO weed detections as the paper's runs (boxes copied from results/.../florence-finetuned), only the
point model changes. Two settings, mirroring the Florence-2 rows:
  P1  context crop (0.2, min 64 px), "the apical meristem"            <-> fine-tuned Florence-2 (FT)
  P2  tight crop (the YOLO box),     "the apical meristem of the weed" <-> zero-shot Florence-2 (Z0 / P0)
Point = centre of the highest-scoring grounded box whose centre lies inside the YOLO box (else the
highest-scoring one). No box above --box_thr -> no point (the scorer falls back to C_geo, as for Florence).

  python run_cnw_gdino.py && python score_cnw_mde_gt.py --run grounding-dino
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from annotate_cnw_meristem import GT_DIR
from run_cnw_meristem import ROOT, context_crop

RES = f'{ROOT}/results/cropandweed_meristem'
SETTINGS = {  # key: (prompt, context, min_crop); context None = tight YOLO crop
    'P1': ('the apical meristem', 0.2, 64),
    'P2': ('the apical meristem of the weed', None, 0),
}


def parse_arguments():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='IDEA-Research/grounding-dino-base')
    p.add_argument('--boxes_run', default='florence-finetuned', help='run whose YOLO weed boxes are reused')
    p.add_argument('--images', default=f'{ROOT}/Dataset/yolo_CropOrWeed2/images/test')
    p.add_argument('--box_thr', type=float, default=0.05)
    p.add_argument('--text_thr', type=float, default=0.05)
    p.add_argument('--name', default='grounding-dino')
    return p.parse_args()


def ground(model, processor, crop, phrase, box_thr, text_thr):
    inputs = processor(images=crop, text=phrase.lower() + '.', return_tensors='pt').to(model.device)
    with torch.no_grad():
        out = model(**inputs)
    r = processor.post_process_grounded_object_detection(
        out, inputs.input_ids, box_threshold=box_thr, text_threshold=text_thr,
        target_sizes=[crop.size[::-1]])[0]
    return r['boxes'].cpu().numpy(), r['scores'].cpu().numpy()


def main():
    args = parse_arguments()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(args.model).to(device).eval()

    boxes = pd.read_csv(f'{RES}/{args.boxes_run}/predictions.csv')
    sample = json.load(open(f'{GT_DIR}/sample.json'))['plants']
    keys = {(p['image'], p['det_id']) for p in sample}
    dets = boxes[[(i, d) in keys for i, d in zip(boxes.image, boxes.det_id)]]
    dets = dets[['image', 'det_id', 'cls', 'conf', 'x1', 'y1', 'x2', 'y2', 'center_x', 'center_y']].copy()

    rows = []
    for image, g in dets.groupby('image'):
        pil = Image.open(f'{args.images}/{image}').convert('RGB')
        W, H = pil.size
        for _, d in g.iterrows():
            row = d.to_dict()
            box = (d.x1, d.y1, d.x2, d.y2)
            for k, (prompt, ctx, min_crop) in SETTINGS.items():
                win = tuple(int(round(v)) for v in box) if ctx is None else context_crop(box, W, H, ctx, min_crop)
                crop = pil.crop(win)
                b, s = ground(model, processor, crop, prompt, args.box_thr, args.text_thr)
                row[f'{k}_found'] = int(len(b) > 0)
                row[f'{k}_x'] = row[f'{k}_y'] = row[f'{k}_area_vs_box'] = row[f'{k}_score'] = np.nan
                if len(b):
                    cx = win[0] + (b[:, 0] + b[:, 2]) / 2
                    cy = win[1] + (b[:, 1] + b[:, 3]) / 2
                    inside = (cx >= d.x1) & (cx <= d.x2) & (cy >= d.y1) & (cy <= d.y2)
                    j = int(np.argmax(s + inside * 10))  # best inside the YOLO box, else best overall
                    area = (b[j, 2] - b[j, 0]) * (b[j, 3] - b[j, 1]) / ((d.x2 - d.x1) * (d.y2 - d.y1))
                    row.update({f'{k}_x': round(float(cx[j]), 2), f'{k}_y': round(float(cy[j]), 2),
                                f'{k}_area_vs_box': round(float(area), 4), f'{k}_score': round(float(s[j]), 4)})
            rows.append(row)
        print(f'{image}: {len(g)} weeds', flush=True)

    out = f'{RES}/{args.name}'
    os.makedirs(out, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(f'{out}/predictions.csv', index=False)
    summary = {'prompts': {k: f'Grounding DINO {"tight" if v[1] is None else "context"}: {v[0]}'
                           for k, v in SETTINGS.items()},
               'model': args.model, 'boxes_run': args.boxes_run, 'box_thr': args.box_thr,
               'text_thr': args.text_thr, 'plants': len(df)}
    for k in SETTINGS:
        summary[f'{k}/found_rate'] = float(df[f'{k}_found'].mean())
        summary[f'{k}/median_area_vs_box'] = float(df[f'{k}_area_vs_box'].median())
        summary[f'{k}/median_center_dist_px'] = float(np.nanmedian(np.hypot(df[f'{k}_x'] - df.center_x,
                                                                             df[f'{k}_y'] - df.center_y)))
    json.dump(summary, open(f'{out}/summary.json', 'w'), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
