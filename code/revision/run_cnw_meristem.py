"""
YOLO (CropAndWeed, Crop/Weed) + Florence-2 apical-meristem localisation on the test split.

For every test image:
  1. YOLO detects Crop and Weed boxes; the center of every box is marked.
  2. For Weed boxes only, a context crop around the box (--context, --min_crop) is given to
     Florence-2 phrase grounding once per prompt (apical meristem, shoot tip, ...). The center of
     the grounded region is mapped back to image pixels. Crops get no VLM point.
  3. Box, box center and one VLM point per prompt are drawn on the same image.

Without context the YOLO crop is the weed itself, so Florence-2 grounds the whole crop and its
point collapses onto the box center (99% of weeds in the first run). The context crop lets the
weed occupy only part of the frame.

Outputs (results/cropandweed_meristem/<name>/):
  images/<image>.jpg   annotated test images (full resolution)
  predictions.csv      one row per detection
  summary.json         YOLO test metrics + per-prompt VLM summary
Everything is also logged to W&B.

Usage:
    python run_cnw_meristem.py
    python run_cnw_meristem.py --prompts "the bud" "the center of the rosette" --context 1.0 --name bud-rosette
"""
import argparse
import csv
import json
import os
import time

import cv2
import numpy as np
import torch
import wandb
from PIL import Image
from transformers import AutoConfig, AutoModelForCausalLM, AutoProcessor
from ultralytics import YOLO

ROOT = '/projects/standard/ceyang/shared/FastVLM_YOLOv7'
TASK = '<CAPTION_TO_PHRASE_GROUNDING>'

# BGR colours
CROP_COLOR = (80, 200, 60)
WEED_COLOR = (40, 40, 230)
CENTER_COLOR = (0, 220, 255)
PROMPT_COLORS = [(255, 0, 255), (255, 200, 0), (0, 140, 255), (255, 255, 255), (160, 80, 255)]

DEFAULT_PROMPTS = ['the apical meristem', 'the shoot tip', 'the growing tip of the plant']


def parse_arguments():
    parser = argparse.ArgumentParser(description='YOLO + Florence-2 apical meristem on CropAndWeed test images')
    parser.add_argument('--yolo', type=str,
                        default=f'{ROOT}/yolo_training_runs/cropandweed-CropOrWeed2-yolov8n-1024/weights/best.pt')
    parser.add_argument('--data', type=str, default=f'{ROOT}/Dataset/yolo_CropOrWeed2/data.yaml')
    parser.add_argument('--images', type=str, default=f'{ROOT}/Dataset/yolo_CropOrWeed2/images/test')
    parser.add_argument('--imgsz', type=int, default=1024)
    parser.add_argument('--conf', type=float, default=0.25)
    parser.add_argument('--florence', type=str, default='microsoft/Florence-2-large-ft')
    parser.add_argument('--prompts', type=str, nargs='+', default=DEFAULT_PROMPTS,
                        help=f'one VLM point per prompt (max {len(PROMPT_COLORS)})')
    parser.add_argument('--context', type=float, default=0.5,
                        help='enlarge each weed box by this fraction of its size before cropping (0.5 -> 1.5x box)')
    parser.add_argument('--min_crop', type=int, default=160, help='minimum side of the context crop in pixels')
    parser.add_argument('--vlm_batch', type=int, default=16, help='weed crops per Florence-2 forward pass')
    parser.add_argument('--name', type=str, default='meristem-context')
    parser.add_argument('--wandb_project', type=str, default='YOLO-Florence-Inference')
    parser.add_argument('--no_wandb', action='store_true')
    parser.add_argument('--no_val', action='store_true', help='skip the YOLO test-split mAP evaluation')
    parser.add_argument('--no_images', action='store_true', help='do not save annotated images (~1 GB per run)')
    parser.add_argument('--limit', type=int, default=0, help='only process the first N images (for testing)')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if len(args.prompts) > len(PROMPT_COLORS):
        parser.error(f'at most {len(PROMPT_COLORS)} prompts')
    return args


def load_florence(model_id, device, processor_id='microsoft/Florence-2-large-ft'):
    config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    config.attn_implementation = 'eager'
    if not config.vision_config.model_type:  # Florence-2 save_pretrained drops it in fine-tuned checkpoints
        config.vision_config.model_type = 'davit'
    dtype = torch.float16 if device == 'cuda' else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_id, trust_remote_code=True, torch_dtype=dtype, config=config).to(device).eval()
    # fine-tuning does not change the processor, so a fine-tuned checkpoint uses the base one
    processor = AutoProcessor.from_pretrained(processor_id, trust_remote_code=True)
    return model, processor


def context_crop(box, W, H, context, min_crop):
    """Square-ish crop around the box, enlarged by `context` and at least `min_crop` px a side."""
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w = min(W, max((x2 - x1) * (1 + context), min_crop))
    h = min(H, max((y2 - y1) * (1 + context), min_crop))
    # shift (not shrink) the window if it runs off the image
    left = int(round(min(max(cx - w / 2, 0), W - w)))
    top = int(round(min(max(cy - h / 2, 0), H - h)))
    return left, top, int(round(left + w)), int(round(top + h))


def florence_grounding(model, processor, crops, phrase, batch_size):
    """Phrase grounding on each crop -> list of grounded boxes in crop pixels (possibly empty)."""
    results = []
    for i in range(0, len(crops), batch_size):
        chunk = crops[i:i + batch_size]
        inputs = processor(text=[TASK + phrase] * len(chunk), images=chunk, return_tensors='pt')
        with torch.no_grad():
            ids = model.generate(input_ids=inputs['input_ids'].to(model.device),
                                 pixel_values=inputs['pixel_values'].to(model.device, model.dtype),
                                 max_new_tokens=256, num_beams=3)
        for text, crop in zip(processor.batch_decode(ids, skip_special_tokens=False), chunk):
            text = text.replace('<pad>', '')  # batch padding
            results.append(processor.post_process_generation(text, task=TASK, image_size=crop.size)[TASK]['bboxes'])
    return results


def pick_point(grounded, origin, det_box):
    """First grounded box whose center lies inside the YOLO weed box (else the first one), in image pixels."""
    if not grounded:
        return None
    ox, oy = origin
    x1, y1, x2, y2 = det_box
    candidates = []
    for gx1, gy1, gx2, gy2 in grounded:
        px, py = ox + (gx1 + gx2) / 2, oy + (gy1 + gy2) / 2
        inside = x1 <= px <= x2 and y1 <= py <= y2
        candidates.append((not inside, px, py, (gx2 - gx1) * (gy2 - gy1), inside))
    _, px, py, area, inside = min(candidates, key=lambda c: c[0])  # stable: keeps Florence's order
    return px, py, area, inside


def draw_point(img, pt, color, radius):
    cv2.circle(img, pt, radius + 2, (0, 0, 0), -1)
    cv2.circle(img, pt, radius, color, -1)


def draw_legend(img, prompts):
    items = [('Crop box', CROP_COLOR, 'box'), ('Weed box', WEED_COLOR, 'box'), ('Box center', CENTER_COLOR, 'dot')]
    items += [(f'VLM: "{p}"', PROMPT_COLORS[k], 'dot') for k, p in enumerate(prompts)]
    font, scale, th = cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
    w = max(cv2.getTextSize(t, font, scale, th)[0][0] for t, _, _ in items) + 60
    cv2.rectangle(img, (10, 10), (10 + w, 20 + 32 * len(items)), (255, 255, 255), -1)
    for k, (text, color, kind) in enumerate(items):
        y = 34 + 32 * k
        if kind == 'box':
            cv2.rectangle(img, (22, y - 10), (44, y + 8), color, 3)
        else:
            draw_point(img, (33, y), color, 7)
        cv2.putText(img, text, (56, y + 7), font, scale, (0, 0, 0), th)


def main():
    args = parse_arguments()
    keys = [f'P{k + 1}' for k in range(len(args.prompts))]
    out_dir = f'{ROOT}/results/cropandweed_meristem/{args.name}'
    os.makedirs(f'{out_dir}/images', exist_ok=True)

    run = None if args.no_wandb else wandb.init(
        project=args.wandb_project, name=args.name, job_type='inference', config=vars(args))

    yolo = YOLO(args.yolo)
    names = yolo.names
    weed_cls = next(k for k, v in names.items() if v == 'Weed')

    summary = {'prompts': dict(zip(keys, args.prompts))}
    if not args.no_val:
        m = yolo.val(data=args.data, split='test', imgsz=args.imgsz, batch=16, plots=False,
                     project=out_dir, name='yolo_test', exist_ok=True, verbose=False)
        summary.update({'yolo_test/precision': m.box.mp, 'yolo_test/recall': m.box.mr,
                        'yolo_test/mAP50': m.box.map50, 'yolo_test/mAP50-95': m.box.map})
        for c, ap in zip(m.box.ap_class_index, m.box.maps[m.box.ap_class_index]):
            summary[f'yolo_test/mAP50-95_{names[int(c)]}'] = float(ap)
        print({k: v for k, v in summary.items() if k.startswith('yolo_test')})

    model, processor = load_florence(args.florence, args.device)

    image_files = sorted(f for f in os.listdir(args.images) if f.endswith('.jpg'))
    if args.limit:
        image_files = image_files[:args.limit]

    rows = []
    table = None if run is None else wandb.Table(
        columns=['image', 'name', 'crop_dets', 'weed_dets'] + [f'{k}_points' for k in keys] + ['yolo_ms', 'vlm_ms'])
    for n, file_name in enumerate(image_files):
        pil = Image.open(os.path.join(args.images, file_name)).convert('RGB')
        canvas = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
        W, H = pil.size

        t = time.perf_counter()
        res = yolo.predict(pil, imgsz=args.imgsz, conf=args.conf, verbose=False, device=args.device)[0]
        yolo_ms = (time.perf_counter() - t) * 1000
        boxes = res.boxes.xyxy.cpu().numpy()
        classes = res.boxes.cls.cpu().numpy().astype(int)
        confs = res.boxes.conf.cpu().numpy()

        # Florence-2 on context crops around weed boxes only
        weed_idx = [i for i, c in enumerate(classes) if c == weed_cls]
        windows = {i: context_crop(boxes[i], W, H, args.context, args.min_crop) for i in weed_idx}
        crops = [pil.crop(windows[i]) for i in weed_idx]
        t = time.perf_counter()
        grounded = {key: dict(zip(weed_idx, florence_grounding(model, processor, crops, prompt, args.vlm_batch)))
                    for key, prompt in zip(keys, args.prompts)}
        vlm_ms = (time.perf_counter() - t) * 1000

        n_points = dict.fromkeys(keys, 0)
        for i, (box, c, conf) in enumerate(zip(boxes, classes, confs)):
            x1, y1, x2, y2 = box
            center = ((x1 + x2) / 2, (y1 + y2) / 2)
            is_weed = c == weed_cls
            cv2.rectangle(canvas, (int(x1), int(y1)), (int(x2), int(y2)), WEED_COLOR if is_weed else CROP_COLOR, 2)
            draw_point(canvas, (int(center[0]), int(center[1])), CENTER_COLOR, 6)

            row = dict(image=file_name, det_id=i, cls=names[int(c)], conf=round(float(conf), 4),
                       x1=round(float(x1), 1), y1=round(float(y1), 1), x2=round(float(x2), 1), y2=round(float(y2), 1),
                       center_x=round(float(center[0]), 1), center_y=round(float(center[1]), 1))
            for key in keys:
                row.update({f'{key}_found': None, f'{key}_x': None, f'{key}_y': None, f'{key}_in_box': None,
                            f'{key}_area_vs_box': None, f'{key}_center_dist_px': None})
            if is_weed:
                box_area = max((x2 - x1) * (y2 - y1), 1.0)
                for k, key in enumerate(keys):
                    pt = pick_point(grounded[key][i], windows[i][:2], box)
                    row[f'{key}_found'] = int(pt is not None)
                    if pt is None:
                        continue
                    px, py, area, inside = pt
                    row.update({f'{key}_x': round(px, 1), f'{key}_y': round(py, 1), f'{key}_in_box': int(inside),
                                # ~1.0 = Florence grounded the whole weed, not a part of it
                                f'{key}_area_vs_box': round(area / box_area, 4),
                                f'{key}_center_dist_px': round(float(np.hypot(px - center[0], py - center[1])), 1)})
                    draw_point(canvas, (int(px), int(py)), PROMPT_COLORS[k], 6)
                    n_points[key] += 1
            rows.append(row)

        draw_legend(canvas, args.prompts)
        if not args.no_images:
            cv2.imwrite(f'{out_dir}/images/{file_name}', canvas)

        n_weed = len(weed_idx)
        if table is not None:
            small = cv2.resize(canvas, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
            table.add_data(wandb.Image(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)), file_name, len(classes) - n_weed,
                           n_weed, *[n_points[k] for k in keys], round(yolo_ms, 1), round(vlm_ms, 1))
        print(f'[{n + 1}/{len(image_files)}] {file_name} crop={len(classes) - n_weed} weed={n_weed} '
              + ' '.join(f'{k}={n_points[k]}/{n_weed}' for k in keys)
              + f' yolo={yolo_ms:.0f}ms vlm={vlm_ms:.0f}ms', flush=True)

    fields = list(rows[0]) if rows else ['image']
    with open(f'{out_dir}/predictions.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    weeds = [r for r in rows if r['cls'] == 'Weed']
    summary.update({'images': len(image_files),
                    'detections/crop': sum(r['cls'] == 'Crop' for r in rows),
                    'detections/weed': len(weeds)})
    for key in keys:
        found = [r for r in weeds if r[f'{key}_found'] == 1]
        area = np.array([r[f'{key}_area_vs_box'] for r in found], dtype=float)
        dist = np.array([r[f'{key}_center_dist_px'] for r in found], dtype=float)
        summary.update({
            f'{key}/point_returned_rate': len(found) / max(len(weeds), 1),
            f'{key}/point_in_box_rate': float(np.mean([r[f'{key}_in_box'] for r in found])) if found else 0.0,
            # share of weeds where Florence grounded the whole weed (or more) instead of a part of it
            f'{key}/whole_weed_rate': float((area > 0.8).mean()) if len(area) else 0.0,
            f'{key}/median_area_vs_box': float(np.median(area)) if len(area) else 0.0,
            f'{key}/median_center_dist_px': float(np.median(dist)) if len(dist) else 0.0,
            f'{key}/mean_center_dist_px': float(dist.mean()) if len(dist) else 0.0,
        })
    with open(f'{out_dir}/summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))

    if run is not None:
        run.summary.update(summary)
        run.log({'test_images': table,
                 'weed_detections': wandb.Table(columns=fields, data=[[r[c] for c in fields] for r in weeds])})
        run.finish()
    print(f'Saved annotated images and predictions to {out_dir}')


if __name__ == '__main__':
    main()
