"""
Parameters and A100 latency of every model in the CropAndWeed comparison (co-author comment 4: efficiency table).

Each call is timed end to end as the pipeline runs it (pre-processing, model, decoding/post-processing), batch 1,
with 10 warm-up calls and torch.cuda.synchronize() around every call; median and p95 over --n calls.
  YOLOv8n detector     full 1920x1088 test image, imgsz 1024, conf 0.25 (fp32, as in the pipeline)
  FT / Z0 Florence-2   one context crop (0.2, min 64), fp16, beam 3, max 256 new tokens (as in the pipeline)
  Grounding DINO       one context crop, fp32, thresholds 0.05
  KP (YOLO-pose)       one context crop, imgsz 320 (n / m / l; trained weights if present, else COCO weights)
  P2PNet               full 1920x1088 test image (no detector, no crop)
Crops come from real YOLO weed detections on the test images. Timing is A100 only, not Jetson.

  python bench_latency.py     -> results/efficiency/latency_a100.csv + W&B run 'latency-a100'
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image

from run_cnw_meristem import ROOT, context_crop, florence_grounding, load_florence

TEST = f'{ROOT}/Dataset/yolo_CropOrWeed2/images/test'
S = '/scratch.global/desai211/meristem_rev'


def timed(fn, items, warm=10):
    for x in items[:warm]:
        fn(x)
    torch.cuda.synchronize()
    ts = []
    for x in items:
        torch.cuda.synchronize(); t0 = time.perf_counter()
        fn(x)
        torch.cuda.synchronize(); ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts)), float(np.percentile(ts, 95))


def nparams(m):
    return int(sum(p.numel() for p in m.parameters()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=200, help='timed calls per model')
    ap.add_argument('--no_wandb', action='store_true')
    ap.add_argument('--extra_only', action='store_true', help='only HRNet, SegFormer and Ma et al. (revision)')
    a = ap.parse_args()
    from ultralytics import YOLO

    dets = pd.read_csv(f'{ROOT}/peng_comments/yolo_weed_dets_test.csv')
    imgs = sorted(dets.image.unique())[:60]
    cache = {i: Image.open(f'{TEST}/{i}').convert('RGB') for i in imgs}
    d = dets[dets.image.isin(imgs)].head(a.n + 10)
    crops = []
    for r in d.itertuples():
        pil = cache[r.image]
        crops.append(pil.crop(context_crop((r.x1, r.y1, r.x2, r.y2), *pil.size, 0.2, 64)))
    frames = [cache[i] for i in imgs]
    frames = (frames * ((a.n + 10) // len(frames) + 1))[:a.n + 10]
    rows = []

    def add(name, unit, model_params, fn, items):
        med, p95 = timed(fn, items)
        rows.append(dict(model=name, unit=unit, params_M=round(model_params / 1e6, 2), median_ms=round(med, 1),
                         p95_ms=round(p95, 1), throughput_per_s=round(1000 / med, 1)))
        print(rows[-1], flush=True)

    if a.extra_only:  # co-author comment 32: the models added in the revision, same harness and crops/frames
        from heatmap_kp import HRNetHeatmap, crop_input, decode, to_tensor as hr_tensor
        hr = HRNetHeatmap(pretrained=False).cuda().eval()
        hr.load_state_dict(torch.load(f'{S}/hrnet/hrnet-w32-s0/best.pt', map_location='cuda'))

        @torch.no_grad()
        def hr_fn(c):  # crops are already context crops; crop_input with the full crop box only resizes to 256
            x, _ = crop_input(c, (0, 0, c.size[0], c.size[1]))
            return decode(hr(hr_tensor(x)[None].cuda()).float()).cpu()
        add('HRNet-W32 heatmap (256 px)', 'weed crop', nparams(hr), hr_fn, crops)
        del hr; torch.cuda.empty_cache()

        from transformers import SegformerForSemanticSegmentation
        from train_segmenter import infer, norm
        sg = SegformerForSemanticSegmentation.from_pretrained(f'{S}/segmenter/segformer-b2/best').cuda().eval()

        @torch.no_grad()
        def sg_fn(im):  # full-resolution weed mask of one frame (the centroid per box is negligible)
            return infer(sg, norm(np.asarray(im, np.float32) / 255.)[None].cuda()).cpu()
        add('SegFormer-B2 mask (full image)', 'frame', nparams(sg), sg_fn, frames)
        del sg; torch.cuda.empty_cache()

        import ma_epa  # noqa: F401  (the fused checkpoint pickles ma_epa.ExGConv)
        for name, w in (('Ma et al. 2026, EPA (640 px, full image)', f'{S}/ma_runs/ma-epa/weights/best_fused.pt'),
                        ('Ma et al. 2026, no EPA (640 px, full image)', f'{S}/ma_runs/ma-plain/weights/best.pt')):
            mm = YOLO(w)
            add(name, 'frame', nparams(mm.model), lambda im: mm.predict(im, imgsz=640, conf=0.01, verbose=False),
                frames)
        df = pd.DataFrame(rows)
        df.insert(0, 'gpu', torch.cuda.get_device_name(0))
        os.makedirs(f'{ROOT}/results/efficiency', exist_ok=True)
        df.to_csv(f'{ROOT}/results/efficiency/latency_a100_extra.csv', index=False)
        print(df.to_string(index=False))
        if not a.no_wandb:
            import wandb
            run = wandb.init(project='YOLO-Florence-Inference', name='latency-a100-extra', job_type='benchmark',
                             config=vars(a))
            run.log({'latency_a100_extra': wandb.Table(dataframe=df)})
            run.finish()
        return

    yolo = YOLO(f'{ROOT}/yolo_training_runs/cropandweed-CropOrWeed2-yolov8n-1024/weights/best.pt')
    add('YOLOv8n detector (1024 px)', 'frame', nparams(yolo.model),
        lambda im: yolo.predict(im, imgsz=1024, conf=0.25, verbose=False), frames)

    for name, path in (('FT: fine-tuned Florence-2-large', f'{ROOT}/checkpoints/florence-meristem/best'),
                       ('Z0: zero-shot Florence-2-large', 'microsoft/Florence-2-large-ft')):
        m, proc = load_florence(path, 'cuda')
        add(name, 'weed crop', nparams(m), lambda c: florence_grounding(m, proc, [c], 'the apical meristem', 1), crops)
        del m; torch.cuda.empty_cache()

    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    from run_cnw_gdino import ground
    gp = AutoProcessor.from_pretrained('IDEA-Research/grounding-dino-base')
    gm = AutoModelForZeroShotObjectDetection.from_pretrained('IDEA-Research/grounding-dino-base').cuda().eval()
    add('Grounding DINO base, zero-shot', 'weed crop', nparams(gm),
        lambda c: ground(gm, gp, c, 'the apical meristem', 0.05, 0.05), crops)
    del gm; torch.cuda.empty_cache()

    for size, trained in (('n', f'{ROOT}/peng_comments/runs/pose/kp/weights/best.pt'),
                          ('m', f'{S}/runs/pose/kp-yolov8m-pose/weights/best.pt'),
                          ('l', f'{S}/runs/pose/kp-yolov8l-pose/weights/best.pt')):
        w = trained if os.path.exists(trained) else f'{S}/yolov8{size}-pose.pt'
        k = YOLO(w)
        add(f'KP: YOLOv8{size}-pose (320 px){"" if w == trained else " [COCO weights]"}', 'weed crop',
            nparams(k.model), lambda c: k.predict(c, imgsz=320, conf=0.01, verbose=False), crops)

    from train_p2pnet_cnw import build_model, pad16, predict, to_tensor
    p2p = build_model(pretrained=False).cuda().eval()
    p2p.load_state_dict(torch.load(f'{ROOT}/checkpoints/p2pnet-cnw/best.pth', map_location='cpu')['model'])
    add('P2PNet (VGG16-BN), full image', 'frame', nparams(p2p),
        lambda im: predict(p2p, pad16(to_tensor(im))[None], 0.5), frames)

    df = pd.DataFrame(rows)
    df.insert(0, 'gpu', torch.cuda.get_device_name(0))
    out = f'{ROOT}/results/efficiency'
    os.makedirs(out, exist_ok=True)
    df.to_csv(f'{out}/latency_a100.csv', index=False)
    print(df.to_string(index=False))
    if not a.no_wandb:
        import wandb
        run = wandb.init(project='YOLO-Florence-Inference', name='latency-a100', job_type='benchmark', config=vars(a))
        run.log({'latency_a100': wandb.Table(dataframe=df)})
        run.finish()


if __name__ == '__main__':
    main()
