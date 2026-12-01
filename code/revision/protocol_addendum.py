"""
Append a dated addendum to ground_truth/heldout/PROTOCOL.md that freezes the methods trained after the protocol was
written (extra seeds, label controls, HRNet, trained segmenter, Ma et al. re-implementation, KP variants, audited
P2PNet v2) with their checkpoint sha256. Must run BEFORE score_heldout.py: refuses if results/heldout exists.
The original protocol text is never edited. Missing checkpoints are listed as missing (rerun when jobs finish).
  python protocol_addendum.py
"""
import os
from datetime import datetime

from draw_heldout_sample import OUT, ROOT, sha256

S = '/scratch.global/desai211/meristem_rev'
CK = {
    'FT seed 1': f'{S}/ckpt/ft-s1/best/model.safetensors',
    'FT seed 2': f'{S}/ckpt/ft-s2/best/model.safetensors',
    'FT-all seed 1': f'{S}/ckpt/ftall-s1/best/model.safetensors',
    'FT-all seed 2': f'{S}/ckpt/ftall-s2/best/model.safetensors',
    'FT control, off-centre only': f'{S}/ckpt/ftctrl-offcentre/best/model.safetensors',
    'FT control, size only': f'{S}/ckpt/ftctrl-size/best/model.safetensors',
    'FT control, count-matched': f'{S}/ckpt/ftctrl-count/best/model.safetensors',
    'KP YOLOv8n-pose seed 1': f'{S}/runs/pose/kp-yolov8n-pose-s1/weights/best.pt',
    'KP YOLOv8n-pose seed 2': f'{S}/runs/pose/kp-yolov8n-pose-s2/weights/best.pt',
    'KP YOLOv8m-pose': f'{S}/runs/pose/kp-yolov8m-pose/weights/best.pt',
    'KP YOLOv8l-pose': f'{S}/runs/pose/kp-yolov8l-pose/weights/best.pt',
    'KP YOLOv8n-pose, all labels': f'{S}/runs/pose/kp-yolov8n-pose-all/weights/best.pt',
    'P2PNet, audited labels (v2)': f'{S}/p2pnet-audited-v2/best.pth',
    'HRNet-W32 heatmap seed 0': f'{S}/hrnet/hrnet-w32-s0/best.pt',
    'HRNet-W32 heatmap seed 1': f'{S}/hrnet/hrnet-w32-s1/best.pt',
    'HRNet-W32 heatmap seed 2': f'{S}/hrnet/hrnet-w32-s2/best.pt',
    'SegFormer-B2 segmenter (mask centroid)': f'{S}/segmenter/segformer-b2/best/model.safetensors',
    'Ma et al. 2026 re-implementation (EPA)': f'{S}/ma_runs/ma-epa/weights/best.pt',
    'Ma et al. 2026 baseline (no EPA)': f'{S}/ma_runs/ma-plain/weights/best.pt',
}


def main():
    if os.path.exists(f'{ROOT}/results/heldout/detected_round1.csv'):  # the primary-only score may exist
        raise SystemExit('results/heldout exists: the held-out sample has been scored; the protocol cannot change now.')
    lines = [f'\n## Addendum 4 ({datetime.now():%Y-%m-%d %H:%M}), before any secondary held-out scoring\n',
             'Methods added after the protocol was written, frozen at the checkpoints selected on the validation '
             'split; scored with the same matching, endpoints and tests as above (all secondary, Holm-corrected '
             'together with the other secondary comparisons). The primary endpoint is unchanged. Each model and its '
             'predictions for every test image come from the job that trained it; no job read the held-out clicks. '
             'Weights (sha256):\n']
    for k, v in CK.items():
        lines.append(f'  - {k}: `{sha256(v) if os.path.exists(v) else "MISSING " + v}`\n')
    open(f'{OUT}/PROTOCOL.md', 'a').write(''.join(lines))
    print(''.join(lines))


if __name__ == '__main__':
    main()
