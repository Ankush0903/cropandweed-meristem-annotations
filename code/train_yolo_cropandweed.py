"""
Train a YOLO detector on the CropAndWeed dataset (YOLO format built by prepare_cropandweed_yolo.py).

W&B logging is handled by Ultralytics' built-in callback (`yolo settings wandb=True`);
runs appear in the W&B project named by --project.

Usage:
    python train_yolo_cropandweed.py
    python train_yolo_cropandweed.py --model yolov8s.pt --imgsz 1280 --epochs 300
"""
import argparse
import os

from ultralytics import YOLO

from paths import YOLO_DS, YOLO_RUNS


def parse_arguments():
    parser = argparse.ArgumentParser(description='train YOLO on CropAndWeed')
    parser.add_argument('--data', type=str, default=os.path.join(YOLO_DS, 'data.yaml'))
    parser.add_argument('--model', type=str, default='yolov8n.pt',
                        help='.pt to fine-tune from pretrained weights, .yaml to train from scratch')
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--patience', type=int, default=50, help='early-stop after this many epochs without val gain')
    # Images are 1920x1088 and many weeds are small; 640 shrinks them ~3x, so default higher
    parser.add_argument('--imgsz', type=int, default=1024)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--cache', type=str, default='ram', help="'ram', 'disk' or 'false'")
    parser.add_argument('--project', type=str, default=YOLO_RUNS)
    parser.add_argument('--name', type=str, default=None)
    parser.add_argument('--resume', action='store_true', help='resume the run in --project/--name from last.pt')
    return parser.parse_args()


def main():
    args = parse_arguments()
    model_tag = os.path.splitext(os.path.basename(args.model))[0]
    name = args.name or f'cropandweed-CropOrWeed2-{model_tag}-{args.imgsz}'

    if args.resume:
        model = YOLO(os.path.join(args.project, name, 'weights', 'last.pt'))
        model.train(resume=True)
    else:
        model = YOLO(args.model)
        model.train(
            data=args.data,
            epochs=args.epochs,
            patience=args.patience,
            imgsz=args.imgsz,
            batch=args.batch,
            workers=args.workers,
            cache=False if args.cache == 'false' else args.cache,
            project=args.project,
            name=name,
            exist_ok=True,
            pretrained=args.model.endswith('.pt'),
            seed=0,
        )

    # Final evaluation on the held-out test split with the best checkpoint
    best = YOLO(os.path.join(args.project, name, 'weights', 'best.pt'))
    best.val(data=args.data, split='test', imgsz=args.imgsz, batch=args.batch,
             project=args.project, name=f'{name}-test', exist_ok=True)


if __name__ == '__main__':
    main()
