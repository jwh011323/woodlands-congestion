"""
Fine-tune a COCO-pretrained YOLO model on the labelled tiles.

Training runs at imgsz 1280 on 640x640 tiles, the same 2x zoom detect.py
uses, so small vehicles look the same size in training and detection.

Augmentation: no vertical flip (the cameras never turn upside down),
left-right flip is fine (directions come from the lane zones, not the model),
colour jitter is kept for night frames, and scale jitter is milder than the
default so the small vehicles do not shrink to nothing.

Input:  data/yolo_tiles/dataset.yaml  (from make_tiles.py)
Output: runs/<name>/weights/best.pt and last.pt

Usage:
    python src/train.py --model models/yolo26s.pt --epochs 40 --name round1_s
    python src/evaluate.py --model runs/round1_s/weights/best.pt
"""

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="models/yolo26s.pt")
    p.add_argument("--data", default="data/yolo_tiles/dataset.yaml")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--batch", type=int, default=4, help="batch 8 with 4 workers stalled on a 16 GB M2")
    p.add_argument("--name", default="round1")
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--workers", type=int, default=0, help="Loader processes (0 = main process)")
    args = p.parse_args()

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(Path("runs").resolve()),
        name=args.name,
        exist_ok=True,
        seed=0,
        patience=0,  # val is only 5 images, too noisy to stop on
        flipud=0.0,
        fliplr=0.5,
        scale=0.3,
        mosaic=1.0,
        close_mosaic=10,
        plots=True,
    )


if __name__ == "__main__":
    main()
