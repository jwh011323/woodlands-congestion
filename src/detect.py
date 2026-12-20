"""
Run YOLO vehicle detection on the usable snapshots and save every box.

Vehicles on these cameras are small, so each 1920x1080 image is cut into
overlapping 640x640 tiles, each tile is run at imgsz 1280 (about 2x zoom),
and the boxes are merged back with class-agnostic NMS. This roughly
doubles the cars found compared with running on the whole image.

Known limit: the pretrained COCO model finds almost none of the motorcycles,
which appear as tiny headlights and riders from this height.

Input:  data/interim/snapshots.csv (from clean_metadata.py)
Output: data/interim/detections.csv, one row per box:
        query_time, camera_id, cls, conf, x1, y1, x2, y2
Rerunning skips snapshots already in the output.

Usage:
    python src/detect.py
    python src/detect.py --start 2025-12-01 --end 2025-12-08 --model models/yolo26s.pt
"""

import argparse
import csv
from pathlib import Path

import cv2
import pandas as pd
import torch
import torchvision
from ultralytics import YOLO

VEHICLES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def tile_origins(size: int, tile: int, overlap: float) -> list[int]:
    step = int(tile * (1 - overlap))
    xs = list(range(0, max(size - tile, 0) + 1, step))
    if xs[-1] != size - tile:
        xs.append(size - tile)
    return xs


def detect_tiled(model, img, device, tile=640, overlap=0.25, imgsz=1280, conf=0.2, iou=0.5):
    h, w = img.shape[:2]
    origins = [(x, y) for y in tile_origins(h, tile, overlap) for x in tile_origins(w, tile, overlap)]
    crops = [img[y:y + tile, x:x + tile] for x, y in origins]
    results = model.predict(crops, imgsz=imgsz, conf=conf, classes=list(VEHICLES),
                            device=device, verbose=False)
    boxes, scores, classes = [], [], []
    for (x, y), r in zip(origins, results):
        b = r.boxes.xyxy.cpu().clone()
        b[:, [0, 2]] += x
        b[:, [1, 3]] += y
        boxes.append(b)
        scores.append(r.boxes.conf.cpu())
        classes.append(r.boxes.cls.cpu())
    b, s, c = torch.cat(boxes), torch.cat(scores), torch.cat(classes)
    # Class-agnostic: one vehicle cut by a tile edge can come back as car and truck.
    keep = torchvision.ops.nms(b, s, iou)
    return b[keep], s[keep], c[keep]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--snapshots", default="data/interim/snapshots.csv")
    p.add_argument("--out", default="data/interim/detections.csv")
    p.add_argument("--model", default="models/yolo26s.pt")
    p.add_argument("--start", help="Only query times >= this (YYYY-MM-DD)")
    p.add_argument("--end", help="Only query times < this (YYYY-MM-DD)")
    p.add_argument("--cameras", nargs="+", default=["2701", "2702"])
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = p.parse_args()

    snaps = pd.read_csv(args.snapshots, dtype={"camera_id": str})
    snaps = snaps[snaps["usable"] & snaps["camera_id"].isin(args.cameras)]
    if args.start:
        snaps = snaps[snaps["query_time"] >= args.start]
    if args.end:
        snaps = snaps[snaps["query_time"] < args.end]

    out = Path(args.out)
    done = set()
    if out.exists():
        prev = pd.read_csv(out, dtype={"camera_id": str}, usecols=["query_time", "camera_id"])
        done = set(zip(prev["query_time"], prev["camera_id"]))
    # Snapshots with no vehicles leave no rows, so track them in a side file.
    empty_path = out.with_suffix(".empty.csv")
    if empty_path.exists():
        e = pd.read_csv(empty_path, dtype={"camera_id": str})
        done |= set(zip(e["query_time"], e["camera_id"]))
    todo = [r for r in snaps.itertuples() if (r.query_time, r.camera_id) not in done]
    print(f"{len(todo)} snapshots to detect ({len(snaps) - len(todo)} already done) on {args.device}")

    model = YOLO(args.model)
    out.parent.mkdir(parents=True, exist_ok=True)
    new_out, new_empty = not out.exists(), not empty_path.exists()
    with out.open("a", newline="") as f, empty_path.open("a", newline="") as fe:
        w = csv.writer(f)
        we = csv.writer(fe)
        if new_out:
            w.writerow(["query_time", "camera_id", "cls", "conf", "x1", "y1", "x2", "y2"])
        if new_empty:
            we.writerow(["query_time", "camera_id"])
        for i, r in enumerate(todo, 1):
            img = cv2.imread(r.file)
            if img is None:
                print(f"  cannot read {r.file}")
                continue
            b, s, c = detect_tiled(model, img, args.device)
            if len(b) == 0:
                we.writerow([r.query_time, r.camera_id])
            for (x1, y1, x2, y2), conf, cls in zip(b.tolist(), s.tolist(), c.tolist()):
                w.writerow([r.query_time, r.camera_id, VEHICLES[int(cls)], round(conf, 3),
                            round(x1), round(y1), round(x2), round(y2)])
            if i % 50 == 0:
                f.flush()
                fe.flush()
                print(f"  {i}/{len(todo)}")
    print("Done ->", out)


if __name__ == "__main__":
    main()
