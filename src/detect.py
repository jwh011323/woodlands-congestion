"""
Run YOLO vehicle detection on the usable snapshots and save every box.

Vehicles on these cameras are small, so each 1920x1080 image is cut into
overlapping 640x640 tiles, each tile is run at imgsz 1280 (about 2x zoom),
and the boxes are merged back with class-agnostic NMS. This roughly
doubles the cars found compared with running on the whole image.

Pixels outside the direction zones in config/zones.json (grown by --margin)
are greyed out first, exactly as in the labelled images the model was
fine-tuned and tested on (see make_label_set.py).

Boxes are saved down to --conf 0.2. Raising the threshold later (e.g. to the
0.25 used for the test results) gives the same boxes as running at 0.25,
since a lower-scored box never removes a higher-scored one in NMS, so the
counting step must apply the chosen threshold.

Input:  data/interim/snapshots.csv (from clean_metadata.py)
Output: data/interim/detections.csv, one row per box:
          query_time, camera_id, cls, conf, x1, y1, x2, y2
        detections.empty.csv  snapshots with no boxes
        detections.done.csv   every finished snapshot, written after its boxes
Rerunning skips finished snapshots and drops boxes of any snapshot that was
cut off mid-write.

Usage:
    python src/detect.py --model models/round2_s.pt --out data/interim/detections_round2_s.csv
    python src/detect.py --start 2025-12-01 --end 2025-12-08 --model models/yolo26s.pt
"""

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision
from ultralytics import YOLO

VEHICLES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def zone_mask(zones: list, shape, margin: int) -> np.ndarray:
    mask = np.zeros(shape[:2], dtype=np.uint8)
    for z in zones:
        cv2.fillPoly(mask, [np.array(z["poly"], dtype=np.int32)], 255)
    if margin > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1))
        mask = cv2.dilate(mask, k)
    return mask


def apply_mask(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = img.copy()
    out[mask == 0] = 114  # the grey YOLO pads with
    return out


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
    p.add_argument("--model", default="models/round2_s.pt")
    p.add_argument("--zones", default="config/zones.json")
    p.add_argument("--margin", type=int, default=25, help="Pixels to grow the zones by (same as make_label_set.py)")
    p.add_argument("--conf", type=float, default=0.2, help="Lowest confidence saved")
    p.add_argument("--start", help="Only query times >= this (YYYY-MM-DD)")
    p.add_argument("--end", help="Only query times < this (YYYY-MM-DD)")
    p.add_argument("--cameras", nargs="+", default=["2701", "2702"])
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = p.parse_args()

    zones = {k: v for k, v in json.loads(Path(args.zones).read_text()).items() if not k.startswith("_")}
    snaps = pd.read_csv(args.snapshots, dtype={"camera_id": str})
    snaps = snaps[snaps["usable"] & snaps["camera_id"].isin(args.cameras)]
    if args.start:
        snaps = snaps[snaps["query_time"] >= args.start]
    if args.end:
        snaps = snaps[snaps["query_time"] < args.end]

    out = Path(args.out)
    empty_path = out.with_suffix(".empty.csv")
    done_path = out.with_suffix(".done.csv")
    done = set()
    if done_path.exists():
        d = pd.read_csv(done_path, dtype={"camera_id": str})
        done = set(zip(d["query_time"], d["camera_id"]))
    elif out.exists():
        p.error(f"{out} exists without {done_path.name}, so finished snapshots are unknown. "
                "Use another --out or move the file away.")
    if out.exists():
        prev = pd.read_csv(out, dtype={"camera_id": str})
        keep = [k in done for k in zip(prev["query_time"], prev["camera_id"])]
        if not all(keep):
            print(f"Dropping {len(keep) - sum(keep)} boxes of snapshots cut off mid-write")
            prev[keep].to_csv(out, index=False)
    todo = [r for r in snaps.itertuples() if (r.query_time, r.camera_id) not in done]
    print(f"{len(todo)} snapshots to detect ({len(snaps) - len(todo)} already done) "
          f"with {args.model} on {args.device}")

    model = YOLO(args.model)
    out.parent.mkdir(parents=True, exist_ok=True)
    new = {pth: not pth.exists() for pth in (out, empty_path, done_path)}
    masks = {}
    t0 = time.time()
    with out.open("a", newline="") as f, empty_path.open("a", newline="") as fe, \
            done_path.open("a", newline="") as fd:
        w, we, wd = csv.writer(f), csv.writer(fe), csv.writer(fd)
        if new[out]:
            w.writerow(["query_time", "camera_id", "cls", "conf", "x1", "y1", "x2", "y2"])
        if new[empty_path]:
            we.writerow(["query_time", "camera_id"])
        if new[done_path]:
            wd.writerow(["query_time", "camera_id", "n_boxes"])
        for i, r in enumerate(todo, 1):
            img = cv2.imread(r.file)
            if img is None:
                print(f"  cannot read {r.file}")
                continue
            key = (r.camera_id, img.shape[:2])
            if key not in masks:
                masks[key] = zone_mask(zones[r.camera_id], img.shape, args.margin)
            b, s, c = detect_tiled(model, apply_mask(img, masks[key]), args.device, conf=args.conf)
            w.writerows([r.query_time, r.camera_id, VEHICLES[int(cls)], round(conf, 3),
                         round(x1), round(y1), round(x2), round(y2)]
                        for (x1, y1, x2, y2), conf, cls in zip(b.tolist(), s.tolist(), c.tolist()))
            if len(b) == 0:
                we.writerow([r.query_time, r.camera_id])
            # A snapshot counts as done only once its boxes are on disk.
            f.flush()
            fe.flush()
            wd.writerow([r.query_time, r.camera_id, len(b)])
            fd.flush()
            if i % 100 == 0:
                rate = (time.time() - t0) / i
                print(f"  {i}/{len(todo)}  {rate:.2f} s/image  ~{rate * (len(todo) - i) / 3600:.1f} h left")
    print("Done ->", out)


if __name__ == "__main__":
    main()
