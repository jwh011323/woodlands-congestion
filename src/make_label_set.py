"""
Pick snapshots to label by hand, mask everything outside the counted roads,
and pre-fill them with boxes from the current model.

Why each step:
- Sampling is stratified by camera and 3-hour slot so night and rush hours
  are as common as quiet daytime frames.
- Train and test images come from different dates (--train-dates and
  --test-dates). Frames 30 minutes apart look alike, so mixing dates would
  let the test set leak into training.
- Pixels outside the direction zones (grown by --margin px) are greyed out.
  Vehicles there would otherwise be unlabelled and teach the model that they
  are background. Detection must use the same mask (see apply_mask).
- Pre-filled boxes turn labelling into fixing: add the missed motorcycles
  and night vehicles, delete wrong boxes, move loose ones.

Output (data/labeling/):
  images/<split>/<camera>_<YYYYmmdd_HHMM>.jpg   masked images
  manifest.csv                                  split, camera, query_time, source file, n_prefilled
  tasks.json                                    Label Studio import with predictions

Usage:
    python src/make_label_set.py
    python src/make_label_set.py --train-per-camera 60 --test-per-camera 20 --image-url http://localhost:8081
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).parent))
from detect import VEHICLES, detect_tiled  # noqa: E402

LABELS = ["car", "bus", "truck", "motorcycle"]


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


def sample(snaps: pd.DataFrame, dates: tuple[str, str], per_camera: int, seed: int) -> pd.DataFrame:
    s = snaps[(snaps["query_time"] >= dates[0]) & (snaps["query_time"] < dates[1])].copy()
    s["slot"] = pd.to_datetime(s["query_time"]).dt.hour // 3
    picks = []
    for cam, g in s.groupby("camera_id"):
        n_slots = g["slot"].nunique()
        base, extra = divmod(per_camera, n_slots)
        for i, (slot, gs) in enumerate(g.groupby("slot")):
            n = min(len(gs), base + (1 if i < extra else 0))
            picks.append(gs.sample(n, random_state=seed + int(slot)))
    return pd.concat(picks)


def to_label_studio(box, w, h, label, score):
    x1, y1, x2, y2 = box
    return {
        "from_name": "label", "to_name": "image", "type": "rectanglelabels",
        "original_width": w, "original_height": h, "image_rotation": 0,
        "value": {"x": 100 * x1 / w, "y": 100 * y1 / h,
                  "width": 100 * (x2 - x1) / w, "height": 100 * (y2 - y1) / h,
                  "rotation": 0, "rectanglelabels": [label]},
        "score": round(score, 3),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--snapshots", default="data/interim/snapshots.csv")
    p.add_argument("--zones", default="config/zones.json")
    p.add_argument("--model", default="models/yolo26m.pt")
    p.add_argument("--out", default="data/labeling")
    p.add_argument("--train-dates", nargs=2, default=["2025-01-01", "2025-01-28"])
    p.add_argument("--test-dates", nargs=2, default=["2025-12-01", "2025-12-08"])
    p.add_argument("--train-per-camera", type=int, default=60)
    p.add_argument("--test-per-camera", type=int, default=20)
    p.add_argument("--margin", type=int, default=25, help="Pixels to grow the zones by before masking")
    p.add_argument("--conf", type=float, default=0.10,
                   help="Min confidence for pre-filled boxes. Low on purpose: deleting a wrong box is quicker than drawing a missed one")
    p.add_argument("--image-url", default="http://localhost:8081",
                   help="Where serve_images.py serves data/labeling/images")
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()

    zones = {k: v for k, v in json.loads(Path(args.zones).read_text()).items() if not k.startswith("_")}
    snaps = pd.read_csv(args.snapshots, dtype={"camera_id": str})
    snaps = snaps[snaps["usable"] & snaps["camera_id"].isin(zones)]

    chosen = pd.concat([
        sample(snaps, tuple(args.train_dates), args.train_per_camera, args.seed).assign(split="train"),
        sample(snaps, tuple(args.test_dates), args.test_per_camera, args.seed).assign(split="test"),
    ]).sort_values(["split", "camera_id", "query_time"])

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = YOLO(args.model)
    out = Path(args.out)
    masks, tasks, rows = {}, [], []
    for r in chosen.itertuples():
        img = cv2.imread(r.file)
        if img is None:
            print(f"  cannot read {r.file}")
            continue
        if r.camera_id not in masks:
            masks[r.camera_id] = zone_mask(zones[r.camera_id], img.shape, args.margin)
        masked = apply_mask(img, masks[r.camera_id])

        stamp = pd.Timestamp(r.query_time).strftime("%Y%m%d_%H%M")
        rel = Path(r.split) / f"{r.camera_id}_{stamp}.jpg"
        dst = out / "images" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dst), masked, [cv2.IMWRITE_JPEG_QUALITY, 95])

        h, w = masked.shape[:2]
        b, s, c = detect_tiled(model, masked, device, conf=args.conf)
        results = [to_label_studio(box, w, h, VEHICLES[int(cls)], score)
                   for box, score, cls in zip(b.tolist(), s.tolist(), c.tolist())]
        tasks.append({
            "data": {"image": f"{args.image_url}/{rel.as_posix()}", "split": r.split,
                     "camera": r.camera_id, "query_time": r.query_time},
            "predictions": [{"model_version": Path(args.model).stem + "-tiled", "result": results}],
        })
        rows.append({"split": r.split, "camera_id": r.camera_id, "query_time": r.query_time,
                     "image": (Path("images") / rel).as_posix(), "source": r.file,
                     "n_prefilled": len(results)})

    (out / "tasks.json").write_text(json.dumps(tasks, indent=1))
    manifest = pd.DataFrame(rows)
    manifest.to_csv(out / "manifest.csv", index=False)
    print(f"{len(tasks)} images -> {out}")
    print(manifest.groupby(["split", "camera_id"])["n_prefilled"].agg(["count", "sum"]).to_string())


if __name__ == "__main__":
    main()
