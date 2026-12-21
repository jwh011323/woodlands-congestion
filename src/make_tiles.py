"""
Cut the labelled 1920x1080 images into 640x640 tiles for training.

detect.py runs the model on 640x640 tiles at imgsz 1280, so the model is
trained on the same tiles at the same zoom. Tiles are cut inside each split
of data/yolo, so one frame never lands in both train and val.

Train uses a denser grid (50% overlap) to get more crops out of few images.
Val and test use the inference grid (25% overlap), so validation scores
match what detect.py sees.

A box cut by a tile edge is clipped to the tile. It is dropped if less than
--min-visible of its area is left, or if a clipped side is under 3 px;
those vehicles are whole in a neighbouring tile. Tiles that are almost all
mask grey and hold no box are skipped.

Input:  data/yolo  (from labels_to_yolo.py)
Output: data/yolo_tiles/{images,labels}/{train,val,test}/ and dataset.yaml

Usage:
    python src/make_tiles.py
"""

import argparse
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from detect import tile_origins  # noqa: E402

MIN_SIDE_PX = 3
MASK_GREY = 114


def read_boxes(label: Path, w: int, h: int) -> list[tuple[int, float, float, float, float]]:
    boxes = []
    for line in label.read_text().split("\n"):
        if not line.strip():
            continue
        c, xc, yc, bw, bh = line.split()
        xc, yc, bw, bh = float(xc) * w, float(yc) * h, float(bw) * w, float(bh) * h
        boxes.append((int(c), xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2))
    return boxes


def grey_fraction(tile: np.ndarray) -> float:
    return float((np.abs(tile.astype(np.int16) - MASK_GREY) <= 3).all(axis=2).mean())


def cut(img_path: Path, label: Path, out_img: Path, out_lab: Path, tile: int, overlap: float,
        min_visible: float) -> tuple[int, int, int]:
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]
    boxes = read_boxes(label, w, h)
    n_tiles = n_boxes = n_dropped = 0
    for y0 in tile_origins(h, tile, overlap):
        for x0 in tile_origins(w, tile, overlap):
            crop = img[y0:y0 + tile, x0:x0 + tile]
            lines = []
            for c, x1, y1, x2, y2 in boxes:
                cx1, cy1 = max(x1, x0), max(y1, y0)
                cx2, cy2 = min(x2, x0 + tile), min(y2, y0 + tile)
                if cx2 <= cx1 or cy2 <= cy1:
                    continue
                if ((cx2 - cx1) * (cy2 - cy1) < min_visible * (x2 - x1) * (y2 - y1)
                        or cx2 - cx1 < MIN_SIDE_PX or cy2 - cy1 < MIN_SIDE_PX):
                    n_dropped += 1
                    continue
                lines.append(f"{c} {((cx1 + cx2) / 2 - x0) / tile:.6f} {((cy1 + cy2) / 2 - y0) / tile:.6f} "
                             f"{(cx2 - cx1) / tile:.6f} {(cy2 - cy1) / tile:.6f}")
            if not lines and grey_fraction(crop) > 0.9:
                continue
            name = f"{img_path.stem}_x{x0}_y{y0}"
            cv2.imwrite(str(out_img / f"{name}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
            (out_lab / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            n_tiles += 1
            n_boxes += len(lines)
    return n_tiles, n_boxes, n_dropped


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/yolo")
    p.add_argument("--out", default="data/yolo_tiles")
    p.add_argument("--tile", type=int, default=640)
    p.add_argument("--train-overlap", type=float, default=0.5)
    p.add_argument("--eval-overlap", type=float, default=0.25, help="Same as detect.py")
    p.add_argument("--min-visible", type=float, default=0.4)
    args = p.parse_args()

    data, out = Path(args.data), Path(args.out)
    for sub in ("images", "labels"):
        shutil.rmtree(out / sub, ignore_errors=True)

    for split in ("train", "val", "test"):
        src = data / "images" / split
        if not src.exists():
            continue
        out_img, out_lab = out / "images" / split, out / "labels" / split
        out_img.mkdir(parents=True)
        out_lab.mkdir(parents=True)
        overlap = args.train_overlap if split == "train" else args.eval_overlap
        totals = np.zeros(3, int)
        imgs = sorted(src.glob("*.jpg"))
        for img in imgs:
            totals += cut(img, data / "labels" / split / f"{img.stem}.txt", out_img, out_lab,
                          args.tile, overlap, args.min_visible)
        print(f"{split}: {len(imgs)} images -> {totals[0]} tiles, {totals[1]} boxes "
              f"({totals[2]} edge fragments dropped)")

    # Keep the 80 COCO names so the pretrained head is reused.
    yaml = (data / "dataset.yaml").read_text().split("\n")
    yaml[0] = f"path: {out.resolve()}"
    (out / "dataset.yaml").write_text("\n".join(yaml))
    print("->", out / "dataset.yaml")


if __name__ == "__main__":
    main()
