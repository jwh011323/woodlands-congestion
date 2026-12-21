"""
Re-run pre-labelling on the images listed in data/labeling/manifest.csv.

Writes data/labeling/prelabels.json: {"<split>/<file>.jpg": [Label Studio results]}.
scripts/ls_replace_predictions.py then swaps these into Label Studio for
tasks nobody has labelled yet.

Settings were chosen on the first 10 hand-labelled test images (class-agnostic
recall at IoU 0.3, boxes matched one to one):

    setting                  recall  precision  night  motorcycle
    yolo26s, 640 tiles, 0.25  0.45     0.97      0.19     0.03    (first pre-labels)
    yolo26m, 640 tiles, 0.10  0.60     0.73      0.41     0.18    (default here)
    yolo26m, 640 tiles, 0.05  0.68     0.62      0.50     0.29
    yolo26s, 320 tiles, 0.10  0.42     0.55      0.17     0.17    (and 100x slower)

Usage:
    python src/prelabel.py
    python src/prelabel.py --model models/yolo26m.pt --conf 0.10
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import pandas as pd
import torch
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).parent))
from detect import VEHICLES, detect_tiled  # noqa: E402
from make_label_set import to_label_studio  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--labeling", default="data/labeling")
    p.add_argument("--model", default="models/yolo26m.pt")
    p.add_argument("--conf", type=float, default=0.10)
    args = p.parse_args()

    root = Path(args.labeling)
    manifest = pd.read_csv(root / "manifest.csv")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = YOLO(args.model)

    out = {}
    for i, rel in enumerate(manifest["image"], 1):
        img = cv2.imread(str(root / rel))
        h, w = img.shape[:2]
        b, s, c = detect_tiled(model, img, device, conf=args.conf)
        key = Path(rel).relative_to("images").as_posix()
        out[key] = [to_label_studio(box, w, h, VEHICLES[int(cls)], score)
                    for box, score, cls in zip(b.tolist(), s.tolist(), c.tolist())]
        if i % 20 == 0:
            print(f"  {i}/{len(manifest)}")

    meta = {"model_version": f"{Path(args.model).stem}-tiled-conf{args.conf}"}
    (root / "prelabels.json").write_text(json.dumps({"meta": meta, "results": out}))
    print(f"{len(out)} images, {sum(map(len, out.values()))} boxes -> {root / 'prelabels.json'}")


if __name__ == "__main__":
    main()
