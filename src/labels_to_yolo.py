"""
Convert a Label Studio JSON export into a YOLO training dataset.

Images keep their split from make_label_set.py. The train split is further
divided by date: the last --val-days dates of it become a validation set, so
validation frames never sit 30 minutes away from a training frame.

Class ids stay at their COCO numbers (car 2, motorcycle 3, bus 5, truck 7)
and dataset.yaml lists all 80 COCO names. Fine-tuning a COCO model then keeps
its pretrained output head instead of starting the class layer from scratch.

Per task the most recent submitted annotation is used. Tasks with only a
draft are skipped unless --include-drafts is given.

Input:  data/labeling/export.json   (Label Studio: Export -> JSON)
Output: data/yolo/images/{train,val,test}/*.jpg   (hard links to data/labeling/images)
        data/yolo/labels/{train,val,test}/*.txt   (class x_centre y_centre width height, 0-1)
        data/yolo/dataset.yaml

Usage:
    python src/labels_to_yolo.py
    python src/labels_to_yolo.py --export data/labeling/export.json --val-days 5
"""

import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path

import pandas as pd

CLASS_IDS = {"car": 2, "motorcycle": 3, "bus": 5, "truck": 7}
MIN_SIDE_PX = 3  # boxes thinner than this are drawing slips


def latest_result(task: dict, include_drafts: bool):
    done = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
    if done:
        return max(done, key=lambda a: a.get("updated_at") or a.get("created_at") or "")["result"], "annotation"
    drafts = task.get("drafts", [])
    if include_drafts and drafts:
        return max(drafts, key=lambda d: d.get("updated_at") or d.get("created_at") or "")["result"], "draft"
    return None, None


def to_yolo_lines(result: list) -> tuple[list[str], Counter]:
    lines, counts = [], Counter()
    for r in result:
        if r.get("type") != "rectanglelabels":
            continue
        v = r["value"]
        label = v["rectanglelabels"][0]
        w_img, h_img = r["original_width"], r["original_height"]
        # Label Studio stores the top-left corner and size in percent.
        x1 = max(0.0, v["x"] / 100)
        y1 = max(0.0, v["y"] / 100)
        x2 = min(1.0, (v["x"] + v["width"]) / 100)
        y2 = min(1.0, (v["y"] + v["height"]) / 100)
        if (x2 - x1) * w_img < MIN_SIDE_PX or (y2 - y1) * h_img < MIN_SIDE_PX:
            counts["dropped_tiny"] += 1
            continue
        lines.append(f"{CLASS_IDS[label]} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} "
                     f"{x2 - x1:.6f} {y2 - y1:.6f}")
        counts[label] += 1
    return lines, counts


def link(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def coco_names(model_path: str) -> dict:
    from ultralytics import YOLO
    return YOLO(model_path).names


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--export", default="data/labeling/export.json")
    p.add_argument("--images", default="data/labeling/images")
    p.add_argument("--out", default="data/yolo")
    p.add_argument("--val-days", type=int, default=5, help="Last N dates of the train split used for validation")
    p.add_argument("--include-drafts", action="store_true", help="Also use tasks that were saved but not submitted")
    p.add_argument("--model", default="models/yolo26s.pt", help="Only read for its 80 class names")
    args = p.parse_args()

    tasks = json.loads(Path(args.export).read_text())
    out = Path(args.out)
    for sub in ("images", "labels"):
        shutil.rmtree(out / sub, ignore_errors=True)

    rows = []
    for t in tasks:
        result, source = latest_result(t, args.include_drafts)
        if result is None:
            continue
        rel = t["data"]["image"].split("/", 3)[-1]  # http://host:port/<split>/<file>.jpg -> <split>/<file>.jpg
        img = Path(args.images) / rel
        if not img.exists():
            print(f"  missing image {img}, skipped")
            continue
        lines, counts = to_yolo_lines(result)
        rows.append({"split": t["data"]["split"], "date": t["data"]["query_time"][:10],
                     "camera": t["data"]["camera"], "img": img, "lines": lines, "source": source, **counts})

    if not rows:
        print("No labelled tasks found. Submit the images in Label Studio (or pass --include-drafts).")
        return

    df = pd.DataFrame(rows)
    train_dates = sorted(df.loc[df["split"] == "train", "date"].unique())
    val_dates = set(train_dates[-args.val_days:]) if len(train_dates) > args.val_days else set()
    df.loc[(df["split"] == "train") & df["date"].isin(val_dates), "split"] = "val"

    for r in df.itertuples():
        link(r.img, out / "images" / r.split / r.img.name)
        label = out / "labels" / r.split / (r.img.stem + ".txt")
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text("\n".join(r.lines) + ("\n" if r.lines else ""))

    names = coco_names(args.model)
    yaml = [f"path: {out.resolve()}", "train: images/train", "val: images/val", "test: images/test", "names:"]
    yaml += [f"  {i}: {names[i]}" for i in sorted(names)]
    (out / "dataset.yaml").write_text("\n".join(yaml) + "\n")

    for col in [*CLASS_IDS, "dropped_tiny"]:
        if col not in df:
            df[col] = 0
    summary = df.groupby(["split", "camera"])[[*CLASS_IDS, "dropped_tiny"]].sum().astype(int)
    summary.insert(0, "images", df.groupby(["split", "camera"]).size())
    print(f"{len(df)} images -> {out}  ({(df['source'] == 'draft').sum()} from drafts)")
    print(summary.to_string())
    missing = [s for s in ("train", "val", "test") if s not in set(df["split"])]
    if missing:
        print(f"No images yet in: {', '.join(missing)} (training needs train and val)")


if __name__ == "__main__":
    main()
