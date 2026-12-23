"""Score a detector against the hand-checked labels in a YOLO dataset split.

Runs tiled detection (as in detect.py) on every image of one split, matches
predictions to labelled boxes, and prints:

- precision and recall per class (a match needs the same class and IoU >= 0.5)
- recall ignoring class, for day and night images
- count error: how far the number of detected vehicles per image is from the
  labelled number, which is what the congestion index depends on

The images in data/yolo are already masked, so no mask is applied here.

    python src/evaluate.py --model models/yolo26s.pt
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import cv2
import torch
import torchvision

sys.path.insert(0, str(Path(__file__).parent))
from detect import VEHICLES, detect_tiled  # noqa: E402


def read_labels(path: Path, w: int, h: int):
    boxes, classes = [], []
    if path.exists():
        for line in path.read_text().split("\n"):
            if not line.strip():
                continue
            k, x, y, bw, bh = line.split()
            x, y, bw, bh = float(x) * w, float(y) * h, float(bw) * w, float(bh) * h
            boxes.append([x - bw / 2, y - bh / 2, x + bw / 2, y + bh / 2])
            classes.append(int(k))
    return torch.tensor(boxes).reshape(-1, 4), torch.tensor(classes, dtype=torch.long)


def match(gt_b, gt_c, pr_b, pr_s, pr_c, iou_thr, same_class):
    """Greedy matching, highest score first. Returns (gt matched mask, pred matched mask)."""
    gt_hit = torch.zeros(len(gt_b), dtype=torch.bool)
    pr_hit = torch.zeros(len(pr_b), dtype=torch.bool)
    if len(gt_b) == 0 or len(pr_b) == 0:
        return gt_hit, pr_hit
    iou = torchvision.ops.box_iou(pr_b, gt_b)
    if same_class:
        iou[pr_c[:, None] != gt_c[None, :]] = 0
    for pi in torch.argsort(pr_s, descending=True).tolist():
        cand = iou[pi].clone()
        cand[gt_hit] = 0
        gi = int(torch.argmax(cand))
        if cand[gi] >= iou_thr:
            gt_hit[gi] = True
            pr_hit[pi] = True
    return gt_hit, pr_hit


def is_night(stem: str) -> bool:
    hour = int(stem[-4:-2])
    return hour >= 19 or hour < 7


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="models/yolo26s.pt")
    p.add_argument("--data", default="data/yolo", help="YOLO dataset folder from labels_to_yolo.py")
    p.add_argument("--split", default="test")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.5, help="IoU needed to count a match")
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = p.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.model)
    images = sorted((Path(args.data) / "images" / args.split).glob("*.jpg"))
    if not images:
        sys.exit(f"No images in {Path(args.data) / 'images' / args.split}")

    t = Counter()
    count_err, count_true, count_bias = 0, 0, 0
    for img_path in images:
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        gt_b, gt_c = read_labels(Path(args.data) / "labels" / args.split / f"{img_path.stem}.txt", w, h)
        pr_b, pr_s, pr_c = detect_tiled(model, img, args.device, conf=args.conf)
        pr_c = pr_c.long()

        gt_hit, pr_hit = match(gt_b, gt_c, pr_b, pr_s, pr_c, args.iou, same_class=True)
        for k in VEHICLES:
            t[f"gt{k}"] += int((gt_c == k).sum())
            t[f"pr{k}"] += int((pr_c == k).sum())
            t[f"tp{k}"] += int(gt_hit[gt_c == k].sum())
        any_hit, any_pr_hit = match(gt_b, gt_c, pr_b, pr_s, pr_c, args.iou, same_class=False)
        t["hit_any"] += int(any_hit.sum())
        t["pr_any_hit"] += int(any_pr_hit.sum())
        period = "night" if is_night(img_path.stem) else "day"
        t[f"gt_{period}"] += len(gt_b)
        t[f"hit_{period}"] += int(any_hit.sum())
        count_err += abs(len(pr_b) - len(gt_b))
        count_bias += len(pr_b) - len(gt_b)
        count_true += len(gt_b)

    print(f"{args.model}  conf {args.conf}  split {args.split}  {len(images)} images\n")
    print(f"{'class':12}{'labelled':>9}{'found':>7}{'recall':>8}{'precision':>11}")
    tp = gt = pr = 0
    for k, name in VEHICLES.items():
        g, f, d = t[f"gt{k}"], t[f"tp{k}"], t[f"pr{k}"]
        tp, gt, pr = tp + f, gt + g, pr + d
        print(f"{name:12}{g:9}{f:7}{f / max(g, 1):8.2f}{f / max(d, 1):11.2f}")
    print(f"{'all':12}{gt:9}{tp:7}{tp / max(gt, 1):8.2f}{tp / max(pr, 1):11.2f}\n")
    print(f"ignoring class: recall {t['hit_any'] / max(gt, 1):.2f}, precision {t['pr_any_hit'] / max(pr, 1):.2f}")
    for period in ("day", "night"):
        g = t[f"gt_{period}"]
        print(f"recall ignoring class, {period:5}: {t[f'hit_{period}'] / max(g, 1):.2f}  ({g} labelled)")
    print(f"count error per image: {count_err / len(images):.1f} vehicles "
          f"({count_err / max(count_true, 1):.0%} of the labelled count), "
          f"mean found minus labelled {count_bias / len(images):+.1f}")


if __name__ == "__main__":
    main()
