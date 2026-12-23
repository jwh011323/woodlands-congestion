"""
Measure how far each camera has turned, week by week.

For every week, the pixel-wise median of up to 11 daytime images removes the
traffic. SIFT features of that median image are matched to the reference week
in which config/zones.json was drawn, and a similarity transform (shift,
rotation, scale) is fitted with RANSAC. The logo and the direction labels
burned into the images never move, so they are masked out: with them included
every week looks perfectly still.

Output: config/camera_offsets.csv
        camera_id, time (middle of the week), a, b, tx, ty, inliers
        (see zones.py for the transform)

Usage:
    python src/camera_drift.py
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd

# Burned-in logo and labels: x0, y0, x1, y1
OVERLAYS = {
    "2701": [(0, 0, 260, 70), (1380, 270, 1580, 410), (1450, 770, 1760, 900)],
    "2702": [(0, 0, 260, 70), (200, 430, 340, 560), (1150, 680, 1390, 810)],
}


def week_features(job):
    cam, files = job
    cv2.setNumThreads(1)
    imgs = [im for im in (cv2.imread(f, cv2.IMREAD_GRAYSCALE) for f in files) if im is not None]
    img = np.median(np.stack(imgs), axis=0).astype(np.uint8)
    keep = np.full(img.shape, 255, dtype=np.uint8)
    for x0, y0, x1, y1 in OVERLAYS[cam]:
        keep[y0:y1, x0:x1] = 0
    kp, desc = cv2.SIFT_create(4000, contrastThreshold=0.02).detectAndCompute(
        cv2.createCLAHE(3, (8, 8)).apply(img), keep)
    return np.float32([k.pt for k in kp]), desc


def fit(ref, cur):
    pairs = cv2.BFMatcher().knnMatch(ref[1], cur[1], k=2)
    good = [m for m, n in pairs if m.distance < 0.75 * n.distance]
    if len(good) < 10:
        return None, 0
    src = ref[0][[m.queryIdx for m in good]]
    dst = cur[0][[m.trainIdx for m in good]]
    m, inliers = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=3, maxIters=5000)
    return m, 0 if m is None else int(inliers.sum())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--snapshots", default="data/interim/snapshots.csv")
    p.add_argument("--reference", default="2025-12-01", help="Monday of the week the zones were drawn on")
    p.add_argument("--min-inliers", type=int, default=30)
    p.add_argument("--out", default="config/camera_offsets.csv")
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()

    s = pd.read_csv(args.snapshots, dtype={"camera_id": str}, parse_dates=["query_time"])
    s = s[s["usable"] & s["query_time"].dt.hour.between(10, 16) & (s["query_time"].dt.minute == 0)]
    s["week"] = s["query_time"].dt.to_period("W-SUN").dt.start_time

    ref = pd.Timestamp(args.reference)
    rows = []
    for cam in OVERLAYS:
        jobs, weeks = [], []
        for week, g in s[s["camera_id"] == cam].groupby("week"):
            if len(g) >= 5:
                pick = np.linspace(0, len(g) - 1, min(11, len(g))).astype(int)
                jobs.append((cam, g["file"].iloc[pick].tolist()))
                weeks.append(week)
        with ProcessPoolExecutor(args.jobs) as pool:
            feats = dict(zip(weeks, pool.map(week_features, jobs)))
        for week, f in feats.items():
            m, n = fit(feats[ref], f)
            if n < args.min_inliers:
                print(f"  {cam} {week:%Y-%m-%d}: only {n} matching points, skipped")
                continue
            rows.append([cam, week + pd.Timedelta(days=3.5), m[0, 0], m[1, 0], m[0, 2], m[1, 2], n])

    out = pd.DataFrame(rows, columns=["camera_id", "time", "a", "b", "tx", "ty", "inliers"])
    out.round({"a": 6, "b": 6, "tx": 2, "ty": 2}).to_csv(args.out, index=False)
    for cam, g in out.groupby("camera_id"):
        dx = g["a"] * 1400 - g["b"] * 600 + g["tx"] - 1400
        dy = g["b"] * 1400 + g["a"] * 600 + g["ty"] - 600
        print(f"{cam}: {len(g)} weeks, shift at (1400, 600) x {dx.min():+.0f}..{dx.max():+.0f} px, "
              f"y {dy.min():+.0f}..{dy.max():+.0f} px")
    print("Wrote", args.out)


if __name__ == "__main__":
    main()
