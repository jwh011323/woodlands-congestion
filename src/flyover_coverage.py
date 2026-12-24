"""
Measure how full the motorcycle lane of the 2702 flyover is.

The detector cannot count motorcycles packed handlebar to handlebar: it finds
0 to 2 in photos showing more than a hundred. This script measures the share
of the lane that is covered instead, without telling vehicles apart.

The lane is straightened into a strip and cut into cells. Empty asphalt is
smooth, vehicles are full of edges, so a cell counts as covered when its edge
strength is well above that of the same cell when empty. "Empty" is the lower
quartile over the surrounding five weeks, separately for daylight and dark.
Cells with road paint or a fence always have edges and are left out.

Cars queue in the lane to the left, which is mostly hidden behind the fence.
They are not measured here; use n_car of flyover_to_my in counts.csv.

Input:  data/interim/image_quality.csv (bad photos are skipped), the images,
        config/camera_offsets.csv
Output: data/processed/flyover_coverage.csv
        query_time, camera_id, coverage (0 = empty, 1 = full)

Usage:
    python src/flyover_coverage.py    # ~1 min
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from zones import Zones  # noqa: E402

CAMERA = "2702"
# Edges of the road surface as (x, y) in the reference week of config/zones.json.
LEFT = [(1195, 480), (1250, 520), (1290, 565), (1340, 610), (1380, 650), (1415, 680), (1470, 750), (1510, 805),
        (1570, 850), (1620, 885), (1690, 960)]
RIGHT = [(1258, 480), (1300, 515), (1337, 552), (1377, 587), (1457, 672), (1507, 712), (1577, 777), (1627, 827),
         (1687, 887), (1752, 960)]
TOP, BOTTOM, WIDTH = 480, 960, 60  # strip: one row per image row, WIDTH columns
ROWS, COLS = 40, 6                 # cells
FIRST_COL = 2                      # columns before this show the car lane or the fence
WINDOW = 17                        # days before and after for the empty lane
PAINT = 35                         # edge strength of a cell that is never smooth by day
FACTOR, OFFSET = 1.5, 30           # covered: edges > FACTOR * empty + OFFSET

_zones = None


def init(zones_path, offsets_path):
    global _zones
    cv2.setNumThreads(1)
    _zones = Zones(zones_path, offsets_path)


def straighten(img, time):
    y = np.arange(TOP, BOTTOM, dtype=float)
    left, right = (np.interp(y, [p[1] for p in e], [p[0] for p in e])[:, None] for e in (LEFT, RIGHT))
    across = (np.arange(WIDTH) + 0.5) / WIDTH
    x, y = left * (1 - across) + right * across, np.repeat(y[:, None], WIDTH, axis=1)
    a, b, tx, ty = _zones.params(CAMERA, time)[0]
    return cv2.remap(img, (a * x - b * y + tx).astype(np.float32), (b * x + a * y + ty).astype(np.float32),
                     cv2.INTER_LINEAR)


def cell_edges(job):
    time, file = job
    img = cv2.imread(file, cv2.IMREAD_GRAYSCALE)
    strip = straighten(cv2.GaussianBlur(img, (0, 0), 1), time).astype(np.float32)
    edges = cv2.magnitude(cv2.Sobel(strip, cv2.CV_32F, 1, 0), cv2.Sobel(strip, cv2.CV_32F, 0, 1))
    return cv2.resize(edges, (COLS, ROWS), interpolation=cv2.INTER_AREA)[:, FIRST_COL:].ravel()


def coverage(edges, time):
    hour = (time.dt.hour + time.dt.minute / 60).to_numpy()
    day = (time.dt.normalize() - time.min().normalize()).dt.days.to_numpy()
    # Around sunrise and sunset a photo can look like either, so both empties apply.
    is_light, is_dark = (hour >= 6.5) & (hour <= 19.5), (hour <= 7.5) | (hour >= 18.5)
    empty = np.zeros_like(edges)
    for week in range(day.max() // 7 + 1):
        near = np.abs(day - (week * 7 + 3)) <= WINDOW
        for use, sample in [(is_light, (hour >= 8) & (hour < 18)), (is_dark, (hour >= 20) | (hour < 6))]:
            here = use & (day // 7 == week)
            if here.any():
                empty[here] = np.maximum(empty[here], np.quantile(edges[near & sample], 0.25, axis=0))
    plain = np.median(empty[(hour >= 8) & (hour < 18)], axis=0) < PAINT
    return (edges[:, plain] > FACTOR * empty[:, plain] + OFFSET).mean(axis=1), plain.sum()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--snapshots", default="data/interim/snapshots.csv")
    p.add_argument("--quality", default="data/interim/image_quality.csv")
    p.add_argument("--zones", default="config/zones.json")
    p.add_argument("--offsets", default="config/camera_offsets.csv")
    p.add_argument("--out", default="data/processed/flyover_coverage.csv")
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()

    keys = ["query_time", "camera_id"]
    df = pd.read_csv(args.quality, dtype={"camera_id": str}, keep_default_na=False)
    df = df.loc[(df["camera_id"] == CAMERA) & (df["bad"] == ""), keys]
    df = df.merge(pd.read_csv(args.snapshots, dtype={"camera_id": str})[keys + ["file"]], on=keys)
    with ProcessPoolExecutor(args.workers, initializer=init, initargs=(args.zones, args.offsets)) as ex:
        edges = np.stack(list(ex.map(cell_edges, zip(df["query_time"], df["file"]), chunksize=100)))

    cover, n = coverage(edges, pd.to_datetime(df["query_time"]))
    df["coverage"] = cover.round(3)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df[[*keys, "coverage"]].to_csv(args.out, index=False)
    print(f"{len(df)} photos, {n} of {edges.shape[1]} cells used -> {args.out}")
    print(df.groupby(pd.to_datetime(df["query_time"]).dt.hour)["coverage"].mean().round(2).to_string())


if __name__ == "__main__":
    main()
