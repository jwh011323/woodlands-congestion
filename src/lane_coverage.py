"""
Measure how full three lanes are in which vehicles cannot be counted well.

The detector cannot count motorcycles packed handlebar to handlebar: it finds
0 to 2 in photos showing more than a hundred. This happens in the two lanes
where they queue for the checkpoint:

  flyover_motorcycles_to_my  the 2702 flyover towards Malaysia
  causeway_fenced_to_sg      beside the railway on 2701, into Singapore

On the flyover, headlights beside packed motorcycles also hide the queue in the
car lane next to them:

  flyover_to_my              the car lane of the flyover

For these, this script measures the share of the lane that is covered, without
telling vehicles apart. Do not use the counts of the two flyover lanes instead.
Beside the railway, cars also queue; they are counted well, but cover less of
the lane than packed motorcycles, so congestion_index.py uses both there.

The lane is straightened into a strip and cut into cells. Empty asphalt is
smooth, vehicles are full of edges, so a cell counts as covered when its edge
strength is well above that of the same cell when empty. "Empty" is the lower
quartile over the surrounding five weeks (the lowest 5 % for the car lane, which
is seldom empty), separately for daylight and dark.
Edge strength is first divided by the visibility of the photo, since haze
weakens all edges. Cells with road paint, a pole or a fence always have edges
and are left out.

The causeway lane is packed with motorcycles in the morning, but at other
times cars use it too. They leave a gap on the railway side, so a queue of
cars gives about 0.5 to 0.8, while packed motorcycles give nearly 1.

Input:  data/interim/image_quality.csv (bad photos are skipped), the images,
        config/camera_offsets.csv
Output: data/processed/lane_coverage.csv
        query_time, camera_id, zone, coverage (0 = empty, 1 = full)

Usage:
    python src/lane_coverage.py    # ~3 min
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

# side_a and side_b are the edges of the road surface as (x, y) in the
# reference week of config/zones.json. The strip gets one row per pixel of the
# axis `along` from start to stop, and `width` columns from side_a to side_b.
LANES = {
    "flyover_motorcycles_to_my": {
        "camera": "2702", "along": "y", "start": 480, "stop": 960, "width": 60,
        "side_a": [(1195, 480), (1250, 520), (1290, 565), (1340, 610), (1380, 650), (1415, 680), (1470, 750),
                   (1510, 805), (1570, 850), (1620, 885), (1690, 960)],
        "side_b": [(1258, 480), (1300, 515), (1337, 552), (1377, 587), (1457, 672), (1507, 712), (1577, 777),
                   (1627, 827), (1687, 887), (1752, 960)],
        "cells": (40, 6), "first_col": 2,  # the columns before show the car lane or the fence
    },
    "flyover_to_my": {  # the car lane, only where no fence hides it
        "camera": "2702", "along": "y", "start": 500, "stop": 690, "width": 24,
        "side_a": [(1214, 500), (1264, 550), (1310, 600), (1357, 650), (1392, 690)],
        "side_b": [(1230, 500), (1298, 550), (1341, 600), (1380, 650), (1420, 690)],
        "cells": (21, 2), "first_col": 0,
        # Queued cars fill this lane most of the day, so it is rarely empty.
        "empty_share": 0.05, "paint": 50, "offset": 20,
    },
    "causeway_fenced_to_sg": {
        "camera": "2701", "along": "x", "start": 900, "stop": 1890, "width": 24,
        "side_a": [(900, 946), (950, 922), (1000, 898), (1050, 875), (1100, 848), (1150, 824), (1200, 795),
                   (1250, 768), (1300, 740), (1350, 711), (1400, 685), (1450, 654), (1500, 625), (1550, 591),
                   (1600, 562), (1650, 532), (1700, 501), (1750, 475), (1800, 449), (1850, 420), (1900, 392)],
        "side_b": [(900, 980), (950, 949), (1000, 923), (1050, 898), (1100, 877), (1150, 850), (1200, 820),
                   (1250, 793), (1300, 767), (1350, 739), (1400, 706), (1450, 675), (1500, 645), (1550, 615),
                   (1600, 586), (1650, 556), (1700, 527), (1750, 498), (1800, 470), (1850, 438), (1900, 410)],
        "cells": (66, 2), "first_col": 0,
    },
}
WINDOW = 17               # days before and after for the empty lane
PAINT = 35                # edge strength of a cell that is never smooth by day
FACTOR, OFFSET = 1.5, 30  # covered: edges > FACTOR * empty + OFFSET

_zones = None


def init(zones_path, offsets_path):
    global _zones
    cv2.setNumThreads(1)
    _zones = Zones(zones_path, offsets_path)


def straighten(img, time, lane):
    key = 0 if lane["along"] == "x" else 1
    along = np.arange(lane["start"], lane["stop"], dtype=float)
    a, b = (np.interp(along, [p[key] for p in lane[e]], [p[1 - key] for p in lane[e]])[:, None]
            for e in ("side_a", "side_b"))
    share = (np.arange(lane["width"]) + 0.5) / lane["width"]
    across, along = a * (1 - share) + b * share, np.repeat(along[:, None], lane["width"], axis=1)
    x, y = (along, across) if key == 0 else (across, along)
    a, b, tx, ty = _zones.params(lane["camera"], time)[0]
    return cv2.remap(img, (a * x - b * y + tx).astype(np.float32), (b * x + a * y + ty).astype(np.float32),
                     cv2.INTER_LINEAR)


def cell_edges(job):
    zone, time, file = job
    lane = LANES[zone]
    img = cv2.imread(file, cv2.IMREAD_GRAYSCALE)
    strip = straighten(cv2.GaussianBlur(img, (0, 0), 1), time, lane).astype(np.float32)
    edges = cv2.magnitude(cv2.Sobel(strip, cv2.CV_32F, 1, 0), cv2.Sobel(strip, cv2.CV_32F, 0, 1))
    rows, cols = lane["cells"]
    return cv2.resize(edges, (cols, rows), interpolation=cv2.INTER_AREA)[:, lane["first_col"]:].ravel()


def empty_lane(edges, time, share=0.25, paint=PAINT):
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
                empty[here] = np.maximum(empty[here], np.quantile(edges[near & sample], share, axis=0))
    return empty, np.median(empty[(hour >= 8) & (hour < 18)], axis=0) < paint


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--snapshots", default="data/interim/snapshots.csv")
    p.add_argument("--quality", default="data/interim/image_quality.csv")
    p.add_argument("--zones", default="config/zones.json")
    p.add_argument("--offsets", default="config/camera_offsets.csv")
    p.add_argument("--out", default="data/processed/lane_coverage.csv")
    p.add_argument("--save-edges", help="Folder for the cell values, to try other thresholds")
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()

    keys = ["query_time", "camera_id"]
    df = pd.read_csv(args.quality, dtype={"camera_id": str}, keep_default_na=False)
    df = df.loc[df["bad"] == "", [*keys, "visibility"]]
    df = df.merge(pd.read_csv(args.snapshots, dtype={"camera_id": str})[keys + ["file"]], on=keys)

    parts = []
    with ProcessPoolExecutor(args.workers, initializer=init, initargs=(args.zones, args.offsets)) as ex:
        for zone, lane in LANES.items():
            d = df[df["camera_id"] == lane["camera"]].assign(zone=zone)
            edges = np.stack(list(ex.map(cell_edges, zip(d["zone"], d["query_time"], d["file"]), chunksize=100)))
            edges /= d["visibility"].clip(0.5, 1.2).to_numpy(np.float32)[:, None]  # haze weakens every edge
            empty, plain = empty_lane(edges, pd.to_datetime(d["query_time"]), lane.get("empty_share", 0.25),
                                      lane.get("paint", PAINT))
            covered = edges[:, plain] > FACTOR * empty[:, plain] + lane.get("offset", OFFSET)
            parts.append(d.assign(coverage=covered.mean(axis=1).round(3)))
            print(f"{zone}: {len(d)} photos, {plain.sum()} of {len(plain)} cells used", flush=True)
            if args.save_edges:
                np.savez(Path(args.save_edges) / f"{zone}.npz", time=d["query_time"].to_numpy(str), edges=edges,
                         empty=empty, plain=plain)

    out = pd.concat(parts)[[*keys, "zone", "coverage"]]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"{len(out)} rows -> {args.out}")
    print(out.pivot_table(index=pd.to_datetime(out["query_time"]).dt.hour, columns="zone", values="coverage")
          .round(2).to_string())


if __name__ == "__main__":
    main()
