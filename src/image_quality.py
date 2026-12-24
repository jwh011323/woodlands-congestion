"""
Find photos that cannot be trusted: vehicles hidden by fog or heavy rain, a
camera out of focus, files cut off during download, and old photos that the
feed sent again under a new timestamp.

Traffic itself must not affect the visibility score, or quiet and busy periods
would be judged differently. So it only looks at a band beside the roads
(railings, walls, pipes, signs), without the road surface and without the
logo and labels burned into the image, which stay sharp in any fog.

  sharpness   mean edge strength in that band
  visibility  sharpness / median sharpness of the photos of the same camera
              and time of day within 90 days (1 = usual). The window is long
              because haze can last for weeks (September and October 2026) and
              would otherwise become the usual state.

A photo is bad for the first of these reasons that applies:

  cut_off     the JPEG has no end marker, or rows are flat grey
  repeat      the same file as an earlier photo of that camera
  wrong_time  inside a period of config/bad_periods.csv
  unclear     visibility below --min-visibility. Below 0.55 the detector finds
              at most about 85% of the usual number of vehicles.

Output: data/interim/image_quality.csv
        query_time, camera_id, truncated, grey_rows, md5, sharpness,
        visibility, bad (the reason, empty for a good photo)

Usage:
    python src/image_quality.py            # measure and judge (~2 min)
    python src/image_quality.py --judge    # judge again with other settings
"""

import argparse
import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from camera_drift import OVERLAYS  # noqa: E402
from zones import Zones  # noqa: E402

ROAD_MARGIN = 15   # px around the zones that vehicles can still cover
BAND = 150         # px around the zones that is measured

_zones = None


def init(zones_path, offsets_path):
    global _zones
    cv2.setNumThreads(1)
    _zones = Zones(zones_path, offsets_path)


@lru_cache(maxsize=4)
def band(cam, day):
    """Half-size mask of the strip beside the roads on that day."""
    road = np.full((540, 960), 255, dtype=np.uint8)
    for z in _zones.polygons(cam, f"{day}T12:00:00"):
        cv2.fillPoly(road, [np.round(z["poly"] / 2).astype(np.int32)], 0)
    dist = cv2.distanceTransform(road, cv2.DIST_L2, 5) * 2
    keep = (dist > ROAD_MARGIN) & (dist <= BAND)
    for x0, y0, x1, y1 in OVERLAYS[cam]:
        keep[y0 // 2:y1 // 2, x0 // 2:x1 // 2] = False
    return keep


def measure(job):
    cam, time, file = job
    raw = Path(file).read_bytes()
    truncated = not raw.rstrip(b"\0").endswith(b"\xff\xd9")
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    md5 = hashlib.md5(raw).hexdigest()
    if img is None:
        return True, 1.0, md5, 0.0
    grey_rows = float(np.mean(np.ptp(img, axis=1) <= 2))

    small = cv2.GaussianBlur(cv2.resize(img, (960, 540), interpolation=cv2.INTER_AREA), (0, 0), 1).astype(np.float32)
    edges = cv2.magnitude(cv2.Sobel(small, cv2.CV_32F, 1, 0), cv2.Sobel(small, cv2.CV_32F, 0, 1))
    return truncated, grey_rows, md5, float(edges[band(cam, time[:10])].mean())


def visibility(df, days):
    """Sharpness against the median of the whole photos of the same camera and time of day within days."""
    time = pd.to_datetime(df["query_time"])
    day = time.dt.normalize().astype("datetime64[s]").astype("int64").to_numpy() // 86400
    sharp, whole = df["sharpness"].to_numpy(), ~df["truncated"].to_numpy(bool)
    out = np.full(len(df), np.nan)
    for idx in df.groupby([df["camera_id"], time.dt.hour, time.dt.minute]).indices.values():
        idx = idx[np.argsort(day[idx])]
        ok = idx[whole[idx]]
        lo = np.searchsorted(day[ok], day[idx] - days)
        hi = np.searchsorted(day[ok], day[idx] + days, side="right")
        for i, a, b in zip(idx, lo, hi):
            out[i] = sharp[i] / np.median(sharp[ok[a:b]])
    return out.round(4)


def judge(df, periods, min_visibility):
    # ISO times, so they can be compared as text.
    wrong_time = np.zeros(len(df), dtype=bool)
    for q in periods.itertuples():
        wrong_time |= ((df["camera_id"] == q.camera_id) & df["query_time"].between(q.start, q.end)).to_numpy()
    order = df.sort_values("query_time")
    repeat = order.duplicated(["camera_id", "md5"]).reindex(df.index)
    return np.select(
        [df["truncated"] | (df["grey_rows"] > 0.02), repeat, wrong_time, df["visibility"] < min_visibility],
        ["cut_off", "repeat", "wrong_time", "unclear"], "")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--snapshots", default="data/interim/snapshots.csv")
    p.add_argument("--zones", default="config/zones.json")
    p.add_argument("--offsets", default="config/camera_offsets.csv")
    p.add_argument("--out", default="data/interim/image_quality.csv")
    p.add_argument("--days", type=int, default=90, help="Window for visibility")
    p.add_argument("--periods", default="config/bad_periods.csv")
    p.add_argument("--min-visibility", type=float, default=0.55)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--judge", action="store_true", help="Only redo the bad column from the saved scores")
    args = p.parse_args()

    if args.judge:
        df = pd.read_csv(args.out, dtype={"camera_id": str})
    else:
        s = pd.read_csv(args.snapshots, dtype={"camera_id": str})
        df = s.loc[s["usable"], ["query_time", "camera_id", "file"]].reset_index(drop=True)
        jobs = list(df[["camera_id", "query_time", "file"]].itertuples(index=False, name=None))
        rows = []
        with ProcessPoolExecutor(args.workers, initializer=init, initargs=(args.zones, args.offsets)) as ex:
            for r in ex.map(measure, jobs, chunksize=100):
                rows.append(r)
                if len(rows) % 5000 == 0:
                    print(f"  {len(rows)}/{len(jobs)}", flush=True)
        df["truncated"], df["grey_rows"], df["md5"], df["sharpness"] = zip(*rows)
        df = df.drop(columns="file").round(4)

    df["visibility"] = visibility(df, args.days)
    periods = pd.read_csv(args.periods, dtype={"camera_id": str})
    df["bad"] = judge(df, periods, args.min_visibility)
    df.to_csv(args.out, index=False)
    print(f"{len(df)} photos -> {args.out}")
    print(df.groupby("camera_id")["bad"].value_counts().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
