"""
Turn detected boxes into per-direction vehicle counts for each snapshot.

A box belongs to a zone in config/zones.json when its centre lies inside the
zone polygon. Zones of the same camera and direction are added together.
Every usable snapshot gets a row for each direction its camera covers, so
snapshots with no vehicles appear as zeros instead of disappearing.

Two measures per row:
  n_*        box counts by class (motorcycles are mostly missed, see detect.py)
  occupancy  summed box area / zone area, which keeps rising in a jam after
             counts flatten out because boxes start to overlap

Input:  data/interim/snapshots.csv, data/interim/detections.csv, config/zones.json
Output: data/processed/counts.csv
        query_time, camera_id, dir, n_car, n_bus, n_truck, n_motorcycle, n_total, occupancy

Usage:
    python src/count_vehicles.py
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

CLASSES = ["car", "bus", "truck", "motorcycle"]


def load_zones(path: Path) -> dict:
    raw = json.loads(path.read_text())
    zones = {}
    for cam, items in raw.items():
        if cam.startswith("_"):
            continue
        zones[cam] = [(z["dir"], np.array(z["poly"], dtype=np.float32), polygon_area(z["poly"]))
                      for z in items]
    return zones


def contains(poly: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return np.array([cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0 for x, y in pts],
                    dtype=bool)


def polygon_area(poly) -> float:
    x, y = np.array(poly, dtype=float).T
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--snapshots", default="data/interim/snapshots.csv")
    p.add_argument("--detections", default="data/interim/detections.csv")
    p.add_argument("--zones", default="config/zones.json")
    p.add_argument("--out", default="data/processed/counts.csv")
    args = p.parse_args()

    zones = load_zones(Path(args.zones))
    det = pd.read_csv(args.detections, dtype={"camera_id": str})
    det["cx"] = (det["x1"] + det["x2"]) / 2
    det["cy"] = (det["y1"] + det["y2"]) / 2
    det["area"] = (det["x2"] - det["x1"]) * (det["y2"] - det["y1"])

    parts = []
    for cam, zs in zones.items():
        d = det[det["camera_id"] == cam]
        pts = d[["cx", "cy"]].to_numpy()
        for direction, poly, _ in zs:
            inside = d[contains(poly, pts)] if len(d) else d
            parts.append(inside.assign(dir=direction))
    assigned = pd.concat(parts, ignore_index=True)

    counts = (assigned.pivot_table(index=["query_time", "camera_id", "dir"], columns="cls",
                                   values="conf", aggfunc="size", fill_value=0)
              .reindex(columns=CLASSES, fill_value=0)
              .add_prefix("n_"))
    area = assigned.groupby(["query_time", "camera_id", "dir"])["area"].sum()

    # One row per usable snapshot and direction, including ones with no boxes.
    snaps = pd.read_csv(args.snapshots, dtype={"camera_id": str})
    snaps = snaps[snaps["usable"]]
    # Only snapshots that detect.py has processed.
    detected = set(zip(det["query_time"], det["camera_id"]))
    empty_path = Path(args.detections).with_suffix(".empty.csv")
    if empty_path.exists():
        e = pd.read_csv(empty_path, dtype={"camera_id": str})
        detected |= set(zip(e["query_time"], e["camera_id"]))
    snaps = snaps[[k in detected for k in zip(snaps["query_time"], snaps["camera_id"])]]

    zone_area = {}
    for cam, zs in zones.items():
        for direction, _, a in zs:
            zone_area[(cam, direction)] = zone_area.get((cam, direction), 0) + a
    keys = [(q, c, d) for q, c in zip(snaps["query_time"], snaps["camera_id"])
            for (zc, d) in zone_area if zc == c]
    idx = pd.MultiIndex.from_tuples(keys, names=["query_time", "camera_id", "dir"])

    out = counts.reindex(idx, fill_value=0)
    out["n_total"] = out[[f"n_{c}" for c in CLASSES]].sum(axis=1)
    za = pd.Series([zone_area[(c, d)] for _, c, d in idx], index=idx)
    out["occupancy"] = (area.reindex(idx, fill_value=0) / za).round(4)
    out = out.reset_index().sort_values(["camera_id", "dir", "query_time"])

    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print(f"{len(out)} rows -> {path}")
    print(out.groupby(["camera_id", "dir"])[["n_total", "occupancy"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
