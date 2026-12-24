"""
Turn detected boxes into vehicle counts per road for each snapshot.

A box belongs to a zone in config/zones.json when its bottom centre, roughly
where the wheels are, lies inside the zone polygon, after correcting for the
camera movement (see zones.py).
Boxes under --conf are ignored. Photos that image_quality.py marked as bad are
left out: a road hidden by fog is unknown, not empty. Every other usable,
detected snapshot gets a row for each zone of its camera, so roads with no
vehicles appear as zeros instead of disappearing. Add the zones of one camera and direction for a direction total.

Two measures per row:
  n_*        box counts by class
  occupancy  summed box area / zone area, which keeps rising in a jam after
             counts flatten out because boxes start to overlap

Input:  data/interim/snapshots.csv, the detections and their .done.csv from
        detect.py, data/interim/image_quality.csv, config/zones.json,
        config/camera_offsets.csv
Output: data/processed/counts.csv
        query_time, camera_id, zone, dir, n_car, n_bus, n_truck, n_motorcycle,
        n_total, occupancy

Usage:
    python src/count_vehicles.py
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from zones import Zones, polygon_area  # noqa: E402

CLASSES = ["car", "bus", "truck", "motorcycle"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--snapshots", default="data/interim/snapshots.csv")
    p.add_argument("--detections", default="data/interim/detections_round2_aligned.csv")
    p.add_argument("--quality", default="data/interim/image_quality.csv")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--zones", default="config/zones.json")
    p.add_argument("--offsets", default="config/camera_offsets.csv")
    p.add_argument("--out", default="data/processed/counts.csv")
    args = p.parse_args()

    zones = Zones(args.zones, args.offsets)
    det = pd.read_csv(args.detections, dtype={"camera_id": str})
    det = det[det["conf"] >= args.conf]
    det["area"] = (det["x2"] - det["x1"]) * (det["y2"] - det["y1"])

    parts = []
    for cam, items in zones.zones.items():
        d = det[det["camera_id"] == cam]
        i = zones.assign(cam, d["query_time"], (d["x1"] + d["x2"]) / 2, d["y2"])
        names = [z["name"] for z in items]
        parts.append(d[i >= 0].assign(zone=[names[k] for k in i[i >= 0]]))
    assigned = pd.concat(parts, ignore_index=True)

    keys = ["query_time", "camera_id", "zone"]
    counts = (assigned.pivot_table(index=keys, columns="cls", values="conf", aggfunc="size", fill_value=0)
              .reindex(columns=CLASSES, fill_value=0)
              .add_prefix("n_"))
    area = assigned.groupby(keys)["area"].sum()

    # One row per usable, detected snapshot and zone, including empty ones.
    snaps = pd.read_csv(args.snapshots, dtype={"camera_id": str})
    done = pd.read_csv(Path(args.detections).with_suffix(".done.csv"), dtype={"camera_id": str})
    snaps = snaps[snaps["usable"]].merge(done[["query_time", "camera_id"]], on=["query_time", "camera_id"])
    quality = pd.read_csv(args.quality, dtype={"camera_id": str}, keep_default_na=False)
    snaps = snaps.merge(quality[["query_time", "camera_id", "bad"]], on=["query_time", "camera_id"], how="left",
                        validate="one_to_one")
    if snaps["bad"].isna().any():
        sys.exit(f"{snaps['bad'].isna().sum()} photos have no quality score; run src/image_quality.py first")
    print(f"{(snaps['bad'] != '').sum()} bad photos left out")
    snaps = snaps[snaps["bad"] == ""]
    info = pd.DataFrame([{"camera_id": cam, "zone": z["name"], "dir": z["dir"], "zone_area": polygon_area(z["poly"])}
                         for cam, items in zones.zones.items() for z in items])
    out = snaps[["query_time", "camera_id"]].merge(info, on="camera_id")
    out = out.join(counts, on=keys).join(area, on=keys)
    n = [f"n_{c}" for c in CLASSES]
    out[n] = out[n].fillna(0).astype(int)
    out["n_total"] = out[n].sum(axis=1)
    out["occupancy"] = (out["area"].fillna(0) / out["zone_area"]).round(4)
    out = out[["query_time", "camera_id", "zone", "dir", *n, "n_total", "occupancy"]]
    out = out.sort_values(["camera_id", "zone", "query_time"])

    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print(f"{len(out)} rows ({len(snaps)} snapshots) -> {path}")
    print(out.groupby(["camera_id", "zone", "dir"])[["n_total", "occupancy"]].mean().round(2))


if __name__ == "__main__":
    main()
