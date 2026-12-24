"""
Turn vehicle counts and lane coverage into one congestion score per road.

The score says how full a road is: 0 = empty, 100 = queued bumper to bumper on
all of its lanes. Unlike a vehicle count it can be compared between roads.

  causeway_to_my             car lanes on the Causeway, waiting for Johor
  causeway_to_sg             bus, lorry and car lane on the Causeway, waiting for Woodlands
  causeway_fenced_to_sg      lane beside the railway, motorcycles and cars
  causeway_road_to_my        road up to the Woodlands checkpoint
  flyover_to_my              car lane of the flyover up to the checkpoint
  flyover_motorcycles_to_my  motorcycle lane of the flyover
  bke_to_sg, city_to_sg      roads leaving the checkpoint; they rarely queue

How it is measured depends on what works on that road:

  length     cars + 2 per bus or lorry, divided by the number that fills the road
  coverage   share of the lane that is covered (lane_coverage.py)
  either     the larger of the two, for the lane that both cars and packed
             motorcycles use
  occupancy  box area / road area, for the two exits, where scattered
             motorcycles matter

The FULL values were fitted to photos whose fullness was estimated by eye
(docs/labeling.md). causeway_middle gets no score: buses and lorries use that
lane in both directions.

Input:  data/processed/counts.csv, data/processed/lane_coverage.csv
Output: data/processed/congestion.csv
        query_time, camera_id, zone, dir, score

Usage:
    python src/congestion_index.py
"""

import argparse
from pathlib import Path

import pandas as pd

BIG = 2  # a bus or lorry takes the room of two cars
ROADS = {  # zone: (measure, value of a full road)
    "causeway_to_my": ("length", 72),
    "causeway_to_sg": ("length", 64),
    "causeway_fenced_to_sg": ("either", 40),
    "causeway_road_to_my": ("length", 50),
    "flyover_to_my": ("coverage", None),
    "flyover_motorcycles_to_my": ("coverage", None),
    "bke_to_sg": ("occupancy", 0.44),
    "city_to_sg": ("occupancy", 0.80),
}


def score(d: pd.DataFrame) -> pd.Series:
    out = pd.Series(float("nan"), index=d.index)
    length = d["n_car"] + BIG * (d["n_bus"] + d["n_truck"])
    for zone, (measure, full) in ROADS.items():
        r = d["zone"] == zone
        if measure == "length":
            out[r] = length[r] / full
        elif measure == "occupancy":
            out[r] = d.loc[r, "occupancy"] / full
        elif measure == "coverage":
            out[r] = d.loc[r, "coverage"]
        else:
            out[r] = d.loc[r, "coverage"].clip(lower=length[r] / full)
    return (100 * out.clip(0, 1)).round(1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--counts", default="data/processed/counts.csv")
    p.add_argument("--coverage", default="data/processed/lane_coverage.csv")
    p.add_argument("--out", default="data/processed/congestion.csv")
    args = p.parse_args()

    keys = ["query_time", "camera_id", "zone"]
    d = pd.read_csv(args.counts, dtype={"camera_id": str})
    d = d[d["zone"].isin(ROADS)]
    d = d.merge(pd.read_csv(args.coverage, dtype={"camera_id": str}), on=keys, how="left", validate="one_to_one")
    d["score"] = score(d)
    if d["score"].isna().any():
        raise SystemExit(f"no score for:\n{d[d['score'].isna()].groupby('zone').size()}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    d[[*keys, "dir", "score"]].to_csv(args.out, index=False)
    print(f"{len(d)} rows -> {args.out}")
    print(d.groupby(["dir", "zone"])["score"].describe(percentiles=[0.5, 0.9]).round(1).to_string())


if __name__ == "__main__":
    main()
