"""
Build a clean snapshot table from data/raw/metadata.csv.

The API returns the most recent image at or before the requested time. When
the feed has a gap, that image can be much older than the query time, and the
same picture then shows up under several query times. Such stale snapshots
are marked unusable so they don't count as fresh observations.

For each (query_time, camera_id) only the last row is kept, since a rerun of
download_images.py appends a new row when it retries a failed snapshot.

Some periods serve low-resolution 352x288 images instead of 1920x1080. The
direction zones are drawn in 1920x1080 pixels, so those are unusable too.

Output columns: query_time, camera_id, image_time, lag_min, width, height,
file, status, usable (True when status is ok, the image file exists, the
size is 1920x1080 and lag_min <= --max-lag).

Usage:
    python src/clean_metadata.py
    python src/clean_metadata.py --max-lag 15 --out data/interim/snapshots.csv
"""

import argparse
from pathlib import Path

import pandas as pd


def clean(meta_path: Path, max_lag: float) -> pd.DataFrame:
    df = pd.read_csv(meta_path, dtype=str, keep_default_na=False)
    df = df.drop_duplicates(["query_time", "camera_id"], keep="last")

    query = pd.to_datetime(df["query_time"])
    # image_time carries a +08:00 offset; query_time is naive SGT.
    image = pd.to_datetime(df["image_time"], errors="coerce", utc=True)
    image = image.dt.tz_convert("Asia/Singapore").dt.tz_localize(None)
    df["lag_min"] = ((query - image).dt.total_seconds() / 60).round(1)

    exists = df["file"].map(lambda f: bool(f) and Path(f).exists())
    full_size = (df["width"] == "1920") & (df["height"] == "1080")
    df["usable"] = (df["status"] == "ok") & exists & full_size & (df["lag_min"] <= max_lag)

    cols = ["query_time", "camera_id", "image_time", "lag_min", "width", "height", "file", "status",
            "usable"]
    return df[cols].sort_values(["camera_id", "query_time"]).reset_index(drop=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--meta", default="data/raw/metadata.csv")
    p.add_argument("--out", default="data/interim/snapshots.csv")
    p.add_argument("--max-lag", type=float, default=15, help="Max minutes between query and image time")
    args = p.parse_args()

    df = clean(Path(args.meta), args.max_lag)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    total = len(df)
    usable = int(df["usable"].sum())
    print(f"{usable}/{total} snapshots usable ({total - usable} dropped) -> {out}")
    print(df.groupby("camera_id")["usable"].agg(["sum", "count"]).to_string())


if __name__ == "__main__":
    main()
