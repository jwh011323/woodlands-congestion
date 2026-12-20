"""
Woodlands Checkpoint traffic-camera image downloader.

Downloads historical images from data.gov.sg's Traffic Images API for the
Woodlands Checkpoint cameras (2701, 2702) at a fixed interval, and records
metadata in a CSV so you can resume or analyse later.

Usage examples:
    # Small test: one week, every 30 minutes (the default)
    python download_images.py --start 2025-12-01 --end 2025-12-08

    # Full run: two years, every 30 minutes (about a day; leave it running)
    python download_images.py --start 2024-01-01 --end 2026-01-01

    # Later, fill in 15-minute points for a period: the 30-minute points
    # already downloaded are skipped, only the new ones are fetched
    python download_images.py --start 2025-10-01 --end 2026-01-01 --interval 15

    # Metadata only (no image files), useful for checking coverage first
    python download_images.py --start 2025-01-01 --end 2025-02-01 --no-images

Resuming: rerun the same command. Only pairs with status "ok" count as done,
so "missing" and "image_failed" pairs are retried. A retried pair then has
more than one row in metadata.csv; keep the last row per
(query_time, camera_id) when analysing.

Optional: set DATAGOVSG_API_KEY in your environment if you have an API key
(data.gov.sg rate-limits anonymous requests). Check data.gov.sg's docs for
the exact header name; this script sends it as "x-api-key".
"""

import argparse
import csv
import os
import time
from datetime import datetime, timedelta
from pathlib import Path

import requests

API_URL = "https://api.data.gov.sg/v1/transport/traffic-images"
DEFAULT_CAMERAS = ["2701", "2702"]  # Woodlands Checkpoint


def make_session() -> requests.Session:
    s = requests.Session()
    s.headers["User-Agent"] = "woodlands-congestion-research/0.1"
    key = os.environ.get("DATAGOVSG_API_KEY")
    if key:
        s.headers["x-api-key"] = key
    return s


def get_with_retry(session, url, params=None, max_tries=6, timeout=20):
    """GET with exponential backoff on rate limits and transient errors."""
    delay = 2.0
    for attempt in range(1, max_tries + 1):
        try:
            r = session.get(url, params=params, timeout=timeout)
            if r.status_code == 200:
                return r
            if r.status_code in (429, 500, 502, 503, 504):
                print(f"  HTTP {r.status_code}, retry {attempt}/{max_tries} in {delay:.0f}s")
            else:
                print(f"  HTTP {r.status_code} for {url} (not retrying)")
                return None
        except requests.RequestException as e:
            print(f"  {type(e).__name__}, retry {attempt}/{max_tries} in {delay:.0f}s")
        time.sleep(delay)
        delay = min(delay * 2, 120)
    return None


def time_steps(start: datetime, end: datetime, interval_min: int):
    t = start
    step = timedelta(minutes=interval_min)
    while t < end:
        yield t
        t += step


def load_done(meta_path: Path) -> set:
    """(query_time, camera_id) pairs already downloaded successfully.

    Rows with status "missing" or "image_failed" are not counted, so a rerun
    retries them.
    """
    if not meta_path.exists():
        return set()
    with meta_path.open(newline="") as f:
        return {(row["query_time"], row["camera_id"])
                for row in csv.DictReader(f) if row["status"] == "ok"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", required=True, help="Start date, YYYY-MM-DD (SGT)")
    p.add_argument("--end", required=True, help="End date (exclusive), YYYY-MM-DD (SGT)")
    p.add_argument("--interval", type=int, default=30, help="Minutes between snapshots (default 30)")
    p.add_argument("--cameras", nargs="+", default=DEFAULT_CAMERAS, help="Camera IDs (default 2701 2702)")
    p.add_argument("--out", default="data/raw", help="Output folder (default data/raw)")
    p.add_argument("--no-images", action="store_true", help="Record metadata only, skip image files")
    p.add_argument("--sleep", type=float, default=0.5, help="Pause between API calls, seconds")
    args = p.parse_args()

    start = datetime.strptime(args.start, "%Y-%m-%d")
    end = datetime.strptime(args.end, "%Y-%m-%d")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "metadata.csv"

    done = load_done(meta_path)
    new_file = not meta_path.exists()
    meta_f = meta_path.open("a", newline="")
    writer = csv.DictWriter(
        meta_f,
        fieldnames=["query_time", "camera_id", "image_time", "width", "height", "image_url", "file", "status"],
    )
    if new_file:
        writer.writeheader()

    session = make_session()
    steps = list(time_steps(start, end, args.interval))
    print(f"{len(steps)} time steps x {len(args.cameras)} cameras -> {out}")

    for i, t in enumerate(steps, 1):
        q = t.strftime("%Y-%m-%dT%H:%M:%S")
        if all((q, c) in done for c in args.cameras):
            continue

        r = get_with_retry(session, API_URL, params={"date_time": q})
        cams = []
        if r is not None:
            try:
                items = r.json().get("items", [])
            except ValueError:
                print(f"  Bad JSON for {q}")
                items = []
            cams = items[0].get("cameras", []) if items else []
        by_id = {c["camera_id"]: c for c in cams}

        for cid in args.cameras:
            if (q, cid) in done:
                continue
            cam = by_id.get(cid)
            row = {"query_time": q, "camera_id": cid, "image_time": "", "width": "", "height": "",
                   "image_url": "", "file": "", "status": "missing"}
            if cam:
                meta = cam.get("image_metadata", {})
                row.update(image_time=cam.get("timestamp", ""), width=meta.get("width", ""),
                           height=meta.get("height", ""), image_url=cam.get("image", ""), status="ok")
                if not args.no_images and row["image_url"]:
                    fname = out / cid / f"{t.strftime('%Y%m%d_%H%M')}.jpg"
                    fname.parent.mkdir(parents=True, exist_ok=True)
                    if not fname.exists():
                        img = get_with_retry(session, row["image_url"])
                        if img is not None:
                            fname.write_bytes(img.content)
                        else:
                            row["status"] = "image_failed"
                    if row["status"] == "ok":
                        row["file"] = str(fname)
            writer.writerow(row)
        meta_f.flush()

        if i % 50 == 0:
            print(f"  {i}/{len(steps)} ({q})")
        time.sleep(args.sleep)

    meta_f.close()
    print("Done. Metadata:", meta_path)


if __name__ == "__main__":
    main()
