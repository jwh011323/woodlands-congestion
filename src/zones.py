"""
Direction zones, moved to where the camera was pointing at a given time.

config/zones.json holds the zones as drawn on images from the week of
2025-12-01. Camera 2701 slowly turned by up to ~75 px over two years, almost
a full carriageway, so fixed zones would count vehicles in the wrong
direction. config/camera_offsets.csv (from camera_drift.py) stores, per week,
the similarity transform from that reference week to the image:

    x' = a*x - b*y + tx
    y' = b*x + a*y + ty

Values between weeks are interpolated.
"""

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

PARAMS = ["a", "b", "tx", "ty"]


class Zones:
    def __init__(self, zones_path="config/zones.json", offsets_path="config/camera_offsets.csv"):
        raw = json.loads(Path(zones_path).read_text())
        self.zones = {k: v for k, v in raw.items() if not k.startswith("_")}
        off = pd.read_csv(offsets_path, dtype={"camera_id": str}, parse_dates=["time"])
        self.offsets = {cam: g.sort_values("time") for cam, g in off.groupby("camera_id")}
        self._masks = {}

    def params(self, cam: str, times) -> np.ndarray:
        """Transform parameters (n, 4) for the given times."""
        g = self.offsets[cam]
        t = pd.DatetimeIndex(np.atleast_1d(pd.to_datetime(times))).as_unit("s").asi8
        ref = pd.DatetimeIndex(g["time"]).as_unit("s").asi8
        return np.column_stack([np.interp(t, ref, g[p]) for p in PARAMS])

    def polygons(self, cam: str, time) -> list[dict]:
        """Zones of a camera in image pixels at the given time."""
        a, b, tx, ty = self.params(cam, time)[0]
        out = []
        for z in self.zones[cam]:
            x, y = np.array(z["poly"], dtype=float).T
            out.append({**z, "poly": np.column_stack([a * x - b * y + tx, b * x + a * y + ty])})
        return out

    def mask(self, cam: str, time, shape, margin: int) -> np.ndarray:
        """Zone mask for that day, grown by margin pixels."""
        day = pd.Timestamp(time).normalize()
        key = (cam, day, tuple(shape[:2]), margin)
        if key not in self._masks:
            self._masks[key] = zone_mask(self.polygons(cam, day + pd.Timedelta(hours=12)), shape, margin)
        return self._masks[key]

    def assign(self, cam: str, times, x, y) -> np.ndarray:
        """Index of the zone holding each image point, -1 for none."""
        a, b, tx, ty = self.params(cam, times).T
        dx, dy, s = np.asarray(x) - tx, np.asarray(y) - ty, a * a + b * b
        rx = np.round((a * dx + b * dy) / s).astype(int)
        ry = np.round((a * dy - b * dx) / s).astype(int)
        # Boxes cut off by the image bottom end at y = 1080; keep them in the road they stand on.
        ry = np.where((ry >= 1080) & (np.asarray(y) >= 1070), 1079, ry)
        canvas = np.full((1080, 1920), -1, dtype=np.int16)
        for i, z in enumerate(self.zones[cam]):
            cv2.fillPoly(canvas, [np.array(z["poly"], dtype=np.int32)], i)
        inside = (rx >= 0) & (rx < 1920) & (ry >= 0) & (ry < 1080)
        out = np.full(len(rx), -1)
        out[inside] = canvas[ry[inside], rx[inside]]
        return out


def zone_mask(zones: list, shape, margin: int) -> np.ndarray:
    mask = np.zeros(shape[:2], dtype=np.uint8)
    for z in zones:
        cv2.fillPoly(mask, [np.round(np.array(z["poly"], dtype=float)).astype(np.int32)], 255)
    if margin > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1))
        mask = cv2.dilate(mask, k)
    return mask


def apply_mask(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = img.copy()
    out[mask == 0] = 114  # the grey YOLO pads with
    return out


def polygon_area(poly) -> float:
    x, y = np.array(poly, dtype=float).T
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
