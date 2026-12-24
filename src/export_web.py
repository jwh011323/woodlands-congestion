"""
Pack scores, forecasts and photo addresses for the replay page (docs/index.html).

The photos themselves are not copied: the page loads them from data.gov.sg, by
the address each was downloaded from.

docs/data/meta.json    roads, zones, weekly camera offsets, public holidays
docs/data/outlook.bin  one byte per value, for the n half hours after the data ends:
                         expected score, low, high, chance of a jam in %, each [road][n]
docs/data/YYYY-MM.bin  one byte per value, 255 = none, for the n half hours of
                       the month:
                         score            [road][n]
                         usual score      [road][n]
                         forecast         [horizon][road][n], by the time it is for
                         photo folder     [camera][n], 1 = December 2024, 0 = no photo
                         photo id         [camera][n][16]
Forecasts exist only for the test period; the models had seen the time before.

Input:  data/processed/congestion.csv, forecast_test.csv, outlook_future.csv,
        data/raw/metadata.csv, config/

Usage:
    python src/export_web.py    # after forecast.py --period test and outlook.py --period future
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from forecast import HORIZONS, PERIODS, calendar, load, usual_score

OUT = Path("docs/data")
CAMERAS = ["2701", "2702"]
ROADS = {
    "causeway_road_to_my": "Road to the checkpoint",
    "flyover_to_my": "Flyover, car lane",
    "flyover_motorcycles_to_my": "Flyover, motorcycle lane",
    "causeway_to_my": "Causeway, car lanes",
    "causeway_to_sg": "Causeway, main lanes",
    "causeway_fenced_to_sg": "Causeway, lane by the railway",
    "bke_to_sg": "Exit to the BKE",
    "city_to_sg": "Exit to the city",
}
NONE = 255

# The two flyover lanes as drawn on the page. The outlines in config/zones.json
# are rougher there: the car lane also takes in the wall and the fence. They stay
# as they are because the detections were made with them; the scores of these two
# lanes come from the areas in lane_coverage.py.
LANE_LINE = [[1130, 448], [1155, 454], [1180, 465], [1202, 476], [1222, 488], [1240, 503], [1257, 521], [1280, 544],
             [1303, 567], [1330, 594], [1355, 618], [1380, 642], [1402, 666], [1417, 684]]
DRAWN = {
    "flyover_to_my": [*LANE_LINE, [1417, 700], [1385, 700], [1370, 686], [1355, 670], [1330, 645], [1310, 623],
                      [1280, 591], [1255, 566], [1234, 543], [1212, 518], [1192, 500], [1175, 483], [1155, 467],
                      [1132, 454]],
    "flyover_motorcycles_to_my": [[1690, 960], [1620, 885], [1570, 850], [1510, 805], [1470, 750], *LANE_LINE[::-1],
                                  [1050, 417], [1050, 395], [1250, 450], [1420, 570], [1600, 740], [1800, 920],
                                  [1840, 960]],
}


def as_bytes(table: pd.DataFrame) -> np.ndarray:
    """Whole points, [road][time]."""
    return table[list(ROADS)].round().fillna(NONE).to_numpy().T.astype(np.uint8)


def main():
    end = pd.Timestamp(PERIODS["test"][1])
    score = load("data/processed/congestion.csv", end)
    index = score.index
    usual = usual_score(score, calendar(index), "median")
    usual[index < index[0] + pd.Timedelta(weeks=5)] = np.nan  # too few weeks to be typical

    f = pd.read_csv("data/processed/forecast_test.csv", parse_dates=["query_time"])
    forecast = [f[f["horizon"] == h].pivot(index="query_time", columns="zone", values="LightGBM").reindex(index)
                for h in HORIZONS]

    m = pd.read_csv("data/raw/metadata.csv", dtype=str, keep_default_na=False)
    m = m.drop_duplicates(["query_time", "camera_id"], keep="last")
    m = m[m["status"] == "ok"]
    part = m["image_url"].str.extract(r"^https://images\.data\.gov\.sg/api/traffic-images/(\d{4})/(\d{2})/([0-9a-f-]{36})\.jpg$")
    if part.isna().any().any():
        raise SystemExit("photo address in an unknown form")
    row = index.get_indexer(pd.to_datetime(m["query_time"]))
    cam = m["camera_id"].map(CAMERAS.index).to_numpy()
    folder = np.zeros((2, len(index)), np.uint8)
    photo = np.zeros((2, len(index), 16), np.uint8)
    ok = row >= 0
    folder[cam[ok], row[ok]] = ((part[0].astype(int) - 2025) * 12 + part[1].astype(int) + 1)[ok]
    ids = np.frombuffer(bytes.fromhex("".join(part[2].str.replace("-", ""))), np.uint8).reshape(-1, 16)
    photo[cam[ok], row[ok]] = ids[ok]

    OUT.mkdir(parents=True, exist_ok=True)
    tables = [as_bytes(t) for t in (score, usual, *forecast)]
    months = index.strftime("%Y-%m")
    for month in months.unique():
        here = months == month
        blocks = [*(t[:, here] for t in tables), folder[:, here], photo[:, here]]
        (OUT / f"{month}.bin").write_bytes(b"".join(b.tobytes() for b in blocks))

    o = pd.read_csv("data/processed/outlook_future.csv", parse_dates=["query_time"])
    o["jam"] *= 100
    outlook = [o.pivot(index="query_time", columns="zone", values=c) for c in ("expected", "low", "high", "jam")]
    if outlook[0].index[0] != index[-1] + pd.Timedelta(minutes=30) or any(t.isna().any().any() for t in outlook):
        raise SystemExit("the outlook does not follow on from the scores")
    (OUT / "outlook.bin").write_bytes(b"".join(as_bytes(t).tobytes() for t in outlook))

    zones = json.loads(Path("config/zones.json").read_text())
    offsets = pd.read_csv("config/camera_offsets.csv", dtype={"camera_id": str}, parse_dates=["time"])
    offsets["step"] = (offsets["time"] - index[0]) / pd.Timedelta(minutes=30)
    holidays = pd.read_csv("config/public_holidays.csv")
    names = {c: "Singapore" if c == "SG" else "Johor" for c in ("SG", "MY")}
    both = holidays.groupby(["date", "country"])["name"].first().unstack()
    meta = {
        "start": index[0].strftime("%Y-%m-%d"),
        "days": len(index) // 48,
        "forecast_from": PERIODS["test"][0],
        "outlook_days": len(outlook[0]) // 48,
        "cameras": CAMERAS,
        "roads": [{"id": z["name"], "name": ROADS[z["name"]], "dir": z["dir"], "camera": c,
                   "poly": DRAWN.get(z["name"], z["poly"])}
                  for name in ROADS for c in CAMERAS for z in zones[c] if z["name"] == name],
        "offsets": {c: g[["step", "a", "b", "tx", "ty"]].round(5).to_numpy().tolist()
                    for c, g in offsets.sort_values("time").groupby("camera_id")},
        "holidays": {day: "; ".join(f"{name} ({names[c]})" for c, name in r.dropna().items())
                     for day, r in both[["SG", "MY"]].iterrows()},
    }
    (OUT / "meta.json").write_text(json.dumps(meta, separators=(",", ":")))
    size = sum(p.stat().st_size for p in OUT.iterdir()) / 1e6
    print(f"{len(months.unique())} months, {size:.1f} MB -> {OUT}")


if __name__ == "__main__":
    main()
