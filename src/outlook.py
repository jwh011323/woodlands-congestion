"""
Expected congestion for dates up to a year ahead, from the calendar alone.

forecast.py needs scores from the last hours or days. This script uses only what
is known long in advance: weekday, time, public and school holidays. For each
road LightGBM gives

  expected    the median score at such times
  low, high   8 of 10 scores should lie between these
  jam         chance of a score of 70 or more

It is compared with two simple methods, both frozen on the last day of the data:

  usual       median at the same weekday and time over the past year, without
              days in or next to public holidays
  usual 16    the same over the past 16 weeks

Nothing is updated within a period, so each test looks as far ahead as its period
is long.

  val      fitted before 2026-01-01, judged on January to May 2026
  test     fitted before 2026-06-01, judged on June to 19 December 2026
  year     fitted before 2026-01-01, judged on all of 2026 up to 19 December
  future   fitted on everything, for 20 December 2026 to 31 December 2027

Input:  data/processed/congestion.csv, config/*_holidays.csv
Output: data/processed/outlook_<period>.csv
        data/processed/outlook_error_<period>.csv   (all but future)

Usage:
    python src/outlook.py --period test
    python src/outlook.py --period future
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import lightgbm as lgb
import numpy as np
import pandas as pd

from forecast import QUEUES, ROADS, ROUNDS, TREES, calendar, load

PERIODS = {"val": ("2026-01-01", "2026-06-01"), "test": ("2026-06-01", "2026-12-20"),
           "year": ("2026-01-01", "2026-12-20"), "future": ("2026-12-20", "2028-01-01")}
METHODS = ["usual 16", "usual", "expected"]
JAM = 70
# The bounds start from 0: started from the 90% point of a road that is often at
# 100, every score is on the same side and the trees never split.
OBJECTIVES = {
    "expected": {"objective": "l1"},
    "low": {"objective": "quantile", "alpha": 0.1, "boost_from_average": False},
    "high": {"objective": "quantile", "alpha": 0.9, "boost_from_average": False},
    "jam": {"objective": "binary"},
}


def frozen_usual(y: pd.Series, cal: pd.DataFrame, start: pd.Timestamp, weeks: int) -> pd.Series:
    """Median by weekday and time over the last weeks before start."""
    use = (y.index < start) & (y.index >= start - pd.Timedelta(weeks=weeks)) & (cal["near_holiday"] == 0)
    typical = y[use].groupby([cal.loc[use, "weekday"], cal.loc[use, "slot"]]).median()
    return typical.reindex(pd.MultiIndex.from_frame(cal[["weekday", "slot"]])).set_axis(y.index)


def outlook_road(road: str, y: pd.DataFrame, start: pd.Timestamp) -> pd.DataFrame:
    cal, y = calendar(y.index), y[road]
    x = cal.drop(columns="near_holiday")
    fit, ahead = y.notna() & (y.index < start), y.index >= start
    out = pd.DataFrame({"zone": road, "score": y, "holiday": cal["near_holiday"],
                        "usual 16": frozen_usual(y, cal, start, 16), "usual": frozen_usual(y, cal, start, 52)})[start:]
    for name, objective in OBJECTIVES.items():
        target = (y >= JAM).astype(int) if name == "jam" else y
        model = lgb.train({**TREES, "feature_fraction": 0.7, **objective}, lgb.Dataset(x[fit], target[fit]), ROUNDS)
        out[name] = model.predict(x[ahead]).clip(0, 1 if name == "jam" else 100)
    out["low"] = out[["low", "expected"]].min(axis=1)  # the fits are separate and may cross slightly
    out["high"] = out[["high", "expected"]].max(axis=1)
    return out.rename_axis("query_time").reset_index()


def report(out: pd.DataFrame, period: str):
    d = out.dropna(subset=["score"]).reset_index(drop=True)
    d["lead"] = pd.cut((d["query_time"] - d["query_time"].min()).dt.days // 7, [-1, 4, 12, 25, 99],
                       labels=["weeks 1-5", "weeks 6-13", "weeks 14-26", "later"])
    error = d[METHODS].sub(d["score"], axis=0).abs()
    table = error.groupby(d["zone"]).mean().loc[ROADS]
    table["in range %"] = (100 * d["score"].between(d["low"].round(), d["high"].round())).groupby(d["zone"]).mean()
    table["range width"] = (d["high"] - d["low"]).groupby(d["zone"]).mean()
    table.round(2).to_csv(f"data/processed/outlook_error_{period}.csv")
    print(f"{period}: mean absolute error in points and share of scores inside the range")
    print(table.round(1).to_string())

    queues = d["zone"].isin(QUEUES)
    def mean_of_roads(part):
        return error[part].groupby(d.loc[part, "zone"]).mean().mean()
    rows = {"all days": queues, "ordinary days": queues & (d["holiday"] == 0),
            "in or next to a holiday": queues & (d["holiday"] == 1)}
    rows |= {k: queues & (d["lead"] == k) for k in d["lead"].cat.categories if (d["lead"] == k).any()}
    print("\nMean of the six roads that queue")
    print(pd.DataFrame({k: mean_of_roads(v) for k, v in rows.items()}).T.round(1).to_string())
    print("\nStated chance of a jam and how often it came true, six roads")
    q = d[queues]
    print((q["score"] >= JAM).astype(int).groupby(pd.cut(q["jam"], np.arange(0, 1.01, 0.2), include_lowest=True), observed=True)
          .agg(["size", "mean"]).round(2).to_string())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--congestion", default="data/processed/congestion.csv")
    p.add_argument("--period", choices=PERIODS, default="future")
    args = p.parse_args()
    start, end = map(pd.Timestamp, PERIODS[args.period])
    y = load(args.congestion, end)
    y = y.reindex(pd.date_range(y.index[0], end, freq="30min", inclusive="left"))

    with ProcessPoolExecutor(3) as pool:
        out = pd.concat(pool.map(outlook_road, ROADS, [y] * len(ROADS), [start] * len(ROADS)), ignore_index=True)
    if out[[*METHODS, *OBJECTIVES]].isna().any().any():
        raise SystemExit("missing values in the outlook")
    path = f"data/processed/outlook_{args.period}.csv"
    out.to_csv(path, index=False, float_format="%.3f")
    print(f"{len(out)} values -> {path}\n")
    if args.period != "future":
        report(out, args.period)


if __name__ == "__main__":
    main()
