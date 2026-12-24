"""
Forecast the congestion score of each road and compare the methods.

Every forecast for a time uses only the scores known 30 minutes, 2 hours or 24
hours earlier and the calendar, which is known ahead.

  last value     the latest score when the forecast is made
  last week      the score at the same time one week earlier
  usual          typical score at the same weekday and time over the past 16
                 weeks, without days in or next to public holidays
  linear         linear regression on the usual score, how far the roads were
                 from it lately, and holidays
  LightGBM       gradient-boosted trees on the same kind of information

Scores are often near 0 or 100, so the best guess depends on what counts as a
small error. Each method is therefore fitted twice: for the mean absolute error
(median of the usual scores, least absolute deviations) and for the root mean
squared error (mean, least squares). Each fit is judged by its own measure.

The data is split by time. Settings were chosen on the validation period with
models fitted on everything before it. For the test period the models are
fitted again on everything before that, once.

  before 2026-01-01          training
  2026-01-01 to 2026-05-31   validation
  2026-06-01 to 2026-12-19   test

Input:  data/processed/congestion.csv, config/*_holidays.csv
Output: data/processed/forecast_<period>.csv   score (empty without a usable photo) and forecasts (absolute-error fit)
        data/processed/forecast_error_<period>.csv   errors per measure, horizon and road

Usage:
    python src/forecast.py --period val
    python src/forecast.py --period test

LightGBM needs the OpenMP library; on macOS: brew install libomp
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import lightgbm as lgb
import numpy as np
import pandas as pd

QUEUES = ["causeway_road_to_my", "flyover_to_my", "flyover_motorcycles_to_my", "causeway_to_my",
          "causeway_to_sg", "causeway_fenced_to_sg"]
ROADS = [*QUEUES, "bke_to_sg", "city_to_sg"]  # the last two leave the checkpoint and rarely queue
METHODS = ["last value", "last week", "usual", "linear", "LightGBM"]
HORIZONS = {"30 min": 1, "2 h": 4, "24 h": 48}  # in steps of 30 minutes
DAY, WEEK = 48, 336
PERIODS = {"val": ("2026-01-01", "2026-06-01"), "test": ("2026-06-01", "2026-12-20")}

# Chosen on the validation period.
USUAL_WEEKS = 16
TREES = {"learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 100, "feature_fraction": 0.5,
         "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 5.0, "seed": 0, "deterministic": True,
         "force_row_wise": True, "num_threads": 2, "verbose": -1}
ROUNDS = 200


def calendar(index: pd.DatetimeIndex) -> pd.DataFrame:
    """What is known in advance about each time."""
    public = pd.read_csv("config/public_holidays.csv", parse_dates=["date"])
    school = pd.read_csv("config/school_holidays.csv", parse_dates=["start", "end"])
    days = pd.date_range(index[0].normalize() - pd.Timedelta(days=10), index[-1].normalize() + pd.Timedelta(days=10))
    d = pd.DataFrame(index=days)
    for c in ("SG", "MY"):
        d[f"holiday_{c}"] = days.isin(public.loc[public["country"] == c, "date"]).astype(int)
        off = (days.weekday >= 5) | (d[f"holiday_{c}"] == 1)
        run = (off != off.shift()).cumsum()
        d[f"off_{c}"] = off.astype(int)
        d[f"run_length_{c}"] = run.map(run.value_counts()).where(off, 0)
        d[f"run_day_{c}"] = (run.groupby(run).cumcount() + 1).where(off, 0)
        d[f"next_run_{c}"] = d[f"run_length_{c}"].shift(-1).fillna(0)
        d[f"last_run_{c}"] = d[f"run_length_{c}"].shift(1).fillna(0)
        d[f"school_{c}"] = 0
        for s in school[school["country"] == c].itertuples():
            d.loc[s.start:s.end, f"school_{c}"] = 1
    any_holiday = d["holiday_SG"] | d["holiday_MY"]
    d["near_holiday"] = any_holiday.rolling(3, center=True, min_periods=1).max().astype(int)
    out = d.reindex(index.normalize()).set_axis(index)
    out.insert(0, "slot", index.hour * 2 + index.minute // 30)
    out.insert(1, "weekday", index.weekday)
    return out


def holiday_effects(cal: pd.DataFrame) -> pd.DataFrame:
    """Generic holiday terms by 3-hour block; single holidays occur too rarely to fit each."""
    kinds = {
        "sg": cal["holiday_SG"], "my": cal["holiday_MY"],
        "first": (cal["run_length_SG"] >= 3) & (cal["run_day_SG"] == 1),
        "middle": (cal["run_length_SG"] >= 3) & (cal["run_day_SG"] > 1) & (cal["run_day_SG"] < cal["run_length_SG"]),
        "last": (cal["run_length_SG"] >= 3) & (cal["run_day_SG"] == cal["run_length_SG"]),
        "before": (cal["off_SG"] == 0) & (cal["next_run_SG"] >= 3),
        "after": (cal["off_SG"] == 0) & (cal["last_run_SG"] >= 3),
        "school_sg": cal["school_SG"], "school_my": cal["school_MY"],
    }
    block = cal["slot"] // 6
    return pd.DataFrame({f"{k}_{b}": v.astype(float) * (block == b) for k, v in kinds.items() for b in range(8)})


def usual_score(y: pd.DataFrame, cal: pd.DataFrame, how: str) -> pd.DataFrame:
    """Median or mean at the same weekday and time over the past weeks; nothing newer than a week."""
    plain = y.where(cal["near_holiday"] == 0)
    slot = [cal["weekday"], cal["slot"]]
    past = plain.groupby(slot).shift().groupby(slot).rolling(USUAL_WEEKS, min_periods=1).agg(how)
    return past.droplevel([0, 1]).sort_index()


def linear(y: pd.DataFrame, usual: dict, holidays: pd.DataFrame, road: str, h: int, start, loss: str) -> pd.Series:
    gap = y - usual["mean"]
    known = gap.ffill(limit=4).shift(h)
    x = pd.DataFrame({"one": 1.0, "median": usual["median"][road], "mean": usual["mean"][road]}, index=y.index)
    for k in (1, 2):
        x[f"gap_{k}"] = known[road].shift(k)
    x["gap_day"] = gap[road].rolling(DAY, min_periods=12).mean().shift(h)
    x["gap_same_time"] = gap[road].rolling(5, min_periods=1).mean().shift(max(h, DAY))
    x = pd.concat([x, known, holidays], axis=1)
    penalty = np.diag([20.0 if c in holidays else 1e-6 for c in x])  # shrink effects seen on few days
    fit = (y[road].notna() & x["mean"].notna() & (y.index < start)).to_numpy()
    x = x.fillna(0).to_numpy()
    a, b = x[fit], y[road].to_numpy()[fit]
    beta = np.linalg.solve(a.T @ a + penalty, a.T @ b)
    if loss == "mae":  # least absolute deviations by reweighted least squares
        for _ in range(30):
            weighted = a / np.maximum(np.abs(b - a @ beta), 0.5)[:, None]
            beta = np.linalg.solve(weighted.T @ a + 0.05 * penalty, weighted.T @ b)
    return pd.Series(x @ beta, y.index)


def features(y: pd.DataFrame, usual: pd.DataFrame, cal: pd.DataFrame, road: str, h: int) -> pd.DataFrame:
    """Row t holds what is known h steps before t, and the calendar of t."""
    gap = y - usual
    f = cal.drop(columns="near_holiday")
    f["usual"] = usual[road]
    f["usual_change"] = usual[road] - usual[road].shift(h)
    for k in (0, 1, 2, 3, 5):
        f[f"score_{k}"] = y[road].shift(h + k)
    f["last_day"] = y[road].shift(max(h, DAY))
    f["last_week"] = y[road].shift(WEEK)
    for other in y:
        f[f"gap_{other}"] = gap[other].shift(h)
        f[f"gap_3h_{other}"] = gap[other].rolling(6, min_periods=1).mean().shift(h)
    f["gap_day"] = gap[road].rolling(DAY, min_periods=12).mean().shift(h)
    f["gap_week"] = gap[road].rolling(WEEK, min_periods=48).mean().shift(h)
    f["gap_same_time"] = gap[road].rolling(5, min_periods=1).mean().shift(max(h, DAY))
    return f


def trees(y: pd.DataFrame, usual: pd.DataFrame, cal: pd.DataFrame, road: str, h: int, start, loss: str) -> pd.Series:
    x = features(y, usual, cal, road, h)
    fit = y[road].notna() & (y.index < start) & (y.index >= y.index[0] + pd.Timedelta(weeks=4))
    params = {**TREES, "objective": {"mae": "l1", "rmse": "l2"}[loss]}
    model = lgb.train(params, lgb.Dataset(x[fit], y.loc[fit, road]), ROUNDS)
    use = y.index >= start
    return pd.Series(model.predict(x[use]), y.index[use])


def load(path: str, end) -> pd.DataFrame:
    d = pd.read_csv(path, parse_dates=["query_time"])
    y = d.pivot(index="query_time", columns="zone", values="score")[ROADS].asfreq("30min")
    return y[y.index < end]


def forecast_road(road: str, y: pd.DataFrame, start) -> pd.DataFrame:
    cal = calendar(y.index)
    holidays = holiday_effects(cal)
    usual = {how: usual_score(y, cal, how) for how in ("mean", "median")}
    parts = []
    for loss in ("mae", "rmse"):
        for name, h in HORIZONS.items():
            f = pd.DataFrame({
                "score": y[road],
                "last value": y[road].ffill().shift(h),
                "last week": y[road].ffill().shift(WEEK),
                "usual": usual["median" if loss == "mae" else "mean"][road],
                "linear": linear(y, usual, holidays, road, h, start, loss),
            })[start:]
            f["LightGBM"] = trees(y, usual["mean"], cal, road, h, start, loss)
            f[METHODS] = f[METHODS].clip(0, 100)
            parts.append(f.assign(measure=loss, zone=road, horizon=name).rename_axis("query_time").reset_index())
    return pd.concat(parts)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--congestion", default="data/processed/congestion.csv")
    p.add_argument("--period", choices=PERIODS, default="val")
    args = p.parse_args()
    start, end = map(pd.Timestamp, PERIODS[args.period])
    y = load(args.congestion, end)

    with ProcessPoolExecutor(3) as pool:
        out = pd.concat(pool.map(forecast_road, ROADS, [y] * len(ROADS), [start] * len(ROADS)))
    if out[METHODS].isna().any().any():
        raise SystemExit(f"missing forecasts:\n{out[METHODS].isna().sum()}")

    path = f"data/processed/forecast_{args.period}.csv"
    out[out["measure"] == "mae"].drop(columns="measure").round(2).to_csv(path, index=False)
    out = out.dropna(subset=["score"])  # judged only where the road was really seen
    for c, values in (("measure", ["mae", "rmse"]), ("horizon", HORIZONS), ("zone", ROADS)):
        out[c] = pd.Categorical(out[c], values)
    error = out[METHODS].sub(out["score"], axis=0)
    by = [out["measure"], out["horizon"], out["zone"]]
    table = pd.concat({"mae": error.abs().groupby(by, observed=True).mean().loc["mae"],
                       "rmse": (error**2).groupby(by, observed=True).mean().loc["rmse"] ** 0.5}, names=["measure"])
    table.round(2).to_csv(f"data/processed/forecast_error_{args.period}.csv")
    print(f"{args.period}: {len(out) // 2} forecasts -> {path}\nError in points, per road")
    print(table.round(1).to_string())
    print("Mean of the six roads that queue")
    print(table[table.index.isin(QUEUES, level="zone")].groupby(["measure", "horizon"], observed=True).mean().round(2).to_string())


if __name__ == "__main__":
    main()
