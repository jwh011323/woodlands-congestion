"""
Draw the results of forecast.py for the test period.

forecast_error.png  mean absolute error of each method, six roads that queue
forecast_week.png   score and day-ahead forecast in an average week: the week
                    whose error is the median of all test weeks

Input:  data/processed/forecast_test.csv
Output: docs/figures/forecast_error.png, forecast_error.csv, forecast_week.png

Usage:
    python src/plot_forecast.py
"""

from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

QUEUES = ["causeway_road_to_my", "flyover_to_my", "flyover_motorcycles_to_my", "causeway_to_my",
          "causeway_to_sg", "causeway_fenced_to_sg"]
METHODS = {"last value": "Latest score", "last week": "Same time last week", "usual": "Usual score",
           "linear": "Linear regression", "LightGBM": "LightGBM"}
HORIZONS = {"30 min": "30 minutes ahead", "2 h": "2 hours ahead", "24 h": "1 day ahead"}
SHOWN = {"causeway_road_to_my": "To Malaysia: road to the checkpoint",
         "causeway_to_sg": "To Singapore: Causeway, main lanes"}
INK, INK2, GRID, GRAY, BLUE = "#191919", "#666666", "#e7e7e7", "#b4b4b4", "#2370cd"
OUT = Path("docs/figures")


def tidy(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelcolor=INK2)


def errors(d: pd.DataFrame):
    table = d[list(METHODS)].sub(d["score"], axis=0).abs().groupby([d["horizon"], d["zone"]]).mean()
    table.round(2).to_csv(OUT / "forecast_error.csv")
    mean = table.groupby("horizon").mean()
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharex=True, sharey=True, layout="constrained")
    for ax, (h, title) in zip(axes, HORIZONS.items()):
        v = mean.loc[h, list(METHODS)]
        bars = ax.barh(list(METHODS.values()), v, height=0.62, color=[GRAY] * 4 + [BLUE])
        ax.bar_label(bars, fmt="%.1f", padding=4, color=INK)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xlim(0, 27)
        ax.set_xticks([])
        tidy(ax)
    axes[0].invert_yaxis()
    fig.suptitle("How far off the forecasts are", x=0.01, ha="left", fontsize=15, fontweight="bold", color=INK)
    fig.supxlabel(f"Mean absolute error in points of the 0-100 score, six roads, {d['query_time'].min():%b %Y} to "
                  f"{d['query_time'].max():%b %Y} (not used for training). Shorter is better.",
                  x=0.01, ha="left", fontsize=9.5, color=INK2)
    fig.savefig(OUT / "forecast_error.png", dpi=150, facecolor="white")


def week(d: pd.DataFrame):
    d = d[(d["horizon"] == "24 h") & d["zone"].isin(SHOWN)]
    monday = d["query_time"].dt.normalize() - pd.to_timedelta(d["query_time"].dt.day_of_week, unit="D")
    error = (d["LightGBM"] - d["score"]).abs().groupby(monday).agg(["mean", "size"])
    error = error[error["size"] > 0.9 * 2 * 336]["mean"].sort_values()
    first = error.index[len(error) // 2]
    fig, axes = plt.subplots(2, 1, figsize=(12, 5.6), sharex=True, sharey=True, layout="constrained")
    for ax, (zone, title) in zip(axes, SHOWN.items()):
        g = d[(monday == first) & (d["zone"] == zone)].set_index("query_time").asfreq("30min")
        ax.plot(g.index, g["score"], ".", ms=5, color="#8c8c8c", label="Score from the photos")
        ax.plot(g.index, g["LightGBM"], color=BLUE, lw=2, label="LightGBM, 1 day ahead")
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_yticks([0, 50, 100])
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xlim(first, first + pd.Timedelta(days=7))
        ax.set_xticks(pd.date_range(first, periods=7))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %-d %b"))
        for label in ax.get_xticklabels():
            label.set_ha("left")
        tidy(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncols=2, frameon=False, labelcolor=INK2)
    fig.suptitle("An average week, forecast one day ahead", x=0.01, ha="left", fontsize=15, fontweight="bold", color=INK)
    fig.supxlabel(f"Week from {first:%-d %B %Y}, with the median error of {len(error)} test weeks ({error[first]:.0f} points on these two roads).",
                  x=0.01, ha="left", fontsize=9.5, color=INK2)
    fig.savefig(OUT / "forecast_week.png", dpi=150, facecolor="white")


def main():
    d = pd.read_csv("data/processed/forecast_test.csv", parse_dates=["query_time"])
    d = d[d["zone"].isin(QUEUES)].dropna(subset=["score"])
    OUT.mkdir(parents=True, exist_ok=True)
    errors(d)
    week(d)


if __name__ == "__main__":
    main()
