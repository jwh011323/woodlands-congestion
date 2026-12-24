"""
Show when the roads are full: by weekday and hour, and around long weekends.

Ordinary days are the days that are neither a public holiday in Singapore or
Johor nor next to one. The usual score of a road is its mean over ordinary
days at the same weekday and half hour. Holidays are described by their
difference from that, so a holiday on a Monday is compared with Mondays.

A long weekend is a run of three days off in Singapore (weekend and public
holiday). Those from Friday to Sunday and those from Saturday to Monday are
shown apart, each with the working day before and after, because the same
weekday plays a different part in them.

Input:  data/processed/congestion.csv, config/public_holidays.csv
Output: docs/figures/week_pattern.png, docs/figures/long_weekends.png,
        docs/figures/week_pattern.csv, docs/figures/long_weekends.csv

Usage:
    python src/analyze_congestion.py
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROADS = {
    "causeway_road_to_my": "To Malaysia: road to the checkpoint",
    "causeway_to_sg": "To Singapore: Causeway, main lanes",
    "flyover_to_my": "To Malaysia: flyover, car lane",
    "causeway_fenced_to_sg": "To Singapore: Causeway, lane beside the railway",
    "flyover_motorcycles_to_my": "To Malaysia: flyover, motorcycle lane",
    "causeway_to_my": "To Malaysia: Causeway, car lanes",
}
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
INK, INK2 = "#191919", "#666666"
SEQ = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
DIV = ["#1b64be", "#efefef", "#ec4647"]  # poles and midpoint
BLUES = LinearSegmentedColormap.from_list("blues", SEQ)
DIVERGING = LinearSegmentedColormap.from_list("blue_red", DIV)


def usual(d: pd.DataFrame, holidays: pd.DataFrame) -> pd.DataFrame:
    """Add the usual score, from ordinary days at the same weekday and half hour."""
    near = {day + pd.Timedelta(days=k) for day in holidays["date"] for k in (-1, 0, 1)}
    d["ordinary"] = ~d["date"].isin(near)
    keys = ["zone", "weekday", "slot"]
    base = d[d["ordinary"]].groupby(keys)["score"].mean().rename("usual")
    d = d.join(base, on=keys)
    d["extra"] = d["score"] - d["usual"]
    return d


def long_weekends(holidays: pd.DataFrame, first, last) -> pd.DataFrame:
    """Each date in or next to a run of 3+ days off in Singapore, with the run it belongs to."""
    days = pd.date_range(first - pd.Timedelta(days=7), last + pd.Timedelta(days=7))
    off = pd.Series(days.weekday >= 5, index=days) | days.isin(holidays.loc[holidays["country"] == "SG", "date"])
    run = (off != off.shift()).cumsum()
    rows = []
    for _, g in off[off].groupby(run[off]):
        if len(g) >= 3:
            start, end = g.index[0], g.index[-1]
            kind = f"{DAYS[start.weekday()]}-{DAYS[end.weekday()]}"
            for day in pd.date_range(start - pd.Timedelta(days=1), end + pd.Timedelta(days=1)):
                rows.append((day, kind, start, (day - start).days))
    w = pd.DataFrame(rows, columns=["date", "weekend", "start", "day"])
    return w[w["date"].between(first, last)]


def heatmaps(tables: dict, path: Path, title: str, note: str, bar: str, cmap, lo, hi):
    rows = max(len(t) for t in tables.values())
    n = (len(tables) + 1) // 2
    fig, axes = plt.subplots(n, 2, figsize=(13, 1.5 + n * (0.95 + 0.27 * rows)), sharex=True, layout="constrained")
    for ax, (name, t) in zip(axes.flat, tables.items()):
        im = ax.pcolormesh(np.arange(25), np.arange(len(t) + 1), t.to_numpy(), cmap=cmap, vmin=lo, vmax=hi,
                           edgecolors="white", linewidth=1.5)
        ax.set_yticks(np.arange(len(t)) + 0.5, t.index)
        ax.set_xticks(range(0, 25, 3), [f"{h:02d}" for h in range(0, 25, 3)])
        ax.invert_yaxis()
        ax.set_title(name, loc="left", fontsize=11, color=INK)
        ax.tick_params(length=0, labelcolor=INK2, labelbottom=True)
        ax.spines[:].set_visible(False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=15, fontweight="bold", color=INK)
    fig.supxlabel(note, x=0.01, ha="left", fontsize=9.5, color=INK2)
    cb = fig.colorbar(im, ax=axes, shrink=0.5, aspect=25, pad=0.015)
    cb.set_label(bar, color=INK2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelcolor=INK2)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--congestion", default="data/processed/congestion.csv")
    p.add_argument("--holidays", default="config/public_holidays.csv")
    p.add_argument("--out", default="docs/figures")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    d = pd.read_csv(args.congestion, dtype={"camera_id": str}, parse_dates=["query_time"])
    d = d[d["zone"].isin(ROADS)]
    t = d["query_time"].dt
    d = d.assign(date=t.normalize(), hour=t.hour, slot=t.hour * 2 + t.minute // 30, weekday=t.weekday)
    holidays = pd.read_csv(args.holidays, parse_dates=["date"])
    d = usual(d, holidays)

    o = d[d["ordinary"]]
    week = o.pivot_table(index=["zone", "weekday"], columns="hour", values="score")
    week.rename(index=dict(enumerate(DAYS)), level=1).round(1).to_csv(out / "week_pattern.csv")
    heatmaps({name: week.loc[z].set_axis(DAYS) for z, name in ROADS.items()}, out / "week_pattern.png",
             "How full the roads are in an ordinary week",
             f"Mean score by hour of day over {o['date'].nunique()} ordinary days, Jan 2025 to Dec 2026. "
             "0 = empty, 100 = all lanes queued. Public holidays and the days next to them are left out.",
             "Score", BLUES, 0, 100)

    weekends = long_weekends(holidays, d["date"].min(), d["date"].max())
    w = d.merge(weekends, on="date")
    # Every date counts the same, however many of its photos were usable.
    keys = ["zone", "weekend", "day", "hour"]
    extra = w.groupby([*keys, "date"])["extra"].mean().groupby(keys).mean().unstack()
    extra.round(1).to_csv(out / "long_weekends.csv")
    counts = weekends.groupby("weekend")["start"].nunique()
    tables = {}
    for z in [z for z in ROADS if not z.startswith("flyover")]:
        for kind, n in counts.items():
            t = extra.loc[z, kind]
            first = DAYS.index(kind[:3])
            off = [f"{DAYS[(first + k) % 7]}{' (off)' if 0 <= k < len(t) - 2 else ''}" for k in t.index]
            tables[f"{ROADS[z]}, {kind} off ({n})"] = t.set_axis(off)
    heatmaps(tables, out / "long_weekends.png", "How long weekends change the roads",
             "Difference from the usual score at the same weekday and hour. Red = fuller than usual, blue = emptier. "
             "In brackets: number of long weekends, few enough that one unusual day shows.",
             "Points above or below usual", DIVERGING, -80, 80)
    full = d.groupby("zone")["score"].agg(at_100=lambda x: 100 * (x >= 100).mean())
    print(f"{o['date'].nunique()} ordinary days, long weekends: {counts.to_dict()} -> {out}")
    print(f"Share of photos at the maximum score (%):\n{full.round(1).to_string()}")


if __name__ == "__main__":
    main()
