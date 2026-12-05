"""README figures: static PNG, the validated palette of the other portfolio repos, direct labels."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .events import PATH_DAYS  # noqa: E402

INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e2dc", "#fcfcfb"
BLUE, ORANGE, NEUTRAL = "#2a78d6", "#eb6834", "#b4b2aa"
# Tone quintiles diverge from negative (orange) through a neutral middle to positive (blue).
QUINTILE = {1: ORANGE, 2: "#eba88b", 3: NEUTRAL, 4: "#8bb0dc", 5: BLUE}
QNAME = {1: "most negative fifth", 2: "2nd", 3: "middle", 4: "4th", 5: "most positive fifth"}

plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                     "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "normal"})


def _style(ax, grid="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)


def car_paths(ev: pd.DataFrame, paths: np.ndarray, out):
    days = np.arange(PATH_DAYS[0], PATH_DAYS[1] + 1)
    fig, ax = plt.subplots(figsize=(7.8, 4.0), dpi=160)
    ax.axvspan(-0.5, 1.5, color=GRID, lw=0)
    ax.text(0.5, 0.98, "release\n(days 0-1)", transform=ax.get_xaxis_transform(), ha="center", va="top",
            fontsize=7, color=INK2)
    for q in (1, 2, 3, 4, 5):
        p = np.nanmean(paths[(ev["q_tone"] == q).to_numpy()], axis=0) * 100
        ax.plot(days, p, color=QUINTILE[q], lw=2 if q in (1, 5) else 1.3)
        end = round(p[-1], 1) + 0.0  # no "-0.0"
        ax.text(days[-1] + 1, p[-1], f"{QNAME[q]}  {end:+.1f}%", va="center", fontsize=7.5, color=INK)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlim(days[0], days[-1] + 22)
    ax.set_xlabel("trading days after the release", color=INK2, fontsize=8)
    ax.set_ylabel("cumulative abnormal return, %", color=INK2, fontsize=8)
    ax.set_title("Average abnormal return by release tone (fifths ranked within each quarter)", loc="left", color=INK)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / "car_paths.png")
    plt.close(fig)


def tone_over_time(ev: pd.DataFrame, out):
    g = ev.groupby("quarter")["tone"]
    q = pd.DataFrame({"median": g.median(), "lo": g.quantile(0.25), "hi": g.quantile(0.75)})
    x = pd.PeriodIndex(q.index, freq="Q").to_timestamp()
    fig, ax = plt.subplots(figsize=(7.8, 3.4), dpi=160)
    ax.fill_between(x, q["lo"], q["hi"], color=BLUE, alpha=0.15, lw=0)
    ax.plot(x, q["median"], color=BLUE, lw=2)
    low = q["median"].idxmin()
    lx = pd.Period(low, freq="Q").to_timestamp()
    ax.annotate(f"{low}: {q['median'].min():.2f}", (lx, q["median"].min()), xytext=(12, -14),
                textcoords="offset points", fontsize=7.5, color=INK, arrowprops={"arrowstyle": "-", "color": INK2})
    ax.set_ylabel("tone: mean P(positive) - P(negative)", color=INK2, fontsize=8)
    ax.set_title("Tone of earnings releases, median and middle half of companies each quarter", loc="left", color=INK)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / "tone_over_time.png")
    plt.close(fig)


def strategies(M: pd.DataFrame, res: dict, out):
    bt = res["backtest"]
    fig, ax = plt.subplots(figsize=(7.8, 4.0), dpi=160)
    x = pd.to_datetime(M.index)
    for name in M:
        if name not in (bt["primary"], bt["best"]):
            ax.plot(x, (1 + M[name]).cumprod(), color=NEUTRAL, lw=0.7, alpha=0.8)
    lines = [(bt["primary"], BLUE, "primary (chosen in advance)")]
    if bt["best"] == bt["primary"]:
        lines = [(bt["primary"], BLUE, "primary (chosen in advance), also the best of 18")]
    else:
        lines.insert(0, (bt["best"], ORANGE, "best of 18 in hindsight"))
    for name, color, label in lines:
        w = (1 + M[name]).cumprod()
        ax.plot(x, w, color=color, lw=2)
        ax.text(x[-1], w.iloc[-1], f"  {label}: {name}  ×{w.iloc[-1]:.2f}", va="center", fontsize=7.5, color=INK)
    ax.axhline(1, color=INK2, lw=0.8)
    lo, hi = ax.get_xlim()
    ax.set_xlim(lo, hi + (hi - lo) * 0.45)
    years = range(x[0].year + 1, x[-1].year + 1, 2)
    ax.set_xticks([pd.Timestamp(f"{y}-01-01") for y in years], [str(y) for y in years])
    ax.set_ylabel("growth of 1, after 10 bp costs", color=INK2, fontsize=8)
    ax.set_title("Long most positive releases, short most negative: 18 variants (gray)", loc="left", color=INK)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / "strategies.png")
    plt.close(fig)


def plot_all(ev, paths, M, res, out):
    car_paths(ev, paths, out)
    tone_over_time(ev, out)
    strategies(M, res, out)
