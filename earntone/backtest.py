"""Calendar-time long-short portfolios on release tone, with no look-ahead.

A release enters the portfolio at the close of day +1 (one full session after the market could
first react) and is held for H trading days. Its tone is ranked against the previous 400
releases only, so the cut-offs never use releases that had not happened yet.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd

LOOKBACK_EVENTS = 400
MIN_HISTORY = 100


def past_percentile(events: pd.DataFrame, col: str) -> pd.Series:
    """Percentile of each release's `col` among the previous LOOKBACK_EVENTS releases (by day 0)."""
    ev = events.sort_values("day0")
    vals, days = ev[col].to_numpy(float), ev["day0"].to_numpy()
    out = np.full(len(ev), np.nan)
    for i in range(len(ev)):
        j = np.searchsorted(days, days[i], side="left")  # strictly earlier day 0
        past = vals[max(0, j - LOOKBACK_EVENTS):j]
        past = past[~np.isnan(past)]
        if len(past) >= MIN_HISTORY and not np.isnan(vals[i]):
            out[i] = (past < vals[i]).mean()
    return pd.Series(out, index=ev.index).reindex(events.index)


@dataclass(frozen=True)
class Variant:
    signal: str  # tone | tone_change | tone_lead
    hold: int  # trading days
    q: float  # top and bottom fraction

    @property
    def name(self) -> str:
        return f"{self.signal}-H{self.hold}-q{int(self.q * 100)}"


SIGNALS = ["tone", "tone_change", "tone_lead"]
VARIANTS = [Variant(s, h, q) for s, h, q in itertools.product(SIGNALS, (5, 20, 60), (0.2, 0.3))]


def weights(events: pd.DataFrame, pct: pd.Series, days: pd.DatetimeIndex, tickers, v: Variant) -> pd.DataFrame:
    """Daily target weights: +1 spread over the long releases held that day, -1 over the shorts."""
    long_ = np.zeros((len(days), len(tickers)))
    short = np.zeros_like(long_)
    col = {t: k for k, t in enumerate(tickers)}
    for (_, e), p in zip(events.iterrows(), pct):
        if np.isnan(p) or e["ticker"] not in col:
            continue
        i0 = days.searchsorted(e["day0"])
        lo, hi = i0 + 2, min(i0 + 2 + v.hold, len(days))
        if p >= 1 - v.q:
            long_[lo:hi, col[e["ticker"]]] += 1
        elif p < v.q:
            short[lo:hi, col[e["ticker"]]] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        w = np.nan_to_num(long_ / long_.sum(1, keepdims=True)) - np.nan_to_num(short / short.sum(1, keepdims=True))
    both = (long_.sum(1) > 0) & (short.sum(1) > 0)
    w[~both] = 0.0  # no half-hedged days: hold cash until both legs exist
    return pd.DataFrame(w, index=days, columns=tickers)


def portfolio_returns(W: pd.DataFrame, R: pd.DataFrame, cost_bps: float = 10) -> pd.Series:
    """Daily return of target weights W on returns R, minus costs on the change in weights."""
    R = R.reindex(index=W.index, columns=W.columns).fillna(0.0)
    gross = (W * R).sum(1)
    turnover = W.diff().fillna(W).abs().sum(1)  # the first day pays for opening the book
    return gross - cost_bps / 1e4 * turnover


def summary(r: pd.Series) -> dict:
    r = r.dropna()
    active = r[r != 0]
    wealth = (1 + r).cumprod()
    return {"ann_return": float(r.mean() * 252), "ann_vol": float(r.std() * np.sqrt(252)),
            "sharpe": float(r.mean() / r.std() * np.sqrt(252)) if r.std() > 0 else np.nan,
            "t": float(r.mean() / r.std() * np.sqrt(len(r))) if r.std() > 0 else np.nan,
            "max_drawdown": float((wealth / wealth.cummax() - 1).min()), "days_invested": float(len(active) / len(r))}
