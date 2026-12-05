"""Event study: put each release on the first trading day the market could react to it, then
measure abnormal returns against the market, with a beta estimated only on data before the event.

Abnormal return = r - beta * r_market. The market model's intercept (the stock's pre-event alpha) is
estimated but not subtracted: carried forward over a 60-day window it turns past winners into
mechanical post-event losers. In this sample the releases with the most positive tone came from
stocks with a pre-event alpha of +9% a year, which manufactured a spurious negative drift.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ESTIMATION = (-260, -21)  # trading days relative to day 0; ends before the pre-release window
MIN_ESTIMATION_DAYS = 120
WINDOWS = {"car_pre": (-20, -2), "car_0_1": (0, 1), "car_2_20": (2, 20), "car_2_60": (2, 60)}
PATH_DAYS = (-5, 60)  # the daily CAR path kept for the event-study chart


def event_day(accepted: pd.Timestamp, trading_days: pd.DatetimeIndex, pre_market: bool = False) -> pd.Timestamp | None:
    """First trading day whose close reflects the release.

    Accepted after the 16:00 New York close: the next trading day. Before the close on a trading
    day: that same day (releases filed before the open are almost all of them). Non-trading days
    roll forward. `pre_market` is for companies that publish before the open but file after the close.
    """
    t = accepted.tz_convert("America/New_York")
    day = pd.Timestamp(t.date())
    if t.hour >= 16 and not pre_market:
        day += pd.Timedelta(days=1)
    i = trading_days.searchsorted(day)
    return trading_days[i] if i < len(trading_days) else None


def daily_returns(prices: dict[str, pd.Series]) -> pd.DataFrame:
    return pd.DataFrame(prices).sort_index().pct_change(fill_method=None)


def event_returns(r: pd.Series, m: pd.Series, day0: pd.Timestamp) -> dict | None:
    """Beta-adjusted abnormal returns around one event: CARs, the CAR path and volatility.
    `car_2_60_alpha` keeps the market-model intercept, for the robustness check."""
    df = pd.concat({"r": r, "m": m}, axis=1).dropna()
    if day0 not in df.index:
        return None
    i0 = df.index.get_loc(day0)
    est = df.iloc[max(0, i0 + ESTIMATION[0]):max(0, i0 + ESTIMATION[1] + 1)]
    if len(est) < MIN_ESTIMATION_DAYS or i0 + 1 >= len(df):
        return None
    beta, alpha = np.polyfit(est["m"], est["r"], 1)
    ar = df["r"] - beta * df["m"]
    out = {"alpha": alpha, "beta": beta}
    for name, (a, b) in WINDOWS.items():
        lo, hi = i0 + a, i0 + b
        out[name] = float(ar.iloc[lo:hi + 1].sum()) if lo >= 0 and hi < len(df) else np.nan
    out["car_2_60_alpha"] = out["car_2_60"] - 59 * alpha if not np.isnan(out["car_2_60"]) else np.nan
    lo, hi = i0 + PATH_DAYS[0], i0 + PATH_DAYS[1]
    if lo >= 0 and hi < len(df):
        out["path"] = ar.iloc[lo:hi + 1].cumsum().to_numpy()
    pre = df["r"].iloc[max(0, i0 - 21):i0 - 1]  # days -21 to -2: as long as the post window, and
    post = df["r"].iloc[i0 + 2:i0 + 22]  # clear of the previous quarter's release (~63 days back)
    if pre.notna().sum() == 20 and post.notna().sum() == 20:
        out["vol_pre"] = float(pre.std() * np.sqrt(252))
        out["vol_post"] = float(post.std() * np.sqrt(252))
    return out
