"""Join tone and prices, run the event study, the regressions and the portfolio backtests."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import data
from .backtest import VARIANTS, Variant, past_percentile, portfolio_returns, summary, weights
from .events import PATH_DAYS, daily_returns, event_day, event_returns
from .stats import deflated_sharpe, mean_t, ols

MIN_SENTENCES = 5
PRIMARY = Variant("tone", 60, 0.2)  # declared before the first backtest run: 60-day drift, top/bottom 20%
FACTORS = ["Mkt-RF", "SMB", "HML", "UMD"]
NEAR_DAYS = 45  # exhibits this close together belong to the same quarter's reporting
# Companies that publish results before the open but whose 8-K EDGAR accepts after the close.
PRE_MARKET_FILERS = {"SCHW"}
MAX_PLAIN_RETURN = 0.25  # bigger moves, also against the market, on a day without company news: data errors


def pick_releases(ev: pd.DataFrame) -> pd.DataFrame:
    """One results release per company and quarter. An exhibit is dropped when another one from the same
    company within NEAR_DAYS reads more like a results release (supplements, call transcripts, delivery
    reports, pre-announcements), or when its headline says plainly that it is not one."""
    score = 2 * ev["results_like"].astype(int) - 2 * ev["not_results"].astype(int) - ev["dividend_only"].astype(int)
    keep = pd.Series(True, index=ev.index)
    for _, g in ev.groupby("ticker"):
        t = g["accepted"]
        for i in g.index:
            near = g.index[((t - t[i]).abs() <= pd.Timedelta(days=NEAR_DAYS)) & (g.index != i)]
            better = (score[near] > score[i]) | ((score[near] == score[i]) & (g.loc[near, "n_sentences"] > g.at[i, "n_sentences"]))
            keep[i] = not better.any()
    plainly_not = (ev["not_results"] & ~ev["results_like"]) | ev["dividend_only"]
    return ev[keep & ~plainly_not]


def clean_returns(R: pd.DataFrame, news: pd.DataFrame, m: pd.Series) -> tuple[pd.DataFrame, int]:
    """Blank daily returns that beat or trail the market by more than MAX_PLAIN_RETURN on a day with no item
    2.02 filing from the company within a day: data errors such as a mishandled spin-off, not news."""
    R = R.copy()
    near = pd.DataFrame(False, index=R.index, columns=R.columns)
    for e in news.itertuples():
        if e.ticker in near:
            i = R.index.get_indexer([e.day0])[0]
            if i >= 0:
                near.iloc[max(0, i - 1):i + 2, near.columns.get_loc(e.ticker)] = True
    excess = R.sub(m.reindex(R.index), axis=0)
    bad = (R.abs() > MAX_PLAIN_RETURN) & (excess.abs() > MAX_PLAIN_RETURN) & ~near
    return R.mask(bad), int(bad.sum().sum())


def build_events(filings: pd.DataFrame, tone: pd.DataFrame, R: pd.DataFrame, m: pd.Series):
    """Events with abnormal returns, the daily CAR paths, and the cleaned return panel."""
    days = m.dropna().index
    filings = filings.assign(day0=[event_day(a, days, pre_market=t in PRE_MARKET_FILERS)
                                   for a, t in zip(filings["accepted"], filings["ticker"])])
    R, n_blanked = clean_returns(R, filings.dropna(subset=["day0"]), m)  # every item 2.02 filing is news
    ev = pick_releases(filings.merge(tone, on="accession"))
    ev = ev[ev["n_sentences"] >= MIN_SENTENCES].dropna(subset=["day0"]).sort_values(["day0", "accepted"])
    ev = ev.drop_duplicates(["ticker", "day0"], keep="last")  # the later of two same-day filings
    rows, paths = [], []
    for e in ev.itertuples():
        if e.ticker not in R:
            continue
        out = event_returns(R[e.ticker], m, e.day0)
        if out is None:
            continue
        paths.append(out.pop("path", np.full(PATH_DAYS[1] - PATH_DAYS[0] + 1, np.nan)))
        rows.append({"accession": e.accession, **out})
    ev = ev.merge(pd.DataFrame(rows), on="accession").sort_values("day0").reset_index(drop=True)
    order = {r["accession"]: i for i, r in enumerate(rows)}
    paths = np.vstack([paths[order[a]] for a in ev["accession"]])
    # Tone relative to the company's previous two to four releases: house style cancels out.
    prev = ev.groupby("ticker")["tone"].transform(lambda s: s.shift(1).rolling(4, min_periods=2).mean())
    ev["tone_change"] = ev["tone"] - prev
    ev["quarter"] = ev["day0"].dt.to_period("Q").astype(str)
    ev["log_vol_ratio"] = np.log(ev["vol_post"] / ev["vol_pre"])
    ev.attrs["returns_blanked"] = n_blanked
    return ev, paths, R


def quintiles(ev: pd.DataFrame, col: str) -> pd.Series:
    """Quintile 1-5 of `col` within each calendar quarter (descriptive: uses the whole quarter)."""
    return ev.groupby("quarter")[col].transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False) + 1)


def zscore(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / s.std()


def event_tests(ev: pd.DataFrame) -> dict:
    out = {"n_events": len(ev), "n_companies": int(ev["ticker"].nunique()),
           "first": str(ev["day0"].min().date()), "last": str(ev["day0"].max().date())}
    cl = ev["quarter"]
    for sig in ("tone", "tone_change"):
        sub = ev.dropna(subset=[sig]).copy()
        sub["q"] = quintiles(sub, sig)
        table = {}
        for y in ("car_pre", "car_0_1", "car_2_20", "car_2_60", "log_vol_ratio"):
            means = sub.groupby("q")[y].mean()
            ends = sub[sub.q.isin([1, 5])]  # top minus bottom quintile, clustered by quarter
            reg = ols(ends[y], (ends["q"] == 5).astype(float).to_frame("top"), cluster=ends["quarter"])
            table[y] = {"by_quintile": {int(k): float(v) for k, v in means.items()},
                        "top_minus_bottom": float(reg.loc["top", "coef"]), "t": float(reg.loc["top", "t"])}
        out[f"quintiles_{sig}"] = table
        sub["z"] = zscore(sub[sig])
        sub["abs_car01"] = sub["car_0_1"].abs()
        regs = {
            "car_0_1": ols(sub["car_0_1"], sub[["z"]], cluster=sub["quarter"]),
            "car_2_60": ols(sub["car_2_60"], sub[["z", "car_0_1"]], cluster=sub["quarter"]),
            "log_vol_ratio": ols(sub["log_vol_ratio"], sub[["z", "abs_car01"]], cluster=sub["quarter"]),
        }
        out[f"regressions_{sig}"] = {k: {"coef_per_sd": float(v.loc["z", "coef"]), "t": float(v.loc["z", "t"]),
                                         "n": int(v["n"].iloc[0])} for k, v in regs.items()}
        # Robustness: the same drift regression with the market model's intercept carried forward.
        alt = ols(sub["car_2_60_alpha"], sub[["z", "car_0_1"]], cluster=sub["quarter"])
        out[f"regressions_{sig}"]["car_2_60_with_alpha"] = {"coef_per_sd": float(alt.loc["z", "coef"]),
                                                          "t": float(alt.loc["z", "t"]), "n": int(alt["n"].iloc[0])}
    by_fifth = ev.groupby(pd.qcut(ev["tone"], 5, labels=False))["alpha"].mean() * 252
    out["pre_event_alpha_by_tone_fifth"] = [float(v) for v in by_fifth]
    out["corr_tone_car01"] = float(ev[["tone", "car_0_1"]].corr().iloc[0, 1])
    out["mean_car01"], out["mean_car01_t"] = mean_t(ev["car_0_1"], cl)
    return out


def backtests(ev: pd.DataFrame, R: pd.DataFrame, ff: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    days = R.index[R.index >= ev["day0"].min()]
    tickers = sorted(ev["ticker"].unique())
    pct = {s: past_percentile(ev, s) for s in {v.signal for v in VARIANTS}}
    net, gross, turnover = {}, {}, {}
    for v in VARIANTS:
        W = weights(ev, pct[v.signal], days, tickers, v)
        net[v.name] = portfolio_returns(W, R[tickers], cost_bps=10)
        gross[v.name] = portfolio_returns(W, R[tickers], cost_bps=0)
        turnover[v.name] = W.diff().fillna(W).abs().sum(1)
    M, G = pd.DataFrame(net), pd.DataFrame(gross)
    start = M.ne(0).idxmax().max()  # every variant invested at least once
    M, G = M.loc[start:], G.loc[start:]
    T = pd.DataFrame(turnover).loc[start:].mean() * 252  # units of weight traded a year
    sr, sr_g = M.mean() / M.std(), G.mean() / G.std()
    best, best_g = sr.idxmax(), sr_g.idxmax()
    res = {"start": str(start.date()), "cost_bps": 10, "variants": {k: summary(M[k]) for k in M},
           "primary": PRIMARY.name, "best": best,
           "deflated_sharpe_best": deflated_sharpe(M[best].to_numpy(), float(sr.var()), M.shape[1]),
           "n_positive_net": int((sr > 0).sum()),
           "gross": {k: {**summary(G[k]), "turnover_per_year": float(T[k]),
                         "breakeven_cost_bps": float(G[k].mean() * 252 / T[k] * 1e4)} for k in G},
           "best_gross": best_g, "n_positive_gross": int((sr_g > 0).sum()),
           "deflated_sharpe_best_gross": deflated_sharpe(G[best_g].to_numpy(), float(sr_g.var()), G.shape[1])}
    X = ff.reindex(M.index)
    for name in {PRIMARY.name, best}:
        reg = ols(M[name], X[FACTORS], hac_lags=5)  # long-short: no financing cost to subtract
        res[f"alpha_{name}"] = {"alpha_ann": float(reg.loc["const", "coef"] * 252), "t": float(reg.loc["const", "t"]),
                                **{f"beta_{f}": float(reg.loc[f, "coef"]) for f in FACTORS}}
    return res, M


def returns_panel(tickers) -> tuple[pd.DataFrame, pd.Series]:
    prices = {t: data.prices(t) for t in tickers}
    R = daily_returns(prices)
    m = data.prices(data.MARKET).pct_change(fill_method=None).rename("m")
    R = R.reindex(m.index)
    return R, m.iloc[1:]
