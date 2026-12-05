"""Regression with standard errors that respect how the data were sampled (numpy only)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats


def ols(y: pd.Series, X: pd.DataFrame, cluster: pd.Series | None = None, hac_lags: int | None = None) -> pd.DataFrame:
    """OLS with an intercept; standard errors clustered (e.g. by calendar quarter, since releases
    in the same season share market news) or Newey-West (for daily time series)."""
    df = pd.concat([y.rename("_y"), X], axis=1).dropna()
    if cluster is not None:
        cl = cluster.reindex(df.index)
        df = df[cl.notna()]
        cl = cl[df.index]
    yv = df["_y"].to_numpy(float)
    Xv = np.column_stack([np.ones(len(df)), df.drop(columns="_y").to_numpy(float)])
    names = ["const", *X.columns]
    XtX_inv = np.linalg.inv(Xv.T @ Xv)
    b = XtX_inv @ Xv.T @ yv
    e = yv - Xv @ b
    n, k = Xv.shape
    if cluster is not None:
        meat = np.zeros((k, k))
        groups = pd.Series(range(n)).groupby(cl.to_numpy()).indices
        for idx in groups.values():
            s = Xv[idx].T @ e[idx]
            meat += np.outer(s, s)
        g = len(groups)
        V = XtX_inv @ meat @ XtX_inv * g / (g - 1) * (n - 1) / (n - k)
        dof = g - 1
    elif hac_lags is not None:
        u = Xv * e[:, None]
        meat = u.T @ u
        for lag in range(1, hac_lags + 1):
            w = 1 - lag / (hac_lags + 1)
            g_ = u[lag:].T @ u[:-lag]
            meat += w * (g_ + g_.T)
        V = XtX_inv @ meat @ XtX_inv
        dof = n - k
    else:
        V = XtX_inv * (e @ e) / (n - k)
        dof = n - k
    se = np.sqrt(np.diag(V))
    t = b / se
    return pd.DataFrame({"coef": b, "se": se, "t": t, "p": 2 * stats.t.sf(np.abs(t), dof)}, index=names).assign(n=n)


def mean_t(x: pd.Series, cluster: pd.Series) -> tuple[float, float]:
    """Mean and its clustered t-statistic."""
    r = ols(x, pd.DataFrame(index=x.index), cluster=cluster)
    return float(r.loc["const", "coef"]), float(r.loc["const", "t"])


# ----- deflated Sharpe ratio (Bailey & Lopez de Prado 2014), as in backtest-overfitting-lab ----
EULER = 0.5772156649015329


def expected_max_sharpe(var_sr: float, n_trials: float) -> float:
    if n_trials <= 1:
        return 0.0
    z1 = stats.norm.ppf(1 - 1 / n_trials)
    z2 = stats.norm.ppf(1 - 1 / (n_trials * math.e))
    return math.sqrt(var_sr) * ((1 - EULER) * z1 + EULER * z2)


def deflated_sharpe(r: np.ndarray, var_sr: float, n_trials: float) -> dict:
    """Probability that the true per-period Sharpe ratio of `r` beats the best of `n_trials`
    zero-skill strategies, allowing for skewness and fat tails."""
    r = np.asarray(r, float)
    r = r[~np.isnan(r)]
    sr = r.mean() / r.std(ddof=1)
    sk, ku = stats.skew(r), stats.kurtosis(r, fisher=False)
    sr0 = expected_max_sharpe(var_sr, n_trials)
    z = (sr - sr0) * math.sqrt(len(r) - 1) / math.sqrt(1 - sk * sr + (ku - 1) / 4 * sr**2)
    return {"sr": sr, "sr0": sr0, "dsr": float(stats.norm.cdf(z)), "n_trials": n_trials}
