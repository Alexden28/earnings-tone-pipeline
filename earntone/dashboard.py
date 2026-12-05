"""Static dashboard for GitHub Pages: one HTML file with its data inlined (no server, no build step)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import data
from .backtest import past_percentile
from .events import PATH_DAYS


def _tidy(name: str) -> str:
    """SEC titles: 'TEXAS INSTRUMENTS INC' -> 'Texas Instruments Inc', 'DANAHER CORP /DE/' -> 'Danaher Corp'."""
    name = re.sub(r"\s*[/\\][A-Z]{2}[/\\]?\s*$", "", name.strip())
    keep = {"US", "USA"}
    special = {"JPMORGAN": "JPMorgan", "NEXTERA": "NextEra", "PAYPAL": "PayPal", "BLACKROCK": "BlackRock"}
    return " ".join(special.get(w) or (w.capitalize() if w.isupper() and len(w) > 1 and "&" not in w and w not in keep
                                       and not any(c.isdigit() for c in w) else w) for w in name.split())


def company_names(reports: Path) -> dict[str, str]:
    """Ticker -> company name; read from the SEC ticker file once and kept in reports/ for CI."""
    keep = reports / "companies.json"
    raw = data.RAW / "sec_company_tickers.json"
    if raw.exists():
        rows = json.loads(raw.read_bytes()).values()
        names = {r["ticker"]: _tidy(r["title"]) for r in rows if r["ticker"] in data.TICKERS}
        keep.write_text(json.dumps(names, indent=1, sort_keys=True), encoding="utf-8")
    return json.loads(keep.read_text(encoding="utf-8")) if keep.exists() else {}


def _r(x, k=4):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), k)


def payload(reports: Path) -> dict:
    res = json.loads((reports / "results.json").read_text(encoding="utf-8"))
    ev = pd.read_csv(reports / "events.csv", parse_dates=["day0"])
    ev["quarter"] = ev["day0"].dt.to_period("Q").astype(str)
    ev["pct"] = past_percentile(ev, "tone")
    ev["q"] = ev.groupby("quarter")["tone"].transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False) + 1)
    paths = np.load(reports / "car_paths.npy")
    days = list(range(PATH_DAYS[0], PATH_DAYS[1] + 1))
    quint = {int(q): [_r(v * 100, 3) for v in np.nanmean(paths[(ev["q"] == q).to_numpy()], axis=0)] for q in range(1, 6)}
    g = ev.groupby("quarter")["tone"]
    by_q = pd.DataFrame({"median": g.median(), "lo": g.quantile(0.25), "hi": g.quantile(0.75), "n": g.size()})
    M = pd.read_csv(reports / "strategies_daily.csv", index_col=0, parse_dates=True)
    bt = res["backtest"]
    wealth = (1 + M).cumprod().resample("W-FRI").last()
    names = company_names(reports)
    events = [{"t": e.ticker, "d": e.day0.strftime("%Y-%m-%d"), "tone": _r(e.tone, 3), "chg": _r(e.tone_change, 3),
               "pct": _r(e.pct, 2), "car01": _r(e.car_0_1 * 100, 2), "car260": _r(e.car_2_60 * 100, 2),
               "n": int(e.n_sentences)} for e in ev.itertuples()]
    return {
        "summary": res["events"], "backtest": bt,
        "names": {t: names.get(t, t) for t in sorted(ev["ticker"].unique())},
        "paths": {"days": days, "q": quint},
        "tone_by_quarter": {"quarter": list(by_q.index), **{k: [_r(v, 3) for v in by_q[k]] for k in ("median", "lo", "hi")}},
        "wealth": {"dates": [d.strftime("%Y-%m-%d") for d in wealth.index],
                   "primary": [_r(v, 3) for v in wealth[bt["primary"]]], "best": [_r(v, 3) for v in wealth[bt["best"]]],
                   "median": [_r(v, 3) for v in wealth.median(axis=1)]},
        "variants": [{"name": k, **{kk: _r(vv, 3) for kk, vv in v.items()}} for k, v in bt["variants"].items()],
        "events": events,
    }


def build(reports: Path, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(payload(reports), separators=(",", ":")).replace("</", "<\\/")
    html = (Path(__file__).with_name("dashboard.html").read_text(encoding="utf-8").replace("/*DATA*/null", blob))
    path = out_dir / "index.html"
    path.write_text(html, encoding="utf-8")
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")
    print(f"dashboard -> {path} ({path.stat().st_size / 1e6:.1f} MB)")
    return path
