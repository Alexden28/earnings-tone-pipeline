"""python -m earntone download | score | study | dashboard

download   earnings 8-Ks and press releases (SEC EDGAR), prices (Yahoo), factors (Kenneth French)
score      sentence sentiment of every release with the finsent-lora RoBERTa model (GPU helps)
study      event study, regressions and backtests -> reports/
dashboard  static site in docs/ (GitHub Pages)
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from . import data

EVENTS = data.ROOT / "data" / "events.csv"
TONE = data.ROOT / "data" / "tone.csv"
REPORTS = data.ROOT / "reports"
DEFAULT_MODEL = os.environ.get("FINSENT_MODEL", str(data.ROOT / "models" / "finsent-roberta"))


def download() -> pd.DataFrame:
    """Earnings filings, press releases and prices for the whole universe (cached; safe to rerun)."""
    ciks = data.ciks()
    filings = pd.concat([data.earnings_filings(t, c) for t, c in ciks.items()], ignore_index=True)
    print(f"{len(filings)} earnings 8-Ks from {filings.ticker.nunique()} companies", flush=True)

    def one(row):
        try:
            return data.release_text(row.cik, row.accession) is not None
        except Exception as e:  # not cached, so the next run retries it
            print(f"  failed {row.ticker} {row.accession}: {e}", flush=True)
            return None

    with ThreadPoolExecutor(8) as pool:  # latency-bound; _sec_get still caps the rate
        has_text = list(pool.map(one, filings.itertuples()))
    failed = [r for r, ok in zip(filings.itertuples(), has_text) if ok is None]
    for k, r in zip([i for i, ok in enumerate(has_text) if ok is None], failed):  # one slow retry
        has_text[k] = one(r)
    if any(ok is None for ok in has_text):
        raise SystemExit(f"{sum(ok is None for ok in has_text)} releases still failing: run download again")
    filings["has_release"] = has_text
    for t in [*ciks, data.MARKET]:
        data.prices(t)
    data.factors()
    EVENTS.parent.mkdir(parents=True, exist_ok=True)
    filings.to_csv(EVENTS, index=False)
    print(f"{sum(has_text)} releases with text -> {EVENTS}")
    return filings


def load_filings() -> pd.DataFrame:
    f = pd.read_csv(EVENTS)
    f["accepted"] = pd.to_datetime(f["accepted"], utc=True, format="ISO8601")
    return f[f["has_release"]]


def score(model_dir: str) -> pd.DataFrame:
    from .tone import SentenceScorer, score_releases
    filings = load_filings()
    t0 = time.time()
    tone = score_releases(filings, lambda a: (data.RAW / "releases" / f"{a}.txt").read_text(encoding="utf-8"),
                          SentenceScorer(model_dir))
    tone.to_csv(TONE, index=False, float_format="%.5f")
    print(f"{len(tone)} releases, {int(tone.n_sentences.sum()):,} sentences scored in {time.time() - t0:.0f}s -> {TONE}")
    return tone


def study() -> dict:
    from . import plots
    from .study import backtests, build_events, event_tests, quintiles, returns_panel
    filings, tone = load_filings(), pd.read_csv(TONE)
    R, m = returns_panel(sorted(filings["ticker"].unique()))
    ev, paths, R = build_events(filings, tone, R, m)
    res = {"events": {**event_tests(ev), "exhibits_scored": len(tone), "sentences_scored": int(tone["n_sentences"].sum()),
                      "sentences_in_sample": int(ev["n_sentences"].sum()), "returns_blanked": ev.attrs["returns_blanked"]}}
    bt, M = backtests(ev, R, data.factors())
    res["backtest"] = bt
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "results.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    cols = ["ticker", "accession", "day0", "accepted", "n_sentences", "tone", "tone_lead", "share_negative",
            "tone_change", "car_pre", "car_0_1", "car_2_20", "car_2_60", "vol_pre", "vol_post"]
    ev[cols].to_csv(REPORTS / "events.csv", index=False, float_format="%.5f")
    M.to_csv(REPORTS / "strategies_daily.csv", float_format="%.6f")
    ev["q_tone"] = quintiles(ev, "tone")
    np.save(REPORTS / "car_paths.npy", paths)
    plots.plot_all(ev, paths, M, res, REPORTS)
    print(json.dumps({k: res["events"][k] for k in ("n_events", "n_companies", "corr_tone_car01")}, indent=1))
    print(json.dumps(res["events"]["regressions_tone"], indent=1))
    print(json.dumps({k: res["backtest"][k] for k in ("primary", "best", "deflated_sharpe_best")}, indent=1))
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="earntone")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download")
    s = sub.add_parser("score")
    s.add_argument("--model-dir", default=DEFAULT_MODEL, help="RoBERTa exported by `python -m finsent export`")
    sub.add_parser("study")
    sub.add_parser("dashboard")
    args = ap.parse_args(argv)
    if args.cmd == "download":
        download()
    elif args.cmd == "score":
        score(args.model_dir)
    elif args.cmd == "study":
        study()
    else:
        from .dashboard import build
        build(REPORTS, data.ROOT / "docs")


if __name__ == "__main__":
    main()
