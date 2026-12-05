"""Downloads, all cached under data/raw/ (git-ignored): earnings press releases from SEC EDGAR,
daily prices from Yahoo Finance's chart API, and daily Fama-French factors.

An earnings release is the exhibit 99 of an 8-K that reports item 2.02 ("Results of Operations
and Financial Condition"). EDGAR stamps every filing with the second it was accepted, which is
what lets the event study place the release before, during or after the trading session.
"""
from __future__ import annotations

import io
import json
import os
import re
import threading
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import lxml.html
import pandas as pd
import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
# The SEC asks automated clients to identify themselves with a name and a contact email, and
# www.sec.gov refuses requests without one: set SEC_USER_AGENT="your-project you@example.com".
SEC_USER_AGENT = os.environ.get("SEC_USER_AGENT", "earnings-tone-pipeline research project")
START = "2015-01-01"

# 100 of today's largest US companies (roughly the S&P 100). Picking today's large caps means
# survivorship bias: companies that shrank or vanished since 2015 are missing.
TICKERS = """AAPL ABBV ABT ACN ADBE ADP AIG AMD AMGN AMT AMZN AVGO AXP BA BAC BK BKNG BLK BMY C CAT CHTR CL
CMCSA COF COP COST CRM CSCO CVS CVX DE DHR DIS DUK EMR F FDX GD GE GILD GM GOOGL GS HD HON IBM INTC INTU
ISRG JNJ JPM KHC KO LIN LLY LMT LOW MA MCD MDLZ MDT MET META MMM MO MRK MS MSFT NEE NFLX NKE NOW NVDA ORCL
PEP PFE PG PM PYPL QCOM RTX SBUX SCHW SO SPG T TGT TMO TMUS TSLA TXN UNH UNP UPS USB V VZ WFC WMT XOM
ADI LRCX""".split()
MARKET = "SPY"


# ----- SEC EDGAR -----------------------------------------------------------------------------
_last_call = [0.0]
_lock = threading.Lock()
_local = threading.local()


def _session() -> requests.Session:
    """One keep-alive session per thread: a new TLS connection per request costs more CPU than parsing."""
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
        _local.session.headers["User-Agent"] = SEC_USER_AGENT
    return _local.session


def _sec_get(url: str) -> requests.Response:
    """GET with the SEC's fair-access limit (10 requests a second, across threads) and retries."""
    for attempt in range(5):
        with _lock:
            wait = 0.12 - (time.time() - _last_call[0])
            if wait > 0:
                time.sleep(wait)
            _last_call[0] = time.time()
        try:
            r = _session().get(url, timeout=60)
        except requests.RequestException:
            time.sleep(5 * (attempt + 1))
            continue
        if r.status_code == 200:
            return r
        if r.status_code in (429, 503):
            time.sleep(10 * (attempt + 1))
            continue
        if r.status_code == 403 and "@" not in SEC_USER_AGENT:
            raise RuntimeError("the SEC refused the request: set SEC_USER_AGENT to a name and contact email")
        r.raise_for_status()
    raise RuntimeError(f"giving up on {url}")


def _cached_json(path: Path, url: str, refresh: bool = False) -> dict:
    if refresh or not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(_sec_get(url).content)
    return json.loads(path.read_bytes())


def ciks(refresh: bool = False) -> dict[str, int]:
    """Ticker -> CIK for the universe, from the SEC's own ticker file."""
    table = _cached_json(RAW / "sec_company_tickers.json", "https://www.sec.gov/files/company_tickers.json", refresh)
    by_ticker = {row["ticker"]: int(row["cik_str"]) for row in table.values()}
    return {t: by_ticker[t] for t in TICKERS if t in by_ticker}


def earnings_filings(ticker: str, cik: int, refresh: bool = False) -> pd.DataFrame:
    """Every 8-K with item 2.02 since START: accession number, filing date and acceptance time (UTC)."""
    base = _cached_json(RAW / "submissions" / f"{cik}.json",
                        f"https://data.sec.gov/submissions/CIK{cik:010d}.json", refresh)
    pages = [base["filings"]["recent"]]
    for extra in base["filings"].get("files", []):  # older filings, for frequent filers such as banks
        if extra["filingTo"] >= START:
            pages.append(_cached_json(RAW / "submissions" / extra["name"],
                                      f"https://data.sec.gov/submissions/{extra['name']}", refresh))
    rows = []
    for p in pages:
        for i, form in enumerate(p["form"]):
            if form == "8-K" and "2.02" in p["items"][i].split(",") and p["filingDate"][i] >= START:
                rows.append({"ticker": ticker, "cik": cik, "accession": p["accessionNumber"][i],
                             "filed": p["filingDate"][i], "accepted": p["acceptanceDateTime"][i]})
    df = pd.DataFrame(rows).drop_duplicates("accession")
    if len(df):
        df["accepted"] = pd.to_datetime(df["accepted"], utc=True, format="ISO8601")
    return df


def _exhibit_url(cik: int, accession: str) -> str | None:
    """The press release: exhibit 99.1 (or the first exhibit 99) listed in the filing index."""
    folder = f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession.replace('-', '')}"
    soup = BeautifulSoup(_sec_get(f"{folder}/{accession}-index.htm").text, "lxml")
    best = None
    for row in soup.select("table.tableFile tr"):
        cells = [c.get_text(strip=True) for c in row.find_all("td")]
        link = row.find("a")
        if len(cells) < 4 or link is None:
            continue
        kind = cells[3].upper()
        if kind.startswith("EX-99"):
            url = "https://www.sec.gov" + link["href"].replace("/ix?doc=", "")
            if kind in ("EX-99.1", "EX-99.01", "EX-99"):
                return url
            best = best or url
    return best


def release_text(cik: int, accession: str) -> str | None:
    """Plain text of the press release, cached; None if the filing has no exhibit 99."""
    path = RAW / "releases" / f"{accession}.txt"
    if path.exists():
        text = path.read_text(encoding="utf-8")
        return text or None
    url = _exhibit_url(cik, accession)
    text = ""
    if url is not None:
        raw = _sec_get(url).content
        try:  # EDGAR exhibits are often Windows-1252 with no declared charset
            raw = raw.decode("utf-8")
        except UnicodeDecodeError:
            raw = raw.decode("cp1252", errors="replace")
        if url.lower().endswith((".htm", ".html")):
            doc = lxml.html.document_fromstring(raw)  # same text as BeautifulSoup's get_text, faster
            for el in doc.xpath("//script|//style|//comment()"):
                el.drop_tree()
            text = "\n".join(doc.itertext())
        else:
            text = raw
        text = re.sub(r"[ \t\xa0]+", " ", text)
        text = re.sub(r"\n\s*\n+", "\n\n", text).strip()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return text or None


# ----- prices ---------------------------------------------------------------------------------
YAHOO_URL = ("https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
             "?period1={p1}&period2={p2}&interval=1d&events=div%2Csplit&includeAdjustedClose=true")


def prices(ticker: str, refresh: bool = False) -> pd.Series:
    """Daily close adjusted for splits and dividends (Yahoo Finance), indexed by trading date."""
    path = RAW / "prices" / f"{ticker}.csv"
    if refresh or not path.exists():
        p1 = int(datetime(2013, 1, 1, tzinfo=timezone.utc).timestamp())
        p2 = int(time.time())
        url = YAHOO_URL.format(symbol=ticker.replace(".", "-"), p1=p1, p2=p2)
        for attempt in range(5):
            r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
            if r.status_code == 200:
                break
            time.sleep(5 * (attempt + 1))
        r.raise_for_status()
        res = r.json()["chart"]["result"][0]
        tz = res["meta"]["exchangeTimezoneName"]
        dates = pd.to_datetime(res["timestamp"], unit="s", utc=True).tz_convert(tz).normalize().tz_localize(None)
        adj = res["indicators"]["adjclose"][0]["adjclose"]
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"date": dates, "adjclose": adj}).dropna().to_csv(path, index=False)
    s = pd.read_csv(path, parse_dates=["date"]).set_index("date")["adjclose"]
    return s[~s.index.duplicated(keep="last")].sort_index()


# ----- factors --------------------------------------------------------------------------------
FF_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{name}_CSV.zip"


def _french(name: str, refresh: bool = False) -> pd.DataFrame:
    path = RAW / f"{name}.csv"
    if refresh or not path.exists():
        r = requests.get(FF_URL.format(name=name), timeout=120)
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(z.read(z.namelist()[0]))
    lines = path.read_text(encoding="latin-1").splitlines()
    head = next(i for i, l in enumerate(lines) if l.strip().startswith(","))
    rows = []
    for l in lines[head + 1:]:
        parts = [p.strip() for p in l.split(",")]
        if not parts[0].isdigit() or len(parts[0]) != 8:
            if rows:
                break
            continue
        rows.append(parts)
    cols = ["date"] + [c.strip() for c in lines[head].split(",")[1:]]
    df = pd.DataFrame(rows, columns=cols)
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    return df.set_index("date").astype(float) / 100


def factors(refresh: bool = False) -> pd.DataFrame:
    """Daily Mkt-RF, SMB, HML, RF and momentum (UMD), in decimals."""
    ff = _french("F-F_Research_Data_Factors_daily", refresh)
    mom = _french("F-F_Momentum_Factor_daily", refresh)
    mom.columns = ["UMD"]
    return ff.join(mom, how="inner")
