"""Offline tests on synthetic data: event timing, no look-ahead, text cleaning, statistics."""
import numpy as np
import pandas as pd
import pytest

from earntone.backtest import Variant, past_percentile, portfolio_returns, weights
from earntone.events import event_day, event_returns
from earntone.stats import deflated_sharpe, ols
from earntone.study import pick_releases
from earntone.text import cut_boilerplate, exhibit_flags, is_narrative, narrative_sentences
from earntone.tone import release_tone, score_releases

DAYS = pd.bdate_range("2020-01-01", periods=600)


@pytest.mark.parametrize("accepted, expected", [
    ("2020-03-04 21:05:00+00:00", "2020-03-05"),  # 16:05 New York: after the close -> next day
    ("2020-03-04 11:30:00+00:00", "2020-03-04"),  # 06:30 New York: before the open -> same day
    ("2020-03-06 22:00:00+00:00", "2020-03-09"),  # Friday after the close -> Monday
    ("2020-03-07 15:00:00+00:00", "2020-03-09"),  # Saturday -> Monday
])
def test_event_day(accepted, expected):
    assert event_day(pd.Timestamp(accepted), DAYS) == pd.Timestamp(expected)


def test_market_model_and_no_look_ahead():
    rng = np.random.default_rng(0)
    m = pd.Series(rng.normal(0, 0.01, len(DAYS)), DAYS)
    r = 0.0002 + 1.3 * m + pd.Series(rng.normal(0, 0.005, len(DAYS)), DAYS)
    day0 = DAYS[400]
    r.loc[day0] += 0.05  # a 5% jump on the announcement
    out = event_returns(r, m, day0)
    assert out["beta"] == pytest.approx(1.3, abs=0.1)
    assert out["car_0_1"] == pytest.approx(0.05, abs=0.015)
    shocked = r.copy()
    shocked.iloc[391:] += 0.02  # anything from day -9 on must not move the market-model fit
    assert event_returns(shocked, m, day0)["beta"] == pytest.approx(out["beta"])


def test_text_cleaning():
    text = ("ACME REPORTS RECORD THIRD QUARTER RESULTS\n\n"
            "Revenue grew 12% to $4.1 billion, driven by strong demand for cloud services.\n\n"
            "Revenue | 4,100 | 3,660 | 12%\n\n" + "Filler paragraph about the results of the quarter. " * 20 +
            "\n\nForward-Looking Statements\n\nThese statements involve risks and uncertainties that could "
            "cause actual results to differ materially.")
    sents = narrative_sentences(text)
    assert sents[0].startswith("Revenue grew 12%")
    assert not any("risks and uncertainties" in s for s in sents)
    assert not is_narrative("Revenue | 4,100 | 3,660 | 12% | 2,950 | 1,200")
    assert not is_narrative("ACME REPORTS RECORD THIRD QUARTER RESULTS FOR THE FISCAL YEAR")
    assert "Forward-Looking" not in cut_boilerplate(text)


def test_release_tone():
    t = release_tone(np.array([0.9, 0.8, -0.9, 0.0, 0.1, 0.5, 0.5]))
    assert t["tone"] == pytest.approx(np.mean([0.9, 0.8, -0.9, 0.0, 0.1, 0.5, 0.5]))
    assert t["tone_lead"] == pytest.approx(np.mean([0.9, 0.8, -0.9, 0.0, 0.1]))
    assert t["share_negative"] == pytest.approx(1 / 7)


def _events(n=300, seed=1):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"ticker": rng.choice(list("ABCDEFGHIJ"), n),
                         "day0": DAYS[np.sort(rng.integers(0, 500, n))], "tone": rng.normal(size=n)})


def test_percentile_uses_only_past_releases():
    ev = _events()
    pct = past_percentile(ev, "tone")
    later = ev.copy()
    later.loc[later.index[200:], "tone"] = 99.0  # changing the future...
    pct2 = past_percentile(later, "tone")
    first = ev["day0"] < ev["day0"].iloc[200]
    pd.testing.assert_series_equal(pct[first], pct2[first])  # ...leaves earlier ranks unchanged
    assert pct.iloc[:100].isna().all()  # too little history to rank


def test_portfolio_returns_and_costs():
    ev = pd.DataFrame({"ticker": ["A", "B"], "day0": [DAYS[10], DAYS[10]], "tone": [1.0, -1.0]})
    W = weights(ev, pd.Series([0.95, 0.05]), DAYS, ["A", "B"], Variant("tone", 3, 0.2))
    assert (W.iloc[12:15]["A"] == 1).all() and (W.iloc[12:15]["B"] == -1).all() and W.iloc[15].abs().sum() == 0
    R = pd.DataFrame({"A": 0.01, "B": -0.01}, index=DAYS)
    r = portfolio_returns(W, R, cost_bps=10)
    assert r.iloc[12] == pytest.approx(0.02 - 0.002)  # +1 and -1 entered: turnover 2 x 10 bp
    assert r.iloc[13] == pytest.approx(0.02)
    assert r.iloc[15] == pytest.approx(-0.002)  # both legs closed


def test_ols_clustered_and_dsr():
    rng = np.random.default_rng(3)
    x = pd.Series(rng.normal(size=2000))
    y = 0.5 * x + pd.Series(rng.normal(size=2000))
    res = ols(y, x.to_frame("x"), cluster=pd.Series(np.repeat(np.arange(100), 20)))
    assert res.loc["x", "coef"] == pytest.approx(0.5, abs=0.06)
    r = rng.normal(0.001, 0.01, 2500)
    assert deflated_sharpe(r, 0.0001, 100)["dsr"] < deflated_sharpe(r, 0.0001, 1)["dsr"]


def test_pre_event_alpha_is_not_carried_into_the_drift():
    """A stock that beat the market before the release, and matches it afterwards, has no drift."""
    rng = np.random.default_rng(7)
    m = pd.Series(rng.normal(0, 0.01, len(DAYS)), DAYS)
    r = m + pd.Series(rng.normal(0, 0.001, len(DAYS)), DAYS)
    day0 = DAYS[400]
    r.iloc[:400] += 0.001  # +25% a year of alpha before the event, none after
    out = event_returns(r, m, day0)
    assert out["alpha"] == pytest.approx(0.001, abs=0.0003)
    assert out["car_2_60"] == pytest.approx(0.0, abs=0.025)  # 59 days of noise: sd 0.008
    assert out["car_2_60_alpha"] < -0.04  # the market model's intercept would invent a -6% drift


def test_unterminated_lines_only_in_the_opening_and_dash_rows_dropped():
    body = " ".join(f"Sales in region {k} grew strongly during the quarter." for k in range(8))
    text = ("Acme Reports Record Third Quarter Revenue and Earnings Growth\n\n" + body +
            "\n\nSegment Results for the Quarter Ended September 30 Were Mixed\n\n"
            "Less: Net Income Attributable to Noncontrolling Interest 48 — — — 48\n\n" + body)
    sents = narrative_sentences(text)
    assert sents[0].startswith("Acme Reports Record")  # headline kept without punctuation
    assert not any(s.startswith("Segment Results") for s in sents)  # later unterminated line dropped
    assert not any("Noncontrolling" in s for s in sents)
    assert not is_narrative("Less: Net Income Attributable to Noncontrolling Interest 48 — — — 48", opening=True)


def test_exhibit_flags():
    assert exhibit_flags("EX-99.1\nAcme Reports Fourth Quarter and Full Year 2024 Results\nRevenue rose.")["results_like"]
    f = exhibit_flags("Exhibit 99.1\nFY 2015 Q3 Earnings Release Conference Call Transcript\nGood afternoon.")
    assert f["not_results"]
    assert exhibit_flags("Tesla Q4 2016 Production and Deliveries\nTesla produced 24,882 vehicles.")["not_results"]
    assert exhibit_flags("Analog Devices Raises Quarterly Dividend\nThe board approved.")["dividend_only"]


def test_pick_releases_keeps_one_results_release_per_quarter():
    t0 = pd.Timestamp("2020-01-20", tz="UTC")
    d = pd.Timedelta(days=1)
    ev = pd.DataFrame([
        ("A", "a1", t0, True, False, False, 40), ("A", "a2", t0 + 5 * d, True, True, False, 90),  # transcript
        ("A", "a3", t0 + 90 * d, True, False, False, 40),
        ("B", "b1", t0, False, True, False, 8), ("B", "b2", t0 + 20 * d, True, False, False, 30),  # deliveries, letter
        ("C", "c1", t0, False, False, True, 10),  # a lone dividend notice
    ], columns=["ticker", "accession", "accepted", "results_like", "not_results", "dividend_only", "n_sentences"])
    assert sorted(pick_releases(ev)["accession"]) == ["a1", "a3", "b2"]


def test_repeated_sentences_dropped_only_after_three_earlier_exhibits():
    boiler = "Acme is a global leader in industrial products and services for customers."
    texts = {f"x{k}": f"Revenue rose {k} percent in the quarter on strong demand everywhere. {boiler}" for k in range(5)}
    rel = pd.DataFrame({"accession": list(texts), "ticker": "A",
                        "accepted": pd.date_range("2020-01-01", periods=5, freq="90D", tz="UTC")})
    out = score_releases(rel, texts.get, lambda s: np.zeros(len(s)))
    assert out["n_sentences"].tolist() == [2, 2, 2, 1, 1]


def test_volatility_windows_have_equal_length():
    rng = np.random.default_rng(9)
    m = pd.Series(rng.normal(0, 0.01, len(DAYS)), DAYS)
    r = m + pd.Series(rng.normal(0, 0.01, len(DAYS)), DAYS)
    r.iloc[340:360] *= 5  # a volatile spell 40-60 days before the event must not enter the pre window
    out = event_returns(r, m, DAYS[400])
    assert out["vol_pre"] == pytest.approx(r.iloc[379:399].std() * np.sqrt(252))
