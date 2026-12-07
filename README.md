# earnings-tone-pipeline: does the tone of an earnings release move the stock?

An end-to-end pipeline from SEC filings to a trading backtest and a live dashboard. It downloads the earnings
press releases that 102 large US companies filed with the SEC since 2015, reads each sentence with the RoBERTa
model fine-tuned in [finsent-lora](https://github.com/Alexden28/finsent-lora), and asks three questions:

1. Does the market react to the tone of a release on the day it comes out?
2. Does tone keep predicting returns afterwards (post-announcement drift), and can that be traded after costs?
3. Do negative releases bring more volatility?

**Dashboard:** [alexden28.github.io/earnings-tone-pipeline](https://alexden28.github.io/earnings-tone-pipeline/)

![Abnormal return by tone](reports/car_paths.png)

## Findings

4,650 earnings releases from 102 companies, January 2015 to October 2026, 256,620 scored
sentences. Of the 4,971 exhibits filed under item 2.02, 321 were set aside: supplements, call transcripts,
delivery reports, pre-announcements, exhibits with fewer than five sentences, or too little price history.

1. **The market reacts to tone, most of all to a change in tone.** Over the release day and the next, releases in
   the most positive fifth of tone beat the most negative fifth by +1.31% (t = 4.7). Measured
   against the company's own recent releases the gap is +1.94% (t = 6.2): one standard deviation
   of tone change comes with +0.66% (t = 7.3). A model trained on short news
   sentences picks up what the market reacts to in earnings releases.
2. **Part of it shows before the release.** Over trading days −20 to −2, releases in the most positive fifth had
   already beaten those in the most negative fifth by +0.95% (t = 3.1); on their own they were
   +0.73% above their beta-adjusted benchmark. Some of this is the companies' own earlier news
   (pre-announcements and delivery reports, which are not counted as releases, fall in that window), some is
   momentum or anticipation.
3. **There is no significant drift.** From day 2 to day 60 the gap between the extreme fifths moves by
   +0.51% for tone (t = 0.9) and +0.15% for tone change (t = 0.3). For large caps,
   prices take in the tone within two trading days.
4. **A textbook market model would have found a reversal that is not there.** With the market model's intercept
   carried forward, a standard deviation of tone seems to predict a -1.03% drift (t =
   -4.6). The most positive releases come from stocks with a pre-event alpha of
   +9% a year, against -4% for the most negative. Subtracting 59 days of that alpha turns
   past winners into apparent losers. Beta-adjusted returns remove the artefact, and a test checks it.
5. **Tone says nothing about volatility afterwards.** Measured over equal 20-day windows before and after the
   release, volatility hardly changes on average, and positive and negative releases look alike (t =
   -0.0 for tone, -1.0 for tone change).
6. **Not tradable after costs.** Before costs 13 of the 18 variants make money, none significantly: the best,
   tone_lead-H5-q30, earns 9.2% a year (Sharpe 0.57, t = 1.9, deflated Sharpe 0.62).
   They trade 29 to 159 times their book a year, so the profitable ones break even at 0–12 bp per
   trade. After 10 bp costs, only 1 of 18 stays positive: the primary variant tone-H60-q20, declared before the
   first backtest ran, earns +0.5% a year (Sharpe 0.05, t = 0.2), with an alpha against
   Mkt-RF, SMB, HML and UMD of -1.2% (t = -0.5). The best variant after costs has a deflated Sharpe
   ratio of 0.04.

| Most positive minus most negative fifth (t) | Days −20 to −2 | Days 0–1 | Days 2–60 | Volatility after vs before, log |
| --- | --- | --- | --- | --- |
| Tone | +0.95% (3.1) | +1.31% (4.7) | +0.51% (0.9) | -0.1 pts (0.0) |
| Tone change vs the company's recent releases | +1.00% (4.0) | +1.94% (6.2) | +0.15% (0.3) | -2.3 pts (-1.0) |

Beta-adjusted abnormal returns; fifths ranked within each calendar quarter; t-statistics clustered by quarter.
Full numbers: [`reports/results.json`](reports/results.json); one row per release:
[`reports/events.csv`](reports/events.csv).

![Tone over time](reports/tone_over_time.png)

Tone falls to its lowest in the second and third quarters of 2020 and peaks in late 2021; by late 2026 it is back
at that peak.

![Strategies](reports/strategies.png)

## What a review before publishing changed

Before publishing, three AI review agents checked the code, the data and every claim in this README, and a
separate skeptic agent tried to refute each finding. Five problems survived and are fixed in the published version:

- **Half of the scored "sentences" were table rows, legal text or boilerplate** repeated in every release. They
  score near zero and diluted every release's tone. Sentences now need closing punctuation outside the opening
  lines, dash-filled rows are dropped, and a sentence the company already used in three earlier filings is
  skipped (earlier filings only, so there is no look-ahead).
- **About 5% of the events were not earnings releases**: Tesla delivery reports, Nike call transcripts, Duke
  Energy and Citigroup statistical supplements, Intuitive Surgical pre-announcements, Analog Devices dividend
  notices. Within 45 days of each other, only the exhibit that reads like a results release is kept.
- **"Volatility falls 8% after a release" was an artefact** of comparing a 60-day window before with a 20-day
  window after, the first of which also held the previous quarter's release. With equal windows it does not fall.
- **Smaller fixes.** The beta estimation window now ends before the pre-release window. Schwab, which publishes
  before the open but files after the close, gets day 0 on the release day. A broken adjustment in Danaher's
  price history (+61% in one day, on the Fortive spin-off) is blanked. Several sentences in this README were
  corrected.

| | First version | Published |
| --- | --- | --- |
| Events | 4,913 (incl. about 260 non-releases) | 4,650 |
| Scored sentences in the sample | 541,226 | 256,620 |
| Tone, top minus bottom fifth, days 0–1 | +0.95% (t = 3.8) | +1.31% (t = 4.7) |
| Tone change, days 0–1 | +1.86% (t = 6.2) | +1.94% (t = 6.2) |
| Tone, days 2–60 | +0.04% (t = 0.1) | +0.51% (t = 0.9) |
| Primary strategy, Sharpe after costs | −0.21 | +0.05 |

No conclusion flipped. The reaction got stronger once the noise was removed, and the drift and the backtest
stayed insignificant.

## Architecture

```mermaid
flowchart LR
    subgraph ingest ["1. download"]
        EDGAR["SEC EDGAR: 8-K item 2.02,<br/>exhibit 99 press releases"]
        YF["Yahoo Finance:<br/>daily adjusted prices"]
        KF["Kenneth French:<br/>daily factors"]
    end
    subgraph nlp ["2. score"]
        pick["one results release<br/>per company and quarter"]
        clean["drop tables, legal text,<br/>repeated boilerplate"]
        model["RoBERTa fine-tuned on<br/>Financial PhraseBank<br/>(finsent-lora)"]
        agg["tone per release:<br/>mean P(pos) - P(neg)"]
        pick --> clean --> model --> agg
    end
    subgraph study ["3. study"]
        day0["day 0 from EDGAR's<br/>acceptance timestamp"]
        car["beta-adjusted abnormal<br/>returns, clustered tests"]
        bt["18 long-short variants,<br/>deflated Sharpe, factor alpha"]
        day0 --> car --> bt
    end
    EDGAR --> pick
    agg --> day0
    YF --> day0
    KF --> bt
    bt --> dash["4. dashboard:<br/>static site on GitHub Pages"]
    car --> dash
```

| Step | Command | Output |
| --- | --- | --- |
| Download | `python -m earntone download` | `data/events.csv` (filings), releases and prices in `data/raw/` (not committed) |
| Score | `python -m earntone score` | `data/tone.csv`: tone, lead tone and share of negative sentences per release |
| Study | `python -m earntone study` | `reports/results.json`, `reports/events.csv`, figures |
| Dashboard | `python -m earntone dashboard` | `docs/index.html`, one static page with its data inlined |

## Method

- **Releases.** Every 8-K that reports item 2.02 (results of operations), from 2015; the exhibit is 99.1, or
  the first exhibit 99. Item 2.02 also covers supplements, call transcripts, delivery reports and
  pre-announcements. When a company filed several exhibits within 45 days, only the one whose headline reads
  most like a results release is kept, and an exhibit whose headline says plainly it is something else is
  dropped. Exhibits with fewer than five scored sentences are dropped too.
- **Sentences.** Text is cut at the first safe-harbor, non-GAAP or "About the company" heading in the second
  half. A kept sentence has 6–80 words, mostly letters, and closing punctuation (headlines in the first five
  lines are exempt). Rows of numbers or dashes, headings in capitals, contact and legal lines are dropped, and so
  is any sentence the company already used word for word in three earlier filings.
- **Tone.** Each sentence gets P(positive) − P(negative) from the finsent-lora RoBERTa (88 macro-F1 on held-out
  PhraseBank sentences). A release's tone is the mean over its sentences. *Lead tone* uses only the first five
  sentences. *Tone change* is the tone minus the mean of the company's previous two to four releases, so a
  company's house style cancels out.
- **Timing.** Day 0 is the first trading day whose close reflects the release: EDGAR's acceptance time after
  16:00 New York time moves it to the next trading day (except for Schwab, which publishes before the open).
- **Abnormal returns.** Return minus beta times the return of SPY, with beta estimated over days −260 to −21.
  The market model's intercept is not subtracted (finding 4 shows why). CAR[0,1] is the reaction, CAR[2,60]
  the drift, CAR[−20,−2] the run-up before the release. Volatility is the annualised standard deviation of
  daily returns over days −21 to −2 and +2 to +21. A daily move of more than 25%, also against the market, on a
  day with no item 2.02 filing from the company is treated as a data error (three in the panel, one of them
  inside the sample: Danaher's spin-off). IBM's −25% on 14 July 2026 stays: it followed IBM's own
  pre-announcement that morning.
- **Tests.** Fifths of tone within each calendar quarter, and regressions on standardised tone. Standard
  errors are clustered by quarter, because releases in the same season share market news.
- **Backtest.** Each release is ranked only against the previous 400 releases. The top and bottom fifth (or
  30%) are bought and shorted at the close of day 1 and held 5, 20 or 60 trading days, equally weighted and
  rebalanced daily, with 10 bp costs on every change in weights; the book goes to cash on days when one leg is
  empty. That gives 3 signals × 3 holding periods × 2 cut-offs = 18 variants. The primary variant (tone, 60 days,
  fifths) was declared in the code before the first backtest run. The best of the 18 is judged by its deflated
  Sharpe ratio, as in [backtest-overfitting-lab](https://github.com/Alexden28/backtest-overfitting-lab).
  Alphas are against Mkt-RF, SMB, HML and UMD, with Newey-West errors.

## Performance

Measured on a laptop (AMD Ryzen 9 8940HX, RTX 5070 Laptop GPU):

| Step | Time | Notes |
| --- | --- | --- |
| Download | 30–60 min | 5,022 filings, two SEC requests each, at most 8 a second; keep-alive sessions matter more than threads |
| Score | 4 min | 270,217 sentences from 4,971 exhibits (RoBERTa-base, bf16, batch 128) |
| Study | 14 s, 0.2 GB peak memory | 4,650 event windows, all regressions, 18 backtests gross and net, three figures |
| Dashboard | under 1 s | one 0.5 MB HTML file with its data inlined |

## Run it

```bash
pip install -e ".[nlp,dev]"
export SEC_USER_AGENT="your-project you@example.com"   # the SEC requires a contact in the User-Agent
python -m earntone download        # ~5,000 filings, about 30 minutes at the SEC's rate limit
pip install git+https://github.com/Alexden28/finsent-lora
python -m finsent export models/finsent-roberta    # train the sentence model (about 1.5 min on a GPU)
python -m earntone score           # every sentence of every release
python -m earntone study           # event study, regressions, backtests, figures
python -m earntone dashboard       # docs/index.html
pytest -q                          # offline tests on synthetic data
```

Or in Docker (CI builds the image and runs the tests inside it on every push):

```bash
docker build -t earntone .
docker run --rm -e SEC_USER_AGENT="your-project you@example.com" -v "$PWD/data:/app/data" earntone download
docker run --rm -v "$PWD/data:/app/data" -v "$PWD/reports:/app/reports" earntone study
```

`data/events.csv` and `data/tone.csv` are committed, so `study` and `dashboard` run without a GPU. `study`
still downloads prices.

## Limitations

- **Survivorship bias.** The 102 companies are today's large caps, chosen after the fact. Companies that
  shrank, merged or failed since 2015 are missing.
- **Uneven coverage.** Filings are found through each company's current SEC filer ID, and a few companies
  publish results under other items or under a predecessor's ID: the median company has 47 releases, but
  Exxon Mobil has 1, BlackRock 9, Linde 28 and Disney 30. BNY Mellon is missing from the SEC ticker file.
- **Tone is not surprise.** No analyst forecasts are used (they are not free), so tone partly measures how good
  the quarter was, which the reported numbers already tell the market.
- **The model reads news, not releases.** It was trained on short news sentences. Earnings releases use their
  own register, and the model has not been validated on it directly.
- **Costs decide the sign, not the significance.** Returns are net of 10 bp per unit of weight traded, with
  daily re-equal-weighting. The profitable variants break even below about 12 bp, so the sign of net returns
  depends on this assumption, but gross returns are not significant either. Shorting fees and market impact
  are not modelled.

Data: SEC EDGAR (public), Yahoo Finance (prices, not redistributed), Kenneth R. French Data Library. Research
code, not investment advice. MIT licence.
