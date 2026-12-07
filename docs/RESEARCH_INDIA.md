# India (NSE): research, design and honest test — December 2026

*Arka's request (2026-12-04): add the Indian market (large and mid caps, the 500), callable from other devices with
detailed reasoning per pick; and deep research on Indian-market-specific methods, training and rigorous backtesting.*

Sections 1–3 were written **before** any Indian backtest result existed. Section 4 onwards reports the results.

## 1. What the evidence says about Indian equities

**Momentum has not faded in India.** It decayed in the US after publication; in India it is still among the
strongest effects. Survivorship-adjusted factor returns from the
[IIM Ahmedabad data library](https://faculty.iima.ac.in/~iffm/Indian-Fama-French-Momentum/) (Agarwalla, Jacob &
Varma, built from CMIE Prowess with dead firms included), monthly, 1994–2025 (`ops/research/india_factors_2026_12.py`):

| era | market | SMB (size) | HML (value) | WML (momentum) | big winners − market (long-only) |
|---|---|---|---|---|---|
| 1994–2007 | +11.1% | −5.1% | +9.5% | +15.5% (t 1.9) | +12.0% (t 2.9) |
| 2008–2015 | −0.8% | +1.9% | +3.5% | +10.5% (t 1.2) | +2.4% (t 0.7) |
| 2016–2025 | +10.2% | −2.5% | +10.5% (t 2.1) | **+11.9% (t 2.6)** | +3.3% (t 1.2) |
| 2021–2025 | +12.4% | +3.3% | +20.1% (t 3.3) | +11.1% (t 2.2) | +3.3% (t 0.7) |
| 1994–2025 | +7.8% | −2.5% | +8.3% (t 2.3) | **+13.1% (t 3.0)** | +6.8% (t 3.1) |

Factor columns are long-short premiums (market = excess over T-bills). These are before costs, and the factor
portfolios include stocks a fund could not trade in size.

- **Academic work agrees on momentum.** NSE's own research note finds 6–12 month momentum with later reversal
  ([Joshipura](https://nsearchives.nseindia.com/content/research/res_paperfinal223.pdf)). It is not explained by size,
  value or illiquidity ([Maheshwari & Dhankar](https://emerald.com/insight/content/doi/10.1108/JAMR-11-2015-0081/full/html)),
  and survives risk models ([Ansari & Khan](https://emerald.com/insight/content/doi/10.1108/03074351211193730/full/html)).
  NSE's Nifty200 Momentum 30 index returned 19.2%/yr against the Nifty 50's 15.1% from April 2005 to February 2026
  ([NSE whitepaper](https://www.niftyindices.com/docs/default-source/indices/nifty200-momentum-30/momentum-strategy-whitepaper_2026.pdf);
  partly back-filled before its 2020 launch).
- **A sceptical view** argues Indian momentum is mostly an illiquidity premium that disappears in liquid stocks
  ([freefincal](https://freefincal.com/is-indian-momentum-investing-just-a-liquidity-illusion/), a practitioner
  backtest). Restricting the book to the large+mid universe tests exactly this.
- **Machine learning on Indian stocks** improves on linear models in one cross-sectional study of 35 characteristics
  ([ResearchGate](https://www.researchgate.net/publication/354819735_The_cross-section_of_Indian_stock_returns_evidence_using_machine_learning)).
  Global evidence says shallow boosted trees are the most reliable
  ([31-country study](https://www.researchgate.net/publication/386518503_MACHINE_LEARNING_FOR_CROSS-SECTIONAL_RETURN_PREDICTABILITY_EVIDENCE_FROM_GLOBAL_STOCK_MARKETS)).
  I found no recent peer-reviewed out-of-sample ML study of NSE stocks.
- **Other Indian evidence:** size, cash-flow-to-price, momentum and short-term reversal predict returns, 1994–2018
  ([SSRN](https://dx.doi.org/10.2139/ssrn.3838938)). Promoter share pledging predicts crash risk
  ([Kalia](https://econpapers.repec.org/RePEc:eme:jamrpp:jamr-01-2023-0003)); it is not tested here (needs exchange
  shareholding data behind NSE's bot protection). Delivery share of volume is a practitioner signal with thin
  academic support ([study of bank stocks](https://www.aminer.org/pub/61c754915244ab9dcb0da8bc/study-on-relationship-between-delivery-quantity-to-total-quantity-traded-and-stock)).
- **Costs:** STT 0.1% on each side of a delivery trade, stamp duty 0.015% on purchases, exchange and SEBI fees
  about 0.003% per side: about 0.22% round trip before brokerage
  ([Zerodha](https://zerodha.com/charges), [Kotak](https://www.kotakneo.com/investing-guide/articles/what-is-stt/)).
  Tested at 15 bps per side, including spread.
- **Market structure:** daily price bands of 2–20% for most stocks
  ([Upstox](https://upstox.com/learning-center/share-market/what-are-the-upper-and-lower-circuit-limits/article-1607/)).
  A stock locked at its band is hard to trade, and repeated locks are lottery-like behaviour.

## 2. Data

| what | source | coverage | notes |
|---|---|---|---|
| Daily OHLC, volume, turnover, every listed stock | NSE bhavcopy (public archive) | 2008-01 → today | includes companies that later failed; series EQ, BE, BZ |
| Delivery share of volume | NSE `sec_bhavdata_full` (2020→), MTO files (→2019) | 2008 → | trade-for-trade (BE/BZ) is 100% delivery by rule |
| Splits and bonuses | Yahoo split records | listed names | the archive's previous close is NOT adjusted (Reliance 2024-10-28 shows −50%) |
| Splits of delisted names | price pattern | — | a move beyond the bands that matches a standard ratio to 4%, with the open gapping the same way |
| Current index members, industry | Nifty 500 / 100 / Midcap 150 / Smallcap 250 lists | today | labels only; never used in tests (that would leak survival) |
| Benchmarks | Yahoo: Nifty 500 (^CRSLDX), Nifty 50 (^NSEI), NIFTYBEES | 2005 → | price indices, like the book |
| Factor history | IIM Ahmedabad | 1993-10 → 2025-12 | survivorship-adjusted |

Not available for free with point-in-time dates: fundamentals (so value and quality cannot be tested yet), shareholding
and pledges, institutional flows by stock. NSE's internal API was not used: reaching it means working around its bot
protection.

## 3. Pre-registered honest test (fixed 2026-12-04, before any result)

- **Universe.** Each day, the 500 most traded common stocks by trailing 63-day median turnover, with a close of at least
  ₹10 and 40 sessions of history. Liquidity rank 1–100 is "large", 101–250 "mid", 251–500 "small". This is a stand-in
  for the Nifty 500, which ranks by free-float market cap; point-in-time caps are not free.
- **Features.**
  - The 31 price and volume features of the US model, plus residual momentum and seasonality.
  - Four India-specific ones: delivery share (5-day level, and its change against the 63-day norm), and the number of
    days in the last month locked at the upper or lower band after a ≥ 4.5% move.
  - No sector features: sectors are only known for today's listed names, so using them would leak survival.
- **Labels.** Forward 5, 21 and 63-session returns. A name that stops trading is scored at its last price, not dropped.
  Labels are ranked within each day's universe.
- **Models.** XGBoost with production settings, refit every 63 sessions from 2011-01-03 on rows whose labels matured
  before the cut (purged, 5-session embargo). Two targets:
  - *base:* the return rank.
  - *fn:* factor-neutral, the return net of beta, volatility, liquidity, 12-1 momentum and last month's return.
- **Composite.** Horizons are blended with weights walked forward from each horizon's realised IC (as in the US engine).
- **Non-learned comparisons, signs fixed from the literature:**
  - 12-1 momentum (+), 1-year volatility (−), last month's return (−), delivery change (+), upper-band locks (−).
  - A Nifty200 Momentum 30 replica: the 200 most traded names, mean z-score of 6- and 12-month return ÷ volatility,
    30 names, equal weight, rebalanced every 126 sessions.
- **Book.** The production rules (top 20, rank on score ÷ vol^0.5, ½ equal + ½ inverse-vol, 8% cap, 25% vol brake,
  half gross below the universe's 200-day trend, partial trading 0.35). No sector cap. Universe large+mid (also run on
  all 500). Rebalance every 21 sessions, four tranches on start days 0/5/10/15. 15 bps per side. Cash earns nothing.
- **Benchmarks.** Nifty 500 and Nifty 50 price indices, and the equal-weight large+mid universe at the same costs.
- **Statistics.**
  - CAGR, Sharpe, maximum drawdown, calendar years.
  - Rank IC (21 and 63 days) by year, and the top decile's 21-day excess.
  - Yearly excess over the Nifty 500 with a stationary-bootstrap 95% interval.
- **Live model rule.** Live picks use whichever learned model (base or fn) has the higher tranched Sharpe in the
  large+mid book. The picks card always quotes that model's honest result against the Nifty 500. If the momentum
  replica beats both, the card says so.
- **What would count as evidence of skill.** A large+mid excess over the Nifty 500 whose 95% interval lies above
  zero, in a test that is not one of many tried. Anything weaker is reported as "no proven edge".

## 4. Results (run 2026-12-04, test window 2011-01-03 → 2026-12-03)

> **Correction (2026-12-04, later).** The momentum-30 book first read +20.3%/yr. Its tranches started only within the
> first half of its 126-session cycle (days 0–63). Spread over the whole cycle (0–105), it makes +19.3%/yr (single start
> days range from 16.5% to 21.0%), +8.1%/yr over the Nifty 500 (95% CI +3.0 to +14.0). The table now shows that figure.

The design above, run once. 63 walk-forward folds per model, about 21 minutes on the RTX 2070. Code: `ts india honest`.
Result file: `reports/alpha/india_honest.json`.

**The model has a real, persistent signal in India, unlike in the US.**

| score | 21-day rank IC (t) | 63-day IC | top decile vs average stock, per 21 days |
|---|---|---|---|
| **base model** | **+0.103 (8.9)**, positive in all 16 years (lowest +0.037 in 2023) | +0.129 | **+1.50%** |
| factor-neutral model | +0.075 (10.9) | +0.086 | +1.16% |
| 12-1 momentum | +0.049 (4.1) | +0.066 | +0.60% |
| momentum-30 style score | +0.038 (3.0) | +0.063 | +0.88% |
| low volatility | +0.064 (4.8) | +0.087 | −0.03% |
| no upper-band locks | +0.037 (6.3) | +0.042 | +0.17% |
| delivery change | +0.021 (4.3) | +0.014 | −0.01% |
| short-term reversal | −0.005 (−1.3) | −0.036 | −0.72% |

For comparison, the US production model's honest IC is about +0.03 and was near zero over the last 12 months.

**Books** (four tranches, 15 bps per side, price returns; cash earns nothing):

| book | CAGR | Sharpe | max drawdown | volatility | vs Nifty 500 per year (95% CI) |
|---|---|---|---|---|---|
| **momentum-30 style** (30 names, 6-monthly) | **+19.3%** | 1.00 | −36.6% | 20% | **+8.1% (+3.0, +14.0)** |
| 12-1 momentum, top-20, all 500 | +15.9% | 1.07 | −31.6% | 15% | +4.4% (−2.6, +10.5) |
| **base model, top-20, all 500** | **+15.5%** | **1.71** | **−16.9%** | 9% | +3.4% (−1.5, +8.8) |
| **base model, top-20, large+mid** (pre-registered main book) | **+13.4%** | **1.41** | **−17.4%** | 9% | +1.6% (−3.5, +6.9) |
| factor-neutral model, top-20, large+mid | +10.4% | 1.17 | −18.9% | 9% | −1.2% (−5.3, +3.4) |
| Nifty 500 (price index) | +10.6% | 0.71 | −38.3% | 16% | |
| Nifty 50 (price index) | +9.6% | 0.64 | −38.4% | 16% | |
| equal-weight large+mid universe | +9.4% | 0.56 | −55.0% | 20% | −0.6% |
| low volatility, top-20, large+mid | +8.6% | 0.99 | −16.6% | 9% | −2.8% |
| short-term reversal, top-20, large+mid | +2.7% | 0.30 | −35.7% | 11% | −8.2% (−12.6, −3.7) |

Reading this:

- **Live model.** By the pre-set rule, live picks use the base model: its large+mid Sharpe (1.41) beats the factor-neutral model's (1.17).
- **The model's book is a risk reducer that keeps up with the market.** It has twice the Sharpe ratio and less than half the drawdown of the Nifty 500. It runs at 9% volatility, about half the index's, because of the regime overlay, the volatility brake and the cash it holds. Its excess return is positive but not proven.
- **What actually beat the index with confidence is momentum**, the Nifty200 Momentum 30 style rule. This is the literature's prediction (§1). As pre-registered, the picks card and the API say so.
- **Delivery and band-lock features carry some signal** in IC terms, but neither is a strategy on its own.
- **Short-term reversal fails in India's large+mid caps.** It is negative with a 95% interval below zero.
- **Rebalance day barely matters.** Across the four start days the base book ranges from 12.6% to 14.0%/yr, and momentum-30 from 18.0% to 21.0%.
- **Execution timing barely matters.** NSE publishes delivery data in the evening, so the main books were re-run trading at the next session's close instead of the same close. The base book went from 13.4% to 13.1%/yr (Sharpe 1.41 → 1.39). Momentum-30 stayed at 20.3%. The results are not an artefact of same-day execution.

**Limits**

- Price returns only. Dividends would add about 1–1.5%/yr to both the books and the index.
- Cash earns nothing in the test. Indian T-bills pay about 6–7%, so a book that is half in cash part of the time is understated relative to a real account.
- The universe ranks by turnover, not free-float market cap.
- Demergers and large special dividends appear as price drops. There are 54 such extreme days in 1.9 million universe rows; those below −85% are cut out as series breaks.
- 15 years is a single history, and India's 2014–2024 bull market flatters every long-only book.
- The test was examined once. The variants (two models, six literature scores, two universes) were all fixed in advance and are all reported.

**Next steps that would matter most:**

- point-in-time fundamentals (value was the second-strongest Indian factor in §1);
- a model that blends with momentum-30 instead of competing with it;
- crediting cash with the T-bill rate.

## 5. Where to see it

- **Daily job:** `ts india daily` runs at 10:00 ET, after NSE publishes the day's files. It writes `~/trade-ops/briefs/india-latest.md`, which the 05:15 digest quotes.
- **Paper books** (₹10 lakh each, in `~/trade-ops/portfolio/india/`): `in_top20`, its equal-weight control `in_ew250`, and `in_nifty50`.
- **API and website:** `docs/API.md`, live at `trade.duttaarka.com` once DNS is in place.

## 6. The full backtest suite (2026-12-04)

`ops/research/india_backtests_2026_12.py` runs on the same simulator as the API and the website (`alpha/sim.py`):
52 strategy variants plus robustness checks, in about 2 minutes. It runs weekly. Results are in
`reports/alpha/india_backtests.json` and through the API at `GET /v1/strategies/in`.

**Strategies at their default settings, 2011-01-03 → 2026-12-04, failed companies included, 15 bps per side:**

| strategy | CAGR | Sharpe (95% CI) | max drawdown | beta | vs Nifty 500 (95% CI) | with cash at India's 3-month rate |
|---|---|---|---|---|---|---|
| **momentum-30** | **+19.3%** | 1.00 (0.49–1.51) | −36.6% | 1.02 | **+8.1% (+3.0, +14.0)** | +19.4%; vs index +8.2% (+3.1, +14.2) |
| blend: model + momentum (post hoc) | +16.5% | 1.32 (0.77–1.86) | −21.6% | 0.58 | +4.5% (−1.1, +10.1) | +18.8%; vs index +6.5% (+0.9, +12.0) |
| 12-1 momentum, top-20 | +15.9% | 1.07 | −31.6% | 0.62 | +4.4% (−3.3, +10.8) | +18.7% |
| **India model, top-20 large+mid** | **+13.4%** | **1.41 (0.82–2.01)** | **−17.4%** | **0.48** | +1.5% (−3.7, +6.7) | **+15.8%; Sharpe 1.64; vs index +3.7% (−1.7, +8.8)** |
| factor-neutral model | +10.4% | 1.17 | −18.9% | 0.47 | −1.2% | +13.0% |
| low volatility | +8.6% | 0.99 | −16.6% | 0.44 | −2.8% | +10.6% |
| equal-weight large+mid (control) | +8.8% | 0.53 | −54.7% | 1.12 | −1.1% | +8.9% |
| Nifty 500 / Nifty 50 (price indices) | +10.6% / +9.6% | 0.71 / 0.64 | −38.3% / −38.4% | | | |

How to read the two leaders:

- **Momentum-30 maximises return.** It beat the index in every sub-period:

  | period | momentum-30 | Nifty 500 |
  |---|---|---|
  | 2011–2015 | +17.7% | +6.5% |
  | 2016–2020 | +14.4% | +11.6% |
  | 2021–2026 | +24.9% | +13.4% |

  - Over rolling 3-year windows it beat the index 95% of the time (worst −2.0%/yr, median +8.0%/yr).
  - It takes full market risk (beta 1.0). Its worst fall was −36.6%, from 2018-01 to 2020-03.
  - Bad years: −16% in 2011, −11% in 2018, −8% in 2022, 0% in 2025.
- **The model minimises risk.** Its beta is 0.48, capturing 54% of the index's up days and 47% of its down days. Its worst fall was 2020-02 to 2020-03, recovered by 2020-09.
  - With idle cash earning the 3-month rate (as it would in a real account), it makes +15.8%/yr at a Sharpe of 1.64.
  - Its excess over the index is still not statistically proven.

**Sensitivity** (one change at a time from the default; full grid in the JSON):

- **Costs:** at 50 bps per side the model makes +11.7%/yr and momentum-30 +19.0%. Neither depends on cheap trading.
- **Model book size:** 10 names give +15.2%/yr, 20 give +13.4%, 50 give +10.7%. The signal is strongest at the top.
- **Rebalance frequency:**
  - Model weekly: +14.9%/yr, but turnover rises to 14× a year.
  - Model quarterly: +11.3%/yr.
  - Momentum-30 monthly: +18.2%/yr; yearly: +17.4%.
- **Universe:** the model makes +9.4%/yr in large caps only and +15.5% across all 500. Like momentum, its edge is larger outside the top 100.
- **Without the trend overlay:** the model makes +16.7%/yr, but its drawdown nearly doubles (−29.3% against −17.4%).

These are one-at-a-time looks, so the best cell of each row is flattered: don't pick settings from them.

**Survivorship bias** (the same rules run on today's survivors only, which is what a survivor-only test shows):

| strategy | inflation from survivors only |
|---|---|
| equal weight | +4.5%/yr |
| momentum-30 | +3.1%/yr |
| model | +0.6%/yr |

This is why the point-in-time archive matters.

**Capacity** (each rebalance's trades as a share of the stock's 21-day median traded value):

- **₹1 crore and ₹10 crore:** trades are well under 1% of daily volume (p95 below 5%). No practical limit.
- **₹100 crore:** momentum-30's p95 trade is 49% of a day's volume, and 29% of its trades exceed 10%. It would need to trade over several days. The model book's p95 is 26%.

**Overfitting:**

- The probability of backtest overfitting across all 52 variants is 0.01: the variants that ranked well in one half of the history kept ranking well in the other.
- The best variant's deflated Sharpe probability is about 1.0 after allowing for 52 trials.
- This argues against luck in the ranking. It does not remove the limits in §4.

**Forward Monte Carlo** (block bootstrap of each book's own daily history):

| book | 1-year median (5–95%) | P(loss), 1 year | P(beat Nifty 500), 1 year / 3 years |
|---|---|---|---|
| momentum-30 | +20% (−16% to +64%) | 18% | 77% / 89% |
| model | +14% (−5% to +36%) | 13% | 58% / 66% |

These assume the future resembles 2011–2026.

**Being tested live** (paper books in ₹, from 2026-12-04):

- `in_top20`: the model.
- `in_mom30`: momentum-30.
- `in_blend`: the blend. It was found after looking at the results, so only its live record counts.
- `in_ew250`: the equal-weight control.
- `in_nifty50`: Nifty 50 ETF.

Every strategy can be replayed with any settings through `POST /v1/simulate/backtest`, or the Backtest tab on the website.

## 7. Three parallel tracks: long-term, short-term, mixed — pre-registered (2026-12-04, before any run)

*Arka: "I need better strategy… more short-term ideas in parallel to long-term ideas. Maintain at least 3 parallel
strategies: long term, short-term and mixed."*

Each track gets several candidates. The candidate that runs live is chosen by a rule set now. All candidates are
reported. Same data, universe, simulator and costs as §3–§6 (point in time, failures included, 15 bps per side,
decisions at a close and returns from the next session).

**Short-term track** (holding about a week): rebalance every 5 sessions, top 20 in large+mid, production weights,
trend overlay on, full rebalancing (signals decay fast). Candidates:

| | candidate | score |
|---|---|---|
| S1 | 5-day model | the walk-forward model's 5-session forecast |
| S2 | short model | mean z-score of the 5- and 21-session forecasts |
| S3 | 1-week reversal | −(last 5 sessions' return) |
| S4 | 1-week continuation | +(last 5 sessions' return) |
| S5 | accumulation | z(delivery share vs its norm) + z(last 5 sessions' return) |
| S6 | breakout | z(volume vs its 3-month norm) + z(position in the 1-month range) + z(price vs 50-day average) |
| S7 | near the 52-week high | distance from the 52-week high (closest first) |

**Long-term track** (holding about six months): 30 names, rebalance every 126 sessions, six start days across the
cycle. Candidates:

| | candidate | rule |
|---|---|---|
| L1 | momentum-30 | the current rule: equal weight, no overlay |
| L2 | momentum-30 + trend | the same, at half gross when the market is below its 200-day trend |
| L3 | low-volatility momentum | momentum-30 among the 200 most traded with 1-year volatility below that day's median |
| L4 | momentum-30, risk-weighted | ½ equal + ½ inverse-volatility weights, 8% cap |
| L5 | 63-day model, quarterly | the walk-forward 63-session forecast, top 30, rebalanced every 63 sessions, production weights |
| L6 | 12-1 momentum-30 | 12-1 momentum among the 200 most traded, top 30, equal weight |

**Mixed track** (monthly): rebalance every 21 sessions, top 20, production rules with partial trading. Candidates:

| | candidate | score |
|---|---|---|
| M1 | India model | the live composite (§4) |
| M2 | blend | ½ model + ½ momentum-30 score |

**Selection rule.**
- **Choose on the first half.** In each track, the candidate with the highest Sharpe ratio over 2011-01-03 → 2018-12-31 (cash at 0) is selected. Within 0.05 Sharpe, the one with lower turnover wins.
- **Judge on the second half.** Its result over 2019-01-01 → today is the out-of-sample evidence for the choice. The other candidates' second halves are reported beside it, so nobody has to take the choice on trust.
- **Short-term gate.** A short-term candidate must also have beaten the Nifty 500 over the first half. If none did, the short-term track holds cash and says so, rather than trading for the sake of it.

**Combined book.** Equal thirds of capital in the three chosen sleeves. Reported with the correlation between sleeves,
to show what running them in parallel adds.

**Also reported:**
- costs of 10, 15, 25 and 40 bps per side for the short-term winner, whose turnover will be high;
- each track's calendar years and sub-periods.

**Live.** Paper books `in_long`, `in_short`, `in_mixed` and `in_combo`, daily picks with reasons per track, the API's
`/v1/picks/in?track=` and the website's track selector.


### 7.1 Results (run 2026-12-04, `ops/research/india_tracks_2026_12.py` → `reports/alpha/india_tracks.json`)

2011-01-03 → 2026-12-04, point in time, failed stocks included, 15 bps per side, cash at 0. Nifty 500 over the same
window: +10.6%/yr, Sharpe 0.71, worst drawdown −38.3%; 2019 → today +13.2%/yr. "Excess" is over the Nifty 500 with a
90% stationary-bootstrap interval.

| | candidate | 2011–26 CAGR | Sharpe | worst DD | **2011–18 Sharpe** (choice) | 2011–18 CAGR | 2019–26 CAGR | 2019–26 excess [90%] | turnover/yr |
|---|---|---|---|---|---|---|---|---|---|
| S1 | 5-day model | +16.4% | 1.46 | −20.6% | 1.66 | +17.9% | +14.9% | +0.7% [−5.8, +7.5] | 46.7 |
| **S2** | 5- and 21-day model | +16.7% | 1.48 | −20.3% | **1.70** | +18.3% | +15.1% | +0.9% [−5.8, +7.9] | 40.3 |
| S3 | 1-week reversal | −5.1% | −0.27 | −64.5% | −0.41 | −7.1% | −3.1% | −15.8% [−22.5, −10.3] | 68.1 |
| S4 | 1-week continuation | −2.1% | −0.06 | −46.9% | −0.24 | −4.6% | +0.5% | −12.1% [−21.0, −2.1] | 66.9 |
| S5 | accumulation | +3.2% | 0.30 | −35.0% | 0.41 | +4.5% | +1.9% | −11.0% [−19.0, −3.0] | 62.1 |
| S6 | breakout | +1.0% | 0.14 | −42.2% | −0.08 | −2.4% | +4.5% | −8.1% [−16.4, −0.1] | 48.8 |
| S7 | near the 52-week high | +5.5% | 0.55 | −23.9% | 0.47 | +4.3% | +6.8% | −6.6% [−13.2, +2.5] | 28.3 |
| L1 | momentum-30 | +19.3% | 1.00 | −36.6% | 0.88 | +14.8% | +23.9% | +9.9% [+3.8, +17.0] | 2.9 |
| L2 | momentum-30 + trend | +16.1% | 1.03 | −28.5% | 0.96 | +13.0% | +19.2% | +5.3% [−1.7, +12.5] | 2.2 |
| L3 | low-volatility momentum | +16.2% | 1.02 | −33.0% | 1.05 | +14.9% | +17.5% | +3.8% [−1.0, +9.9] | 2.4 |
| L4 | momentum-30, risk-weighted | +18.9% | 1.02 | −34.5% | 0.91 | +14.7% | +23.2% | +9.2% [+3.4, +15.7] | 2.9 |
| **L5** | 63-day model, quarterly | +13.3% | 1.16 | −27.9% | **1.26** | +11.6% | +15.1% | +1.1% [−5.5, +8.1] | 3.8 |
| L6 | 12-1 momentum-30 | +16.8% | 0.83 | −49.1% | 0.70 | +12.3% | +21.5% | +8.4% [+0.9, +16.6] | 2.7 |
| **M1** | India model | +13.4% | 1.41 | −17.4% | **1.54** | +12.9% | +13.8% | −0.4% [−7.1, +7.1] | 4.3 |
| M2 | blend | +16.5% | 1.32 | −21.6% | 1.40 | +15.4% | +17.5% | +3.2% [−3.5, +11.6] | 3.3 |

**The rule chose L5 (long), S2 (short) and M1 (mixed).** No tie-break was needed. These three now run live as
`in_long`, `in_short` and `in_mixed`, with `in_combo` holding equal thirds.

**What the second half says about the choice.**
- **No chosen track beat the Nifty 500 by a margin the data can confirm after 2019.** L5 +1.1%, S2 +0.9%, M1 −0.4%; every interval spans zero. Their case rests on risk: Sharpe 1.2–1.5 against the index's 0.7, and drawdowns of −17% to −28% against −38%. They earn index-like returns with a smaller fall.
- **The Sharpe rule passed over the highest-returning long strategy.** Momentum-30 (L1) was the only long candidate whose post-2019 excess is clearly positive (+9.9%, interval +3.8 to +17.0). Its 2011–18 Sharpe (0.88) was the lowest of the momentum variants, because it is fully invested through crashes (worst drawdown −36.6%). Choosing L1 now would be a choice made with the second half in view, so the rule's pick stands. L1 keeps its own paper book (`in_mom30`, running since 2026-12-04). Arka can override the long track by writing `{"long": "L1"}` to `data/gold/india/track_overrides.json`; the API and site then label it "Arka's override".
- **Simple short-term price rules do not work in India after costs.** Reversal, continuation, accumulation, breakout and 52-week-high all lost to the index in both halves; S3–S6 lost money outright at 50–70 round trips a year. Only the model's 5- and 21-day forecasts cleared the gate.
- **The short-term track lives or dies on costs.** S2 at 10 / 15 / 25 / 40 bps per side: +19.1% / +16.7% / +12.1% / +5.5% a year. Above roughly 25 bps it falls behind the index (+10.6%). Retail delivery trades in India pay STT, exchange and stamp charges of about 12–15 bps a side before spread and slippage, so the 15 bps assumption is not generous.

**Running three tracks diversifies less than it sounds.**
- Combined thirds: +14.5%/yr, Sharpe 1.38, worst drawdown −20.9%; 2019 → today +14.7% (excess +0.5%, interval −5.7 to +7.1).
- The sleeves' daily returns are correlated 0.88 (L5–S2), 0.97 (L5–M1) and 0.91 (S2–M1). All three are the same model at different horizons, and today's books share most of their top names.
- **Swapping in momentum would not change that much.** Momentum-30's correlations with the model sleeves are 0.84–0.88, because every long-only Indian equity book moves mostly with the market.

**Not pre-registered: every one-per-track combination** (in the JSON as `post_hoc_combinations`; none is chosen from it).

| combination | CAGR | Sharpe | worst DD | 2019–26 | highest sleeve correlation |
|---|---|---|---|---|---|
| L5 + S2 + M1 (the rule's) | +14.5% | 1.38 | −20.9% | +14.7% | 0.97 |
| L2 + S2 + M1 | +15.5% | 1.32 | −19.4% | +16.2% | 0.91 |
| L1 + S2 + M1 | +16.6% | 1.29 | −22.9% | +17.8% | 0.91 |
| L1 + S2 + M2 | +17.6% | 1.27 | −23.4% | +19.0% | 0.93 |

**Weekly.** `ops/weekly_retrain.sh` re-runs the script on the refreshed walk-forward scores. The rule may change a
track's pick only if the extended 2011–18 scores change the ranking; any change shows in the weekly diff and the API's
`chosen_by` field.

## 8. A large simulation for robust, high-return track choices — pre-registered (2026-12-06, before any run)

*Arka, 2026-12-06: "Run a lot of simulation on Indian data too to make robust and effective choice with high
returns. Balance between risk/exploration and stability."*

The §7 rule chose each track by first-half Sharpe ratio. In the second half that favoured steadiness over return:
the chosen long sleeve (L5) made +15.1%/yr against momentum-30's +23.9%. This section searches a much wider space
and chooses with a rule that trades return against drawdown explicitly. It judges the rule by running it in real
time.

**Data and simulator.**
- **Window:** the same point-in-time panel (failed and delisted names included), 2011-01-03 → 2026-12-04.
- **Simulation:** a new GPU simulator (`ops/research/india_grid_2026_12.py`). Decisions are made at a close and earn
  from the next session. Positions drift between rebalances. Costs are 15 bps per side on turnover. Price
  returns, like the Nifty 500 benchmark (price index). Uninvested cash earns India's 3-month rate.
- **Tranches:** each configuration runs as four tranches with staggered start days, averaged. The rebalance cycle
  is split evenly: every 5 sessions → offsets 0, 1, 2, 3; 21 → 0, 5, 10, 15; 63 → 0, 15, 31, 47; 126 → 0, 31,
  63, 94.
- **Validation:** before any result is read, the simulator is checked against `alpha/sim.py` on momentum-30 (L1):
  2011–26 CAGR within 1%/yr.

**Grid** (21,504 configurations, 86,016 full-period simulations):
- **signal** (14): `mom30` (risk-adjusted 6- and 12-month return); `mom12_1`; `resmom` (residual 12-1 momentum);
  `mom6v` (6-month return ÷ 1-year volatility); `high52` (near the 52-week high); `trend` (distance above the
  200-day average); `lowvol`; `model` (live composite); `model_fn`; `model63` (63-session forecast); `model_st`
  (mean z of the 5- and 21-session forecasts); `mom30+lowvol`; `mom30+model`; `mom30+high52` (z-score sums);
- **established filter** (3), the "hard to fail" choice, known at each date:
  - `F0`: none;
  - `F1`: at least 504 sessions of trading history, price ≥ ₹50, no lower-circuit lock in the last 21 sessions;
  - `F2`: F1, and 1-year volatility below that day's 80th percentile in the universe;
- **universe** (4): the 100, 200, 250 or 500 most traded names (point in time);
- **holdings** (4): 10, 20, 30 or 50;
- **rebalance** (4): every 5 sessions (short track), 21 (mixed), 63 or 126 (long);
- **weights** (2): equal, or ½ equal + ½ inverse volatility;
- **buffer** (2): none, or a holding is kept while it ranks within 1.5 × holdings;
- **overlay** (2): none, or half exposure while the Nifty 500 is below its 200-day average (checked daily, one
  session old, 15 bps per unit of exposure change).

**Balanced selection rule** (per track):
- **Admissible:** max drawdown no deeper than the Nifty 500's over the same window, and Sharpe ratio at least the
  Nifty 500's.
- **Objective:** CAGR. The pick is the admissible configuration with the best plateau, the average objective
  over itself and every configuration one step away in one parameter (§5 of RESEARCH_US_ENGINE). An inadmissible
  neighbour counts as min(its excess over the Nifty 500, 0).
- **Also reported:** a *stable* pick (the same rule with Sharpe as the objective) and an *exploratory* pick (CAGR,
  with drawdown allowed 10 points deeper than the Nifty 500's).

**Evidence.**
1. **Walk-forward:** at each year-end from 2015 to 2025, each track chooses by the rule with data from 2011-01-03
   to that date and holds the next year. The out-of-sample record is 2016 → 2026-12-04, and it is the main
   evidence.
2. **The §7 split:** choose on 2011–18, judge on 2019–26.
3. **PBO** (CSCV, 16 blocks) per track, **SPA** against the Nifty 500 and against momentum-30, and the **deflated
   Sharpe** with the full trial count.
4. **1,000,000 five-year paths** of the joint daily returns (chosen pick, Nifty 500, momentum-30), stationary
   bootstrap with mean block 63 sessions: P(beat the Nifty 500), P(beat momentum-30) and the drawdown distribution.

**No clean holdout exists.** All of 2011–2026 has been looked at in §4–§7, and the signal list draws on those
results (momentum-30 did well). The walk-forward record measures what this rule would have earned in real time.
It does not remove that design bias.

**Combined book:** 50% long + 30% mixed + 20% short (core and satellites), reset monthly; equal thirds are also
reported.

**Adoption:** a walk-forward pick that beats both the Nifty 500 and the current §7 choice of its track over 2016–26
is *proposed* to Arka as the new track strategy. Nothing in the live books changes without Arka's OK.

### 8.1 Results (2026-12-06)

All numbers are price returns before tax. Stages and raw output: `reports/alpha/india_grid.json`. The simulator
passed its check against `alpha/sim.py`.

**Admissible configurations.** Under the balanced rule (drawdown and Sharpe at least as good as the Nifty 500's,
2011–26) the counts were: short 2,492 of 5,376; mixed 3,211 of 5,376; long 6,928 of 10,752. Over 2011-01-03 →
2026-12-04 the Nifty 500 made 10.4%/yr, with Sharpe 0.31 and maximum drawdown −38.3%.

**Full-period picks** (in sample, optimistic):

| track | mode | pick | CAGR | Sharpe | max DD |
|---|---|---|---|---|---|
| short | balanced | model_st/F0/top500/k10/r5/ew/buf/trend | 42.5% | 1.85 | −21.7% |
| short | stable | model/F2/top500/k50/r5/ew/buf/trend | 24.6% | 1.32 | −24.6% |
| short | exploratory | model_st/F0/top500/k20/r5/ew/buf | 42.5% | 1.65 | −34.9% |
| mixed | balanced | mom30+model/F2/top500/k20/r21/ew/buf/trend | 29.4% | 1.33 | −24.5% |
| mixed | stable | mom30+model/F2/top500/k30/r21/ew/buf/trend | 27.8% | 1.30 | −27.9% |
| mixed | exploratory | mom30+model/F2/top500/k20/r21/ew/buf | 32.6% | 1.28 | −33.8% |
| long | balanced = exploratory | mom30+model/F2/top500/k10/r63/ew/buf | 31.3% | 1.16 | −32.5% |
| long | stable | mom30+model/F2/top500/k30/r63/risk/buf/trend | 24.4% | 1.18 | −26.6% |

**1. Walk-forward** (the main evidence; out of sample 2016-01-01 → 2026-12-04; a 30 bps charge at every switch):

| | CAGR | vol | Sharpe | max DD | vs Nifty 500 | t (annual) | years ahead |
|---|---|---|---|---|---|---|---|
| short | 38.3% | 19.0% | 1.52 | −37.7% | +26.0 | 3.8 | 10/11 |
| mixed | 27.3% | 18.6% | 1.10 | −37.1% | +15.0 | 2.5 | 8/11 |
| long | 26.8% | 20.5% | 1.00 | −34.1% | +14.5 | 2.2 | 7/11 |
| combo 50/30/20 | 29.3% | 19.0% | 1.17 | −33.1% | +17.0 | 2.8 | 8/11 |
| equal thirds | 30.9% | 18.6% | 1.26 | −33.0% | +18.6 | 3.0 | 8/11 |
| Nifty 500 | 12.3% | 15.9% | 0.47 | −38.3% | | | |
| momentum-30 (L1) | 19.1% | 21.1% | 0.68 | −37.9% | | | |
| §7 choices S2 / M1 / L5 | 15.5% / 12.8% / 12.7% | | | | | | |

- Every track beat both benchmarks and its §7 choice. The adoption condition is met for all three.
- The choices settled early. From the 2019 year-end the short track always chose `model_st/…/top500/k10/r5`, the
  mixed track `mom30+model/F2/top500/k20/r21`, and the long track `mom30+model/…/top500/k10–20/r63`. Before that
  the rule chose 20–30 holdings.
- Calendar years, combo vs Nifty 500: 2016 +3.7 vs +3.8; 2017 +82.6 vs +35.9; 2018 −7.9 vs −3.4; 2019 +5.9 vs
  +7.7; 2020 +71.5 vs +16.7; 2021 +92.6 vs +30.2; 2022 +8.8 vs +2.4; 2023 +70.6 vs +25.8; 2024 +24.0 vs +15.2; 2025
  +8.4 vs +6.7; 2026 to date +9.2 vs +0.8.

**2. The §7 split** (choose on 2011–18, judge on 2019-01-01 → 2026-12-04). Over those years the Nifty 500 made 12.9%
and momentum-30 22.8%. The §7 choices made 14.6% (S2), 13.4% (M1) and 14.6% (L5).

| track | balanced (out) | stable (out) | exploratory (out) | balanced pick's rank in its track |
|---|---|---|---|---|
| short | 35.4%, DD −39.3% | 31.4%, DD −22.3% | 38.1%, DD −37.7% | beats 98% |
| mixed | 33.1%, DD −32.0% | 29.9%, DD −34.7% | 34.7%, DD −33.0% | beats 98% |
| long | 31.3%, DD −30.6% | 31.2%, DD −30.5% | 39.2%, DD −33.3% | beats 99% |

Out of sample, the 2011–18 choices beat 94–100% of their track's configurations.

**3. Stress tests of the walk-forward records** (the picks are fixed, so these measure fragility, not a new
choice):

| scenario | short | mixed | long | combo |
|---|---|---|---|---|
| base (15 bps per side) | 38.3% | 27.3% | 26.8% | 29.3% |
| 25 bps per side | 31.7% | 25.9% | 25.9% | 27.2% |
| 40 bps per side | 22.3% | 23.9% | 24.5% | 24.1% |
| trade one session late | 32.6% | 27.7% | 26.3% | 28.1% |
| no buys of upper-circuit names | 33.8% | 27.2% | 26.6% | 28.3% |
| all: 25 bps + one session late + no locked buys | 23.8% | 26.1% | 25.1% | 25.3% |

The monthly and quarterly tracks barely move. The weekly short track loses 15 of its 38 points under the combined
stress. Its edge is real but cost-sensitive.

**Established-names variant** (post hoc, added 2026-12-06): the same walk-forward, restricted to the 250 most traded
names. Short 31.3% (t 4.1, 10/11 years, DD −36.3%); mixed 22.7% (t 1.7); long 24.1% (t 2.0, DD −30.3%); combo
25.3% (Sharpe 1.00, DD −32.4%). Its picks are `model_st/F0/top250/k10/r5/ew/buf`,
`mom30+model/F2/top250/k10/r21/ew/buf/trend` and `mom30+model/F2/top250/k10/r63/ew/buf`. Leaving the smaller names
out costs about 4 points a year; most of the edge remains.

**Universe control** (no selection: equal weight of every eligible name, monthly, 2016–26):

| | top 100 | top 200 | top 250 | top 500 |
|---|---|---|---|---|
| F0 | 9.7% | 11.4% | 11.9% | 12.1% |
| F2 | 12.3% | 13.1% | 13.3% | 14.3% |

Owning the universe gives at most 2 points over the Nifty 500. The picks' 14–26 points of excess come from the
stock selection.

**4. Statistics** (whole grid, 2011–26, daily):
- **SPA:** p < 0.0001 in every track, against the Nifty 500 and against momentum-30.
- **PBO (CSCV, 12,870 splits):** short 0.000, mixed 0.001, long 0.002.
- **Deflated Sharpe** of the balanced pick's daily excess over the Nifty 500, N = 21,504: short 0.23, mixed 0.02,
  long 0.17. With this many trials and this spread of Sharpe ratios, the best-of-N benchmark (daily SR 0.096–0.138)
  sits above each pick's daily SR. The test does not certify the picks by themselves. SPA, which allows for the
  correlation across the grid, says the best of the grid is real; PBO says the ranking persists out of sample.

**5. One million five-year paths** (stationary bootstrap, mean block 63, joint returns):

| | median CAGR | 5th–95th pct | P(beat Nifty 500) | P(beat momentum-30) | median max DD | P(DD worse than −30%) |
|---|---|---|---|---|---|---|
| short (walk-forward record) | 38.9% | 16.9% → 68.5% | 1.000 | 0.997 | −26.6% | 0.43 |
| mixed | 27.8% | 8.1% → 53.4% | 0.986 | 0.938 | −28.5% | 0.46 |
| long | 27.5% | 6.4% → 54.0% | 0.965 | 0.917 | −30.4% | 0.59 |
| combo | 30.0% | 9.5% → 56.2% | 0.992 | 0.977 | −29.0% | 0.47 |
| Nifty 500 | 12.7% | −0.3% → 26.8% | | 0.124 | −23.6% | 0.39 |
| momentum-30 | 19.4% | 1.8% → 40.9% | 0.876 | | −32.5% | 0.58 |

The paths resample the past, so they assume the edge persists. They describe the spread of outcomes if it does,
not the chance that it decays.

**Caveats.**
- **No clean holdout.** Every year was seen in §4–§7, and the `model` signals came out of that work. The
  walk-forward and the split measure the rule, not the design.
- **Drawdowns are equity-like.** The tracks' worst out-of-sample drawdowns (−34% to −38%) match the Nifty 500's.
  In the paths, about half of all five-year windows see a fall worse than −30%.
- **Concentration.** The picks hold 10–20 names.
- **The edge rests on one model.** `model_st` and `mom30+model` use the India model's causal walk-forward scores
  (refit every 63 sessions, purged, embargoed). If that pipeline changes, these results need rerunning.
- **Pre-tax, and the short track pays more tax.** The weekly track realises almost all gains as short-term capital
  gains (20%), against 12.5% long-term. It also pays the most costs.
- **Price limits.** The upper-circuit rule is a proxy built from daily bars, not order-book data.

**Proposal to Arka (not applied).** Replace the §7 track choices with the balanced full-period picks. These are also
the walk-forward choices since 2020, give or take a buffer or overlay:
- **short:** `model_st/F0/top500/k10/r5/ew/buf/trend`, replacing S2;
- **mixed:** `mom30+model/F2/top500/k20/r21/ew/buf/trend`, replacing M1;
- **long:** `mom30+model/F2/top500/k10/r63/ew/buf`, replacing L5.

The established-names variant (top 250, same signals) gives up about 4 points a year for more liquidity and steadier
names. Nothing changes in the paper books until Arka says which, if either.
