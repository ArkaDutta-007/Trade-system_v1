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
| **momentum-30 style** (30 names, 6-monthly) | **+20.3%** | 1.04 | −36.0% | 20% | **+9.0% (+3.5, +14.4)** |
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

