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
