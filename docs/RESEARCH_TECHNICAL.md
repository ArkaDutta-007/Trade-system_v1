# Chart patterns, support/resistance and a buy/sell weighting — do they carry information?

*Arka, 2026-12-06: "TradingView-like forecast (graphical plotting 1M–3M–6M–1Y–2Y), buy/sell weightage, reasons
(LLM-augmented, detailed bullets)… simulation needs proper triggers and support-resistance pattern recognition
(cup & handle, triangles, flags-pennants, head & shoulders, wedges…)".*

The site will draw these patterns and simulate their triggers. Before it does, this note asks how each pattern
has actually behaved. Without that, the chart would show textbook shapes with textbook confidence, and the
literature says that confidence is mostly unearned (Lo, Mamaysky & Wang 2000 find modest information in some
patterns; Bulkowski's catalogues are not out-of-sample).

## 1. Pre-registration (2026-12-06, before any study run)

**Engine.** `src/trading_system/technical/`:
- **Pivots:** zigzag swing points that reversed by ≥ 2 ATR(14). A pivot is usable only from the bar that
  confirmed it.
- **Support and resistance:** confirmed pivots of the last 504 bars, clustered within 0.6 ATR, at least two
  touches each.
- **Setups:** head & shoulders and its inverse, double top/bottom, ascending/descending/symmetrical triangles,
  rising/falling wedges, rectangles, bull/bear flags and pennants, and cup & handle. Each has a trigger line,
  a stop and a measured-move target. Thresholds are in ATR units and were fixed from textbook definitions before
  any data was looked at. Geometry tests: `tests/test_technical.py`, including a no-look-ahead test.
- **Trigger:** a close beyond the trigger line, in the setup's direction, before the setup expires or is
  invalidated.

**Data.**
- **India:** NSE 2008-01 → 2026-12-04, adjusted OHLC, failed and delisted names included. Events count only
  when the name was among the 500 most traded (63-session average turnover, point in time) and closed at or
  above ₹20.
- **US:** `ohlcv_deep`, 1,000 large names, 1995 → 2026-11. These are **survivors**, so levels are biased up.
  Only market-relative results are read.

**Outcome.** The directional excess log return after the trigger close: dir × (stock − equal-weight universe
mean), over 5, 21 and 63 sessions. Also reported: target-before-stop rate (close-based, within 63 sessions) and
the average R multiple.

**Verdict per pattern and direction.**
- **"Has worked":** development-window (≤ 2018) mean directional 21-session excess > 0 with a month-clustered
  t > 2, and the 2019 → 2026 window has the same sign with t > 1.
- **"Mixed":** one window only.
- **"No edge":** otherwise.

This verdict and its numbers are shown next to every pattern on the site.

**Buy/sell weighting.** The candidate inputs, each known at month-end:
- trend: close vs 200-day average, 50 vs 200-day;
- 12-1 momentum;
- RSI(14);
- distance to the 52-week high;
- position between nearest support and resistance;
- net direction of patterns triggered in the last 20 sessions;
- ATR/price.

Procedure:
1. Measure each input's cross-sectional rank IC with the next 21-session excess return, monthly, ≤ 2018 only.
2. Weight = IC/sd(IC) for inputs with |t| > 2, 0 otherwise, keeping the estimated sign.
3. Judge the resulting composite once, on 2019 → 2026: IC and the top-minus-bottom quintile spread.

Where the forecast layer has a validated stock-specific view, it enters too, weighted by its own development
IC/sd(IC); today that is India at 1W–3M (docs/RESEARCH_FORECAST.md §6.1). The site shows the buy weight as the
composite's percentile across the market's names, with every input's contribution and the composite's 2019–26
record.

**Not claimed.** A pattern on the chart is a description. The simulation shows what *this stock's own recent
volatility* implies for the trigger, stop and target. It is not a forecast that the pattern will work.

## 2. Results (2026-12-06; `ops/research/technical_2026_12.py study` then `report`; `reports/alpha/technical.json`)

The study was run once with the rules above. No threshold, pattern definition or input was changed after seeing results.

**How to read the two outcome columns.** *x21* is market-relative: the stock's 21-session log return minus the
equal-weight universe's, signed by the pattern's direction. *R* is absolute: the trade as drawn (entry at the
trigger close, exit at the target, the stop or 63 sessions), in units of the entry-to-stop risk. In markets that
mostly rose, *R* flatters long setups and penalises short ones even when they carry no market-relative information.
The verdict uses x21 only.

### 2.1 India (NSE top 500 by turnover, ₹20+, 2008 → 2026; dev ≤ 2018, test 2019 →)

| pattern (direction) | verdict | dev n | dev x21 (t) | test n | test x21 (t) | test target rate | test avg R |
|---|---|---:|---:|---:|---:|---:|---:|
| double top (short) | **has worked** | 5,527 | +0.62% (2.4) | 4,374 | +0.50% (2.2) | 41% | −0.11 |
| descending triangle (short) | **has worked** | 1,072 | +1.57% (3.2) | 801 | +0.68% (1.3) | 28% | −0.09 |
| bear flag (short) | **has worked** | 11,787 | +0.92% (2.4) | 9,285 | +0.35% (1.1) | 13% | −0.23 |
| bear pennant (short) | mixed | 2,802 | +1.65% (3.0) | 2,171 | +0.36% (0.8) | 13% | −0.26 |
| head & shoulders (short) | mixed | 2,336 | +0.17% (0.5) | 2,015 | +0.75% (1.8) | 28% | −0.13 |
| rectangle (short) | mixed | 859 | +0.90% (2.0) | 707 | +1.54% (1.9) | 42% | −0.20 |
| symmetrical triangle (short) | mixed | 1,488 | +0.57% (1.5) | 1,136 | +0.48% (1.2) | 12% | −0.23 |
| rising wedge (short) | no edge | 4,987 | −0.43% (−1.6) | 4,248 | −0.15% (−0.5) | 28% | −0.23 |
| cup & handle (long) | no edge | 2,753 | +0.76% (1.7) | 2,371 | −0.66% (−1.7) | 25% | +0.23 |
| inverse head & shoulders (long) | no edge | 2,376 | +0.24% (0.8) | 1,869 | −0.77% (−2.5) | 43% | +0.11 |
| ascending triangle (long) | no edge | 1,444 | +0.68% (1.6) | 1,096 | −0.51% (−1.0) | 41% | +0.18 |
| double bottom (long) | no edge | 7,051 | +0.18% (0.8) | 5,696 | −0.06% (−0.2) | 55% | +0.12 |
| bull flag / pennant (long) | no edge | 10,236 / 2,956 | −0.01% / +0.41% | 9,258 / 2,400 | −0.23% / −0.14% | 27% / 31% | +0.31 / +0.31 |
| falling wedge (long) | no edge | 3,829 | −0.52% (−1.6) | 3,097 | −0.07% (−0.2) | 38% | +0.18 |
| rectangle / sym. triangle (long) | no edge | 1,006 / 1,733 | +0.05% / +0.07% | 821 / 1,287 | −0.17% / +0.04% | 58% / 26% | +0.06 / +0.35 |

**Reading.** In India, completed *bearish* patterns have been followed by the stock lagging the market: double
tops, descending triangles and bear flags in both windows. The lag is small (0.35–0.7% over a month in 2019 → 2026).
As stand-alone short trades with the drawn stop, they still lost on average (R < 0), because the market rose. Their
use is as a reason to avoid or underweight a name, not to short it. No bullish pattern beat the market after its
breakout in either market. The breakout itself often reached its target (double bottoms: 55%), but no more often
than the market's own rise explains.

### 2.2 US (1,000 large survivors, 1995 → 2026-11)

Every pattern in both directions: **no edge**. The best development-window t was 1.1, and the
two |t| > 2 results (double top, development; head & shoulders, test) have the *wrong* sign for the pattern. This is
consistent with a liquid, heavily arbitraged market. On the site, each US pattern carries its "no edge" record.

### 2.3 Buy/sell weighting

| input | India weight | US weight |
|---|---:|---:|
| close vs 200-day average | 0.20 | 0 |
| 50- vs 200-day average | 0.26 | 0 |
| 12-1 momentum | 0.27 | 0 |
| RSI(14) | 0 | −0.28 (reversal) |
| near the 52-week high | 0.27 | 0 |
| position between support and resistance | 0.36 | 0 |
| patterns triggered in the last 20 sessions | 0 | −0.19 (contrarian) |
| ATR / price (volatility) | −0.26 | 0 |
| forecast layer's 1M stock-specific view | 0.59 | — (no validated view) |

The composite was judged once on 2019 → 2026 (monthly, 21-session excess):

| | rank IC (t) | top-minus-bottom fifth, per month (t) | months |
|---|---:|---:|---:|
| India, technical inputs only | **+0.034 (1.9)** | **+1.32% (2.3)** | 94 |
| US, technical inputs only | −0.001 (−0.1) | −0.17% (−0.4) | 93 |

With the forecast layer added, the India weighting is dominated by a component with its own out-of-sample record
(1M view: development IC 0.100, t 5.8; 2019 → 2026 IC 0.067, t 4.6; docs/RESEARCH_FORECAST.md §6.1).

**Verdicts.**
- **India:** the buy/sell weight is a modest, tested ranking signal.
- **US:** it has **no out-of-sample information**. The site says so next to the gauge, and the
  weight should be read as a summary of the chart, not a prediction.

### 2.4 What goes live
- **The chart:** candles, support/resistance, every forming or recently triggered setup with its trigger, stop and
  target, and the forecast cone for 1M–2Y. The cone comes from the forecast layer (docs/RESEARCH_FORECAST.md),
  not from the patterns.
- **Pattern records:** each setup shows its market's record from the tables above.
- **Gauge:** the buy/sell gauge, with each input's contribution and the composite's 2019 → 2026 record.
- **Reasons:** written reasons, as deterministic bullets for every name. For the 30 highest and 10 lowest buy
  weights per market each day, qwen3.7-flash writes detailed bullets from the same facts only.
- **Simulator:** a trigger simulator (block bootstrap of the stock's own last two years of returns) that runs in the
  browser with editable trigger, stop, target, wait, hold and drift.

**Not done / next.**
- The pattern detector's thresholds were not tuned. Tuning them on the development window is the obvious next step,
  but it would need a fresh test window to judge.
- Volume confirmation of breakouts is not used.
- The US sample is survivors only.

## 3. Are the simulator's probabilities calibrated? Pre-registration (2026-12-07, before the run)

The site's trigger simulator turns a setup's stop and target into probabilities: target first, stop first, time
exit. They come from a block bootstrap of the stock's own last two years of returns. This section asks whether
those probabilities matched what happened.

**Sample.**
- Every in-universe event from §2 in India, and a deterministic one-in-three sample in the US.
- At the trigger close, simulate with the stock's prior 503 daily returns (2,000 paths, 63-session hold, close-based
  exits, as on the site).
- Exclude outcomes still open at the data's end.

**Drifts.** Zero, and the stock's own prior two-year mean (the site's "historical" option). The site's default,
"model", has no history before 2025, so it is not tested.

**Measures, by market and window** (development ≤ 2018, test 2019 →):
- mean predicted vs realised rates for target, stop and time;
- the multi-class Brier score and its skill against climatology, where climatology is the pattern type's
  development-window outcome shares;
- reliability in deciles of predicted target probability.

**Pattern edge in probability terms.** Realised target rate minus the zero-drift predicted rate, per pattern and
direction, with a month-clustered t. A pattern "beats its volatility" if the gap is > 0 with t > 2 in development
and the same sign with t > 1 in test.

**Rule.** Nothing is tuned on the test window. If the default drift is miscalibrated in development by more than
5 percentage points on target-first, the site will say so next to the simulator. Any fix is reported with its
test-window result.

### 3.1 Results (2026-12-07; `technical_2026_12.py calib` → `calib_report`, `reports/alpha/technical.json` "calibration")

204,214 simulated setups: India 103,663 (2010-01 → 2026-12) and US 100,551 (1996-12 → 2026-12, a one-in-three
sample). Each setup used 2,000 paths, its own prior 503 returns and a 63-session hold. Outcomes still open were excluded.

| | n | target first: realised / zero drift / own mean | stop first: realised / zero / own | Brier skill vs pattern climatology: zero / own |
|---|---:|---|---|---|
| India dev (≤ 2018) | 54,799 | **.292** / .294 / .318 | .471 / .500 / .481 | **+4.7%** / +1.4% |
| India test (2019 →) | 48,864 | **.303** / .305 / .329 | .494 / .506 / .489 | **+5.6%** / +2.4% |
| US dev | 64,806 | **.316** / .319 / .348 | .514 / .516 / .495 | **+1.6%** / −0.1% |
| US test | 35,745 | **.309** / .316 / .339 | .534 / .517 / .500 | **+3.9%** / +1.4% |

**Calibration.**
- **Zero drift is calibrated on average.** Target-first is within 0.7 points everywhere, and within 3 points in
  predicted-probability deciles 2–8. Two ends are off:
  - The lowest decile is under-predicted (4–5% predicted vs 5–7% realised): fat tails reach a distant target more
    often than the bootstrap allows.
  - The top deciles (targets very close to entry) are over-confident in India's development window (84% → 74%,
    97% → 91%). Elsewhere they are within 5 points (US test 84% → 89%).
- **The own 2-year mean over-predicts targets**, by 2.4–3.2 points overall and by 5–9 points on bullish setups, and
  its top deciles are over-confident (45% predicted, 37–40% realised). The past two years' drift fades.
- **The pre-registered rule is not triggered.** No tested drift is off by more than 5 points overall in development.
  The site now says which drift was calibrated and that the own-mean option overstates (chart.js simulator hint;
  "historical" is relabelled "own 2-year mean (overstates)").

**Patterns versus volatility (pre-registered measure, zero drift).**
- **India: none beats its volatility.** Most gaps are negative in test (double top −8.1 points, t −3.6). Setups reach
  their target *less* often than a random walk with the same volatility would.
- **US: rectangle (long), double bottom and falling wedge pass the rule** (dev +5.3/+3.0/+4.6 points, t 2.6/2.5/3.0;
  test +4.0/+2.6/+6.6, t 1.6/1.7/3.1).

**Post-hoc check (not pre-registered, so it decides nothing on its own): the US passes are drift.**
- **Every US bearish mirror fails by a similar amount:** rectangle short −5.8, double top −8.7, rising wedge −5.5.
  That is the signature of the panel's upward drift (survivors), not of a pattern.
- **Against the stock's own prior 2-year drift, no US pattern beats its volatility.** Falling wedge is dev −0.5
  points (t −0.3) and test +2.8 (t 0.9); rectangle long is −2.2 / −2.3; double bottom is −3.7 / −3.0.
- **The pattern table keeps its §2 verdicts.** No pattern is marked as having an edge.

**Fix that follows from this (applies to the site's default "model" drift, which has no history before 2025 and so
was not tested).** The site and the precomputed simulations set the bootstrap's mean daily *log* return to
log(1 + E[r₂₁])/21, a simple-return mean. That overstates the drift by ½σ² a day (about 8%/yr at 40% volatility), and
the table above shows that extra drift inflates target odds. The drift is now log(1 + E)/21 − ½σ²
(`technical/sim.py log_drift`, `chart.js driftOf`), so the paths reproduce the forecast's 1-month expected return.
Tests: `test_log_drift_makes_paths_carry_the_forecast_expected_return`, and the JS ≡ Python drift check in
`tests/test_web_chart.py`.
