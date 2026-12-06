# One forecaster, seven horizons: design and pre-registration (2026-12-06)

*Arka: "improve algorithms, logic and basis for both Indian and US stocks … best picks, with a proper forecasting
window from 1D to 2Y, very close in terms of regression errors … be very specific and make it state of the art."*

The research behind this design, with sources, is in `reports/Multi horizon stock return forecasting.md` (private) and
the notes under `research_notes/` (private). This file fixes the design, the tests and the pass marks **before** any
new model is evaluated. Results go in §6 when they exist; nothing above §6 changes after the first run except by a
dated amendment that says why.

## 1. What "accurate" can mean here

Most of a single stock's return over a day, a month or a year is unpredictable. The best published models explain
about 0.4% of the variance of monthly returns (0.7% for the largest 1,000 US stocks) and 3–5% of annual returns.
So the target is not a small error on each stock. It is:

1. **Expected returns that are the right size and order.** The realised-on-forecast slope is close to 1, the
   cross-sectional R² is positive, and the ranking accuracy (rank IC) is significant.
2. **Ranges that are honest and as narrow as the data allow.** An 80% range holds the outcome 80% of the time, for
   calm and volatile stocks alike, at every horizon.

## 2. Baseline to beat (measured 2026-12-06, `ops/research/forecast_baseline_2026_12.py`)

| | India 5d | India 21d | India 63d | US 5d | US 21d | US 63d |
|---|---|---|---|---|---|---|
| Rank IC (t) | 0.069 (12.9) | 0.067 (5.9) | 0.075 (3.7) | 0.015 (3.6) | 0.024 (3.3) | 0.039 (3.5) |
| Slope, realised on forecast | 0.94 | 0.58 | 0.72 | 0.94 | 1.17 | 1.29 |
| Cross-sectional R² | +0.24% | −0.07% | −0.43% | −0.02% | +0.20% | +0.63% |
| 80% range coverage | 80.4% | 80.3% | 79.5% | 78.5% | 78.1% | 77.4% |

There are no models at 1, 126, 252 or 504 days. The ranges ignore each stock's own volatility. These numbers are
re-measured with the repaired harness (§4) before any comparison.

## 3. The design

For each market (US, India), stock and day, and each horizon h ∈ {1, 5, 21, 63, 126, 252, 504} sessions, the
forecaster gives the median and mean return and the 5/10/25/50/75/90/95% quantiles. Everything is in log returns
in excess of the risk-free rate; quantiles become simple returns through exp(·) − 1 at the end.

**Location.** median log excess return = β̂ · π_h + α̂_h − ½ σ̂²_h. Here:
- β̂ is a beta shrunk toward 1.
- π_h is a long-run market premium, never negative.
- α̂_h is the calibrated stock-specific forecast.
- −½σ̂² is the volatility drag between mean and median.

**Stock-specific forecast (α̂).**
- **Models.** One model per horizon segment: 1, 2–5, 6–21, 22–63, 64–126, 127–252, 253–504 sessions. A horizon's
  forecast is the sum of its segments, so the term structure is consistent by construction.
- **Short segments** (≤ 63 sessions): gradient-boosted trees (several seeds) blended with ridge regression on
  rank-transformed features. The label is the market-relative excess log return over the segment, Gaussian-ranked
  per day.
- **Long segments** (> 63 sessions): small linear models of slow signals. These are value, profitability, investment
  and accruals (US), long-term reversal, low volatility, 52-week-high and size, all industry-demeaned where industry
  is known.
- **Scaling.** Every segment's score is multiplied by its trailing realised-on-forecast slope, taken from the
  training window only and floored at 0. This replaces today's isotonic map.

**Scale (σ̂).** One pooled volatility model per horizon. It regresses the log realised variance over the next h
sessions on:
- exponentially weighted averages (centres of mass 1, 5, 25, 125, 250 days) of a daily variance proxy: squared
  overnight gap plus the Rogers–Satchell range term;
- each stock's long-run level;
- market volatility.

It is scored by QLIKE.

**Shape and calibration.**
- **Shape.** Pooled empirical quantiles of volatility-standardised residuals, by volatility tercile.
- **Calibration.** A daily online quantile-tracking offset per (market, horizon, quantile), pooled across stocks. It
  is updated only from forecasts whose outcome is known, so an h-day forecast updates it h days later.

**Picks.** Each horizon's picks are the top of the ranking by α̂_h / σ̂_h within the liquid universe. They come with
the forecast, the range and the reasons (the existing TreeSHAP layer). The short, mixed and long tracks map to 5,
21 and 126–252 days.

## 4. How it is tested (fixed now)

**Data and universes.**
- India: the point-in-time 250 most liquid names (primary) and the top 500 (secondary), delisted names included.
- US: the production panel's ~1,000 names (primary; mostly survivors, so level results are biased upward) and the
  all-ticker panel since 2024-09 (secondary, h ≤ 21).

**Windows.**
- Development: forecasts dated 2014-01-01 → 2024-12-31.
- **Final holdout: forecasts dated 2025-01-01 onward are not looked at until the design is frozen**, then run once.
  The harness refuses holdout dates unless called with `--final`.

**Training.** Walk-forward with an expanding window, refit every 63 sessions (126 for segments beyond 63). A training
row is used only if its label had fully matured by the refit date (purging per horizon). Features keyed to filings
use the filing date plus one session.

**Metrics, per horizon.**
- Pooled R² against zero on excess log returns.
- Cross-sectional R²: both sides demeaned by date.
- Rank IC with a zero-variance guard. Newey–West t with ⌈1.5h⌉ lags, and the mean over non-overlapping start
  offsets.
- Fama–MacBeth slope of realised on forecast.
- Pinball loss at the seven quantiles, and CRPS.
- 50/80/90% coverage and width, pooled and by volatility decile, liquidity bucket and year.
- QLIKE for the volatility model.

**Tests.**
- **Against zero:** Clark–West, a HAC t-test on the daily cross-sectional mean of r·r̂.
- **Against the current system:** panel Diebold–Mariano on the daily cross-sectional mean loss difference, with
  the Harvey–Leybourne–Newbold correction and ⌈1.5h⌉ lags.
- **Across many variants:** model confidence set with bootstrap blocks ≥ 2h.

Every variant evaluated is appended to the trial registry `reports/alpha/forecast_trials.jsonl`. The deflated
Sharpe ratio and the probability of backtest overfitting (CSCV, 16 blocks) are computed over the registry before
promotion.

**Pass marks.** Measured on the development window, then confirmed once on the holdout.

| horizons | point forecast | ranking | ranges |
|---|---|---|---|
| 5, 21, 63 | cross-sectional R² > 0 (Clark–West p < 0.05) **and** better than today's (panel DM p < 0.05, one-sided, Holm across the three); slope within 0.75–1.25 | rank IC no more than 0.005 below today's | pinball loss below today's ranges (panel DM p < 0.05); coverage within ±2 points pooled and ±3 points in every volatility decile and liquidity bucket |
| 1 | cross-sectional R² ≥ 0 | reported | as above |
| 126, 252, 504 (monitored, cannot be certified with ≈ 24/12/5 independent windows) | cross-sectional R² > 0 and slope > 0 in both markets and in both halves of the window; the year-2 segment alone has a positive IC | reported | coverage within ±5 points pooled |

A new feature family also needs t > 3. A horizon that fails keeps its forecasts at α̂ = 0, so it says "no
stock-specific view" rather than guess. Ranges are still produced.

## 5. Order of work

1. **Repair the harness** (§4 metrics and tests, purging, holdout lock, trial registry), then re-measure the baseline.
2. **Slope-calibrated location and the volatility-based range layer** for all seven horizons, with today's 5/21/63-day
   models and α̂ = 0 elsewhere.
3. **Stronger short-horizon models:** market-relative labels, seed ensembles plus ridge, recency weights, a 1-day
   model.
4. **Features:**
   - US: point-in-time fundamentals, earnings-event returns, insider buying, short interest.
   - India: 52-week-high ratio, firm age, delivery shocks.
5. **Long-horizon segments** (126–504 days).
6. **Independent audit** of the whole pipeline for leakage by a separate session, then the one-time holdout run.
7. Go live in the API, site, paper books and the daily brief. The old forecasts stay in the ledger for comparison.

## 6. Results

*(empty until the first run)*
