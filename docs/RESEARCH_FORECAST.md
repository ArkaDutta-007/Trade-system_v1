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

### 6.0 Amendment, 2026-12-06 (after the first stage-2 run; before any holdout run)

Changes to §3–§5, each with its reason. Everything evaluated before an item counts in the trial registry.

1. **Scale fitted by QLIKE, not log-OLS.** OLS on log realised variance needs a mean correction. That correction
   breaks when the proxy is often ~0, as with one-day squared returns. The first run's one-day variance lost to a
   naive EWMA (QLIKE 2.44 vs 2.26). A Gamma-GLM / QLIKE M-estimator with a log link estimates the conditional mean
   directly (Patton 2011).
2. **Shape by volatility decile, not tercile.** With terciles, 80% coverage ran 73–82% across deciles, which fails
   the ±3-point mark. Long horizons (≥ 126) use all matured history instead of a 3-year window, because three
   years hold one or two independent 2-year outcomes.
3. **Online quantile tracking dropped.** It lost to the untracked ranges at every horizon in both markets (panel DM
   +2.8 to +9.2), and it oscillated with h-session delayed feedback.
4. **Location = drift·h + Jensen drag (coefficient 1) + α̂.** β̂ is dropped: low-beta stocks have not earned less
   (Frazzini–Pedersen), and a pooled drift keeps the term structure simple. The drag is structural, not part of α̂:
   with α̂ = 0, every stock has the same expected simple return. α̂ is a walk-forward Fama–MacBeth-calibrated
   combination of components (§3). Today's isotonic forecast unchanged (`iso_fixed`) is always a candidate.
5. **Choice rule, fixed here.** For 1/5/21/63, take the candidates with a realised slope within 0.75–1.25, plus
   `iso_fixed`. Choose the one with the lowest development-window cross-sectional squared error. Serve it only if
   its Clark–West t > 1.645; otherwise serve drift + drag ("no stock-specific view"). For 126/252/504, serve α̂ = 0
   unless a variant passes the monitored marks in §4.
6. **Fixes from the independent audit** (step 6, run early). Every stage was re-run after these:
   - **Targets span exactly h sessions of the market calendar.** They used to span h rows. A name with a gap
     inside the window now gets no target. This was a leak: 1.2% of US rows at h = 63 entered training before their
     outcome was known.
   - **Long windows reaching the holdout are excluded.** Development forecasts whose outcome ends after 2024-12-31
     are dropped.
   - **India renames are not delistings.** 124 of 337 "gone" top-250 tickers continue under the same ISIN. Their
     rows are no longer scored at the last price; their target is left empty.
   - **India's 3-month T-bill is lagged a month.** It is a monthly average dated the 1st of its month.
   - **Today's forecasts become excess returns at the rate known on the day,** not the realised future rate.
   - **Context columns are point-in-time.** The volatility decile and the market volatility level are computed
     among that day's point-in-time market (India: top 500). Before, they used every name ever in the panel.
   - **The drift comes from an index.** It is the survivor-free index (SPY total return; Nifty 500), not the
     survivor universe's average (which gave 9–14%/yr). Its trailing 10-year mean is combined with a 4%/yr
     long-run premium prior by precision (prior s.d. 2.5%/yr), so a decade moves it about a fifth of the way.
   - **Comparisons with today's system use the same stock-days.**
   - **The §4 selection statistics are now implemented** (`forecast/selection.py`): Holm across 5/21/63, the model
     confidence set (block ≥ 2h), PBO by CSCV and the deflated Sharpe ratio.
7. **What the holdout can certify.** The legacy engines' own design used 2025–26 outcomes: the US objective was
   chosen on 2024-11 → 2026-09, date-level features were dropped after a 2003 → 2026 test, and the India base model
   was chosen on 2011–2026 Sharpe. Stage 3 reuses those feature sets. So the holdout can cleanly certify only:
   - the scale and range layer;
   - drift + drag;
   - the literature-signed slow-signal variants.

   Variants built on today's scores or features are reported on the holdout but marked "inputs chosen with 2025–26
   data".
8. **Known remaining biases, disclosed.**
   - The US panel is ~1,000 survivors: 993 of 1,014 tickers trade to the end. This inflates cross-sectional US
     results as well as levels; the engine's own note gives point-in-time IC 0.034 against 0.062.
   - India's T-bill rate before 2011-11 is back-filled.
   - India returns are price returns (dividends excluded), and so is the Nifty 500 drift.
   - The HLN factor is derived for h−1 rectangular lags and applied to Bartlett ⌈1.5h⌉. This errs on the
     conservative side.
   - Newey–West with 756 lags (h = 504) on ~2,200 dates is unreliable. That is why h ≥ 126 is monitored, not
     certified.

### 6.1 Results (2026-12-06)

**Choices.** These come from `forecast_v3_2026_12.py select` (`reports/alpha/forecast_selection.json`), served by
`forecast/live.py` `CHOICE`. A correction: the first `select` applied the short-horizon rule to 126/252, which
would have served the India slow composite there. Amendment item 5 requires the monitored marks instead, and no
long-horizon variant passes them in either market. The India slow composite has a negative cross-sectional R² in
2019H2–2024 at 126 and 252. The rule was fixed before the holdout run.

**Holdout runs.**
- **Attempt 1** stopped at India h = 504 with a division by zero (no matured windows).
- **Attempt 2** completed, but it scored names that had stopped trading before their h-session window elapsed.
  `data.targets` scores such a name at its last price, so its target exists early. The long-window holdout cells
  then held only such names. It is kept as `holdout_attempt2`.
- **Attempt 3** (reported) scores only forecasts whose whole window had elapsed by 2026-12-04.

All three used the same cached models and walk-forward fits, with nothing refitted. India 1–252 matched exactly
across attempts. Training was never affected: every fit uses rows with di + h ≤ s.

Columns:
- **dev:** development window 2014–2024; the scored statistic is the cross-sectional R² (R²xs).
- **holdout:** forecasts dated 2025-01-01 onward whose window has elapsed (n = forecast dates).
- **ranges vs today's:** panel DM on 10/90 pinball loss, same stock-days.
- **cov80:** pooled 80%-range coverage.

**India.**

| h | served | dev R²xs · slope · CW t · cov80 | holdout R²xs (CW t) · slope · cov80 | ranges vs today's (holdout) |
|---|---|---|---|---|
| 1 | GBM (new) | +0.0038 · 1.05 · 15.8 · 79.6% | +0.0006 (5.7) · 0.71 · 76.4% (n 474) | – |
| 5 | today's forecast, new ranges | +0.0055 · 1.03 · 7.6 · 79.6% | +0.0018 (3.3) · 1.11 · 77.8% (n 470) | −2.6%, p < 0.001 |
| 21 | today's forecast, new ranges | +0.0056 · 1.00 · 4.1 · 79.6% | +0.0007 (1.0) · 0.81 · 77.2% (n 454) | −2.6%, p 0.002 |
| 63 | today's forecast, new ranges | +0.0088 · 0.88 · 2.9 · 78.3% | +0.0009 (0.6) · 0.91 · 80.4% (n 412) | −2.5%, p 0.017 |
| 126 | drift + drag | +0.0012 · 2.26 · 1.9 · 78.1% | −0.0017 (−0.7) · 85.8% (n 349) | – |
| 252 | drift + drag | +0.0022 · 2.41 · 1.9 · 76.5% | −0.0002 (0.3) · 88.3% (n 223) | – |
| 504 | drift + drag | +0.0044 · 2.36 · 2.3 · 74.6% | no window has elapsed | – |

**US.**

| h | served | dev R²xs · slope · CW t · cov80 | holdout R²xs (CW t) · slope · cov80 | ranges vs today's (holdout) |
|---|---|---|---|---|
| 1 | ML blend (new) | +0.0001 · 1.00 · 2.7 · 79.2% | +0.0003 (2.6) · 1.43 · 80.7% (n 481) | – |
| 5 | drift + drag | −0.0002 · 0.42 · −0.9 · 79.1% | −0.0003 (−0.4) · 80.9% (n 477) | −8.1%, p < 0.001 |
| 21 | drift + drag | −0.0008 · 0.66 · −1.1 · 78.7% | −0.0015 (−0.4) · 80.1% (n 461) | −8.1%, p < 0.001 |
| 63 | drift + drag | −0.0021 · 0.39 · −1.3 · 78.4% | −0.0086 (−1.6) · 79.2% (n 419) | −10.4%, p < 0.001 |
| 126 | drift + drag | −0.0032 · −0.22 · −1.2 · 76.8% | −0.0176 (−2.8) · 74.3% (n 356) | – |
| 252 | drift + drag | −0.0054 · −0.79 · −1.5 · 75.9% | −0.0255 (−5.0) · 71.0% (n 230) | – |
| 504 | drift + drag | −0.0080 · −1.09 · −2.7 · 77.5% | no window has elapsed | – |

**Against the §4 pass marks.**
- **Point forecasts, 5/21/63: no horizon beats today's.** India serves today's forecast itself (Holm-adjusted DM
  p 0.83–0.90). The US serves no stock-specific view. On the development window, today's US point forecasts had a
  negative cross-sectional R² (−0.001 to −0.005, slope 0.27–0.54, CW t < 1), so no view did better.
- **Ranges, 5/21/63: better than today's in every cell, on the holdout too.** India's pinball loss is 2.5–2.6%
  lower, the US's 8–10% lower, all with p ≤ 0.02. This is the certified improvement.
- **Coverage:** pooled within ±2 points for US 5/21/63 and India 63. India 5 and 21 read 77.8% and 77.2%, just
  outside. Every market fails the per-decile ±3 mark in the most volatile deciles: India 70–73%; US 72% at h = 63.
- **1 day:** cross-sectional R² ≥ 0 in both markets on the holdout (India CW t 5.7, US 2.6). India's GBM is
  overconfident in the holdout (slope 0.71) and its ranges under-cover (76.4%).
- **Long horizons (monitored):** fail.
  - In the US at 126 and 252, the Jensen drag ranks names the wrong way (R²xs −0.018 and −0.026, IC −0.12 and
    −0.15), and the ranges under-cover: 74% and 71% pooled, and 57–65% in the most volatile deciles. In
    2025–26 the most volatile US names rose far more than the drag and ranges allowed.
  - In the development window the US drag slope was also negative. This is partly expected from a survivor panel:
    the volatile names that failed are missing.
  - India's long ranges over-covered (86% and 88%).

**What goes live.**
- India: one-day GBM; today's 5/21/63 forecasts with the new ranges.
- US: the one-day ML blend.
- Elsewhere: the market drift for every name, with calibrated ranges. The site labels these windows as having no
  stock-specific view.

**For the next revision** (to be pre-registered and judged on data after 2026-12-04, not this holdout):
- drop the drag's cross-sectional part at long horizons, or widen the upper tail for high-volatility names;
- recalibrate India's 1-day slope.

## 7. Amendment, 2026-12-07: centring the shape (written before the run)

**Problem seen in the live output.** For 98% of US names at 3M–2Y the forecast median is above the forecast mean
(AAPL 2Y: median +38%, mean +24%). India shows this for only 12% of names at 2Y. The mean is the location
`m` = drift + drag (+ α), with the drift taken from the survivor-free index, with a log-normal correction. The quantiles
are `m + σ·z_τ`, where `z_τ` are quantiles of past standardised residuals `z = (r − m)/σ`. In the US those
residuals come from a panel of survivors (993 of 1,014 tickers trade to the end), which beat the index. So the shape
carries a second, untested location term, the survivor premium, that the drift was built to avoid (§6.0 item 6).

**Change tested.** `shape_walkforward(centre=True)` subtracts each group's training-window mean of `z` before
taking quantiles. The shape then describes dispersion only, and E[log return] = `m`, as §3 defines the location.

**Rule.** It is evaluated on the development window, 2014-01 → 2024-12, using only forecasts whose window has fully
elapsed, at 21, 63, 126, 252 and 504 sessions, with location = drift + drag. The 2025–26 holdout is spent and is
not used.
- **Adopt in both markets** if India's mean pinball loss rises by no more than 0.5% at every one of these horizons
  and its median hit rate (share of outcomes below the median) stays within ±0.02 of 0.50 or moves closer to it.
  India is the gate because its panel includes delisted names, so its outcomes are unbiased.
- **The US is reported, not gated.** Its outcomes are survivors', so they favour the uncentred shape by
  construction.
- **Expected:** India's mean `z` ≈ 0 (little change); the US mean `z` > 0 and rising with the horizon.

### 7.1 Result (2026-12-07; `ops/research/forecast_shape_2026_12.py`, `reports/alpha/forecast_shape.json`)

Development window, fully elapsed windows only, location = drift + drag; uncentred → centred:

| | h | pinball | median hit | 80% coverage | mean z of outcomes |
|---|---:|---|---|---|---:|
| India | 21 | −0.9% | .490 → .495 | .794 → .799 | +0.02 |
| India | 63 | −2.6% | .487 → .495 | .779 → .794 | +0.03 |
| India | 126 | **−4.2%** | .426 → .512 | .783 → .812 | +0.04 |
| India | 252 | **−3.6%** | .433 → .509 | .780 → .806 | +0.03 |
| India | 504 | −2.0% | .458 → .492 | .768 → .789 | +0.06 |
| US (survivors) | 21 | −0.2% | .509 → .483 | .787 → .786 | +0.04 |
| US (survivors) | 63 | −0.3% | .518 → .465 | .785 → .780 | +0.08 |
| US (survivors) | 126 | +1.1% | .529 → .451 | .766 → .752 | +0.13 |
| US (survivors) | 252 | +2.9% | .538 → .424 | .758 → .731 | +0.21 |
| US (survivors) | 504 | +7.4% | .556 → .365 | .761 → .702 | +0.34 |

**Verdict: adopted in both markets** (`forecast/live.py`, `centre=True`).

- **India passes at every horizon, and better than the rule required.** Accuracy improves by 0.9–4.2%, and the
  median hit rate moves to within .012 of .50 everywhere. The uncentred median had been *too low* at 6M–1Y, because
  the long-horizon shape pooled all history back to 2008, whose mean residual was negative.
- **The US numbers behave as predicted.** The survivors' outcomes beat the index-based location by 0.04σ at 1M,
  rising to 0.34σ at 2Y, so they reward the uncentred shape. Even so, the uncentred median was already too high on
  survivors at 6M–2Y (hit .53–.56). Adding back the companies that failed can only push outcomes down, toward the
  centred shape.
- **Live effect** (`ts forecast term`, as of 2026-12-03). The share of US names whose median sits above the expected
  return at 1M–2Y falls from 91–100% to 0–5%. The typical 2Y median goes from +33.5% to +10.0%, against an expected
  +23.7%: the lognormal gap at about 45% two-year volatility. The cone no longer shows a survivor premium that the
  drift was built to exclude.
