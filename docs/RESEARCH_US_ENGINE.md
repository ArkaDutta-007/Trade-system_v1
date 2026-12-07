# US engine: a managed momentum core — pre-registration (2026-12-06)

Arka, 2026-12-06: *"Fix the US engine... I need considerably better performance than SPY/momentum funds. Run
millions of simulations, use CPU-GPU as long as you want."*

This file fixes the search space, the costs, the selection rule and the pass marks **before** any configuration in
it is evaluated. Results go in §8, below a dated line; nothing above that line changes after the first run except
by a dated amendment that says what changed and why.

## 1. Why this design and not another stock picker

- **The stock-picking signal is weak on honest data.** Over the two point-in-time years (2024-09 →) no top-20 book
  beat SPY; the best, `top20_fn`, made +9.4%/yr against SPY's +13.7% (RESEARCH_2026-11 §14). Our deep US history
  holds ~1,000 of today's survivors, so any stock-level backtest before 2024-09 is biased upward and cannot
  certify an edge.
- **Large-cap momentum is a survivor-free, century-long effect.** Ken French's "big, high prior-return" portfolio
  (large caps in the top 30% of 12-2 month return, value-weighted, CRSP with failed firms) beat the market by
  +2.2 to +3.3%/yr in 1927–62, 1963–99 and 2000–14, and tied it in 2015–24. It is what momentum funds (SPMO,
  MTUM) hold. Beating those funds therefore means adding something on top of the momentum tilt.
- **What can be added is risk control, used to carry more of the tilt.** Momentum crashes are concentrated in
  rebounds after bear markets ([Daniel & Moskowitz 2016](https://doi.org/10.1016/j.jfineco.2015.12.002));
  scaling momentum by its own forecast volatility nearly doubles its Sharpe ratio in long-short form
  ([Barroso & Santa-Clara 2015](https://doi.org/10.1016/j.jfineco.2014.11.010)); market exposure scaled by inverse
  volatility raises Sharpe ([Moreira & Muir 2017](https://doi.org/10.1111/jofi.12513)). A higher Sharpe ratio
  turns into a higher return at the same risk only through modest leverage, so leverage is in the search.
- **Known counter-evidence, registered now.** Real-time volatility management does not beat the unmanaged
  portfolio in most of 103 equity strategies ([Cederburg, O'Doherty, Wang & Yan 2020](https://doi.org/10.1016/j.jfineco.2020.04.015));
  part of the published gain comes from an in-sample scaling constant ([Liu, Tang & Zhou 2019](https://doi.org/10.1093/rapstu/raz008)).
  Here the target volatility is a fixed number from the grid, never a full-sample statistic. Our own November pass
  found that the market's 200-day trend rule cost 3%/yr since 2005 and volatility scaling 1.1%/yr
  (RESEARCH_2026-11 §4, §13): risk control has bought protection, not return, in the recent era.

## 2. Data

| series | source | span | role |
|---|---|---|---|
| market (Mkt-RF + RF), T-bill (RF) | Ken French daily factors | 1926-07 → 2026-09 | benchmark, cash, signals |
| BigHi, BigLo, SmallHi, … | Ken French 6 portfolios ME × prior 12-2, daily, VW | 1926-11 → 2026-09 | momentum sleeve ("momentum fund") |
| Hi decile | Ken French 10 portfolios on prior 12-2, daily, VW | 1926-11 → 2026-09 | concentrated momentum sleeve |
| SPY, SPMO (2015-10 →), MTUM (2013-04 →), BIL | Yahoo daily, adjusted | → 2026-12-04 | implementation check and holdout extension |

All Ken French series are built from CRSP and include delisting returns, so failed firms are in every portfolio.

## 3. The engine family

Every signal is computed from data through the close of day t−2 and traded at the close of t−1, so the
return of day t is earned with a full day of slack (no same-close trading).

`R_t = E_t · [w_t · S_t + (1 − w_t) · M_t] + (1 − E_t) · RF_t − max(E_t − 1, 0) · spread − costs_t`

- `M`: market; `S`: momentum sleeve; `w`: momentum weight; `E`: exposure (above 1 = borrowed at RF + spread).
- **Sleeve** (`sleeve`): `mkt` (w ≡ 0), `bighi` (w ≡ 1), `hi10` (top decile, w ≡ 1), `half` (w ≡ 0.5).
- **Crash rule** (`crash`, momentum sleeves only), which sets w to 0 (market only) while active:
  - `none`;
  - `bear24`: the market's trailing 24-month return is below zero (Daniel–Moskowitz bear state);
  - `bear24v`: `bear24` and the market's 126-day volatility is above its expanding median;
  - `bsc`: w scaled by min(1, 12% ÷ the 126-day volatility of BigHi − market), the Barroso–Santa-Clara scaling
    applied to the tilt.
- **Volatility target** (`target`): none (E = L, static leverage), or 12%, 15% or 18% a year: E = min(L, target ÷ σ̂).
- **Volatility forecast** (`est`, on the blended sleeve before leverage): EWMA with centre of mass 21 days; EWMA
  with centre of mass 63 days; `blend`, the equal-weight average of EWMA variances with centres of mass 5, 21 and
  126 days (no fitted weights).
- **Leverage cap** (`L`): 1, 1.25, 1.5, 2.
- **Trend filter** (`trend`), applied to E:
  - `none`;
  - `sma200`: E × 0 while the market is below its 200-day average;
  - `sma200h`: E × 0.5 while below it;
  - `tsmom`: E × 0 while the market's 12-month excess return is negative.
- **Rebalance** (`reb`): daily, weekly (every 5 sessions) or monthly (every 21). E and w are held between
  rebalances.

Grid: 13 sleeve/crash pairs × 10 exposure rules × 4 caps × 4 trend filters × 3 schedules = **6,240
configurations**. All of them count as trials, plus the ~20 market-timing and rotation rules tested in November.

## 4. Costs (fixed before the first run)

- Trading: 5 bps per unit of change in each sleeve's dollar exposure.
- Borrowing: RF + 1.0%/yr on E − 1. A sensitivity run at RF + 1.5% is reported for the chosen configuration.
- Implementation drag:
  - market 0.03%/yr (an index ETF);
  - BigHi 0.6%/yr (fund fee plus monthly reconstitution; Frazzini, Israel & Moskowitz 2018 put large-cap momentum
    costs well below this);
  - Hi decile 1.0%/yr.

## 5. Selection (development sample 1927-01 → 2024-12 only)

- **Eras**: E1 1927–1962, E2 1963–1999, E3 2000–2014, E4 2015–2024.
- **Admissible**: max drawdown no deeper than the market's in every era, and full-sample volatility no higher than
  the market's. A return gained by taking more risk on either measure does not count.
- **Objective**: among admissible configurations, the highest *minimum across eras* of (CAGR − market CAGR).
- **Plateau rule**: the configuration served is the one whose grid neighbourhood has the best average objective.
  The neighbourhood is the configuration and every configuration one step away in one parameter. A step is
  the adjacent value of an ordered parameter (cap; schedule; target in the order 12%, 15%, 18%, none = no
  scaling) or any other value of a categorical one (sleeve, crash rule, forecast, trend filter). An inadmissible
  neighbour counts as min(its objective, 0). This prefers stable regions to isolated peaks.
- **Annualising**: Ken French daily data include Saturday sessions before 1952 (about 300 rows a year), so
  rates such as the borrowing spread are spread over each calendar year's own row count. CAGR uses calendar
  time, and volatility and Sharpe use the era's rows per year.
- **Leave-one-era-out**: choose with three eras and score the fourth. The rule must beat the market in at least
  three of the four held-out eras.

### 5b. Amendment (2026-12-06, after the grid, selection and stats stages; before the forward and holdout results)

The first run showed that the era rule above is dominated by 2015–2024, where no admissible configuration beat
the market. That raises the question the fixed choice cannot answer: **what would running this search in real
time have earned?** Registered now, before it is run, and before any holdout number is seen:

- At each year-end Y from 1956 to 2024, choose a configuration from data 1927-01 → Y-12-31 only and hold it in
  year Y+1. Admissible means max drawdown and volatility over that history no worse than the market's.
  - **WF1**: the highest CAGR over the history.
  - **WF2**: the best plateau (§5 neighbourhood) of CAGR excess over the market across the history.
  - **WF3**: as WF2, but the objective is the smaller of the excess over the whole history and the excess over its
    last 20 years.
- Returns come from the continuous historical simulation, so signals carry over across the switch. A change of
  configuration costs 20 bps.
- Reported: the out-of-sample track for 1957–2024 against the market and BigHi, by era, with a Newey–West t of
  the excess log return. A walk-forward rule counts as "considerably better" if it beats the market by ≥ 3%/yr
  and BigHi by ≥ 1%/yr over 1957–2024 and beats the market in 2015–2024.
- The 2024 year-end choices of WF1–WF3 enter the holdout (§7) alongside the §5 choice, in the same single run.

## 6. Pass marks: "considerably better"

Benchmarks are what an investor in them earned: the market net of 0.03%/yr and BigHi (the "momentum fund")
net of 0.6%/yr. The chosen configuration passes only if **all** of these hold on 1927–2024:

1. CAGR ≥ market + 3.0%/yr and ≥ BigHi + 1.0%/yr, with net costs.
2. Sharpe ratio above both the market's and BigHi's in each of the four eras.
3. Hansen's SPA test (stationary bootstrap, mean block 63 sessions, 2,000 resamples, all 6,240 configurations)
   rejects "no configuration beats the benchmark" at 5%, against the market and separately against BigHi, on daily
   log-return differences.
4. Deflated Sharpe ratio of its daily excess over the market ≥ 0.95, with the full trial count.
5. Probability of backtest overfitting (CSCV, 16 blocks) < 0.25.
6. Forward simulation: in 1,000,000 ten-year paths drawn by a stationary block bootstrap of the joint daily
   returns (mean block 252 sessions, 1927–2024), with the strategy recomputed on every path, it beats the market
   in ≥ 75% of paths and BigHi in ≥ 60%.

If no configuration passes, §8 says so and nothing becomes a paper book on these grounds. The best
admissible configuration is still reported for what it is.

## 7. Holdout and live use

- **Holdout**: 2025-01-02 → 2026-09-30 on Ken French data, extended to 2026-12-04 with SPMO as the sleeve, SPY as
  the market and BIL as cash. It is run once, after selection, and reported with its interval. It cannot
  overturn the selection.
- **Already seen**: before writing this file I printed the buy-and-hold returns of the market and BigHi for
  2025–26 (17.6% and 19.3%/yr). No managed configuration has been evaluated on 2025 or later. The November pass
  evaluated the market-only trend and volatility rules through 2026-09, so the `mkt` sleeve's holdout is not clean.
- **Live**: a configuration that passes becomes a paper book (`us_core`) holding SPMO, SPY and cash, with leverage
  recorded notionally. It never places real trades. It is judged by the existing rule (no verdict before 252
  sessions; a 95% interval of the yearly excess over SPY and over SPMO).

## 8. Results (2026-12-06)

Compute: the 6,240 configurations × 25,751 sessions ran in 7 s on the RTX 2070 Super. The 1,000,000 ten-year paths
× 9 strategies (each strategy recomputed on every path) took 59 s; the SPA, PBO and walk-forward stages took
seconds. Compute was not the constraint. Report: `reports/alpha/us_engine.json`; code:
`ops/research/us_engine_2026_12.py`. Before the run, the engine was checked: EWMA matches pandas to 1e-10;
market buy-and-hold is exact; a shock on day t cannot move a position before day t+2.

### Verdict

**Nothing passes.** No configuration is "considerably better" than the market and the momentum fund by the marks
registered in §5–§6 and §5b, so no paper book starts on these grounds (§7).

- **Over a century the idea works.** Momentum with volatility targeting, a trend cut and up to 2× leverage beat
  the market by about 4%/yr when the search was run year by year in real time (1957–2024), with a worst drawdown
  of −34% against −55%. The search over 6,240 configurations does not explain that: SPA p < 0.001 and PBO 0.14.
- **It stopped working in 2015.** Of the 5,168 admissible configurations, 80–100% beat the market in each era up
  to 2014 and almost none in 2015–2024. Every real-time rule lost to the market in that decade.
- **It did not come back in 2025–26.** On the funds themselves, the real-time pick made 5.3%/yr against SPY's
  13.1% and SPMO's 17.7%. In this era, risk control bought smaller drawdowns, not more return, as November's pass
  found for the market alone.

### Benchmarks, 1927–2024, net of costs

| | CAGR | Sharpe | max DD | 1927–62 | 1963–99 | 2000–14 | 2015–24 |
|---|---|---|---|---|---|---|---|
| market | 10.1% | .46 | −84% | 8.9% | 12.7% | 4.7% | 12.9% |
| BigHi (momentum fund) | 12.2% | .53 | −80% | 11.5% | 15.3% | 6.2% | 12.3% |

### The registered choice (§5)

`mkt/none/static/L1.25/sma200h/r5`: 1.25× the market, half exposure below the 200-day average, weekly. It made
11.9%/yr (Sharpe .57, max DD −73%) and beat the market in every era: +3.2, +0.7, +1.6 and +1.4%/yr. It trailed
BigHi by 0.3%/yr.

| mark | result |
|---|---|
| 1 CAGR ≥ market + 3%, ≥ BigHi + 1% | ✗ (+1.8%, −0.3%) |
| 2 Sharpe above both in every era | ✗ (1963–99: .54 against BigHi's .61) |
| 3 SPA vs market and vs BigHi (whole grid) | ✓ (p < 0.001; p = 0.0015) |
| 4 Deflated Sharpe ≥ .95 | ✗ (.08) |
| 5 PBO < .25 | ✓ (.14) |
| 6 forward: beats market in ≥ 75% of paths, BigHi in ≥ 60% | ✗ (74.7%, 37.6%) |
| leave-one-era-out ≥ 3 of 4 | ✓. With 2015–24 held out, the rule chosen on 1927–2014 lost 3.9%/yr in 2015–24 |

### What the grid shows

- **Best admissible over 1927–2024:** `hi10/bear24v/vt18-ewma21/L2/sma200h/r5`. That is the top momentum decile;
  the market alone in a bear state with high volatility; exposure set to 18% volatility, capped at 2×; half
  exposure below the 200-day average.
  - It made 16.2%/yr (Sharpe .78, volatility 17.2%, max DD −49%).
  - Excess over the market by era: +6.3, +9.2, +3.4 and −0.9%/yr.
- **Share of admissible configurations beating the market:** 99% (1927–62), 80% (1963–99), 100% (2000–14) and
  under 0.1% (2015–24).
- **SPA:** the best t-statistics are 4.9 against the market (`half/bear24v/static/L1.5/sma200h/r5`) and 4.3
  against BigHi.

### Walk-forward selection (§5b), out of sample 1957–2024

| rule | CAGR | Sharpe | max DD | 2015–24 | t vs market (annual) | years ahead of market | changes |
|---|---|---|---|---|---|---|---|
| WF1 best CAGR | 14.7% | .68 | −34% | 12.0% | 2.5 | 65% | 11 |
| WF2 plateau | 14.2% | .66 | −35% | 10.6% | 2.1 | 60% | 13 |
| WF3 plateau, last 20 years | 14.0% | .63 | −40% | 6.6% | 2.0 | 60% | 46 |
| market | 10.6% | .46 | −55% | 12.9% | | | |
| BigHi | 12.5% | .53 | −50% | 12.3% | | | |

WF1 and WF2 clear the return margins over 1957–2024: market + 4.1 and + 3.6%/yr, BigHi + 2.2 and + 1.7%/yr. Both
fail the 2015–2024 condition, so neither counts. WF1's pick at the end of 2024 is the configuration in "Best
admissible" above.

### Forward simulation (1,000,000 ten-year paths, stationary bootstrap, mean block 252 sessions)

| | median CAGR | 5th percentile | P(beat market) | P(beat BigHi) | median max DD |
|---|---|---|---|---|---|
| market | 10.6% | −1.6% | | 17% | −38% |
| BigHi | 12.6% | −0.1% | 83% | | −38% |
| registered choice | 11.5% | +0.2% | 75% | 38% | −36% |
| WF1's 2024 pick | 15.0% | +2.8% | 84% | 75% | −32% |

The paths are drawn from the whole century. 2015–2024 is one decade in ten of that sample, so the simulation
cannot show that the edge has faded.

### Holdout (run once, 2026-12-06)

Ken French data, 2025-01 → 2026-09:

| | CAGR | Sharpe | max DD | excess vs market (± 1 s.e.) |
|---|---|---|---|---|
| registered choice | 16.7% | .75 | −17% | −0.7% ± 4.1% |
| WF1 | 19.1% | .82 | −14% | +1.4% ± 11.4% |
| WF2 | 17.5% | .76 | −15% | +0.1% ± 10.9% |
| WF3 | 15.3% | .61 | −17% | −1.8% ± 10.5% |
| market | 17.4% | .78 | −20% | |
| BigHi | 18.5% | .67 | −25% | |

The funds themselves (SPMO as the sleeve, SPY as the market, BIL as cash):

| | dev 2015-10 → 2024 | holdout 2025-01 → 2026-12-04 | 2025 | 2026 Jan–Sep | 2026-10-01 → 12-04 |
|---|---|---|---|---|---|
| registered choice | 16.4% | 10.6% | +16.0% | +11.4% | −5.9% |
| WF1 | 16.7% | 5.3% | +9.9% | +15.6% | −13.1% |
| SPY | 14.2% | 13.1% | +17.7% | +12.7% | −4.5% |
| SPMO | 16.9% | 17.7% | +26.6% | +27.8% | −15.5% |

SPMO ran at about 26% volatility in the holdout, so the 18% target held WF1 at 0.5–0.9× of it. It kept a
fraction of the run-up and still took most of the October–November fall. Twenty-three months cannot separate
these rules statistically (standard errors 4–11%/yr), and the holdout does not support them.

### What would change this

1. **Stock-level data that include failed firms (CRSP through RIT's WRDS).** Then stock selection, the part
   that funds cannot copy, can be tested over decades instead of two years. This is the one input that could change
   the answer. Ask RIT Libraries (Jennifer Freer, jlfwml@rit.edu) about student access.
2. **A realistic target.** With free survivor-free data, the evidence supports "the momentum fund, or the market,
   plus a small edge", not "considerably better than both" in the current era.

## 9. Established large and mid caps, three tracks — pre-registered (2026-12-06, before any run)

*Arka, 2026-12-06: "Focus on US large and midcaps and don't focus/train on failing companies. Bet on companies
that are already established and hard to fail. Also do the short-term, mid-term and long-term thing. Balance
between risk/exploration and stability."*

**Failing companies.** The rule has to be applied with what is known at the time. A filter that drops companies
because they *later* failed sees the future, and a backtest built that way overstates returns. Our own US price
history shows the size of the problem: it holds only 38% of the S&P 500's actual members in 1998, 54% in 2008 and
74% in 2018. The names missing are the ones that later left the index. So "established and hard to fail" is
defined here by size and balance-sheet strength known at each date. That is also what the distress literature
tests: firms with a high predicted failure risk earn low returns ([Campbell, Hilscher & Szilagyi
2008](https://doi.org/10.1111/j.1540-6261.2008.01416.x)), and profitable, conservative firms earn more
([Novy-Marx 2013](https://doi.org/10.1016/j.jfineco.2013.01.003); [Fama & French 2015](https://doi.org/10.1016/j.jfineco.2014.10.010);
[Asness, Frazzini & Pedersen 2019](https://doi.org/10.1007/s11142-018-9470-2)).

**Universe.** Ken French's "Big" portfolios: US stocks above the NYSE median market cap (large and mid caps),
value-weighted, CRSP with delisting returns. They are formed with information known at the time, and the
failures that do happen among them are included.

**Sleeves** (daily, 1963-07 → 2026-09, VW):
- `qual`: big, robust operating profitability (top 30%).
- `cons`: big, conservative investment (lowest 30% asset growth).
- `val`: big, high book-to-market.
- `mom`: big, high 12-2 return.
- `strev`: big, last month's losers (short-term reversal).
- `ltrev`: big, the 60-13 month losers (long-term reversal).
- Blends: `qc` = ½ qual + ½ cons; `qm` = ½ qual + ½ mom; `qvm` = ⅓ qual + ⅓ val + ⅓ mom; `qcm` = ⅓ qual + ⅓ cons
  + ⅓ mom.
- `mkt`: the market, the benchmark.

**Tracks.**
- Short term: `strev` (monthly re-formation).
- Mid term: `mom`, `qm`.
- Long term: `qual`, `cons`, `val`, `ltrev`, `qc` (annual re-formation).
- Mixed: `qvm`, `qcm`.

**Overlay grid** (the §3 engine):
- target: none, 15% or 18% a year, with the forecast EWMA-21 or `blend`;
- cap 1, 1.25 or 1.5;
- trend: none, `sma200` or `sma200h`;
- rebalance every 5 or 21 sessions;
- for sleeves containing `mom`, crash rule `none` or `bear24v`.

That gives 1,350 configurations. The deflated Sharpe counts them plus the 6,260 trials of §3–§5b.

**Costs.** Implementation drag a year:
- `qual`, `cons`, `val`, `ltrev`: 0.3%;
- `mom`: 0.6%;
- `strev`: 2.0% (it re-forms monthly, with high turnover);
- the market: 0.03%.

Trading 5 bps per unit of exposure change; borrowing at RF + 1%.

**Samples.**
- Development: 1964-01 → 2024-12, in eras 1964–81, 1982–99, 2000–14 and 2015–24.
- Holdout: 2025-01 → 2026-09, clean for every sleeve except `mom` and its blends. The 2025–26 momentum results
  were seen in §8.

**Balanced selection rule** (per track, and the same rule in walk-forward):
- **Admissible:** max drawdown no deeper than the market's in every era; volatility at most 1.1× the market's (a
  little room to explore); ahead of the market in at least 3 of the 4 eras (stability).
- **Objective:** the plateau average (§5 neighbourhood) of the CAGR excess over the market.
- **Walk-forward:** at each year-end from 1984 to 2024, choose with data from 1964 to that date and hold the next
  year. The track's out-of-sample record is 1985–2024; its 2024 choice enters the holdout. In walk-forward the era condition
  uses the eras with at least 5 years of data at the selection date (the latest one possibly incomplete).

**Combined book:** 50% long + 30% mid + 20% short (the short sleeve's share goes to long if the short track has no
admissible configuration). Equal shares of the four tracks are also reported.

**Pass marks**, for a track's walk-forward record:
1. 1985–2024 excess over the market ≥ +2%/yr, with an annual t ≥ 2.0;
2. max drawdown no deeper than the market's;
3. 2015–24 excess ≥ −1%/yr.

A track that passes becomes a US paper book (no real trades), implemented with large/mid-cap stocks from the live
universe that match its sleeve's definition (§10 describes that build if anything passes). A track that fails is
reported as failed.

### 9.1 Results (2026-12-06)

The 1,350 configurations × 15,355 sessions ran in 3 s, and the 1,000,000 ten-year paths in 41 s. Report:
`reports/alpha/us_tracks.json`; code: `ops/research/us_tracks_2026_12.py`. The multi-sleeve engine matches the §3
engine to 1e-16 when rebalance days and the volatility median start on the same day.

**Verdict: no track passes.** Every established large/mid-cap style beat the market over 1964–2024 before any
management. Choosing among managed versions in real time, though, earned the market's return over 1985–2024. What
it did buy was a much smaller worst loss: the combined book fell at most 32%, against the market's 55%.

**Unmanaged sleeves, 1964–2024, net of their drag**

| sleeve | CAGR | max DD | 1964–81 | 1982–99 | 2000–14 | 2015–24 |
|---|---|---|---|---|---|---|
| market | 10.6% | −55% | 7.5% | 17.7% | 4.7% | 12.9% |
| `qual` profitable | 11.5% | −50% | 7.1% | 19.1% | 5.9% | **15.2%** |
| `cons` conservative investment | 12.0% | −54% | 8.6% | 19.4% | 7.5% | 12.5% |
| `val` value | 12.2% | −68% | 11.7% | 18.5% | 6.5% | 10.6% |
| `mom` momentum | 12.4% | −50% | 10.5% | 20.1% | 6.2% | 12.3% |
| `strev` short-term reversal | 15.6% | −63% | 15.8% | 26.5% | 6.9% | 10.4% |
| `ltrev` long-term reversal | 11.7% | −55% | 8.2% | 20.5% | 7.6% | 8.8% |
| `qc` | 11.8% | −49% | 7.9% | 19.3% | 6.8% | 13.9% |
| `qm` | 12.1% | −47% | 8.8% | 19.6% | 6.2% | 13.8% |
| `qcm` | 12.1% | −50% | 8.8% | 19.6% | 6.7% | 13.5% |

**Walk-forward (the registered evidence), out of sample 1985–2024**

| track | CAGR | Sharpe | max DD | 2015–24 | excess vs market | annual t | pass |
|---|---|---|---|---|---|---|---|
| short | 10.9% | .53 | −52% | 8.1% | −0.7% | −0.5 | ✗ |
| mid | 11.1% | .56 | −39% | 8.5% | −0.5% | −0.3 | ✗ |
| long | 11.9% | .62 | −39% | 11.1% | +0.2% | 0.1 | ✗ |
| mixed | 11.8% | .61 | −35% | 11.6% | +0.2% | 0.1 | ✗ |
| combined (50/30/20) | 11.6% | .62 | −32% | 10.0% | 0.0% | 0.0 | ✗ |
| market | 11.6% | .53 | −55% | 12.9% | | | |

The rule kept choosing volatility-targeted, levered versions. In this era that traded return for steadiness.

**Statistics on 1964–2024**
- **SPA:** p is .0005 for short, .007 for mid, .0045 for long and below .0001 for mixed.
- **PBO:** .00, .04, .10 and .00.
- **Deflated Sharpe of the fixed picks:** .03, .08, .02 and .01.

Some configurations in every track beat the market by more than luck. Any single pick, chosen against the whole
search, does not clear the bar.

**Forward simulation** (1,000,000 ten-year paths drawn from 1964–2024): the combined book beats the market in 83%
of paths, with a median worst drawdown of −27% against −34%. The paths inherit the 1964–2014 decades, in which
these styles worked.

**Holdout** (2025-01 → 2026-09, run once with the walk-forward's 2024 picks):

| track | pick | CAGR | Sharpe | max DD |
|---|---|---|---|---|
| short | `strev/none/vt18-ewma21/L1/none/r5` | 17.7% | .76 | −18% |
| mid (not clean) | `mom/bear24v/vt18-ewma21/L1.25/sma200h/r5` | 9.8% | .38 | −15% |
| long | `cons/none/vt18-ewma21/L1.25/none/r5` | **22.8%** | **1.04** | −17% |
| mixed (not clean) | `qcm/bear24v/vt18-ewma21/L1.5/sma200h/r5` | 13.1% | .57 | −15% |
| combined | | 18.1% | .89 | −16% |
| market | | 17.4% | .78 | −20% |

Only the mid track has fund proxies for all its parts. Rebuilt with SPMO, it made 5.6%/yr against SPY's 13.1%
(2025-01 → 2026-12-04). Twenty-one months is too short to confirm the long track's +5.4%/yr.

**What this means for the US engine.** On established large and mid caps, with data that include the failures,
the honest offer is the market's return with about 40% smaller worst losses, not a higher return. Higher returns
appear in the 1964–2014 decades and in the long track's short holdout. They do not appear in a real-time record
since 1985.

## 10. The tracks on the site (2026-12-06, at Arka's request; no track passed, so none is a paper book)

`src/trading_system/alpha/us_tracks.py` (`ts us-tracks build`, daily in `ops/daily_update.sh`) shows the four §9 tracks
on today's stocks, separately for **large caps (≥ $10B)** and **mid caps ($2–10B)**:
- **Universe:** the live US universe.
- **Established filter** (known today): US common stock, listed ≥ 5 years, last fiscal year's operating income > 0 and
  book equity > 0, price ≥ $5. Today 641 of 926 names pass.
- **Sleeves** are French's definitions on these names. Breakpoints are the segment's 30th/70th percentiles, not NYSE's,
  and the sleeves are value-weighted. Profitability is operating income ÷ book equity (French also subtracts
  interest).
- **Exposure today:** each track's 2024 walk-forward choice (the holdout configuration):
  - the volatility target uses the sleeve's EWMA-21 volatility, with the price-sorted sleeves re-formed every 21
    sessions with then-known data;
  - `sma200h` and `bear24v` use SPY, with the volatility threshold set to the Ken French market's long-run median of
    126-day volatility.

Each track card carries its §9.1 record, which failed the pass marks. The large/mid split and the stock-level build
were not tested separately. The sleeves are concentrated, as value-weighted sleeves are: on 2026-12-04, MSFT and NVDA
make up 39% of the large-cap short-term sleeve and AAPL 37% of the large-cap long-term one.

### 10.1 Does the stock-level build track French's portfolios? Pre-registration (2026-12-07, before the run)

The site's track evidence comes from Ken French's Big portfolios; the holdings come from §10's stock-level rules.
`ops/research/us_tracks_live_2026_12.py` rebuilds those rules historically. Each sleeve's daily returns are then
compared with French's over the same dates.

**Rules, rebuilt historically.**
- **Universe:** `ohlcv_deep`, the 1,000 large names of today, 1995 →. Market caps ≈ today's × the adjusted-price
  ratio; fundamentals are EDGAR annual reports, used from their filing date.
- **Established at each formation date:** listed ≥ 5 years, price ≥ $5, and, from 2010-06 when EDGAR filings
  begin, operating income > 0 and equity > 0.
- **Re-formation:** `strev` and `mom` monthly from 1996. `cons` and `qual` each June from 2010.
- **Weighting:** value-weighted, buy-and-hold between formations.

**Measures, per sleeve:**
- correlation of daily returns;
- correlation of monthly *active* returns (sleeve − market), the real test, since every large-cap portfolio moves
  ≈ 0.95 with the market;
- tracking error;
- annual returns. These are biased up for ours, because the universe is survivors.

Each track's 2024 overlay (volatility target on EWMA-21, cap, `sma200h`, `bear24v`) is also applied identically to
both versions and to the market. Costs are left out on both sides, since the comparison is relative.

**Criterion.** A sleeve is a faithful proxy if its monthly active-return correlation with French's is ≥ 0.6. Below
that, the site will say the stock-level version is a loose proxy of the tested portfolio.

**Results (2026-12-07; `reports/alpha/us_tracks_live.json`).**

| sleeve | period | daily corr | monthly active corr | tracking error | ours (survivors) | French | market | verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `qual` | 2010-07 → 2026-09 | .983 | **.79** | 3.3% | 18.1% | 16.7% | 15.1% | faithful |
| `cons` | 2010-07 → 2026-09 | .956 | **.74** | 5.1% | 15.8% | 16.1% | 15.1% | faithful |
| `mom` | 1996-02 → 2026-09 | .895 | **.70** | 10.2% | 12.8% | 12.5% | 10.6% | faithful |
| `strev` | 1996-02 → 2026-09 | .866 | **.37** | 13.2% | 11.7% | 14.2% | 10.6% | **loose proxy** |

- The **short-term (reversal) list is a loose proxy.** Last month's biggest losers are where failing companies
  cluster, and a survivors-only universe of 1,000 names cannot reproduce French's breadth there. The site's
  short-term cards now say that the record shown is the portfolio's, not the list's.
- **The other three are faithful,** with active-return correlations of .70–.79. Their record transfers to the
  stock-level lists about as well as one can check with survivor data.
- **The overlays leave the two versions close.** With each 2024 overlay applied identically, without costs, daily
  correlation between ours and French's is .84 (short), .91 (mid), .95 (long) and .99 (mixed), and the drawdowns
  nearly match: −42/−40%, −32/−32%, −23/−21% and −19/−19%, against the market's −55% (1997 →) and −34% (2011 →).
  These runs apply 2024's choices to the whole history. They are a fidelity check, not new evidence of
  outperformance.
