"""Today's forecasts (the system before docs/RESEARCH_FORECAST.md), rebuilt causally for comparison.

The walk-forward model scores in the forecast ledgers are mapped to returns the way the live calibrator does it:
an isotonic fit of realised on score over the trailing 3 years of matured pairs, refit every 63 sessions, with an
80% band from the trailing residual quantiles per score quintile. Output is converted to excess log returns so it
is scored on the same footing as the new forecaster.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[3]
LEDGER = {"in": ("data/ledger/india_forecasts.parquet", "backtest_base"), "us": ("data/ledger/alpha_forecasts.parquet", "backtest")}
LIVE_MODE = {"in": "live_base", "us": "live"}


def scores(market: str, h: int) -> pl.DataFrame:
    """The walk-forward (backtest-mode) scores, extended with live-mode rows for any later dates."""
    p, mode = LEDGER[market]
    lf = pl.scan_parquet(REPO / p).filter(pl.col("horizon") == h)
    bt = lf.filter(pl.col("mode") == mode).select("date", "ticker", "score", "realized_ret").collect()
    end = bt["date"].max()
    lv = (lf.filter((pl.col("mode") == LIVE_MODE[market]) & (pl.col("date") > end))
            .select("date", "ticker", "score", pl.col("realized_ret").cast(bt.schema["realized_ret"])).collect()) if end else bt.clear()
    return pl.concat([bt, lv.unique(["date", "ticker"], keep="last")]) if lv.height else bt


def forecasts(market: str, h: int, dates: list) -> pl.DataFrame:
    """``date, ticker, score, f_simple, q10_simple, q90_simple`` — causal: the map used on date t was fitted on
    pairs whose h-day outcome was known by the refit date."""
    from sklearn.isotonic import IsotonicRegression
    led = scores(market, h).drop_nulls("score")      # outcomes may be pending: those rows are forecast, not trained on
    di = {d: i for i, d in enumerate(dates)}
    led = led.filter(pl.col("date").is_in(list(di))).with_columns(pl.col("date").replace_strict(di, return_dtype=pl.Int32).alias("di"))
    out = []
    for s in range(756 + h, len(dates), 63):
        tr = led.filter((pl.col("di") >= s - h - 756) & (pl.col("di") <= s - h)).drop_nulls("realized_ret")
        te = led.filter((pl.col("di") >= s) & (pl.col("di") < s + 63))
        if tr.height < 5000 or te.height == 0:
            continue
        x = tr["score"].to_numpy()
        y = np.clip(tr["realized_ret"].to_numpy(), -0.95, 5.0)
        iso = IsotonicRegression(out_of_bounds="clip").fit(x, y)
        res = y - iso.predict(x)
        edges = np.quantile(x, [0.2, 0.4, 0.6, 0.8])
        qb = np.searchsorted(edges, x, side="right")
        lo = np.array([np.quantile(res[qb == k], 0.10) for k in range(5)])
        hi = np.array([np.quantile(res[qb == k], 0.90) for k in range(5)])
        xt = te["score"].to_numpy()
        f = iso.predict(xt)
        kb = np.searchsorted(edges, xt, side="right")
        out.append(te.select("date", "ticker", "score").with_columns(f_simple=pl.Series(f), q10_simple=pl.Series(f + lo[kb]),
                                                                     q90_simple=pl.Series(f + hi[kb])))
    return pl.concat(out)


def to_log_excess(df: pl.DataFrame, rf_h: str = "rf_h") -> pl.DataFrame:
    """Simple total-return forecasts → excess log returns (``rf_h``: log risk-free accrual over the horizon)."""
    def c(x: str) -> pl.Expr:
        return (pl.col(x).clip(-0.99, None) + 1).log() - pl.col(rf_h)

    return df.with_columns(f=c("f_simple"), q10=c("q10_simple"), q90=c("q90_simple"))
