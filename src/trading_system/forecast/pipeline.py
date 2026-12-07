"""Frames shared by the research harness (ops/research/forecast_v3_2026_12.py) and the live forecaster (live.py),
so the numbers served are produced by the same code that was evaluated."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from . import data as D
from . import legacy as LG
from . import model as M

UNIVERSE = {"in": 250, "us": 10_000}      # India: point-in-time 250 most liquid; US: the whole ~1,000-name panel
CONTEXT = {"in": 500, "us": 10_000}       # names that define "the market" each day (India: point-in-time top 500)
INDEX = {"in": "^CRSLDX", "us": "SPY"}    # survivor-free market series for the drift


def universe(p: pl.DataFrame, market: str) -> pl.DataFrame:
    return p.filter(pl.col("liq_rank") <= UNIVERSE[market])


def with_rf_h(p: pl.DataFrame, hs) -> pl.DataFrame:
    """Log risk-free accrual over each horizon at the rate known on the day (to turn total-return forecasts into
    excess forecasts without peeking at future rates)."""
    return p.with_columns(*[((1 + pl.col("rate").fill_null(0)).log() * h / 252).alias(f"rf_{h}") for h in hs])


def pit(market: str) -> pl.Expr:
    return pl.col("liq_rank").is_not_null() & (pl.col("liq_rank") <= CONTEXT[market])


def add_context(p: pl.DataFrame, market: str) -> pl.DataFrame:
    """``vol_dec``: each stock's decile of trailing 21-session volatility among that day's point-in-time market
    (``CONTEXT``; null outside it). Known at the close; the range shape is conditioned on it."""
    p = p.sort(["ticker", "date"]).with_columns(vol21=pl.col("var_d").rolling_mean(21, min_samples=10).over("ticker"))
    v = pl.when(pit(market)).then(pl.col("vol21"))
    rk = v.rank("ordinal").over("date") / v.count().over("date")
    return p.with_columns(vol_dec=(rk * 10).ceil().clip(1, 10).cast(pl.Int8).cast(pl.Utf8).str.zfill(2))


def index_excess(market: str, p: pl.DataFrame) -> pl.DataFrame:
    """``date, ex``: the market index's daily log return minus the day's risk-free, on the market's calendar.
    US: SPY total return (deep history, then the daily bars); India: Nifty 500 (price index, like the targets)."""
    if market == "us":
        deep = (pl.scan_parquet(D.REPO / "data/bronze/massive/ohlcv_deep.parquet").filter(pl.col("ticker") == "SPY")
                  .select("date", px=pl.col("adj_close")).collect())
        lr = deep.sort("date").with_columns(lr=(pl.col("px") / pl.col("px").shift(1)).log())
        raw = D.REPO / "data/bronze/massive/bars_raw.parquet"
        if raw.exists():
            rec = (pl.scan_parquet(raw).filter((pl.col("ticker") == "SPY") & (pl.col("date") >= deep["date"].max()))
                     .select("date", px=pl.col("close")).collect().unique("date").sort("date")
                     .with_columns(lr=(pl.col("px") / pl.col("px").shift(1)).log()).filter(pl.col("date") > deep["date"].max()))
            lr = pl.concat([lr, rec])
    else:
        b = pl.read_parquet(D.REPO / "data/bronze/nse/benchmarks.parquet").filter(pl.col("ticker") == INDEX[market]).sort("date")
        lr = b.select("date", px=pl.col("adj_close")).with_columns(lr=(pl.col("px") / pl.col("px").shift(1)).log())
    rf = p.group_by("date").agg(pl.col("rf_lr").median())
    return rf.join(lr.select("date", "lr"), on="date", how="left").select("date", ex=pl.col("lr") - pl.col("rf_lr")).sort("date")


def normal_scores(col: str) -> pl.Expr:
    """Per-date centred uniform rank score of ``col`` (Gu–Kelly–Xiu style), scaled to unit variance — immune to
    drift in the raw score scale across model vintages."""
    n = pl.col(col).count().over("date")
    u = (pl.col(col).rank("average").over("date") - 0.5) / n - 0.5
    return u * np.sqrt(12.0)


def market_frame(m: str, cache: bool = True):
    """Calendar, full panel with scale features, and the universe with context columns and the drift."""
    p = add_context(D.panel(m, cache=cache), m)
    dates, p = M.calendar(p)
    p = M.scale_features(p, ctx=pit(m))
    u = universe(p, m).with_columns(
        vol_terc=((pl.col("lv_25").rank("ordinal").over("date") / pl.col("lv_25").count().over("date")) * 3).ceil().clip(1, 3).cast(pl.Int8),
        liq_b=pl.when(pl.col("liq_rank") <= 100).then(pl.lit("1_top100")).when(pl.col("liq_rank") <= 250).then(pl.lit("2_101-250")).otherwise(pl.lit("3_rest")))
    u = with_rf_h(u, (5, 21, 63)).join(M.drift(index_excess(m, p)), on="date", how="left")
    return dates, p, u


def base_frame(u: pl.DataFrame, h: int, start_di: int = 504) -> pl.DataFrame:
    """One horizon: outcome ``r`` (null until known), σ̂ from the QLIKE scale model, and the structural location
    ``base`` = drift·h + ½·(index variance − the stock's forecast variance): the expected log excess return of a
    stock with the index's arithmetic expected return (π is the index's expected *log* excess return)."""
    sc = M.scale_walkforward(u, h, start_di=start_di)
    keep = ["date", "ticker", "di", "pi_d", "ivar_d", "vol_terc", "vol_dec", "liq_b", "liq_rank"] + ([f"rf_{h}"] if f"rf_{h}" in u.columns else [])
    d = (u.select(*keep, pl.col(f"y_{h}").alias("r"), pl.col(f"rv_{h}").alias("rv"), naive=(pl.col("lv_25").exp() * h))
          .join(sc, on=["date", "ticker"], how="inner"))
    d = d.with_columns(drag=-0.5 * pl.col("var_h"), sig=pl.col("var_h").sqrt())
    return d.with_columns(base=(pl.col("pi_d") + 0.5 * pl.col("ivar_d")) * h + pl.col("drag"))


def legacy_columns(d: pl.DataFrame, m: str, h: int, dates: list) -> pl.DataFrame:
    """Today's system as location components: its isotonic forecast (``iso``, with its band) and its raw score in
    three transforms (``score``, ``score_z``, ``grinold`` = score_z·σ̂)."""
    iso = LG.to_log_excess(LG.forecasts(m, h, dates).join(d.select("date", "ticker", pl.col(f"rf_{h}").alias("rf_h")),
                                                        on=["date", "ticker"], how="inner"))
    d = d.join(iso.select("date", "ticker", iso="f", leg_q10="q10", leg_q90="q90"), on=["date", "ticker"], how="left")
    d = d.join(LG.scores(m, h).select("date", "ticker", "score"), on=["date", "ticker"], how="left")
    return d.with_columns(score_z=normal_scores("score")).with_columns(grinold=pl.col("score_z") * pl.col("sig"))


# Slow signals for 6M–2Y (docs/RESEARCH_FORECAST.md §6, stage 5). A-priori signs (+: higher rank → higher expected
# return), from the literature, fixed before any run: value (Fama–French), profitability (Novy-Marx 2013), investment
# and accruals (Cooper et al. 2008; Sloan 1996), low volatility (Ang et al. 2006), 52-week high (George–Hwang 2004),
# size, 12–1 momentum (Jegadeesh–Titman; not at 2 years).
SLOW = {"us": {"bm": 1, "ep_ttm": 1, "cfp_ttm": 1, "gp_assets": 1, "asset_growth": -1, "accruals": -1,
               "vol_252": -1, "dist_52w_high": 1, "log_mcap": -1, "mom_12_1": 1},
        "in": {"vol_252": -1, "dist_52w_high": 1, "log_dv_21": -1, "mom_12_1": 1}}
_REPO = Path(__file__).resolve().parents[3]


def slow_signals(m: str, h: int) -> tuple[pl.DataFrame, list[str]]:
    """Signed, sector-demeaned per-date ranks of the slow signals, and their equal-weight composite ``slow``."""
    path = _REPO / ("data/gold/alpha_panel.parquet" if m == "us" else "data/gold/india/panel.parquet")
    sig = {k: v for k, v in SLOW[m].items() if not (k == "mom_12_1" and h >= 504)}
    df = pl.read_parquet(path, columns=["date", "ticker", "sector", *sig])

    def rk(f: str) -> pl.Expr:
        return ((pl.col(f).rank("average").over("date") - 0.5) / pl.col(f).count().over("date")) - 0.5

    df = df.with_columns(*[(rk(f) * sgn).alias(f"x_{f}") for f, sgn in sig.items()])
    sec = pl.col("sector").fill_null("?")
    df = df.with_columns(*[pl.when(sec != "?").then(pl.col(f"x_{f}") - pl.col(f"x_{f}").mean().over(["date", sec]))
                           .otherwise(pl.col(f"x_{f}")).alias(f"x_{f}") for f in sig])
    cols = [f"x_{f}" for f in sig]
    df = df.with_columns(slow=pl.mean_horizontal(cols))
    return df.select("date", "ticker", "slow", *cols), cols
