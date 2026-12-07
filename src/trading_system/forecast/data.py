"""Daily panels for the multi-horizon forecaster (docs/RESEARCH_FORECAST.md).

One long table per market — ``date, ticker`` plus split-adjusted OHLC, volume, liquidity rank, sector, the daily
log return, a daily variance proxy, and the targets:

    y_{h}    excess log return over sessions (t, t+h]: log(P_{t+h}/P_t) − Σ log(1+rf)
    rv_{h}   realised variance over (t, t+h]: Σ daily log return²  (the scale model's target)
    s_{a}_{b} excess log return over the forward segment (t+a, t+b]  (segment models)

A name that stops trading for good is scored at its last price (``DELIST`` switches to −95% for a sensitivity run).
"""
from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import numpy as np
import polars as pl

HORIZONS = (1, 5, 21, 63, 126, 252, 504)
SEGMENTS = ((0, 1), (1, 5), (5, 21), (21, 63), (63, 126), (126, 252), (252, 504))
REPO = Path(__file__).resolve().parents[3]
DELIST = "last_price"            # or "minus95"


def _rf_daily(market: str) -> pl.DataFrame:
    """Daily log risk-free return by calendar date: US fed funds (DFF), India 3-month T-bill (monthly, carried)."""
    if market == "us":
        r = pl.read_parquet(REPO / "data/silver/macro_cache/macro_cache/DFF.parquet").rename({"value": "rate"}) \
              .with_columns(pl.col("rate") / 100)
    else:
        # the 3-month T-bill series is a monthly average dated the 1st of its month: usable from the next month on
        r = pl.read_parquet(REPO / "data/bronze/nse/rf.parquet").with_columns(pl.col("date").dt.offset_by("1mo"))
    return r.sort("date").select("date", "rate")


def _attach_rf(df: pl.DataFrame, market: str) -> pl.DataFrame:
    rf = _rf_daily(market)
    df = df.sort("date").join_asof(rf, on="date", strategy="backward")
    first = rf["rate"][0]
    df = df.with_columns(pl.col("rate").fill_null(first))
    # per-session log rf: annual rate accrued over the calendar days to the next session
    return df


def load_us() -> pl.DataFrame:
    """The production panel's ~1,000 names (mostly survivors) with OHLC from the deep Massive history."""
    ap = pl.read_parquet(REPO / "data/gold/alpha_panel.parquet", columns=["date", "ticker", "close", "adj_close", "volume", "sector"])
    deep = pl.scan_parquet(REPO / "data/bronze/massive/ohlcv_deep.parquet").select("date", "ticker", "open", "high", "low", pl.col("close").alias("c_raw")) \
             .collect()
    # the deep history is refreshed weekly; the daily bars fill the sessions after it (same raw → adjusted scaling)
    raw = REPO / "data/bronze/massive/bars_raw.parquet"
    if raw.exists():
        end = deep["date"].max()
        names = ap["ticker"].unique().implode()
        recent = (pl.scan_parquet(raw).filter((pl.col("date") > end) & pl.col("ticker").is_in(names))
                    .select("date", "ticker", "open", "high", "low", pl.col("close").alias("c_raw")).collect()
                    .unique(["date", "ticker"], keep="last"))
        deep = pl.concat([deep, recent.cast(deep.schema)])
    df = ap.join(deep, on=["date", "ticker"], how="left")
    k = pl.col("adj_close") / pl.col("c_raw")
    df = df.with_columns(open=pl.col("open") * k, high=pl.col("high") * k, low=pl.col("low") * k).drop("c_raw")
    df = df.with_columns(dollar_vol=pl.col("close") * pl.col("volume"))
    return _common(df, "us", liq_col="dollar_vol")


def load_in() -> pl.DataFrame:
    """NSE names that were ever in the point-in-time top 500, every session they traded (delisted names included)."""
    pw = pl.read_parquet(REPO / "data/gold/india/panel.parquet", columns=["date", "ticker", "liq_rank", "sector"])
    names = pw["ticker"].unique()
    px = pl.read_parquet(REPO / "data/bronze/nse/prices.parquet",
                         columns=["date", "ticker", "open_a", "high_a", "low_a", "close", "adj_close", "volume", "turnover", "deliv_pct", "series", "isin"]) \
           .filter(pl.col("ticker").is_in(names.implode())) \
           .rename({"open_a": "open", "high_a": "high", "low_a": "low"})
    df = px.join(pw, on=["date", "ticker"], how="left")
    last = df.sort("date").group_by("ticker").agg(pl.col("date").last().alias("ld"), pl.col("isin").last().alias("isin"))
    first = (pl.read_parquet(REPO / "data/bronze/nse/prices.parquet", columns=["date", "ticker", "isin"]).sort("date")
               .group_by("ticker").agg(pl.col("date").first().alias("fd"), pl.col("isin").first().alias("isin")))
    renamed = (last.join(first, on="isin", suffix="_new").filter((pl.col("ticker_new") != pl.col("ticker")) & (pl.col("fd") > pl.col("ld"))
                                                                  & (pl.col("fd") <= pl.col("ld") + timedelta(days=15)))["ticker"].unique())
    df = df.with_columns(continues=pl.col("ticker").is_in(renamed.implode()))
    return _common(df.rename({"turnover": "dollar_vol"}), "in", liq_col=None)


def _common(df: pl.DataFrame, market: str, liq_col: str | None) -> pl.DataFrame:
    T = "ticker"
    df = df.filter(pl.col("adj_close") > 0).sort([T, "date"])
    if liq_col is not None:          # US: rank by 63-session median dollar volume
        df = df.with_columns(_m=pl.col(liq_col).rolling_median(63, min_samples=40).over(T)) \
               .with_columns(liq_rank=pl.col("_m").rank(descending=True, method="ordinal").over("date").cast(pl.Int32)).drop("_m")
    df = _attach_rf(df, market).sort([T, "date"])
    cal = df.select(pl.col("date").unique().sort()).with_row_index("_cal")
    df = df.join(cal.with_columns(pl.col("_cal").cast(pl.Int32)), on="date", how="left").sort([T, "date"])
    if "continues" not in df.columns:
        df = df.with_columns(continues=pl.lit(False))
    lag = pl.when(pl.col("_cal") - pl.col("_cal").shift(1).over(T) <= 10).then(pl.col("adj_close").shift(1).over(T))
    df = df.with_columns(
        lr=(pl.col("adj_close") / lag).log(),
        gap=(pl.col("open") / lag).log(),
        days=(pl.col("date") - pl.col("date").shift(1).over(T)).dt.total_days().fill_null(1).clip(1, 10),
    ).with_columns(
        rf_lr=(1 + pl.col("rate")).log() * pl.col("days") / 365.0,
        # Rogers–Satchell intraday variance + squared overnight gap: unbiased under drift, uses only OHLC
        rs=((pl.col("high") / pl.col("close")).log() * (pl.col("high") / pl.col("open")).log()
            + (pl.col("low") / pl.col("close")).log() * (pl.col("low") / pl.col("open")).log()),
    ).with_columns(var_d=(pl.col("gap").fill_null(0) ** 2 + pl.col("rs").fill_null(pl.col("lr") ** 2)).clip(0, 0.25))
    df = df.with_columns(lr=pl.col("lr").clip(-1.5, 1.5))
    return df.drop("days")


def targets(df: pl.DataFrame, horizons=HORIZONS, segments=SEGMENTS) -> pl.DataFrame:
    """Forward excess log returns, realised variances and segment returns, by cumulative sums over each name's
    sessions. A window must span exactly h sessions of the market calendar (``_cal``): a name with a gap inside
    the window gets no target, so "outcome known by session t+h" holds for every row the purge lets through.
    Names that stop trading for good (not renamed: ``continues``) are scored at their last price, the dead leg
    paying −rf for the remaining sessions."""
    T = "ticker"
    end = df["date"].max()
    df = df.sort([T, "date"]).with_columns(
        _cl=(pl.col("lr").fill_null(0) - pl.col("rf_lr")).cum_sum().over(T),       # cumulative excess log return
        _cv=(pl.col("lr").fill_null(0) ** 2).cum_sum().over(T),
        _gone=(pl.col("date").last().over(T) < end - timedelta(days=30)) & ~pl.col("continues").fill_null(False),
        _calast=pl.col("_cal").last().over(T),
    )
    df = df.with_columns(_last_cl=pl.col("_cl").last().over(T), _last_cv=pl.col("_cv").last().over(T))
    rf_a = pl.col("rate").fill_null(0)

    def fwd(col: str, last: str, h: int) -> pl.Expr:
        ahead = pl.col(col).shift(-h).over(T)
        exact = pl.col("_cal").shift(-h).over(T) == pl.col("_cal") + h
        left = h - (pl.col("_calast") - pl.col("_cal"))                 # sessions after the last trade
        dead = pl.col(last) - (1 + rf_a).log() * left / 252 if col == "_cl" else pl.col(last)
        if col == "_cl" and DELIST == "minus95":
            dead = pl.col(last) + np.log(0.05)
        dead_ok = ahead.is_null() & pl.col("_gone") & (pl.col("_calast") <= pl.col("_cal") + h)
        return pl.when(ahead.is_not_null() & exact).then(ahead).when(dead_ok).then(dead) - pl.col(col)

    out = df.with_columns(*[fwd("_cl", "_last_cl", h).alias(f"y_{h}") for h in horizons],
                          *[fwd("_cv", "_last_cv", h).alias(f"rv_{h}") for h in horizons])
    out = out.with_columns(*[(pl.col(f"y_{b}") - (pl.col(f"y_{a}") if a else 0)).alias(f"s_{a}_{b}") for a, b in segments
                             if f"y_{b}" in out.columns and (a == 0 or f"y_{a}" in out.columns)])
    return out.drop([c for c in out.columns if c.startswith("_")] + ["continues"])


def panel(market: str, cache: bool = True) -> pl.DataFrame:
    p = REPO / f"data/gold/forecast/panel_{market}.parquet"
    if cache and p.exists():
        return pl.read_parquet(p)
    df = targets(load_us() if market == "us" else load_in())
    p.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(p)
    return df
