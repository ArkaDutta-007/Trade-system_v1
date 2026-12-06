#!/usr/bin/env python3
"""Baseline: how accurate are today's return forecasts, horizon by horizon (1 day → 2 years)?

Before redesigning the forecaster (docs/RESEARCH_FORECAST.md), measure the current system and the naive
benchmarks any new design must beat. Everything is causal: a forecast made on date t uses only returns that
had matured by t.

Forecasts evaluated
- zero:            r̂ = 0
- hist_mean:       the pooled average h-session return of the universe over the trailing 5 years (matured by t)
- model:           the walk-forward model score mapped to a return by an isotonic fit on the trailing 3 years of
                   matured (score, return) pairs, refit every 63 sessions (the live calibrator's method); its
                   80% band is the trailing conformal residual quantiles per score quintile
Metrics per horizon
- R²(zero), R²(hist mean): pooled out-of-sample R² (Campbell-Thompson / Gu-Kelly-Xiu)
- R²(xs): cross-sectional R², both sides demeaned by date (stock selection only, no market timing)
- rank IC: mean daily Spearman, Newey-West t with h lags
- slope: Fama-MacBeth slope of realised on forecast return (1 = forecasts are the right size)
- coverage / width / pinball of the 80% band
- noise: cross-sectional sd of realised returns vs sd of the forecasts
Output → reports/alpha/forecast_baseline.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from trading_system.config import get_config  # noqa: E402

HS = (1, 5, 21, 63, 126, 252, 504)
EVAL_START = "2014-01-01"
CLIP = (-0.95, 5.0)


def nw_t(x: np.ndarray, lags: int) -> float:
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return float("nan")
    e = x - x.mean()
    v = e @ e / n
    for k in range(1, min(lags, n - 1) + 1):
        v += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / np.sqrt(v / n)) if v > 0 else float("nan")


def fwd(px: pl.DataFrame, hs) -> pl.DataFrame:
    """Simple forward returns; a name that stops trading for good is scored at its last price."""
    end = px["date"].max()
    out = px.sort(["ticker", "date"]).with_columns(_last=pl.col("adj_close").last().over("ticker"),
                                                   _ld=pl.col("date").last().over("ticker"),
                                                   _i=pl.int_range(pl.len()).over("ticker"), _n=pl.len().over("ticker"))
    gone = pl.col("_ld") < end - pl.duration(days=21)
    for h in hs:
        f = pl.col("adj_close").shift(-h).over("ticker") / pl.col("adj_close") - 1
        out = out.with_columns(pl.when(f.is_not_null()).then(f).when(gone).then(pl.col("_last") / pl.col("adj_close") - 1)
                               .clip(*CLIP).alias(f"r{h}"))
    return out.drop("_last", "_ld", "_i", "_n")


def hist_mean(df: pl.DataFrame, h: int, dates: list) -> pl.DataFrame:
    """Trailing-5y pooled mean of matured h-returns, as known on each date (matured = start date ≤ t − h sessions)."""
    m = df.group_by("date").agg(pl.col(f"r{h}").mean().alias("m")).sort("date")
    idx = {d: i for i, d in enumerate(dates)}
    mv = np.full(len(dates), np.nan)
    mv[[idx[d] for d in m["date"]]] = m["m"].to_numpy()
    out = np.full(len(dates), np.nan)
    for i in range(len(dates)):
        j = i - h                       # last start date whose h-return is known at i
        lo = max(0, j - 1260)
        if j > 250:
            w = mv[lo:j + 1]
            out[i] = np.nanmean(w)
    return pl.DataFrame({"date": dates, "hm": out})


def calibrated(led: pl.DataFrame, h: int, dates: list) -> pl.DataFrame:
    """Walk-forward isotonic score → return map (trailing 3y, refit every 63 sessions) plus conformal band."""
    from sklearn.isotonic import IsotonicRegression
    led = led.sort("date")
    di = {d: i for i, d in enumerate(dates)}
    led = led.with_columns(pl.col("date").replace_strict(di, return_dtype=pl.Int32).alias("di"))
    out = []
    starts = range(756 + h, len(dates), 63)
    for s in starts:
        tr = led.filter((pl.col("di") >= s - h - 756) & (pl.col("di") <= s - h))
        te = led.filter((pl.col("di") >= s) & (pl.col("di") < s + 63))
        if tr.height < 5000 or te.height == 0:
            continue
        x, y = tr["score"].to_numpy(), tr["realized_ret"].to_numpy()
        iso = IsotonicRegression(out_of_bounds="clip").fit(x, y)
        res = y - iso.predict(x)
        edges = np.quantile(x, [0.2, 0.4, 0.6, 0.8])
        qb = np.searchsorted(edges, x, side="right")
        lo = np.array([np.quantile(res[qb == k], 0.10) for k in range(5)])
        hi = np.array([np.quantile(res[qb == k], 0.90) for k in range(5)])
        xt = te["score"].to_numpy()
        f = iso.predict(xt)
        kb = np.searchsorted(edges, xt, side="right")
        out.append(te.select("date", "ticker").with_columns(model=pl.Series(f), q10=pl.Series(f + lo[kb]), q90=pl.Series(f + hi[kb])))
    return pl.concat(out) if out else pl.DataFrame()


def metrics(d: pl.DataFrame, h: int, f: str, band: bool = False) -> dict:
    d = d.drop_nulls([f, "r"])
    r, p = d["r"].to_numpy(), d[f].to_numpy()
    out = {"n": d.height, "r2_zero": float(1 - ((r - p) ** 2).sum() / (r ** 2).sum())}
    if "hm" in d.columns:
        hm = d["hm"].to_numpy()
        ok = np.isfinite(hm)
        out["r2_histmean"] = float(1 - ((r[ok] - p[ok]) ** 2).sum() / ((r[ok] - hm[ok]) ** 2).sum())
    x = d.with_columns((pl.col("r") - pl.col("r").mean().over("date")).alias("rd"), (pl.col(f) - pl.col(f).mean().over("date")).alias("fd"))
    rd, fd = x["rd"].to_numpy(), x["fd"].to_numpy()
    out["r2_xs"] = float(1 - ((rd - fd) ** 2).sum() / (rd ** 2).sum())
    g = x.group_by("date").agg(ic=pl.corr(pl.col(f).rank(), pl.col("r").rank()),
                               b=(pl.col("rd") * pl.col("fd")).sum() / (pl.col("fd") ** 2).sum(),
                               sd_r=pl.col("r").std(), sd_f=pl.col(f).std()).sort("date")
    ic = g["ic"].drop_nulls().to_numpy()
    b = g["b"].drop_nulls().drop_nans().to_numpy() if g["b"].dtype.is_float() else np.array([])
    if ic.size and np.nanstd(ic) > 0:
        out |= {"rank_ic": float(np.nanmean(ic)), "rank_ic_t": nw_t(ic, h)}
    if b.size:
        out |= {"fm_slope": float(np.mean(b)), "fm_slope_t_vs1": nw_t(b - 1, h)}
    out |= {"xs_sd_realized": float(g["sd_r"].median()), "xs_sd_forecast": float(g["sd_f"].median() or 0.0)}
    if band:
        lo, hi = d["q10"].to_numpy(), d["q90"].to_numpy()
        out |= {"coverage80": float(((r >= lo) & (r <= hi)).mean()), "width80": float(np.median(hi - lo)),
                "pinball10": float(np.mean(np.maximum(0.1 * (r - lo), (0.1 - 1) * (r - lo)))),
                "pinball90": float(np.mean(np.maximum(0.9 * (r - hi), (0.9 - 1) * (r - hi))))}
    return out


def market(name: str, px: pl.DataFrame, led: pl.DataFrame | None, uni: pl.DataFrame | None) -> dict:
    t0 = time.time()
    df = fwd(px, HS)
    if uni is not None:
        df = df.join(uni, on=["date", "ticker"], how="semi")
    dates = sorted(df["date"].unique().to_list())
    res = {}
    for h in HS:
        d = df.select("date", "ticker", pl.col(f"r{h}").alias("r")).drop_nulls("r")
        hm = hist_mean(df.select("date", pl.col(f"r{h}")), h, dates)
        d = d.join(hm, on="date", how="left").with_columns(zero=pl.lit(0.0))
        dd = d.filter(pl.col("date") >= pl.lit(EVAL_START).str.to_date())
        res[h] = {"zero": metrics(dd.with_columns(pl.lit(0.0).alias("zero")), h, "zero"),
                  "hist_mean": metrics(dd, h, "hm")}
        if led is not None and h in led["horizon"].unique().to_list():
            lh = led.filter(pl.col("horizon") == h).select("date", "ticker", "score", "realized_ret").drop_nulls()
            if uni is not None:
                lh = lh.join(uni, on=["date", "ticker"], how="semi")
            cal = calibrated(lh, h, dates)
            m = dd.join(cal, on=["date", "ticker"], how="inner")
            res[h]["model"] = metrics(m, h, "model", band=True)
        line = " · ".join(f"{k}: R²0 {v['r2_zero']:+.4f} R²hm {v.get('r2_histmean', float('nan')):+.4f} R²xs {v['r2_xs']:+.4f}"
                          + (f" IC {v['rank_ic']:+.3f} (t {v['rank_ic_t']:.1f}) slope {v.get('fm_slope', float('nan')):.2f}" if "rank_ic" in v else "")
                          + (f" cov80 {v['coverage80']:.1%} w {v['width80']:.1%}" if "coverage80" in v else "")
                          for k, v in res[h].items())
        print(f"{name} h={h:<3} xs-sd realised {res[h]['zero']['xs_sd_realized']:.1%} | {line}", flush=True)
    print(f"{name} done in {(time.time() - t0) / 60:.1f} min", flush=True)
    return res


def main():
    cfg = get_config(str(REPO / "configs/default.yaml"))
    out = {"eval_start": EVAL_START, "horizons": HS}
    # India: point-in-time large+mid universe (liquidity rank ≤ 250), delisted names included
    pw = pl.read_parquet(REPO / "data/gold/india/panel.parquet", columns=["date", "ticker", "adj_close", "liq_rank"])
    nse = pl.read_parquet(REPO / "data/bronze/nse/prices.parquet").select("date", "ticker", "adj_close") \
        if (REPO / "data/bronze/nse/prices.parquet").exists() else pw.select("date", "ticker", "adj_close")
    uni_in = pw.filter(pl.col("liq_rank") <= 250).select("date", "ticker")
    led_in = pl.read_parquet(REPO / "data/ledger/india_forecasts.parquet").filter(pl.col("mode") == "backtest_base")
    out["india"] = market("IN", nse.filter(pl.col("ticker").is_in(pw["ticker"].unique().implode())), led_in, uni_in)
    # US: the production panel's ~1,000 names (mostly survivors: biased upward in level, less so cross-sectionally)
    ap = pl.read_parquet(REPO / "data/gold/alpha_panel.parquet", columns=["date", "ticker", "adj_close"])
    led_us = pl.read_parquet(REPO / "data/ledger/alpha_forecasts.parquet").filter(pl.col("mode") == "backtest")
    out["us"] = market("US", ap, led_us, None)
    (REPO / "reports/alpha/forecast_baseline.json").write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
