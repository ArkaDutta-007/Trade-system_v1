#!/usr/bin/env python3
"""Multi-horizon forecaster, staged evaluation (docs/RESEARCH_FORECAST.md).

    python ops/research/forecast_v3_2026_12.py legacy        # step 1: today's system on the repaired harness
    python ops/research/forecast_v3_2026_12.py stage2        # step 2: slope-calibrated location + volatility ranges
    … add --final only once, after the design is frozen (opens the 2025+ holdout)

Results → reports/alpha/forecast_v3.json (merged by stage); every variant → reports/alpha/forecast_trials.jsonl;
per-date losses → data/gold/forecast/losses/ (for Diebold–Mariano comparisons between stages).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from trading_system.forecast import data as D  # noqa: E402
from trading_system.forecast import evaluate as E  # noqa: E402
from trading_system.forecast import legacy as LG  # noqa: E402

OUT = REPO / "reports/alpha/forecast_v3.json"
LOSS = REPO / "data/gold/forecast/losses"
UNIVERSE = {"in": 250, "us": 10_000}      # India: PIT 250 most liquid; US: the whole ~1,000-name panel


def universe(p: pl.DataFrame, market: str) -> pl.DataFrame:
    return p.filter(pl.col("liq_rank") <= UNIVERSE[market])


def with_rf_h(p: pl.DataFrame, hs) -> pl.DataFrame:
    """Log risk-free accrual over each horizon (to convert total-return forecasts to excess)."""
    T = "ticker"
    p = p.sort([T, "date"]).with_columns(_c=pl.col("rf_lr").cum_sum().over(T))
    return p.with_columns(*[(pl.col("_c").shift(-h).over(T) - pl.col("_c")).fill_null(pl.col("rf_lr") * h).alias(f"rf_{h}") for h in hs]).drop("_c")


def add_context(p: pl.DataFrame) -> pl.DataFrame:
    """``vol_dec``: each stock's decile of trailing 21-session volatility within that day's universe (1 = calmest)."""
    p = p.sort(["ticker", "date"]).with_columns(vol21=pl.col("var_d").rolling_mean(21, min_samples=10).over("ticker"))
    rk = pl.col("vol21").rank("ordinal").over("date") / pl.col("vol21").count().over("date")
    return p.with_columns(vol_dec=(rk * 10).ceil().clip(1, 10).cast(pl.Int8).cast(pl.Utf8).str.zfill(2))


def save(stage: str, res: dict) -> None:
    allr = json.loads(OUT.read_text()) if OUT.exists() else {}
    allr[stage] = res
    OUT.write_text(json.dumps(allr, indent=1, default=str))


def fmt(m: dict) -> str:
    g = lambda k, f="{:+.4f}": f.format(m[k]) if k in m and m[k] == m[k] else "–"
    return (f"R²0 {g('r2_zero')} R²xs {g('r2_xs')} (CW t {g('cw_xs_t', '{:.1f}')}) IC {g('rank_ic', '{:+.3f}')} "
            f"(t {g('rank_ic_t', '{:.1f}')}, non-overlap t {g('rank_ic_nonoverlap_t', '{:.1f}')}) slope {g('slope', '{:.2f}')}")


def legacy(final: bool) -> None:
    res = {}
    for m in ("in", "us"):
        p = D.panel(m)
        dates = sorted(p["date"].unique().to_list())
        p = add_context(p)
        p = with_rf_h(universe(p, m), (5, 21, 63))
        bucket = pl.when(pl.col("liq_rank") <= 100).then(pl.lit("1_top100")).when(pl.col("liq_rank") <= 250).then(pl.lit("2_101-250")).otherwise(pl.lit("3_rest"))
        res[m] = {}
        for h in (5, 21, 63):
            t0 = time.time()
            lf = LG.forecasts(m, h, dates)
            d = E.window(p.select("date", "ticker", "liq_rank", "vol_dec", pl.col(f"y_{h}").alias("r"), pl.col(f"rf_{h}").alias("rf_h"))
                         .join(lf, on=["date", "ticker"], how="inner"), final)
            d = LG.to_log_excess(d).with_columns(liq=bucket, year=pl.col("date").dt.year())
            pt = E.point(d, "f", h)
            ds = E.distribution(d, {0.10: "q10", 0.90: "q90"}, h, by=["vol_dec", "liq", "year"])
            res[m][h] = {"point": pt, "dist": ds}
            LOSS.mkdir(parents=True, exist_ok=True)
            E.daily_loss(d, "se_xs", "f").write_parquet(LOSS / f"legacy_{m}_{h}_se_xs.parquet")
            E.daily_loss(d, "pinball", {0.10: "q10", 0.90: "q90"}).write_parquet(LOSS / f"legacy_{m}_{h}_pinball1090.parquet")
            E.register({"stage": "legacy", "market": m, "h": h, "variant": "isotonic+quintile-conformal", "final": final, **{k: v for k, v in pt.items()},
                        "cov80": ds.get("cov80"), "pinball_10": ds.get("pinball_10"), "pinball_90": ds.get("pinball_90")})
            vd = " ".join(f"{v['cov80']:.0%}" for v in ds.get("cov80_by_vol_dec", {}).values())
            print(f"{m.upper()} h={h:<3} {fmt(pt)} | cov80 {ds['cov80']:.1%} w {ds['width80']:.1%} pin10/90 {ds['pinball_10']:.4f}/{ds['pinball_90']:.4f} "
                  f"| cov80 by vol decile {vd} ({time.time() - t0:.0f}s)", flush=True)
    save("legacy" + ("_final" if final else ""), res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["legacy"])
    ap.add_argument("--final", action="store_true", help="open the 2025+ holdout (run once, after the design is frozen)")
    a = ap.parse_args()
    {"legacy": legacy}[a.stage](a.final)
