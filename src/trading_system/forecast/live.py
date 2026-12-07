"""Today's term structure of forecasts, 1 session → 2 years, per stock (docs/RESEARCH_FORECAST.md).

    data/gold/forecast/term_{market}.parquet   one row per (ticker, horizon) for the latest session
    data/gold/forecast/term_{market}.json      what was used per horizon and how it scored on the development window

Built with the same walk-forward functions that were evaluated (pipeline.py, model.py): the scale model, location
slopes and range shape that apply to the latest session are the ones the walk-forward would have used that day.
Units: ``m``/``q*`` are excess log returns; ``*_simple`` are total simple returns (risk-free accrual added back at
today's rate), the numbers a person reads.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from . import data as D
from . import model as M
from . import pipeline as PL

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "data/gold/forecast"
LABEL = {1: "1D", 5: "1W", 21: "1M", 63: "3M", 126: "6M", 252: "1Y", 504: "2Y"}
ZC = ("05", "10", "25", "50", "75", "90", "95")
LEGACY_COMPS = {"iso", "score", "score_z", "grinold"}

# Location components per market and horizon, chosen on the development window by the rule fixed in
# docs/RESEARCH_FORECAST.md §6 (amendment 2026-12-06); `ops/research/forecast_v3_2026_12.py select` →
# reports/alpha/forecast_selection.json. (stage key in reports/alpha/forecast_v3.json, variant, comps, fixed coefs).
# An empty component list = no stock-specific view: drift + Jensen drag only. 126/252/504: no variant passed the
# monitored marks (the India slow composite failed in 2019H2–2024), so none serves a view. build() still supports
# the slow composite ("g_slow") for when one does.
_BASE = ("stage2b", "drift+drag|vol_dec", [], None)
_ISO = ("stage2b", "iso_fixed|vol_dec", ["iso"], {"iso": 1.0})          # today's forecast as is, new scale and ranges
CHOICE: dict[str, dict[int, tuple[str, str, list[str], dict | None]]] = {
    "in": {1: ("stage3", "ml_gbm|vol_dec", ["g_gbm"], None), 5: _ISO, 21: _ISO, 63: _ISO, 126: _BASE, 252: _BASE, 504: _BASE},
    "us": {1: ("stage3", "ml_blend|vol_dec", ["g_blend"], None), 5: _BASE, 21: _BASE, 63: _BASE, 126: _BASE, 252: _BASE, 504: _BASE}}


def evidence(market: str) -> dict:
    """The chosen variant's development-window record per horizon (empty if the results file is missing)."""
    f = REPO / "reports/alpha/forecast_v3.json"
    res = json.loads(f.read_text()) if f.exists() else {}
    out = {}
    for h, (stage, variant, comps, _) in CHOICE[market].items():
        o = res.get(stage, {}).get(market, {}).get(str(h), {}).get("variants", {}).get(variant, {})
        pt, ds = o.get("point_m", {}), o.get("dist", {})
        out[str(h)] = {"label": LABEL[h], "stock_specific_view": bool(comps), "components": comps, "variant": f"{stage}:{variant}",
                       "dev_r2_xs": pt.get("r2_xs"), "dev_rank_ic": pt.get("rank_ic"), "dev_slope": pt.get("slope"),
                       "dev_cov50": ds.get("cov50"), "dev_cov80": ds.get("cov80"), "dev_cov90": ds.get("cov90"),
                       "dev_qlike": res.get(stage, {}).get(market, {}).get(str(h), {}).get("qlike"),
                       "dev_qlike_naive": res.get(stage, {}).get(market, {}).get(str(h), {}).get("qlike_naive")}
    return out


def build(market: str, cache: bool = False, log=print) -> pl.DataFrame:
    """Rebuild the panel (unless ``cache``), run every horizon's walk-forward and keep the latest session."""
    t0 = time.time()
    dates, _, u = PL.market_frame(market, cache=cache)
    asof = dates[-1]
    rate = u.filter(pl.col("date") == asof)["rate"].drop_nulls()
    rate = float(rate[0]) if len(rate) else 0.0
    rows = []
    for h in D.HORIZONS:
        stage, variant, comps, fixed = CHOICE[market][h]
        d = PL.base_frame(u, h)
        if LEGACY_COMPS & set(comps):
            d = PL.legacy_columns(d, market, h, dates)
        if any(c.startswith("g_") for c in comps):
            from . import alpha as A
            d = d.join(A.predictions(d, market, h, dates, log=log), on=["date", "ticker"], how="left").with_columns(
                *[(pl.col(f"ml_{k}") * pl.col("sig")).alias(f"g_{k}") for k in ("gbm", "ridge", "blend")])
        if "g_slow" in comps:
            sl, _ = PL.slow_signals(market, h)
            d = d.join(sl.select("date", "ticker", "slow"), on=["date", "ticker"], how="left").with_columns(
                g_slow=pl.col("slow") * pl.col("sig"))
        if comps:
            loc = M.location_walkforward(d.filter(pl.all_horizontal(pl.col(c).is_not_null() for c in comps)), comps, h,
                                         offset="base", fixed=fixed)
            d = d.join(loc.select("date", "ticker", "alpha"), on=["date", "ticker"], how="left")
        else:
            d = d.with_columns(alpha=pl.lit(0.0))
        d = d.with_columns(m=pl.col("base") + pl.col("alpha").fill_null(0.0))
        d = d.with_columns(z=(pl.col("r") - pl.col("m")) / pl.col("sig"))
        zq = M.shape_walkforward(d, h, group="vol_dec", window=None if h >= 126 else 756, start_di=len(dates) - 1,
                                 centre=True)   # RESEARCH_FORECAST §7: the shape carries dispersion, not a second location
        t = d.filter(pl.col("date") == asof).join(zq, on=["date", "ticker"], how="inner")
        rf_h = float(np.log1p(rate) * h / 252)
        t = t.with_columns(*[(pl.col("m") + pl.col("sig") * pl.col(f"z_{c}")).alias(f"q{c}") for c in ZC])
        t = t.with_columns(
            h=pl.lit(h, pl.Int16), label=pl.lit(LABEL[h]), rf_h=pl.lit(rf_h),
            alpha=pl.col("alpha").fill_null(0.0),
            exp_simple=(pl.col("m") + rf_h + 0.5 * pl.col("var_h")).exp() - 1,
            **{f"q{c}_simple": (pl.col(f"q{c}") + rf_h).exp() - 1 for c in ZC})
        t = t.with_columns(ir=pl.when(pl.col("sig") > 0).then(pl.col("alpha") / pl.col("sig")).otherwise(0.0))
        t = t.with_columns(ir_rank=pl.col("ir").rank("ordinal", descending=True).over("h").cast(pl.Int32))
        rows.append(t.select("date", "ticker", "h", "label", "liq_rank", "vol_dec", "sig", "var_h", "base", "alpha", "m", "rf_h",
                             *[f"q{c}" for c in ZC], "exp_simple", *[f"q{c}_simple" for c in ZC], "ir", "ir_rank"))
        log(f"  {market} {LABEL[h]}: {t.height} names ({time.time() - t0:.0f}s)")
    return pl.concat(rows).sort(["h", "ir_rank"])


def write(market: str, cache: bool = False, log=print) -> Path:
    df = build(market, cache=cache, log=log)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"term_{market}.parquet"
    tmp = path.with_suffix(".tmp")
    df.write_parquet(tmp)
    tmp.replace(path)
    meta = {"market": market, "as_of": str(df["date"].max()), "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "horizons": evidence(market),
            "units": "m/q*: excess log return; *_simple: total simple return incl. risk-free at today's rate",
            "method": "docs/RESEARCH_FORECAST.md"}
    (OUT / f"term_{market}.json").write_text(json.dumps(meta, indent=1, default=str))
    return path


def load(market: str) -> tuple[pl.DataFrame, dict] | None:
    p = OUT / f"term_{market}.parquet"
    if not p.exists():
        return None
    j = OUT / f"term_{market}.json"
    return pl.read_parquet(p), (json.loads(j.read_text()) if j.exists() else {})
