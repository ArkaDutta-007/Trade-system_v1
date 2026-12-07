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
from trading_system.forecast.pipeline import add_context, market_frame, universe, with_rf_h  # noqa: E402
from trading_system.forecast import pipeline as PL  # noqa: E402


def save(stage: str, res: dict) -> None:
    """Merge one stage's results into OUT under a lock (stages may run side by side)."""
    import fcntl
    with open(OUT.with_suffix(".lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        allr = json.loads(OUT.read_text()) if OUT.exists() else {}
        allr[stage] = res
        tmp = OUT.with_suffix(".tmp")
        tmp.write_text(json.dumps(allr, indent=1, default=str))
        tmp.replace(OUT)


def fmt(m: dict) -> str:
    def g(k: str, f: str = "{:+.4f}") -> str:
        return f.format(m[k]) if k in m and m[k] == m[k] else "–"

    return (f"R²0 {g('r2_zero')} R²xs {g('r2_xs')} (CW t {g('cw_xs_t', '{:.1f}')}) IC {g('rank_ic', '{:+.3f}')} "
            f"(t {g('rank_ic_t', '{:.1f}')}, non-overlap t {g('rank_ic_nonoverlap_t', '{:.1f}')}) slope {g('slope', '{:.2f}')}")


def legacy(final: bool) -> None:
    res = {}
    for m in ("in", "us"):
        p = D.panel(m)
        dates = sorted(p["date"].unique().to_list())
        p = add_context(p, m)
        p = with_rf_h(universe(p, m), (5, 21, 63))
        bucket = pl.when(pl.col("liq_rank") <= 100).then(pl.lit("1_top100")).when(pl.col("liq_rank") <= 250).then(pl.lit("2_101-250")).otherwise(pl.lit("3_rest"))
        res[m] = {}
        for h in (5, 21, 63):
            t0 = time.time()
            lf = LG.forecasts(m, h, dates)
            d = E.window(p.select("date", "ticker", "liq_rank", "vol_dec", pl.col(f"y_{h}").alias("r"), pl.col(f"rf_{h}").alias("rf_h"))
                         .join(lf, on=["date", "ticker"], how="inner"), final, h=h, dates=dates)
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


LOC = {"score": ["score"], "score_z": ["score_z"], "grinold": ["grinold"], "iso": ["iso"]}
ZC = ("05", "10", "25", "50", "75", "90", "95")


def horizon_frame(m: str, u: pl.DataFrame, h: int, dates: list, final: bool, legacy_comps: bool = True, logols: bool = True):
    """pipeline.base_frame (+ today's system as components for 5/21/63) and the QLIKE table: QLIKE fit vs the
    first stage-2 log-OLS fit vs a naive EWMA."""
    from trading_system.forecast import model as M
    d = PL.base_frame(u, h)
    if logols:
        sc_old = M.scale_walkforward(u, h, method="logols").rename({"var_h": "var_old"})
        d = d.join(sc_old, on=["date", "ticker"], how="left")
    else:
        d = d.with_columns(var_old=pl.col("var_h"))
    if legacy_comps and h in (5, 21, 63):
        d = PL.legacy_columns(d, m, h, dates)
    ev0 = E.window(d.drop_nulls(["r", "var_h"]), final, h=h, dates=dates)
    q = {"qlike": M.qlike(ev0["rv"].to_numpy(), ev0["var_h"].to_numpy()),
         "qlike_logols": M.qlike(ev0.drop_nulls("var_old")["rv"].to_numpy(), ev0.drop_nulls("var_old")["var_old"].to_numpy()),
         "qlike_naive": M.qlike(ev0["rv"].to_numpy(), ev0["naive"].to_numpy())}
    return d, q


def eval_variant(m: str, h: int, d: pl.DataFrame, comps: list[str], group: str, dates: list, final: bool,
                 tag: str, name: str, extra: dict | None = None, frame: bool = False, fixed: dict | None = None,
                 only_holdout: bool = False):
    """Location (base + calibrated comps) → standardised-residual shape by ``group`` → metrics, losses, DM vs legacy,
    trial registry, one printed line."""
    from trading_system.forecast import model as M
    if comps:
        loc = M.location_walkforward(d.filter(pl.all_horizontal(pl.col(c).is_not_null() for c in comps)), comps, h, offset="base", fixed=fixed)
        dd = d.join(loc, on=["date", "ticker"], how="left")
    else:
        dd = d.with_columns(alpha=pl.lit(0.0))
    dd = dd.with_columns(m=pl.col("base") + pl.col("alpha").fill_null(0.0))
    dd = dd.with_columns(z=(pl.col("r") - pl.col("m")) / pl.col("sig"))
    zq = M.shape_walkforward(dd, h, group=group, window=None if h >= 126 else 756)
    dd = dd.join(zq, on=["date", "ticker"], how="left").with_columns(
        *[(pl.col("m") + pl.col("sig") * pl.col(f"z_{c}")).alias(f"q_{c}") for c in ZC])
    ev = E.window(dd.drop_nulls(["r", "q_50"]), final, h=h, dates=dates).with_columns(
        liq=pl.col("liq_b"), year=pl.col("date").dt.year(), alpha=pl.col("alpha").fill_null(0.0))
    if only_holdout:     # forecasts dated in the holdout whose whole h-session window has elapsed by the last session
        ev = ev.filter((pl.col("date") >= E.HOLDOUT) & (pl.col("date") <= dates[len(dates) - 1 - h]))
        if ev.height == 0:
            return None
    qc = {t: f"q_{c}" for t, c in zip(M.TAUS, ZC)}
    o = {"point_m": E.point(ev, "m", h), "dist": E.distribution(ev, qc, h, by=["vol_dec", "liq", "year"]),
         "coefs": {c: float(ev[f"coef_{c}"].mean()) for c in comps if f"coef_{c}" in ev.columns}}
    key = f"{tag}_{name.replace('+', '_').replace('|', '_')}_{m}_{h}"
    LOSS.mkdir(parents=True, exist_ok=True)
    E.daily_loss(ev, "se_xs", "m").write_parquet(LOSS / f"{key}_se_xs.parquet")
    E.daily_loss(ev, "pinball", {0.10: "q_10", 0.90: "q_90"}).write_parquet(LOSS / f"{key}_pinball1090.parquet")
    E.daily_loss(ev, "pinball", qc).write_parquet(LOSS / f"{key}_pinball7.parquet")
    if "iso" in ev.columns and "leg_q10" in ev.columns:
        # today's forecasts, scored on exactly the same rows (stock-days both systems cover)
        c = ev.drop_nulls(["iso", "leg_q10", "leg_q90"])
        o["n_common"] = c.height
        o["point_legacy_common"] = E.point(c, "iso", h)
        o["point_common"] = E.point(c, "m", h)
        for nm, kind, a, b in (("dm_point_vs_legacy", "se_xs", "m", "iso"),
                               ("dm_band_vs_legacy", "pinball", {0.10: "q_10", 0.90: "q_90"}, {0.10: "leg_q10", 0.90: "leg_q90"})):
            o[nm] = E.dm(E.daily_loss(c, kind, a), E.daily_loss(c, kind, b), h)
    o["loss_key"] = key
    ds = o["dist"]
    E.register({"stage": tag, "market": m, "h": h, "variant": name, "final": final, **o["point_m"],
                **{k: ds.get(k) for k in ("crps", "cov50", "cov80", "cov90", "width80")}, **(extra or {})})
    vd = " ".join(f"{x['cov80']:.0%}" for x in ds.get("cov80_by_vol_dec", {}).values())
    dmp, dmb = o.get("dm_point_vs_legacy"), o.get("dm_band_vs_legacy")
    vs = (f"\n   {'':<24} same rows as legacy: R²xs {o['point_common']['r2_xs']:+.4f} vs {o['point_legacy_common']['r2_xs']:+.4f} · "
          f"point DM {dmp['dm']:+.2f} (p {dmp['p_a_better']:.3f}) · band DM {dmb['dm']:+.2f} (p {dmb['p_a_better']:.3f}, {dmb.get('rel', 0):+.1%})"
          if dmp else "")
    cf = {k: round(x, 3) for k, x in o["coefs"].items()}
    print(f"   {name:<24} {fmt(o['point_m'])} {cf or ''}\n"
          f"   {'':<24} cov {ds['cov50']:.1%}/{ds['cov80']:.1%}/{ds['cov90']:.1%} CRPS {ds['crps']:.4f} | vol dec {vd}{vs}", flush=True)
    return (o, ev) if frame else o


def stage2(final: bool, markets=("in", "us"), hs=D.HORIZONS, tag: str = "stage2b") -> None:
    """Scale (pooled QLIKE volatility model) → location (drift + Jensen drag + calibrated stock-specific term) →
    shape (empirical standardised quantiles by volatility decile). Location variants for 5/21/63 are evaluated side
    by side; the choice rule is fixed before looking: lowest dev-window cross-sectional squared error among variants
    whose calibration slope is within 0.75–1.25 (docs/RESEARCH_FORECAST.md §6, amendment 2026-12-06)."""
    res = json.loads(OUT.read_text()).get(tag, {}) if OUT.exists() else {}
    for m in markets:
        t_m = time.time()
        dates, p, u = market_frame(m)
        res.setdefault(m, {})
        for h in hs:
            t0 = time.time()
            d, q = horizon_frame(m, u, h, dates, final)
            out = {**q, "variants": {}}
            print(f"{m.upper()} h={h:<3} QLIKE {q['qlike']:.3f} (log-OLS {q['qlike_logols']:.3f}, naive EWMA {q['qlike_naive']:.3f})", flush=True)
            variants = {"drift+drag": []} | (LOC if h in (5, 21, 63) else {})
            for group, v in [("vol_dec", v) for v in variants] + [("vol_terc", "drift+drag")]:
                out["variants"][f"{v}|{group}"] = eval_variant(m, h, d, variants[v], group, dates, final, tag, f"{v}|{group}", {"qlike": q["qlike"]})
            if h in (5, 21, 63):      # today's point forecast as is (coefficient 1) with the new ranges
                out["variants"]["iso_fixed|vol_dec"] = eval_variant(m, h, d, ["iso"], "vol_dec", dates, final, tag, "iso_fixed|vol_dec",
                                                                    {"qlike": q["qlike"]}, fixed={"iso": 1.0})
            res[m][h] = out
            save(tag + ("_final" if final else ""), res)
            print(f"   ({time.time() - t0:.0f}s)", flush=True)
        print(f"{m} done in {(time.time() - t_m) / 60:.1f} min", flush=True)


def stage3(final: bool, markets=("in", "us"), hs=(1, 5, 21, 63), tag: str = "stage3", refresh: bool = False) -> None:
    """New stock-specific models (forecast/alpha.py): vol-scaled market-relative label, XGBoost seeds + ridge, recency
    weights, a 1-session model. Each prediction z enters the location as z·σ̂ with a walk-forward Fama–MacBeth slope.
    Predictions are cached in data/gold/forecast/ml_{market}_{h}.parquet (``--refresh`` retrains)."""
    import bisect
    from datetime import date as _date
    from trading_system.forecast import alpha as A
    res = json.loads(OUT.read_text()).get(tag, {}) if OUT.exists() else {}
    for m in markets:
        t_m = time.time()
        dates, p, u = market_frame(m)
        feats_df = A.load_features(m)
        feats = [c for c in feats_df.columns if c not in ("date", "ticker")]
        start_di = max(756, bisect.bisect_left(dates, _date(2008, 1, 2)))
        res.setdefault(m, {})
        for h in hs:
            t0 = time.time()
            d, q = horizon_frame(m, u, h, dates, final, logols=False)
            cache = REPO / f"data/gold/forecast/ml_{m}_{h}.parquet"
            if refresh or not cache.exists():
                x = d.select("date", "ticker", "di", "r", "sig").with_columns(lab=A.label(d, h)) \
                     .join(feats_df, on=["date", "ticker"], how="inner")
                print(f"{m.upper()} h={h}: training on {x.height:,} rows, {len(feats)} features, refits from {dates[start_di]}", flush=True)
                ml = A.blend(A.walkforward(x, feats, h, start_di))
                ml.write_parquet(cache)
            ml = pl.read_parquet(cache)
            d = d.join(ml, on=["date", "ticker"], how="left").with_columns(
                *[(pl.col(f"ml_{k}") * pl.col("sig")).alias(f"g_{k}") for k in ("gbm", "ridge", "blend")])
            variants = {"ml_gbm": ["g_gbm"], "ml_ridge": ["g_ridge"], "ml_blend": ["g_blend"]}
            if h in (5, 21, 63):
                variants["ml_blend+legacy"] = ["g_blend", "grinold"]
            out = {**q, "variants": {}}
            print(f"{m.upper()} h={h:<3} (stage 3)", flush=True)
            for v, comps in variants.items():
                out["variants"][f"{v}|vol_dec"] = eval_variant(m, h, d, comps, "vol_dec", dates, final, tag, f"{v}|vol_dec")
            res[m][h] = out
            save(tag + ("_final" if final else ""), res)
            print(f"   ({time.time() - t0:.0f}s)", flush=True)
        print(f"{m} done in {(time.time() - t_m) / 60:.1f} min", flush=True)


SLOW, slow_signals = PL.SLOW, PL.slow_signals      # moved into forecast/pipeline.py (same code), 2026-12-06


def stage5(final: bool, markets=("in", "us"), hs=(126, 252, 504), tag: str = "stage5") -> None:
    """Long horizons: drift + drag, plus slow signals as an equal-weight composite (one walk-forward slope) or as
    separate components (slopes floored at 0). Monitored pass marks: R²xs > 0 and slope > 0 in both halves of the
    development window; for 504, the 252→504 segment alone has a positive rank IC."""
    from datetime import date as _date
    res = json.loads(OUT.read_text()).get(tag, {}) if OUT.exists() else {}
    for m in markets:
        dates, p, u = market_frame(m)
        res.setdefault(m, {})
        for h in hs:
            t0 = time.time()
            d, q = horizon_frame(m, u, h, dates, final)
            sl, cols = slow_signals(m, h)
            d = d.join(sl, on=["date", "ticker"], how="left").with_columns(
                g_slow=pl.col("slow") * pl.col("sig"), *[(pl.col(c) * pl.col("sig")).alias(f"g{c}") for c in cols])
            if h == 504:
                d = d.join(u.select("date", "ticker", "s_252_504"), on=["date", "ticker"], how="left")
            print(f"{m.upper()} h={h:<3} (stage 5) QLIKE {q['qlike']:.3f} vs naive {q['qlike_naive']:.3f}", flush=True)
            out = {**q, "variants": {}}
            for v, comps in (("drift+drag", []), ("slow_composite", ["g_slow"]), ("slow_multi", [f"g{c}" for c in cols])):
                o, ev = eval_variant(m, h, d, comps, "vol_dec", dates, final, tag, f"{v}|vol_dec", frame=True)
                mid = _date(2019, 7, 1)
                o["halves"] = {k: E.point(x, "m", h) for k, x in (("2014-2019H1", ev.filter(pl.col("date") < mid)),
                                                                   ("2019H2-2024", ev.filter(pl.col("date") >= mid)))}
                if h == 504 and "s_252_504" in ev.columns:
                    o["year2_segment"] = E.point(ev.with_columns(r=pl.col("s_252_504")), "m", 252)
                hv = " · ".join(f"{k}: R²xs {x.get('r2_xs', float('nan')):+.4f} slope {x.get('slope', float('nan')):.2f}" for k, x in o["halves"].items())
                y2 = f" · year-2 segment IC {o['year2_segment'].get('rank_ic', float('nan')):+.3f}" if "year2_segment" in o else ""
                print(f"   {'':<24} halves: {hv}{y2}", flush=True)
                out["variants"][f"{v}|vol_dec"] = o
            res[m][h] = out
            save(tag + ("_final" if final else ""), res)
            print(f"   ({time.time() - t0:.0f}s)", flush=True)


def isofixed(final: bool, markets=("in", "us"), hs=(5, 21, 63), tag: str = "stage2b") -> None:
    """Today's point forecast unchanged (coefficient 1) with the new scale and ranges — merged into stage2b."""
    res = json.loads(OUT.read_text()).get(tag + ("_final" if final else ""), {}) if OUT.exists() else {}
    for m in markets:
        dates, p, u = market_frame(m)
        for h in hs:
            d, q = horizon_frame(m, u, h, dates, final)
            print(f"{m.upper()} h={h:<3}", flush=True)
            o = eval_variant(m, h, d, ["iso"], "vol_dec", dates, final, tag, "iso_fixed|vol_dec", {"qlike": q["qlike"]}, fixed={"iso": 1.0})
            res.setdefault(m, {}).setdefault(str(h), {**q, "variants": {}})["variants"]["iso_fixed|vol_dec"] = o
            save(tag + ("_final" if final else ""), res)


def holdout(markets=("in", "us")) -> None:
    """The one-time holdout (docs §5 step 6): forecasts dated 2025-01-01 onward whose outcome has matured. Per
    market and horizon: the served choice (forecast/live.py CHOICE), drift + drag, and — at 5/21/63 — today's
    forecasts on the same stock-days (DM tests inside eval_variant). Models, slopes and ranges are the same
    walk-forward as in development. Refuses to run twice. Loss files get their own "holdout" keys."""
    from trading_system.forecast import live as FL
    from trading_system.forecast import model as M
    allr = json.loads(OUT.read_text()) if OUT.exists() else {}
    if allr.get("holdout", {}).get("complete"):
        raise SystemExit("the holdout has already been run (reports/alpha/forecast_v3.json → holdout); it runs once")
    # attempt 1 (2026-12-06) stopped at IN h=504 (ZeroDivisionError) after printing IN 1–252. Attempt 2 completed
    # but scored rows of names that stopped trading, whose targets exist before their h-session window has elapsed
    # (data.targets scores a dead name at its last price), so long windows held only such names; kept as
    # "holdout_attempt2". Attempt 3 scores only forecasts whose whole window has elapsed. Same models and fits.
    res = {"complete": False}
    for m in markets:
        dates, p, u = market_frame(m)
        res[m] = {}
        for h in D.HORIZONS:
            t0 = time.time()
            stage, variant, comps, fixed = FL.CHOICE[m][h]
            d, _ = horizon_frame(m, u, h, dates, True, logols=False)
            if any(c in ("g_gbm", "g_ridge", "g_blend") for c in comps):
                ml = pl.read_parquet(REPO / f"data/gold/forecast/ml_{m}_{h}.parquet")
                d = d.join(ml, on=["date", "ticker"], how="left").with_columns(
                    *[(pl.col(f"ml_{k}") * pl.col("sig")).alias(f"g_{k}") for k in ("gbm", "ridge", "blend")])
            if "g_slow" in comps:
                sl, _ = PL.slow_signals(m, h)
                d = d.join(sl.select("date", "ticker", "slow"), on=["date", "ticker"], how="left").with_columns(
                    g_slow=pl.col("slow") * pl.col("sig"))
            ho = d.filter((pl.col("date") >= E.HOLDOUT) & (pl.col("date") <= dates[max(len(dates) - 1 - h, 0)])).drop_nulls(["r", "var_h"])
            out = {"served": f"{stage}:{variant}", "n_dates": ho["date"].n_unique(),
                   "qlike": M.qlike(ho["rv"].to_numpy(), ho["var_h"].to_numpy()) if ho.height else None,
                   "qlike_naive": M.qlike(ho["rv"].to_numpy(), ho["naive"].to_numpy()) if ho.height else None, "variants": {}}
            print(f"{m.upper()} h={h:<3} holdout: {out['n_dates']} forecast dates with matured outcomes", flush=True)
            runs = {variant: (comps, fixed)} | ({"drift+drag|vol_dec": ([], None)} if comps else {})
            for v, (cc, fx) in runs.items():
                try:
                    o = eval_variant(m, h, d, cc, "vol_dec", dates, True, "holdout", v, fixed=fx, only_holdout=True)
                except ZeroDivisionError:
                    o = {"too_few_outcomes": True}
                    print(f"   {v}: too few matured outcomes to score", flush=True)
                if o is not None:
                    out["variants"][v] = o
            res[m][str(h)] = out
            save("holdout", res)
            print(f"   ({time.time() - t0:.0f}s)", flush=True)
    res["complete"] = True
    save("holdout", res)


def select(final: bool = False) -> None:
    """Choose each horizon's location by the rule fixed before the corrected runs (docs §6 amendment 2026-12-06):
    among variants with realised slope 0.75–1.25, plus today's forecast unchanged (iso_fixed), the lowest
    cross-sectional squared error; served only if its Clark–West t > 1.645, else drift + drag. For 126/252/504 only variants passing the monitored
    marks in both markets are candidates (amendment item 5). Then the selection
    statistics: model confidence set, PBO (CSCV), deflated Sharpe vs drift + drag, Holm across 5/21/63."""
    from trading_system.forecast import selection as S
    res = json.loads(OUT.read_text())
    reg = [json.loads(x) for x in (REPO / "reports/alpha/forecast_trials.jsonl").read_text().splitlines() if x.strip()]

    def monitored(o: dict, h: int) -> bool:
        """§4 monitored marks for 126/252/504: R²xs > 0 and slope > 0 overall and in both halves of the window;
        at 504 the year-2 segment alone has a positive rank IC."""
        p, hv = o["point_m"], o.get("halves", {})
        ok = p.get("r2_xs", -1) > 0 and p.get("slope", -1) > 0 and len(hv) == 2 and all(
            x.get("r2_xs", -1) > 0 and x.get("slope", -1) > 0 for x in hv.values())
        return ok and (h != 504 or o.get("year2_segment", {}).get("rank_ic", -1) > 0)

    # amendment item 5: for 126/252/504 a variant is served only if it passes the monitored marks in both markets
    long_pass = {h: set.intersection(*[{v for v, o in res.get("stage5", {}).get(m, {}).get(str(h), {}).get("variants", {}).items()
                                        if not v.startswith("drift+drag") and monitored(o, h)} for m in ("in", "us")])
                 for h in (126, 252, 504)}
    out = {}
    for m in ("in", "us"):
        out[m] = {}
        for h in D.HORIZONS:
            cand = {}
            for stage in ("stage2b", "stage3", "stage5"):
                for v, o in res.get(stage, {}).get(m, {}).get(str(h), {}).get("variants", {}).items():
                    if v.endswith("|vol_dec"):
                        cand[f"{stage}:{v}"] = o
            if not cand:
                continue
            base_key = next((k for k in cand if k.endswith("drift+drag|vol_dec")), None)
            ok = {k: o for k, o in cand.items() if k == base_key or "iso_fixed" in k
                  or 0.75 <= o["point_m"].get("slope", float("nan")) <= 1.25}
            if h >= 126:
                ok = {k: o for k, o in cand.items() if k == base_key or (k.startswith("stage5:") and k.split(":")[1] in long_pass[h])}
            best = min(ok, key=lambda k: 1 - ok[k]["point_m"]["r2_xs"])
            served = best if (best == base_key or ok[best]["point_m"].get("cw_xs_t", 0) > 1.645) else base_key
            losses = {k: pl.read_parquet(LOSS / f"{o['loss_key']}_se_xs.parquet") for k, o in cand.items() if "loss_key" in o}
            names = list(losses)
            dates, L = S.aligned(losses)
            rec = {"chosen_by_rule": best, "served": served, "n_candidates": len(cand),
                   "candidates": {k: {"r2_xs": o["point_m"]["r2_xs"], "slope": o["point_m"].get("slope"), "cw_t": o["point_m"].get("cw_xs_t"),
                                      "ic": o["point_m"].get("rank_ic"), "cov80": o["dist"].get("cov80"),
                                      "dm_vs_legacy_p": o.get("dm_point_vs_legacy", {}).get("p_a_better")} for k, o in cand.items()}}
            if len(names) >= 2:
                rec["mcs"] = S.mcs(L, names, h)
                if base_key in names:
                    bi = names.index(base_key)
                    perf = L[:, [bi]] - L                                   # error reduction vs drift + drag
                    others = [i for i in range(len(names)) if i != bi]
                    if len(others) >= 2:
                        rec["pbo"] = S.pbo(perf[:, others])
                    tried = {(x.get("stage"), x.get("variant")) for x in reg if x.get("market") == m and str(x.get("h")) == str(h)}
                    srs = perf[:, others].mean(0) / (perf[:, others].std(0) + 1e-18)
                    if served != base_key and served in names:
                        rec["dsr"] = S.deflated_sharpe(perf[:, names.index(served)], n_trials=len(tried), sr_var=float(np.var(srs)), h=h)
            out[m][str(h)] = rec
        ps = {str(h): out[m][str(h)]["candidates"][out[m][str(h)]["served"]].get("dm_vs_legacy_p") for h in (5, 21, 63)
              if str(h) in out[m] and out[m][str(h)]["served"] in out[m][str(h)]["candidates"]}
        out[m]["holm_dm_vs_legacy"] = S.holm({k: v for k, v in ps.items() if v is not None})
    (REPO / "reports/alpha/forecast_selection.json").write_text(json.dumps(out, indent=1, default=str))
    for m, hs in out.items():
        print(f"== {m.upper()} ==  Holm-adjusted DM vs today's (served variant): {hs.get('holm_dm_vs_legacy')}")
        for h, rec in hs.items():
            if h == "holm_dm_vs_legacy":
                continue
            c = rec["candidates"][rec["served"]]
            extra = []
            if "mcs" in rec:
                extra.append(f"MCS(10%) keeps {len(rec['mcs']['superior_set'])}/{len(rec['candidates'])}: " + ", ".join(x.split(':')[1].split('|')[0] for x in rec['mcs']['superior_set']))
            if "pbo" in rec:
                extra.append(f"PBO {rec['pbo']['pbo']:.2f}")
            if "dsr" in rec:
                extra.append(f"DSR {rec['dsr']['dsr']:.2f} (N={rec['dsr']['n_trials']})")
            print(f"  h={h:<3} served {rec['served'].split(':')[1]:<28} R²xs {c['r2_xs']:+.4f} slope {c['slope'] if c['slope'] is None else round(c['slope'], 2)} "
                  f"CW t {c['cw_t'] if c['cw_t'] is None else round(c['cw_t'], 1)} cov80 {c['cov80']:.3f} | " + " · ".join(extra))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["legacy", "stage2", "stage3", "stage5", "isofixed", "select", "holdout"])
    ap.add_argument("--market", nargs="*", default=["in", "us"])
    ap.add_argument("--final", action="store_true", help="open the 2025+ holdout (run once, after the design is frozen)")
    ap.add_argument("--h", nargs="*", type=int, help="horizons (default: all for stage2, 1/5/21/63 for stage3)")
    ap.add_argument("--refresh", action="store_true", help="stage3: retrain the models even if cached")
    a = ap.parse_args()
    if a.stage == "legacy":
        legacy(a.final)
    elif a.stage == "stage2":
        stage2(a.final, tuple(a.market), tuple(a.h) if a.h else D.HORIZONS)
    elif a.stage == "select":
        select(a.final)
    elif a.stage == "holdout":
        holdout(tuple(a.market))
    elif a.stage == "isofixed":
        isofixed(a.final, tuple(a.market))
    elif a.stage == "stage3":
        stage3(a.final, tuple(a.market), tuple(a.h) if a.h else (1, 5, 21, 63), refresh=a.refresh)
    else:
        stage5(a.final, tuple(a.market), tuple(a.h) if a.h else (126, 252, 504))
