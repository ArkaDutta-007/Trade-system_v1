#!/usr/bin/env python3
"""The three parallel tracks (RESEARCH_INDIA §7, pre-registered 2026-12-04, commit 66d64d7).

Runs every candidate on the honest point-in-time panel, picks each track's live strategy by the pre-set rule
(best Sharpe over 2011-01-03 → 2018-12-31; within 0.05 the lower turnover; a short-term candidate must also have
beaten the Nifty 500 in that half), reports the choice's 2019 → today result as out-of-sample evidence, and
builds the combined book (equal thirds, rebalanced to thirds each month).
Results → reports/alpha/india_tracks.json (its "chosen" block drives the live track books).
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from trading_system.alpha import india as I  # noqa: E402
from trading_system.alpha import sim  # noqa: E402
from trading_system.config import get_config  # noqa: E402

SPLIT = date(2018, 12, 31)


def half(r: np.ndarray, b: np.ndarray, dates: list, first: bool) -> dict:
    m = np.array([(d <= SPLIT) == first for d in dates])
    s = sim.stats(r[m])
    e = sim.excess_ci(r[m], b[m], n_boot=200)
    return {"cagr": s["cagr"], "sharpe": s["sharpe"], "maxdd": s["maxdd"], "nifty500": sim.stats(b[m])["cagr"], "vs_nifty500": e}


def combo(rs: list[np.ndarray], dates: list) -> np.ndarray:
    """Equal thirds, drifting with each sleeve's returns, reset to thirds on the first session of each month."""
    w = np.full(len(rs), 1 / len(rs))
    out = np.zeros(len(dates))
    for t in range(len(dates)):
        if t and dates[t].month != dates[t - 1].month:
            w = np.full(len(rs), 1 / len(rs))
        g = np.array([r[t] for r in rs])
        out[t] = float(w @ g)
        w = w * (1 + g) / (1 + out[t])
    return out


def main():
    t0 = time.time()
    cfg = get_config(str(REPO / "configs/default.yaml"))
    pw = I.load_panel(cfg)
    mk = I.market(cfg, pw)
    wf = pl.read_parquet(I.root(cfg) / f"wf_{I.live_model(cfg)}.parquet")
    bm = pl.read_parquet(I.store(cfg).bronze / "benchmarks.parquet").filter(pl.col("ticker") == "^CRSLDX")
    res = {"run": str(date.today()), "preregistered": "docs/RESEARCH_INDIA.md §7 (commit 66d64d7)", "split": str(SPLIT), "candidates": {}}
    series, dates, b500 = {}, None, None
    for code, (track, desc) in I.CANDIDATES.items():
        sc, scfg, uni = I.candidate(cfg, code, pw, wf)
        elig = None if uni == "top200" else I.universe_rows(pw, uni)
        r = sim.backtest(mk, sc, elig, scfg)
        if dates is None:
            dates = r["dates"]
            b500 = sim.benchmark_returns(mk, bm, dates)
        ret = r["returns"][-len(dates):]
        series[code] = ret
        s = sim.stats(ret, dates)
        res["candidates"][code] = {"track": track, "description": desc, "full": {**{k: s[k] for k in ("cagr", "sharpe", "maxdd", "vol")},
                                   "vs_nifty500": sim.excess_ci(ret, b500, n_boot=300)},
                                   "first_half": half(ret, b500, dates, True), "second_half": half(ret, b500, dates, False),
                                   "turnover_per_year": r["turnover_per_year"], "by_start_day": r["by_start_day"], "by_year": s["by_year"]}
        c = res["candidates"][code]
        print(f"{code} {track:<5} {desc:<44} full {c['full']['cagr']:+6.1%} Sh {c['full']['sharpe']:.2f} DD {c['full']['maxdd']:+6.1%} | "
              f"2011-18 Sh {c['first_half']['sharpe']:.2f} ({c['first_half']['cagr']:+.1%} vs {c['first_half']['nifty500']:+.1%}) | "
              f"2019-26 {c['second_half']['cagr']:+.1%} vs {c['second_half']['nifty500']:+.1%} | turn {c['turnover_per_year']:.1f}", flush=True)
    # the pre-registered choice
    chosen, why = {}, {}
    for track in ("long", "short", "mixed"):
        cands = [k for k, v in res["candidates"].items() if v["track"] == track]
        if track == "short":
            cands = [k for k in cands if res["candidates"][k]["first_half"]["vs_nifty500"]["excess"] > 0]
        if not cands:
            chosen[track], why[track] = None, "no candidate beat the Nifty 500 over 2011-2018: the track holds cash"
            continue
        best = max(cands, key=lambda k: res["candidates"][k]["first_half"]["sharpe"])
        close = [k for k in cands if res["candidates"][best]["first_half"]["sharpe"] - res["candidates"][k]["first_half"]["sharpe"] <= 0.05]
        pick = min(close, key=lambda k: res["candidates"][k]["turnover_per_year"])
        chosen[track] = pick
        why[track] = (f"highest 2011-2018 Sharpe ({res['candidates'][best]['first_half']['sharpe']:.2f}, {best})"
                      + (f"; {pick} within 0.05 with lower turnover" if pick != best else ""))
    res["chosen"], res["why"] = chosen, why
    live = [series[c] for c in chosen.values() if c]
    if live:
        cb = combo(live, dates)
        s = sim.stats(cb, dates)
        res["combined"] = {"sleeves": [c for c in chosen.values() if c], "full": {**{k: s[k] for k in ("cagr", "sharpe", "maxdd", "vol")},
                           "vs_nifty500": sim.excess_ci(cb, b500, n_boot=300)}, "first_half": half(cb, b500, dates, True),
                           "second_half": half(cb, b500, dates, False), "by_year": s["by_year"],
                           "correlation": {f"{a}-{b}": float(np.corrcoef(series[a], series[b])[0, 1]) for i, a in enumerate(chosen.values()) if a
                                           for b in list(chosen.values())[i + 1:] if b}}
    # NOT pre-registered: every one-per-track combination, so Arka can see what overriding the rule would have meant.
    # The 2019+ half is no longer out of sample for any combination chosen by looking at this table.
    res["post_hoc_combinations"] = {}
    by = {t: [k for k, v in res["candidates"].items() if v["track"] == t] for t in ("long", "short", "mixed")}
    shorts = [k for k in by["short"] if res["candidates"][k]["first_half"]["vs_nifty500"]["excess"] > 0] or [None]
    for lc in by["long"]:
        for scode in shorts:
            for mc in by["mixed"]:
                sl = [c for c in (lc, scode, mc) if c]
                cb = combo([series[c] for c in sl], dates)
                s_ = sim.stats(cb, dates)
                res["post_hoc_combinations"]["+".join(sl)] = {
                    "cagr": s_["cagr"], "sharpe": s_["sharpe"], "maxdd": s_["maxdd"], "second_half_cagr": half(cb, b500, dates, False)["cagr"],
                    "max_correlation": max(float(np.corrcoef(series[a], series[b])[0, 1]) for i, a in enumerate(sl) for b in sl[i + 1:])}
    res["correlation_all"] = {a: {b: round(float(np.corrcoef(series[a], series[b])[0, 1]), 2) for b in series} for a in series}
    sc = chosen.get("short")
    if sc:
        scs, scfg, uni = I.candidate(cfg, sc, pw, wf)
        res["short_cost_sensitivity"] = {}
        for c in (10, 15, 25, 40):
            r = sim.backtest(mk, scs, I.universe_rows(pw, uni), replace(scfg, cost_bps=c))
            res["short_cost_sensitivity"][c] = sim.stats(r["returns"][-len(dates):])["cagr"]
    bs = sim.stats(b500, dates)
    res["nifty500"] = {"full": {k: bs[k] for k in ("cagr", "sharpe", "maxdd")}, "by_year": bs["by_year"]}
    res["window"] = [str(dates[0]), str(dates[-1])]
    res["minutes"] = round((time.time() - t0) / 60, 1)
    (REPO / "reports" / "alpha" / "india_tracks.json").write_text(json.dumps(res, indent=1, default=str))
    print("\nchosen:", chosen, why, flush=True)
    for track, code in chosen.items():
        if code:
            c = res["candidates"][code]
            print(f"  {track:<5} {code}: 2019-2026 (out of sample for the choice) {c['second_half']['cagr']:+.1%}/yr vs Nifty 500 {c['second_half']['nifty500']:+.1%} "
                  f"· excess {c['second_half']['vs_nifty500']['excess']:+.1%} [{c['second_half']['vs_nifty500']['lo']:+.1%}, {c['second_half']['vs_nifty500']['hi']:+.1%}]")
    if "combined" in res:
        cbd = res["combined"]
        print(f"  combined thirds: full {cbd['full']['cagr']:+.1%} Sh {cbd['full']['sharpe']:.2f} DD {cbd['full']['maxdd']:+.1%} · 2019-2026 "
              f"{cbd['second_half']['cagr']:+.1%} · correlations {', '.join(f'{k} {v:.2f}' for k, v in cbd['correlation'].items())}")
    print("  post hoc (NOT pre-registered) — best combinations by Sharpe:")
    for k, v in sorted(res["post_hoc_combinations"].items(), key=lambda x: -x[1]["sharpe"])[:6]:
        print(f"    {k:<10} {v['cagr']:+.1%} Sh {v['sharpe']:.2f} DD {v['maxdd']:+.1%} · 2019-26 {v['second_half_cagr']:+.1%} · max corr {v['max_correlation']:.2f}")
    if sc:
        print("  short-term costs:", {k: f"{v:+.1%}" for k, v in res["short_cost_sensitivity"].items()})
    print(f"done in {res['minutes']} min")


if __name__ == "__main__":
    main()
