#!/usr/bin/env python3
"""Full backtest suite for the Indian strategies (RESEARCH_INDIA §6). Point-in-time NSE universe, failures included.

Every number comes from alpha/sim.py, the same simulator the API and the website use. Decisions are taken at a
session's close with that day's scores and earn from the next session. Costs are per side on turnover; returns
are price returns (no dividends), as is the Nifty 500 benchmark.

  A  every strategy in india.STRATEGIES at its default settings, with cash at 0 and with cash earning India's
     3-month rate (FRED INDIR3TIB01STM): CAGR, Sharpe (95% CI), drawdown and its dates, beta, up/down capture,
     excess vs the Nifty 500 (95% CI), sub-periods, calendar years, rolling 3-year excess
  B  sensitivity of the model, momentum-30 and blend books: costs, book size, rebalance frequency, universe,
     trend overlay, partial trading
  C  survivorship: the same strategies restricted to companies still trading today (what a survivor-only test sees)
  D  capacity: each rebalance's trades as a share of the name's 21-day median traded value, for ₹1 cr, ₹10 cr
     and ₹100 cr portfolios
  E  overfitting: probability of backtest overfitting across all A+B variants (CSCV) and the deflated Sharpe of
     the best one
  F  forward Monte Carlo: block bootstrap of each book's own daily returns → 1- and 3-year outcome distributions
     and the probability of beating the Nifty 500
Strategy scores are saved to data/gold/india/strategies/ (the API replays them). Results → reports/alpha/india_backtests.json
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
from trading_system.research.stats import bootstrap_ci, deflated_sharpe, pbo_cscv  # noqa: E402

PERIODS = {"2011-2015": (date(2011, 1, 1), date(2015, 12, 31)), "2016-2020": (date(2016, 1, 1), date(2020, 12, 31)),
           "2021-2026": (date(2021, 1, 1), date(2026, 12, 31))}


def describe(r: np.ndarray, dates: list, bench: np.ndarray) -> dict:
    s = sim.stats(r, dates)
    eq = np.cumprod(1 + r)
    peak = np.maximum.accumulate(eq)
    t_tr = int(np.argmin(eq / peak - 1))
    t_pk = int(np.argmax(eq[: t_tr + 1])) if t_tr > 0 else 0
    rec = next((i for i in range(t_tr, len(eq)) if eq[i] >= eq[t_pk]), None)
    cov = np.cov(r, bench)
    up, dn = bench > 0, bench < 0
    s.update(sharpe_ci=[round(x, 2) for x in (lambda c: (c["lo"], c["hi"]))(bootstrap_ci(r, n_boot=300))],
             worst_drawdown={"peak": str(dates[t_pk]), "trough": str(dates[t_tr]), "recovered": str(dates[rec]) if rec else "not yet"},
             beta=float(cov[0, 1] / cov[1, 1]),
             up_capture=float(r[up].mean() / bench[up].mean()), down_capture=float(r[dn].mean() / bench[dn].mean()),
             vs_nifty500=sim.excess_ci(r, bench, n_boot=300),
             periods={k: {"cagr": sim.stats(r[[a <= d <= b for d in dates]])["cagr"],
                          "nifty500": sim.stats(bench[[a <= d <= b for d in dates]])["cagr"]} for k, (a, b) in PERIODS.items()})
    n = 756
    if len(r) > n:
        lr, lb = np.log1p(r), np.log1p(bench)
        roll = (np.convolve(lr, np.ones(n), "valid") - np.convolve(lb, np.ones(n), "valid")) / 3
        s["rolling_3y_excess"] = {"min": float(np.expm1(roll.min())), "median": float(np.expm1(np.median(roll))), "max": float(np.expm1(roll.max())),
                                  "share_positive": float((roll > 0).mean())}
    return s


def capacity(res: dict, pw: pl.DataFrame, caps=(1e7, 1e8, 1e9)) -> dict:
    """Trades at each rebalance as a share of the name's 21-day median traded value (ADV)."""
    adv = (pw.sort(["ticker", "date"]).with_columns(adv=pl.col("turnover").rolling_median(21, min_samples=10).over("ticker"))
             .select("date", "ticker", "adv"))
    A = {(d, t): v for d, t, v in adv.iter_rows() if v}
    rows, prev = [], {}
    for h in res["holdings"]:
        d = date.fromisoformat(h["date"])
        cur = h["holdings"]
        for t in set(cur) | set(prev):
            dw = abs(cur.get(t, 0.0) - prev.get(t, 0.0))
            if dw > 1e-4 and A.get((d, t)):
                rows.append((dw, A[(d, t)]))
        prev = cur
    if not rows:
        return {}
    dw, a = np.array([x[0] for x in rows]), np.array([x[1] for x in rows])
    out = {}
    for c in caps:
        sh = dw * c / a
        out[f"₹{c / 1e7:,.0f} cr"] = {"median_trade_pct_adv": float(np.median(sh)), "p95_trade_pct_adv": float(np.quantile(sh, .95)),
                                      "share_trades_over_10pct_adv": float((sh > 0.10).mean())}
    return out


def forward_mc(r: np.ndarray, b: np.ndarray, years: int, paths: int = 4000, block: int = 21, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    n, H = len(r), 252 * years
    t = np.arange(H)
    beat, outs = 0, np.empty(paths)
    for k in range(paths):
        restart = rng.random(H) < 1 / block
        restart[0] = True
        last = np.maximum.accumulate(np.where(restart, t, 0))
        idx = (rng.integers(n, size=H)[last] + t - last) % n
        x, y = np.prod(1 + r[idx]) - 1, np.prod(1 + b[idx]) - 1
        outs[k] = x
        beat += x > y
    q = np.quantile(outs, [.05, .5, .95])
    return {"years": years, "p05": float(q[0]), "median": float(q[1]), "p95": float(q[2]), "p_loss": float((outs < 0).mean()), "p_beat_nifty500": beat / paths}


def main():
    t0 = time.time()
    cfg = get_config(str(REPO / "configs/default.yaml"))
    pw = I.load_panel(cfg)
    mk = I.market(cfg, pw)
    bm = pl.read_parquet(I.store(cfg).bronze / "benchmarks.parquet")
    out_dir = I.root(cfg) / "strategies"
    out_dir.mkdir(exist_ok=True)
    res = {"run": str(date.today()), "A": {}, "B": {}, "C": {}, "D": {}, "F": {}}
    series = {}

    def run(key, sc, cfg_sim, uni, cash, store_series=True):
        r = sim.backtest(mk, sc, I.universe_rows(pw, uni) if uni != "top200" else None, replace(cfg_sim, cash_interest=cash))
        if store_series:
            series[key] = r
        return r

    strat = {}
    for name in I.STRATEGIES:
        sc, cs, uni = I.strategy(cfg, name, pw)
        sc.write_parquet(out_dir / f"{name}.parquet")
        strat[name] = (sc, cs, uni)
    first = run("model · cash 0", *strat["model"], False)
    dates = first["dates"]
    bench = {n: sim.benchmark_returns(mk, bm.filter(pl.col("ticker") == t), dates) for t, n in (("^CRSLDX", "Nifty 500"), ("^NSEI", "Nifty 50"))}
    b500 = bench["Nifty 500"]
    res["benchmarks"] = {n: describe(v, dates, b500) for n, v in bench.items()}
    res["window"] = [str(dates[0]), str(dates[-1])]
    print(f"window {dates[0]} → {dates[-1]} · Nifty 500 {res['benchmarks']['Nifty 500']['cagr']:+.1%}/yr · Nifty 50 {res['benchmarks']['Nifty 50']['cagr']:+.1%}/yr", flush=True)
    # A
    for name, (sc, cs, uni) in strat.items():
        for cash in (False, True):
            key = f"{name} · cash {'T-bill' if cash else '0'}"
            r = first if key == "model · cash 0" else run(key, sc, cs, uni, cash)
            ret = r["returns"][-len(dates):]
            res["A"][key] = {**describe(ret, dates, b500), "by_start_day": r["by_start_day"], "turnover_per_year": r["turnover_per_year"],
                             "description": I.STRATEGIES[name][0], "universe": uni}
            a = res["A"][key]
            print(f"A {key:<34} CAGR {a['cagr']:+6.1%} Sh {a['sharpe']:.2f} {a['sharpe_ci']} DD {a['maxdd']:+6.1%} β {a['beta']:.2f} "
                  f"vs N500 {a['vs_nifty500']['excess']:+5.1%} [{a['vs_nifty500']['lo']:+.1%},{a['vs_nifty500']['hi']:+.1%}] turn {a['turnover_per_year']:.1f}", flush=True)
    # B
    grid = {"model": {"cost_bps": [5, 15, 30, 50], "top_k": [10, 20, 30, 50], "rebalance": [5, 10, 21, 63], "universe": ["large", "large+mid", "all"],
                      "regime_overlay": [True, False], "trade_rate": [0.35, 1.0]},
            "momentum30": {"cost_bps": [5, 15, 30, 50], "top_k": [10, 20, 30, 50], "rebalance": [21, 63, 126, 252]},
            "blend": {"cost_bps": [15, 30], "top_k": [10, 20, 30], "universe": ["large+mid", "all"]}}
    for name, g in grid.items():
        sc, cs, uni = strat[name]
        for k, vals in g.items():
            for v in vals:
                c2, u2 = cs, uni
                if k == "universe":
                    u2 = v
                elif k == "top_k":
                    c2 = replace(cs, top_k=v, book=replace(cs.book, top_k=v))
                else:
                    c2 = replace(cs, **{k: v})
                key = f"{name} · {k}={v}"
                r = run(key, sc, c2, u2, False)
                s = sim.stats(r["returns"][-len(dates):])
                e = sim.excess_ci(r["returns"][-len(dates):], b500, n_boot=200)
                res["B"][key] = {**s, "vs_nifty500": e, "turnover_per_year": r["turnover_per_year"]}
                print(f"B {key:<34} CAGR {s['cagr']:+6.1%} Sh {s['sharpe']:.2f} DD {s['maxdd']:+6.1%} vs N500 {e['excess']:+5.1%} turn {r['turnover_per_year']:.1f}", flush=True)
    # C — survivors only
    last = pw["date"].max()
    alive = set(pw.filter(pl.col("date") == last)["ticker"].to_list())
    pws = pw.filter(pl.col("ticker").is_in(list(alive)))
    for name in ("model", "momentum30", "equal_weight"):
        sc, cs, uni = strat[name]
        sc_s = sc.filter(pl.col("ticker").is_in(list(alive)))
        r = sim.backtest(mk, sc_s, I.universe_rows(pws, uni) if uni != "top200" else None, cs)
        s = sim.stats(r["returns"][-len(dates):])
        pit = res["A"][f"{name} · cash 0"]
        res["C"][name] = {"survivors_only_cagr": s["cagr"], "point_in_time_cagr": pit["cagr"], "bias_per_year": s["cagr"] - pit["cagr"],
                          "survivors_only_sharpe": s["sharpe"], "point_in_time_sharpe": pit["sharpe"]}
        print(f"C {name:<14} survivors-only {s['cagr']:+.1%} vs point-in-time {pit['cagr']:+.1%} → bias {s['cagr'] - pit['cagr']:+.1%}/yr", flush=True)
    # D
    for name in ("model", "momentum30", "blend"):
        res["D"][name] = capacity(series[f"{name} · cash 0"], pw)
        print(f"D {name:<12} " + " · ".join(f"{k}: median trade {v['median_trade_pct_adv']:.2%} of ADV, p95 {v['p95_trade_pct_adv']:.1%}" for k, v in res["D"][name].items()), flush=True)
    # E
    keys = [k for k in series]
    n = min(len(series[k]["returns"]) for k in keys)
    mat = np.column_stack([series[k]["returns"][-n:] for k in keys])
    srs = mat.mean(0) / (mat.std(0) + 1e-12)
    best = keys[int(np.argmax(srs))]
    res["E"] = {"variants": len(keys), "pbo": pbo_cscv(mat, n_blocks=16), "best": best,
                "deflated_sharpe_best": deflated_sharpe(series[best]["returns"][-n:], srs)}
    print(f"E {len(keys)} variants · PBO {res['E']['pbo'].get('pbo'):.2f} · best by Sharpe: {best} · deflated Sharpe probability {res['E']['deflated_sharpe_best'].get('dsr', float('nan')):.3f}", flush=True)
    # F
    for key in ("model · cash 0", "momentum30 · cash 0", "blend · cash 0", "equal_weight · cash 0"):
        r = series[key]["returns"][-len(dates):]
        res["F"][key] = [forward_mc(r, b500, y) for y in (1, 3)]
        f1, f3 = res["F"][key]
        print(f"F {key:<22} 1y: median {f1['median']:+.1%} (5-95% {f1['p05']:+.0%}…{f1['p95']:+.0%}) P(loss) {f1['p_loss']:.0%} P(beat N500) {f1['p_beat_nifty500']:.0%}"
              f" · 3y: median {f3['median']:+.0%} P(beat) {f3['p_beat_nifty500']:.0%}", flush=True)
    res["minutes"] = round((time.time() - t0) / 60, 1)
    (REPO / "reports" / "alpha" / "india_backtests.json").write_text(json.dumps(res, indent=1, default=str))
    print(f"done in {res['minutes']} min")


if __name__ == "__main__":
    main()
