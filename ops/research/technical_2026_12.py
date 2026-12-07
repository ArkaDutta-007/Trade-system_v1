"""Do chart patterns and simple technical inputs carry information? (docs/RESEARCH_TECHNICAL.md §1, pre-registered
2026-12-06.)

  python ops/research/technical_2026_12.py study --market in us   # events + month-end inputs → data/gold/technical/
  python ops/research/technical_2026_12.py report                 # verdicts, input ICs, composite weights → reports/alpha/technical.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from trading_system.technical import core as C  # noqa: E402
from trading_system.technical import patterns as PT  # noqa: E402

OUT = REPO / "data/gold/technical"
REP = REPO / "reports/alpha/technical.json"
HS = (5, 21, 63)
WARM = 260
SPLIT = 2018                       # development ≤ 2018, test 2019 →
INPUTS = ["trend200", "sma50_200", "mom12_1", "rsi14", "hi52", "sr_pos", "pat20", "atr_pct"]


def load(market: str) -> pl.DataFrame:
    """date, ticker, h, l, c (adjusted), in_uni."""
    if market == "in":
        p = pl.scan_parquet(REPO / "data/bronze/nse/prices.parquet").select(
            "date", "ticker", h="high_a", l="low_a", c="adj_close", raw="close", to="turnover")
        p = p.filter(pl.col("date") >= pl.date(2008, 1, 1)).drop_nulls(["h", "l", "c"]).collect().sort(["ticker", "date"])
        p = p.with_columns(tv=pl.col("to").rolling_mean(63, min_samples=20).over("ticker"))
        p = p.with_columns(rk=pl.col("tv").rank("ordinal", descending=True).over("date"))
        p = p.with_columns(in_uni=(pl.col("rk") <= 500) & (pl.col("raw") >= 20))
    else:
        p = pl.scan_parquet(REPO / "data/bronze/massive/ohlcv_deep.parquet").filter(pl.col("date") >= pl.date(1995, 1, 1))
        p = p.with_columns(f=pl.col("adj_close") / pl.col("close")).select(
            "date", "ticker", h=pl.col("high") * pl.col("f"), l=pl.col("low") * pl.col("f"), c="adj_close", raw="close")
        p = p.drop_nulls(["h", "l", "c"]).collect().sort(["ticker", "date"]).with_columns(in_uni=pl.col("raw") >= 5)
    p = p.filter((pl.col("c") > 0) & (pl.col("h") >= pl.col("l")))
    p = p.with_columns(h=pl.max_horizontal("h", "c"), l=pl.min_horizontal("l", "c"))
    return p.select("date", "ticker", "h", "l", "c", "in_uni")


def one(args) -> tuple[list, list]:
    """All triggered setups and month-end inputs of one name."""
    tk, d, h, lo, c = args
    n = len(c)
    if n < WARM + 70:
        return [], []
    a = C.atr(h, lo, c)
    piv = C.Pivots(h, lo, a, 2.0)
    ev, _, _ = PT.walk(h, lo, c, a, piv, WARM, n - 1)
    lc = np.log(c)
    fwd = {k: np.concatenate([lc[k:] - lc[:-k], np.full(k, np.nan)]) for k in HS}
    rows = []
    for e in ev:
        t = e["entry"]
        r = PT.resolve(c, e)
        risk = abs(e["price"] - e["stop"])
        rows.append((tk, d[t], e["type"], int(e["dir"]), float(e["quality"]), float(e["height"] / a[t]),
                     float(risk / e["price"]), r["outcome"], int(r["bars"]),
                     float(e["dir"] * (r["exit"] - e["price"]) / risk) if risk > 0 else np.nan,
                     *[float(fwd[k][t]) for k in HS]))
    # month-end inputs
    s50, s200, rs = C.sma(c, 50), C.sma(c, 200), C.rsi(c, 14)
    months = np.array([x.year * 12 + x.month for x in d])
    ends = np.flatnonzero(np.diff(months, append=months[-1] + 1) != 0)
    ent = np.array([e["entry"] for e in ev]) if ev else np.zeros(0, int)
    edir = np.array([e["dir"] for e in ev]) if ev else np.zeros(0, int)
    comp = []
    for t in ends[ends >= WARM]:
        lv = C.levels(piv, c, a, t)
        sup, res = C.nearest(lv, c[t])
        lo_, hi_ = (sup["price"] if sup else np.nan), (res["price"] if res else np.nan)
        srp = (c[t] - lo_) / (hi_ - lo_) if sup and res and hi_ > lo_ else np.nan
        pat = float(edir[(ent > t - 20) & (ent <= t)].sum())
        comp.append((tk, d[t], c[t] / s200[t] - 1, s50[t] / s200[t] - 1, c[t - 21] / c[t - 252] - 1, rs[t],
                     c[t] / h[max(0, t - 251):t + 1].max() - 1, srp, pat, a[t] / c[t], float(fwd[21][t]), float(fwd[63][t])))
    return rows, comp


EV_COLS = ["ticker", "date", "type", "dir", "quality", "height_atr", "risk_pct", "outcome", "bars", "R", "f5", "f21", "f63"]


def study(markets):
    OUT.mkdir(parents=True, exist_ok=True)
    for m in markets:
        t0 = time.time()
        p = load(m)
        lc = pl.col("c").log()
        p = p.with_columns(*[(lc.shift(-k).over("ticker") - lc).alias(f"f{k}") for k in HS])
        ew = p.filter("in_uni").group_by("date").agg(*[pl.col(f"f{k}").mean().alias(f"m{k}") for k in HS])
        jobs = [(tk, g["date"].to_list(), g["h"].to_numpy(), g["l"].to_numpy(), g["c"].to_numpy())
                for (tk,), g in p.partition_by("ticker", as_dict=True).items()]
        print(f"{m}: {p.height:,} rows, {len(jobs)} names, loaded in {time.time() - t0:.0f}s", flush=True)
        evs, comps = [], []
        with ProcessPoolExecutor(14) as ex:
            for k, (r, cp) in enumerate(ex.map(one, jobs, chunksize=8)):
                evs += r
                comps += cp
                if k % 500 == 0:
                    print(f"  {k}/{len(jobs)} names, {len(evs):,} events ({time.time() - t0:.0f}s)", flush=True)
        uni = p.select("date", "ticker", "in_uni")
        e = pl.DataFrame(evs, schema=EV_COLS, orient="row").join(uni, on=["date", "ticker"], how="left").filter("in_uni")
        e = e.join(ew, on="date", how="left").with_columns(*[(pl.col("dir") * (pl.col(f"f{k}") - pl.col(f"m{k}"))).alias(f"x{k}") for k in HS])
        cp = pl.DataFrame(comps, schema=["ticker", "date", *INPUTS, "f21", "f63"], orient="row")
        cp = cp.join(uni, on=["date", "ticker"], how="left").filter("in_uni").join(ew, on="date", how="left").with_columns(
            x21=pl.col("f21") - pl.col("m21"), x63=pl.col("f63") - pl.col("m63"))
        e.drop("in_uni").write_parquet(OUT / f"events_{m}.parquet")
        cp.drop("in_uni").write_parquet(OUT / f"inputs_{m}.parquet")
        print(f"{m}: {e.height:,} in-universe events, {cp.height:,} month-end input rows ({time.time() - t0:.0f}s)", flush=True)


def clustered(df: pl.DataFrame, col: str) -> tuple[float, float, int]:
    """Mean of the monthly means and its t-stat (months as clusters)."""
    g = df.filter(pl.col(col).is_finite()).group_by(pl.col("date").dt.strftime("%Y-%m")).agg(pl.col(col).mean())[col].to_numpy()
    if len(g) < 6:
        return float("nan"), float("nan"), len(g)
    return float(g.mean()), float(g.mean() / (g.std(ddof=1) / math.sqrt(len(g)))), len(g)


def report():
    rep = {"split": SPLIT, "markets": {}}
    for m in ("in", "us"):
        f = OUT / f"events_{m}.parquet"
        if not f.exists():
            continue
        e = pl.read_parquet(f)
        res = {}
        for (typ, d), g in sorted(e.group_by(["type", "dir"]), key=lambda x: x[0]):
            r = {"name": PT.NAMES[typ], "dir": int(d), "textbook_dir": PT.BIAS[typ]}
            for w, x in (("dev", g.filter(pl.col("date").dt.year() <= SPLIT)), ("test", g.filter(pl.col("date").dt.year() > SPLIT))):
                s = {"n": x.height, "names": x["ticker"].n_unique()}
                for k in HS:
                    s[f"x{k}"], s[f"t{k}"], s["months"] = clustered(x, f"x{k}")
                done = x.filter(pl.col("outcome").is_in(["target", "stop", "time"]))
                s["target_rate"] = float((done["outcome"] == "target").mean()) if done.height else None
                s["stop_rate"] = float((done["outcome"] == "stop").mean()) if done.height else None
                s["avg_R"] = float(done["R"].drop_nans().mean()) if done.height else None
                s["median_bars"] = float(done["bars"].median()) if done.height else None
                r[w] = s
            dv, ts = r["dev"], r["test"]
            ok_dev = dv["x21"] == dv["x21"] and dv["x21"] > 0 and dv["t21"] > 2
            ok_test = ts["x21"] == ts["x21"] and ts["x21"] > 0 and ts["t21"] > 1
            r["verdict"] = "has worked" if ok_dev and ok_test else "mixed" if ok_dev or ok_test else "no edge"
            res[f"{typ}:{d}"] = r
            print(f"{m} {PT.NAMES[typ]:26s} {'long ' if d > 0 else 'short'} dev n {dv['n']:6d} x21 {dv['x21']:+.4f} (t {dv['t21']:5.1f}) "
                  f"tgt {dv['target_rate'] or 0:.2f} R {dv['avg_R'] or 0:+.2f} | test n {ts['n']:6d} x21 {ts['x21']:+.4f} (t {ts['t21']:5.1f}) "
                  f"R {ts['avg_R'] or 0:+.2f} → {r['verdict']}", flush=True)
        rep["markets"][m] = {"patterns": res, "inputs": inputs_report(m)}
        fi = forecast_input(m)
        if fi:
            rep["markets"][m]["inputs"]["forecast"] = fi
    REP.write_text(json.dumps(rep, indent=1, default=str))


def inputs_report(m: str) -> dict:
    cp = pl.read_parquet(OUT / f"inputs_{m}.parquet").with_columns(ym=pl.col("date").dt.strftime("%Y-%m"))
    rank = lambda col: pl.col(col).rank().over("ym")  # noqa: E731
    out = {}
    cp = cp.filter(pl.col("x21").is_finite())
    ic = cp.with_columns(*[rank(c).alias(f"r_{c}") for c in INPUTS], r_y=rank("x21"))
    by = ic.group_by("ym").agg(*[pl.corr(f"r_{c}", "r_y").alias(c) for c in INPUTS]).sort("ym")
    dev, test = by.filter(pl.col("ym") <= f"{SPLIT}-12"), by.filter(pl.col("ym") > f"{SPLIT}-12")
    w = {}
    for c in INPUTS:
        s = {}
        for nm, x in (("dev", dev), ("test", test)):
            v = x[c].drop_nulls().drop_nans().to_numpy()
            s[nm] = {"ic": float(v.mean()), "t": float(v.mean() / (v.std(ddof=1) / math.sqrt(len(v)))), "months": len(v)} if len(v) > 6 else {}
        tdev = s["dev"].get("t", 0)
        w[c] = float(s["dev"]["ic"] / (dev[c].drop_nulls().drop_nans().std())) if abs(tdev) > 2 else 0.0
        s["weight"] = w[c]
        out[c] = s
    # the composite, judged once on the test window
    z = cp.with_columns(*[((pl.col(c) - pl.col(c).mean().over("ym")) / pl.col(c).std().over("ym")).fill_null(0).fill_nan(0).alias(f"z_{c}") for c in INPUTS])
    z = z.with_columns(comp=pl.sum_horizontal(*[pl.col(f"z_{c}") * w[c] for c in INPUTS]))
    zt = z.filter(pl.col("ym") > f"{SPLIT}-12")
    by = zt.with_columns(rc=pl.col("comp").rank().over("ym"), ry=pl.col("x21").rank().over("ym"),
                         q=(pl.col("comp").rank().over("ym") / pl.len().over("ym") * 5).ceil().clip(1, 5))
    icm = by.group_by("ym").agg(pl.corr("rc", "ry").alias("ic"))["ic"].drop_nans().to_numpy()
    spread = by.group_by("ym", "q").agg(pl.col("x21").mean()).pivot(on="q", index="ym", values="x21")
    sp = (spread["5.0"] - spread["1.0"]).drop_nulls().drop_nans().to_numpy() if "5.0" in spread.columns else np.array([np.nan])
    out["composite_test"] = {"ic": float(icm.mean()), "ic_t": float(icm.mean() / (icm.std(ddof=1) / math.sqrt(len(icm)))),
                             "q5_minus_q1_21d": float(sp.mean()), "q5_minus_q1_t": float(sp.mean() / (sp.std(ddof=1) / math.sqrt(len(sp)))),
                             "months": len(icm)}
    print(f"{m} inputs:\n  " + "\n  ".join(f"{c} dev IC {out[c]['dev'].get('ic', 0):+.3f} (t {out[c]['dev'].get('t', 0):.1f}) "
                                       f"test {out[c]['test'].get('ic', 0):+.3f} w {out[c]['weight']:+.2f}" for c in INPUTS))
    print(f"{m} composite on 2019–26: IC {out['composite_test']['ic']:+.3f} (t {out['composite_test']['ic_t']:.1f}), "
          f"Q5−Q1 {out['composite_test']['q5_minus_q1_21d']:+.4f}/21d (t {out['composite_test']['q5_minus_q1_t']:.1f})")
    return out


def forecast_input(m: str) -> dict:
    """The forecast layer's 1-month view as a buy/sell input — only where one is served (India, today's 21-session
    forecast): its monthly rank IC with the same month-end excess returns, ≤ 2018 for the weight, 2019 → reported."""
    if m != "in":
        return {}
    from trading_system.forecast import legacy as LG
    from trading_system.forecast import pipeline as PL
    dates, _, _ = PL.market_frame("in", cache=True)
    f = LG.forecasts("in", 21, dates).select("date", "ticker", fc="f_simple")
    cp = pl.read_parquet(OUT / "inputs_in.parquet").filter(pl.col("x21").is_finite())
    if not cp["ticker"].str.ends_with(".NS").any():
        f = f.with_columns(pl.col("ticker").str.replace(r"\.NS$", ""))
    j = cp.join(f, on=["date", "ticker"], how="inner").with_columns(ym=pl.col("date").dt.strftime("%Y-%m"))
    by = j.with_columns(a=pl.col("fc").rank().over("ym"), b=pl.col("x21").rank().over("ym")).group_by("ym").agg(
        ic=pl.corr("a", "b"), n=pl.len()).filter(pl.col("n") >= 30).sort("ym")
    out = {"rows": j.height}
    for nm, x in (("dev", by.filter(pl.col("ym") <= f"{SPLIT}-12")), ("test", by.filter(pl.col("ym") > f"{SPLIT}-12"))):
        v = x["ic"].drop_nulls().drop_nans().to_numpy()
        out[nm] = {"ic": float(v.mean()), "t": float(v.mean() / (v.std(ddof=1) / math.sqrt(len(v)))), "months": len(v)} if len(v) > 6 else {}
    d = out["dev"]
    out["weight"] = float(d["ic"] / (d["ic"] / d["t"] * math.sqrt(d["months"]))) if d and abs(d["t"]) > 2 else 0.0
    print(f"in forecast input: dev IC {d.get('ic', 0):+.3f} (t {d.get('t', 0):.1f}, {d.get('months')} months) · test "
          f"{out['test'].get('ic', 0):+.3f} (t {out['test'].get('t', 0):.1f}) → weight {out['weight']:+.2f}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["study", "report"])
    ap.add_argument("--market", nargs="*", default=["in", "us"])
    a = ap.parse_args()
    study(a.market) if a.stage == "study" else report()
