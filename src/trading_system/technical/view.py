"""Per-stock chart payloads for the site and the API: two years of daily OHLCV, support/resistance, chart-pattern
setups (forming or recently triggered) with their trigger simulations and historical record, the buy/sell
weighting with each input's contribution, the 1D–2Y forecast cone and the written reasons.

    data/gold/technical/view_{market}.json    {"as_of", "cal": [dates], "names": {ticker: payload}, "evidence": …}

Built daily after ``ts forecast term`` (``ts technical build``).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from . import core as C
from . import patterns as PT
from . import reasons as RS
from . import sim as SM

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "data/gold/technical"
BARS = 504                 # chart history
WALK = 400                 # bars the pattern engine replays to find live setups
RECENT = 30                # a setup triggered within this many sessions is shown with its progress
INPUT_TEXT = {"trend200": "price vs 200-day average", "sma50_200": "50-day vs 200-day average", "mom12_1": "12-1 month momentum",
              "rsi14": "RSI(14)", "hi52": "distance from 52-week high", "sr_pos": "position between support and resistance",
              "pat20": "patterns triggered in the last 20 sessions (net direction)", "atr_pct": "daily range (ATR) as % of price",
              "forecast": "model forecast vs market (1M)"}


def r4(x) -> float | None:
    return None if x is None or not np.isfinite(x) else float(f"{x:.5g}")


def prices(market: str, tickers: list[str]) -> pl.DataFrame:
    if market == "us":
        p = (pl.scan_parquet(REPO / "data/bronze/massive/ohlcv_all.parquet").filter(pl.col("ticker").is_in(tickers))
             .with_columns(f=pl.col("adj_close") / pl.col("close"))
             .select("date", "ticker", o=pl.col("open") * pl.col("f"), h=pl.col("high") * pl.col("f"),
                     l=pl.col("low") * pl.col("f"), c="adj_close", v="volume"))
    else:
        p = (pl.scan_parquet(REPO / "data/bronze/nse/prices.parquet").filter(pl.col("ticker").is_in(tickers))
             .select("date", "ticker", o="open_a", h="high_a", l="low_a", c="adj_close", v="volume"))
    p = p.drop_nulls(["h", "l", "c"]).filter(pl.col("c") > 0).collect().sort(["ticker", "date"])
    return p.with_columns(h=pl.max_horizontal("h", "c", "o"), l=pl.min_horizontal("l", "c", "o"))


def liquid_in(n: int = 500) -> list[str]:
    """India's research universe today: the ``n`` most traded names (63-session mean turnover), raw close ≥ ₹20 — the
    rule the pattern study used, and the universe the India picks come from."""
    p = pl.scan_parquet(REPO / "data/bronze/nse/prices.parquet").select("date", "ticker", "close", "turnover")
    last = p.select(pl.col("date").max()).collect().item()
    days = p.select(pl.col("date").unique().sort().tail(63)).collect()["date"]
    g = (p.filter(pl.col("date").is_in(days.implode())).group_by("ticker")
         .agg(pl.col("turnover").mean().alias("tv"), pl.col("close").filter(pl.col("date") == last).first().alias("px"))
         .filter(pl.col("px") >= 20).sort("tv", descending=True).head(n).collect())
    return g["ticker"].to_list()


def study() -> dict:
    f = REPO / "reports/alpha/technical.json"
    return json.loads(f.read_text()) if f.exists() else {}


def inputs_at(h, lo, c, a, piv, ev, t) -> tuple:
    s50, s200, rs = C.sma(c, 50), C.sma(c, 200), C.rsi(c, 14)
    lv = C.levels(piv, c, a, t)
    sup, res = C.nearest(lv, c[t])
    srp = (c[t] - sup["price"]) / (res["price"] - sup["price"]) if sup and res and res["price"] > sup["price"] else np.nan
    return {"trend200": c[t] / s200[t] - 1, "sma50_200": s50[t] / s200[t] - 1,
            "mom12_1": c[t - 21] / c[t - 252] - 1 if t >= 252 else np.nan, "rsi14": rs[t],
            "hi52": c[t] / h[max(0, t - 251):t + 1].max() - 1, "sr_pos": srp,
            "pat20": float(sum(e["dir"] for e in ev if t - 20 < e["entry"] <= t)), "atr_pct": a[t] / c[t]}, lv, sup, res


def build(market: str, llm_top: int = 0, llm_names: set[str] | None = None, log=print) -> Path:
    """``llm_top``: model-written reasons for the ``llm_top`` strongest buys and ``llm_top // 3`` strongest sells
    (plus ``llm_names``); every other name gets the template bullets."""
    t0 = time.time()
    from ..forecast import live as FL
    got = FL.load(market)
    if got is None:
        raise SystemExit("no forecast term structure: run `ts forecast term` first")
    term, tmeta = got
    tickers = term["ticker"].unique().to_list()
    if market == "in":
        tickers = sorted(set(tickers) | set(liquid_in()))
    px = prices(market, tickers)
    cal = sorted(px["date"].unique().to_list())[-BARS:]
    st = study().get("markets", {}).get(market, {})
    pstats, wts = st.get("patterns", {}), {k: v.get("weight", 0.0) for k, v in st.get("inputs", {}).items() if isinstance(v, dict) and "weight" in v}
    views = {str(h): v.get("stock_specific_view") for h, v in tmeta.get("horizons", {}).items()}
    fc = {}
    for (tk,), g in term.sort("h").partition_by("ticker", as_dict=True).items():
        fc[tk] = [[int(x["h"]), r4(x["exp_simple"]), *[r4(x[f"q{q}_simple"]) for q in ("05", "10", "25", "50", "75", "90", "95")],
                   bool(views.get(str(x["h"]))), r4(x["alpha"] / x["sig"]) if x["sig"] else 0.0] for x in g.iter_rows(named=True)]
    names, rows = {}, []
    cal_ix = {d: i for i, d in enumerate(cal)}
    for (tk,), g in px.partition_by("ticker", as_dict=True).items():
        g = g.tail(BARS + 300)
        h, lo, c, o, v = (g[k].to_numpy() for k in ("h", "l", "c", "o", "v"))
        n = len(c)
        if n < 260 or g["date"][-1] != cal[-1]:
            continue
        a = C.atr(h, lo, c)
        piv = C.Pivots(h, lo, a, 2.0)
        t = n - 1
        ev, act, _ = PT.walk(h, lo, c, a, piv, max(30, n - WALK), t)
        inp, lv, sup, res = inputs_at(h, lo, c, a, piv, ev, t)
        dates = g["date"].to_list()
        ix = lambda b: cal_ix.get(dates[b], None) if 0 <= b < n else None  # noqa: E731
        k0 = max(0, n - BARS)
        jump = np.flatnonzero(np.abs(np.diff(np.log(c[k0:]))) > np.log(10))   # bad adjustment stubs (×10 in a day)
        if len(jump) and n - (k0 + int(jump[-1]) + 1) >= 60:
            k0 += int(jump[-1]) + 1
        r = np.diff(np.log(c[k0:]))
        f1m = next((x for x in fc.get(tk, []) if x[0] == 21), None)
        drift = SM.log_drift(f1m[1] if f1m else None, 21, r)   # paths carry the forecast's 1-month E[r]
        recent = {}
        for e in ev:   # one triggered setup per pattern and direction: the latest
            k = (e["setup"].type, e["setup"].dir)
            if t - e["entry"] <= RECENT and (k not in recent or e["entry"] >= recent[k]["entry"]):
                recent[k] = e
        pats = []
        for e in sorted(recent.values(), key=lambda e: -e["entry"]):
            s = e["setup"]
            prog = PT.resolve(c, e, horizon=63)
            status = prog["outcome"] if prog["outcome"] in ("target", "stop") else "triggered"
            hold = max(5, 63 - (t - e["entry"]))
            sim = {**SM.trigger_sim(r, float(c[t]), s.dir, None, e["stop"], e["target"], hold=hold, drift=drift, n=3000),
                   "wait": 0, "hold": hold} if status == "triggered" else None
            pats.append(_pat(s, status, ix, e["entry"], e["trigger"], e["target"], sim, pstats))
        done = set()
        for s in sorted(act, key=lambda s: -s.quality):
            if (s.type, s.dir) in done or len(done) >= 4:   # the best-quality forming setup of each kind, at most 4
                continue
            done.add((s.type, s.dir))
            lvl = s.level(t)
            tgt = lvl + s.dir * s.height
            wait = max(3, min(30, s.expiry - t))
            sim = {**SM.trigger_sim(r, float(c[t]), s.dir, (lvl, s.slope), s.stop, tgt, wait=wait, drift=drift, n=3000),
                   "wait": wait, "hold": 63}
            pats.append(_pat(s, "forming", ix, None, lvl, tgt, sim, pstats))
        end = cal_ix.get(dates[n - 1])
        names[tk] = {
            "t": tk, "i0": max(0, end - (n - 1 - k0)) if end is not None else cal_ix.get(dates[k0], 0),
            "o": [r4(x) for x in o[k0:]], "h": [r4(x) for x in h[k0:]], "l": [r4(x) for x in lo[k0:]], "c": [r4(x) for x in c[k0:]],
            "v": [r4(x) for x in v[k0:]],
            "atr": r4(a[t]), "lv": [[r4(x["price"]), x["touches"], x["kind"]] for x in lv],
            "sup": r4(sup["price"]) if sup else None, "res": r4(res["price"]) if res else None,
            "sw": [r4(q) if q is not None else None for q in C.swing_beyond(piv, c, t)],   # single swing low / high
            "pat": pats, "fc": fc.get(tk, []), "inp": {k: r4(x) for k, x in inp.items()}}
        rows.append({"ticker": tk, **{k: (x if x is not None and np.isfinite(x) else None) for k, x in inp.items()},
                     "forecast": next((x[-1] for x in fc.get(tk, []) if x[0] == 21 and x[-2]), None)})
    _score(market, names, pl.DataFrame(rows), wts, st)
    evidence = {"patterns": {k: _hist(v) for k, v in pstats.items()}, "inputs": st.get("inputs", {}),
                "note": "docs/RESEARCH_TECHNICAL.md; development ≤ 2018, test 2019 →"}
    as_of = str(cal[-1])
    want = set(llm_names or set()) & set(names)
    if llm_top:
        ranked = sorted((x for x in names.values() if x.get("sc")), key=lambda x: -x["sc"]["buy"])
        want |= {x["t"] for x in ranked[:llm_top]} | {x["t"] for x in ranked[-(llm_top // 3):]}
    if want:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(4) as ex:
            got = dict(zip(want, ex.map(lambda tk: RS.llm_bullets(market, tk, as_of, facts(market, names[tk], as_of)), want)))
        for tk, r in got.items():
            if r:
                names[tk]["rs"] = r
        log(f"  model-written reasons: {sum(1 for r in got.values() if r)}/{len(want)}")
    for tk, x in names.items():
        x["tb"] = template(market, x)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"view_{market}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"market": market, "as_of": as_of, "cal": [str(d) for d in cal], "names": names, "evidence": evidence},
                              separators=(",", ":"), default=str))
    tmp.replace(path)
    log(f"technical {market}: {len(names)} names, {sum(len(x['pat']) for x in names.values())} setups ({time.time() - t0:.0f}s)")
    return path


def _hist(v: dict) -> dict:
    ts, dv = v.get("test", {}), v.get("dev", {})
    return {"verdict": v.get("verdict"), "name": v.get("name"), "dir": v.get("dir"),
            "n": (dv.get("n") or 0) + (ts.get("n") or 0), "x21_dev": dv.get("x21"), "t21_dev": dv.get("t21"),
            "x21_test": ts.get("x21"), "t21_test": ts.get("t21"), "target_rate": ts.get("target_rate"), "avg_R": ts.get("avg_R")}


def _pat(s, status, ix, entry, level, target, sim, pstats) -> dict:
    return {"ty": s.type, "name": PT.NAMES[s.type], "dir": s.dir, "st": status, "f": ix(s.found), "e": ix(entry) if entry is not None else None,
            "b0": ix(s.b0), "p0": r4(s.p0), "sl": r4(s.slope), "lvl": r4(level), "stop": r4(s.stop), "tgt": r4(target),
            "ht": r4(s.height), "q": r4(s.quality), "exp": ix(s.expiry) if s.expiry is not None else None,
            "pts": [[ix(b), r4(p)] for b, p in s.points if ix(b) is not None],
            "ln": [[[ix(b0), r4(p0)], [ix(b1), r4(p1)]] for (b0, p0), (b1, p1) in s.lines if ix(b0) is not None and ix(b1) is not None],
            "sim": sim, "hist": _hist(pstats.get(f"{s.type}:{s.dir}", {}))}


def _score(market: str, names: dict, df: pl.DataFrame, wts: dict, st: dict) -> None:
    """Composite = Σ weight × cross-sectional z of each input (weights from the study's development window; the
    forecast enters only where a validated stock-specific view exists). Buy weight = the composite's percentile."""
    cols = [k for k in wts if k != "forecast" and k in df.columns and wts[k]]
    fw = st.get("inputs", {}).get("forecast", {}).get("weight", 0.0) if isinstance(st.get("inputs", {}).get("forecast"), dict) else 0.0
    if fw and df["forecast"].drop_nulls().len() > 10:
        cols.append("forecast")
        wts = {**wts, "forecast": fw}
    if not cols:
        return
    z = df.with_columns(*[((pl.col(k) - pl.col(k).mean()) / pl.col(k).std()).fill_null(0.0).fill_nan(0.0).clip(-3, 3).alias(f"z_{k}") for k in cols])
    z = z.with_columns(comp=pl.sum_horizontal(*[pl.col(f"z_{k}") * wts[k] for k in cols]))
    z = z.with_columns(pctl=(pl.col("comp").rank("average") - 0.5) / pl.len())
    ct = st.get("inputs", {}).get("composite_test", {})
    tested = (ct.get("ic_t") or 0) > 1 or "forecast" in cols   # the 2019 → 2026 record, or a validated forecast view
    for x in z.iter_rows(named=True):
        b = round(100 * x["pctl"])
        if tested:
            label = "Strong buy" if b >= 80 else "Buy" if b >= 60 else "Neutral" if b > 40 else "Sell" if b > 20 else "Strong sell"
        else:   # no out-of-sample information: describe the tilt, don't call it a buy or a sell
            label = "Chart leans up (untested)" if b >= 60 else "Chart leans down (untested)" if b <= 40 else "Neutral (untested)"
        comp = sorted([[INPUT_TEXT[k], r4(x[k]), r4(x[f"z_{k}"] * wts[k])] for k in cols], key=lambda q: -abs(q[2] or 0))
        names[x["ticker"]]["sc"] = {"buy": b, "sell": 100 - b, "label": label, "comp": comp,
                                    "record": {"ic": ct.get("ic"), "ic_t": ct.get("ic_t"), "q5_q1_21d": ct.get("q5_minus_q1_21d"),
                                               "q5_q1_t": ct.get("q5_minus_q1_t")}}


def _no_level(x: dict, i: int, side: str, cur: str = "") -> str:
    """Words for a missing support (i = 0) / resistance (i = 1): no price on that side turned the stock twice in two
    years, so name the nearest single swing point instead — a null here came back from the model as 'undefined'."""
    sw = (x.get("sw") or [None, None])[i]
    tail = (f"; the nearest single swing point {side} is {cur}{sw:.4g} ({(sw / x['c'][-1] - 1) * 100:+.1f}%)" if sw
            else f"; no swing point {side} the price in two years")
    return f"no level {side} (no price {side} turned the stock twice in two years){tail}"


def facts(market: str, x: dict, as_of: str) -> dict:
    cur = "₹" if market == "in" else "$"
    hz = {1: "1 day", 5: "1 week", 21: "1 month", 63: "3 months", 126: "6 months", 252: "1 year", 504: "2 years"}
    return {"ticker": x["t"], "market": "India (NSE)" if market == "in" else "US", "as_of": as_of, "currency": cur,
            "last_close": x["c"][-1], "atr_daily": x["atr"],
            # a missing level is stated in words: a bare null came back from the model as "resistance is undefined"
            "support": x.get("sup") or _no_level(x, 0, "below"), "resistance": x.get("res") or _no_level(x, 1, "above"),
            "levels": x["lv"],
            "buy_sell": x.get("sc"), "technical_inputs": x["inp"],
            "forecast": [{"window": hz[f[0]], "expected_return": f[1], "range80": [f[3], f[7]], "median": f[5],
                          "stock_specific_view": f[9]} for f in x["fc"]],
            "patterns": [{k: p[k] for k in ("name", "dir", "st", "lvl", "stop", "tgt", "q", "sim", "hist")} for p in x["pat"]]}


def fmt_input(label: str, v) -> str:
    if v is None:
        return "–"
    if label.startswith("RSI"):
        return f"{v:.0f}"
    if label.startswith("position between"):
        return f"{v * 100:.0f}% of the way from support to resistance"
    if label.startswith("patterns triggered"):
        return f"{v:+.0f}"
    if label.startswith("model forecast"):
        return f"{v:+.2f} σ"
    return _p(v)


def _p(v, d=1) -> str:
    return "–" if v is None else f"{v * 100:+.{d}f}%"


def template(market: str, x: dict) -> dict:
    """Deterministic bullets from the same facts (used where no model-written text exists)."""
    cur = "₹" if market == "in" else "$"
    c = x["c"][-1]
    up, dn, watch = [], [], []
    sc = x.get("sc")
    if sc:
        for q in [q for q in sc["comp"] if abs(q[2] or 0) >= 0.02][:6]:
            (up if q[2] > 0 else dn).append(f"{q[0][0].upper() + q[0][1:]}: {fmt_input(q[0], q[1])} — "
                                            f"{'adds' if q[2] > 0 else 'subtracts'} {abs(q[2]):.2f} {'to' if q[2] > 0 else 'from'} the buy/sell score.")
    i = x["inp"]
    if i.get("trend200") is not None:
        (up if i["trend200"] > 0 else dn).append(f"Price is {_p(i['trend200'])} vs its 200-day average"
                                                 + (", 50-day above 200-day (uptrend)." if (i.get("sma50_200") or 0) > 0 else ", 50-day below 200-day."))
    for f in x["fc"]:
        if f[0] in (21, 63, 252):
            txt = (f"Forecast {({21: '1M', 63: '3M', 252: '1Y'})[f[0]]}: expected {_p(f[1])}, 80% range {_p(f[3])} to {_p(f[7])}"
                   + (f"; {f[10]:+.2f} σ vs the market (stock-specific view)." if f[9] else " (market drift: no stock-specific view)."))
            (watch if not f[9] else up if (f[10] or 0) > 0 else dn).append(txt)
    for p in x["pat"]:
        h = p["hist"] or {}
        rec = (f" History in this market: {h.get('verdict', 'not studied')}"
               + (f", {_p(h.get('x21_test'), 2)} vs market over 21 sessions after the break (2019–26), target reached "
                  f"{(h.get('target_rate') or 0) * 100:.0f}% of the time" if h.get("x21_test") is not None else "") + ".")
        sim = p.get("sim") or {}
        sm = (f" Simulation: {sim.get('p_trigger', 1) * 100:.0f}% chance it triggers; once in, target first "
              f"{(sim.get('p_target') or 0) * 100:.0f}%, stop first {(sim.get('p_stop') or 0) * 100:.0f}%." if sim else "")
        side = "bullish" if p["dir"] > 0 else "bearish"
        if p["st"] == "forming":
            txt = (f"{p['name'].capitalize()} ({side}) forming: {'buy' if p['dir'] > 0 else 'sell'} trigger on a close "
                   f"{'above' if p['dir'] > 0 else 'below'} {cur}{p['lvl']:.4g} ({(p['lvl'] / c - 1) * 100:+.1f}% away), stop {cur}{p['stop']:.4g}, "
                   f"measured target {cur}{p['tgt']:.4g}.")
            watch.append(txt + sm + rec)
        else:
            txt = f"{p['name'].capitalize()} ({side}) {('hit its target' if p['st'] == 'target' else 'hit its stop' if p['st'] == 'stop' else 'triggered')} — target {cur}{p['tgt']:.4g}, stop {cur}{p['stop']:.4g}."
            (up if p["dir"] > 0 else dn).append(txt + sm + rec)
    lvl = lambda k, i, side: (f"{cur}{x[k]:.4g} ({(x[k] / c - 1) * 100:+.1f}%)" if x.get(k)   # noqa: E731
                              else _no_level(x, i, side, cur))
    watch.append(f"Nearest support {lvl('sup', 0, 'below')}; resistance {lvl('res', 1, 'above')}.")
    return {"by": "template", "groups": {"why it could go up": up, "why it could go down": dn, "what to watch": watch}}
