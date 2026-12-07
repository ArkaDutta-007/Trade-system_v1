"""US large- and mid-cap tracks (docs/RESEARCH_US_ENGINE.md §9): today's holdings of the short-, mid-, long-term and
mixed research tracks, built from *established* names in the live universe, in two segments.

Segments (today's market cap, Massive reference data): large ≥ $10B, mid $2B–$10B.

Established ("hard to fail", using only what is known today, so no look-ahead):
- US common stock;
- listed at least five years;
- last fiscal year's operating income > 0 and book equity > 0 (SEC EDGAR);
- price ≥ $5.

Sleeves follow Ken French's "Big" portfolio definitions, the ones the research tested. Breakpoints are the 30th/70th
percentiles within the segment's established names (French uses NYSE breakpoints); value-weighted, as in the research:
- strev: bottom 30% by last month's return (21 sessions), re-formed monthly;
- mom: top 30% by the 12-2 month return (sessions −252 … −21), re-formed monthly;
- cons: bottom 30% by total-asset growth over the last fiscal year, re-formed yearly;
- qual: top 30% by operating profitability, re-formed yearly. French uses revenue − cost of goods − SG&A − interest;
  here it is operating income over book equity;
- qcm: ⅓ qual + ⅓ cons + ⅓ mom.

Exposure today comes from the overlay each track's walk-forward chose for 2025 on (the holdout configuration):
- a volatility target on the sleeve's EWMA-21 volatility;
- a leverage cap;
- sma200h: half exposure while SPY is below its 200-day average;
- bear24v: momentum moves to the market while SPY's 24-month return is negative and its 126-day volatility is above
  the long-run median from Ken French's market series.

None of these tracks passed the research's pass marks. They are published as research tracks, each with its record.
"""
from __future__ import annotations

import json
import math
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "data/gold/us_tracks"
REPORT = REPO / "reports/alpha/us_tracks.json"
FIDELITY = REPO / "reports/alpha/us_tracks_live.json"     # RESEARCH_US_ENGINE §10.1
TRACK_SLEEVES = {"short": ["strev"], "mid": ["mom"], "long": ["cons"], "mixed": ["qual", "cons", "mom"]}
SEGMENTS = {"large": (10e9, float("inf")), "mid": (2e9, 10e9)}
SEG_LABEL = {"large": "Large cap (≥ $10B)", "mid": "Mid cap ($2–10B)"}
TRACKS = ["short", "mid", "long", "mixed"]
FALLBACK = {"short": "strev/none/vt18-ewma21/L1/none/r5", "mid": "mom/bear24v/vt18-ewma21/L1.25/sma200h/r5",
            "long": "cons/none/vt18-ewma21/L1.25/none/r5", "mixed": "qcm/bear24v/vt18-ewma21/L1.5/sma200h/r5"}
BLENDS = {"qcm": {"qual": 1 / 3, "cons": 1 / 3, "mom": 1 / 3}, "qc": {"qual": .5, "cons": .5}, "qm": {"qual": .5, "mom": .5}}
SLEEVE_TEXT = {
    "strev": "last month's biggest losers (bottom 30% by 21-session return), re-formed monthly",
    "mom": "12-2 month momentum leaders (top 30% by the return from 12 months to 1 month ago), re-formed monthly",
    "cons": "conservative investors (bottom 30% by total-asset growth over the last fiscal year), re-formed yearly",
    "qual": "most profitable (top 30% by operating income ÷ book equity), re-formed yearly",
    "qcm": "one third each: most profitable, conservative investors and momentum leaders",
}
HOLD = {"short": "about a month (sleeve re-formed monthly; exposure reset weekly)",
        "mid": "about a month (sleeve re-formed monthly; exposure reset weekly)",
        "long": "about a year (sleeve re-formed yearly; exposure reset weekly)",
        "mixed": "a month to a year (momentum part monthly, the rest yearly; exposure reset weekly)"}
HZ = {"short": "21", "mid": "63", "long": "252", "mixed": "63"}
LABEL = {"short": "Short-term", "mid": "Mid-term", "long": "Long-term", "mixed": "Mixed"}


def _universe() -> list[str]:
    from ..forecast.live import OUT as FOUT
    return pl.read_parquet(FOUT / "term_us.parquet", columns=["ticker"])["ticker"].unique().to_list()


def _fundamentals(tickers: list[str], today: date) -> pl.DataFrame:
    """Latest two fiscal years per ticker: operating profitability and asset growth (annual reports, known today)."""
    f = (pl.scan_parquet(REPO / "data/bronze/edgar/financials.parquet")
         .filter((pl.col("timeframe") == "annual") & pl.col("ticker").is_in(tickers))
         .select("ticker", "end_date", op="income_statement__operating_income_loss", eq="balance_sheet__equity",
                 assets="balance_sheet__assets")
         .collect().unique(["ticker", "end_date"]).sort(["ticker", "end_date"]))
    last = f.group_by("ticker").tail(2)
    cur = last.group_by("ticker").last()
    prev = last.group_by("ticker").first().select("ticker", assets_prev="assets", end_prev="end_date")
    return (cur.join(prev, on="ticker").filter(pl.col("end_date") > pl.col("end_prev"))
            .filter(pl.col("end_date") >= today - timedelta(days=550))
            .with_columns(opprof=pl.col("op") / pl.col("eq"), inv=pl.col("assets") / pl.col("assets_prev") - 1))


def _prices(tickers: list[str], n: int = 600) -> tuple:
    p = (pl.scan_parquet(REPO / "data/bronze/massive/ohlcv_all.parquet").filter(pl.col("ticker").is_in(tickers))
         .select("date", "ticker", "adj_close", "raw_close").collect())
    dates = sorted(p["date"].unique().to_list())[-n:]
    w = (p.filter(pl.col("date").is_in(dates)).pivot(on="ticker", index="date", values="adj_close").sort("date"))
    cols = [c for c in w.columns if c != "date"]
    raw = p.filter(pl.col("date") == dates[-1]).select("ticker", "raw_close")
    return w["date"].to_list(), cols, w.select(cols).to_numpy().astype(float), raw


def _ewm_vol(r: np.ndarray, com: float = 21) -> float:
    """Annualised volatility from an EWMA of squared daily returns (pandas adjust=True, com=21, as in the research)."""
    r = r[np.isfinite(r)]
    a = 1 / (1 + com)
    w = (1 - a) ** np.arange(len(r))[::-1]
    return float(math.sqrt(np.sum(w * r * r) / np.sum(w) * 252))


def _french_median_vol() -> float:
    """Long-run median of the market's 126-day volatility (Ken French daily market, 1926 →): the bear24v threshold."""
    f = REPO / "data/external/french/F-F_Research_Data_Factors_daily.csv"
    rows = []
    for line in f.read_text().splitlines():
        p = line.split(",")
        if p and p[0].strip().isdigit() and len(p[0].strip()) == 8 and len(p) >= 5:
            rows.append((float(p[1]) + float(p[4])) / 100)
    m = np.array(rows)
    v = np.sqrt(np.convolve(m * m, np.ones(126) / 126, "valid") * 252)   # ≈ the rolling 126-day std (mean ≈ 0)
    return float(np.median(v))


def _parse(code: str) -> dict:
    sl, crash, tgt, cap, trend, reb = code.split("/")
    return {"sleeve": sl, "crash": crash, "target": None if tgt == "static" else float(tgt.split("-")[0][2:]) / 100,
            "est": tgt.split("-")[1] if "-" in tgt else None, "L": float(cap[1:]), "trend": trend, "reb": int(reb[1:])}


def _exposure(c: dict, vol: float, sig: dict) -> tuple[float, bool, list[str]]:
    """The track overlay for today (RESEARCH_US_ENGINE §9): exposure = min(cap, target ÷ the sleeve's EWMA volatility)
    (or the cap when there is no target), halved below SPY's 200-day average under ``sma200h``; ``bear24v`` moves
    momentum to the market while SPY's 24-month return is negative AND its 126-day volatility is above the long-run
    median. Returns (exposure, momentum-to-market, plain-language notes)."""
    crash = c["crash"] == "bear24v" and sig["bear"] and sig["hivol"]
    if c["target"] is None:
        e, notes = c["L"], [f"fixed {c['L']:.0%}"]
    else:
        e = min(c["L"], c["target"] / vol) if vol > 0 else 1.0
        notes = [f"volatility target {c['target']:.0%} ÷ the sleeve's EWMA-21 volatility {vol:.1%}, capped at {c['L']:.0%}"]
    if c["trend"] == "sma200h":
        notes.append(f"halved while SPY is below its 200-day average (now {sig['spy_vs_sma200']:+.1%} from it"
                     + (": halved)" if sig["below"] else ": not halved)"))
        e *= 0.5 if sig["below"] else 1.0
    if c["crash"] == "bear24v":
        notes.append("momentum moved to the market when SPY's 24-month return is negative and its volatility is high"
                     + (" — ACTIVE now" if crash else " (not active now)"))
    return e, crash, notes


def _record(rep: dict, tr: str) -> dict:
    wf, ho = rep.get("walkforward", {}), rep.get("holdout", {})
    o, m = wf.get("spans", {}).get("oos", {}).get(tr, {}), wf.get("spans", {}).get("oos", {}).get("mkt", {})
    t = wf.get("tracks", {}).get(tr, {})
    h, hm = ho.get("french", {}).get(tr, {}), ho.get("french", {}).get("mkt", {})
    clean = ho.get("clean", {}).get(tr, True)
    if not o:
        return {"text": "Research track (docs/RESEARCH_US_ENGINE.md §9); its report is missing."}
    text = (f"Research track that did NOT pass its pass marks (docs/RESEARCH_US_ENGINE.md §9). Tested on Ken French's large+mid "
            f"('Big') portfolios, failed companies included, re-chosen each year with past data only: 1985–2024 "
            f"{o['cagr']:+.1%}/yr vs the market's {m.get('cagr', float('nan')):+.1%} (excess {t.get('excess_oos', 0):+.1%}/yr, t "
            f"{t.get('t_annual', 0):.1f}), Sharpe {o['sharpe']:.2f} vs {m.get('sharpe', float('nan')):.2f}, worst drawdown "
            f"{o['maxdd']:.0%} vs {m.get('maxdd', float('nan')):.0%}.")
    if h:
        text += (f" Holdout 2025-01 → 2026-09, run once{'' if clean else ' (not clean: momentum results from this period had been seen)'}: "
                 f"{h['cagr']:+.1%}/yr vs the market's {hm.get('cagr', float('nan')):+.1%}, worst drawdown {h['maxdd']:.0%} vs "
                 f"{hm.get('maxdd', float('nan')):.0%}.")
    fid = json.loads(FIDELITY.read_text()).get("sleeves", {}) if FIDELITY.exists() else {}
    cs = {s_: fid[s_]["corr_monthly_active"] for s_ in TRACK_SLEEVES[tr] if s_ in fid}
    if cs:
        worst = min(cs, key=cs.get)
        text += (f" This stock-level list vs the tested portfolio (§10.1, rebuilt on 1,000 surviving large names): monthly "
                 f"active-return correlation {', '.join(f'{k} {v:.2f}' for k, v in cs.items())} — "
                 + ("a faithful proxy." if cs[worst] >= 0.6 else
                    f"a LOOSE proxy ({worst} {cs[worst]:.2f} < 0.6): the record above is the portfolio's, not this list's."))
    text += " The large/mid split is not separately tested."
    return {"text": text, "fidelity_active_corr": cs, "walkforward_1985_2024": o, "market_1985_2024": m, "holdout": h, "holdout_clean": clean,
            "excess": t.get("excess_oos"), "t_annual": t.get("t_annual"), "pass": t.get("pass", False)}


def build(log=print) -> Path:
    t0 = time.time()
    today = date.today()
    rep = json.loads(REPORT.read_text()) if REPORT.exists() else {}
    codes = {tr: rep.get("holdout", {}).get("configs", {}).get(tr) or FALLBACK[tr] for tr in TRACKS}
    uni = _universe()
    det = (pl.read_parquet(REPO / "data/bronze/massive/details.parquet")
           .filter(pl.col("ticker").is_in(uni) & (pl.col("type") == "CS") & pl.col("market_cap").is_not_null())
           .select("ticker", "name", "market_cap", "list_date", sector="sic_description"))
    dates, cols, P, raw = _prices(uni + ["SPY"])
    ix = {c: i for i, c in enumerate(cols)}
    hist = (pl.scan_parquet(REPO / "data/bronze/massive/ohlcv_all.parquet").filter(pl.col("ticker").is_in(uni))
            .group_by("ticker").agg(pl.col("date").min().alias("first_bar")).collect())
    fund = _fundamentals(uni, today)
    five = today - timedelta(days=5 * 365)
    d = (det.join(hist, on="ticker", how="left").join(fund, on="ticker", how="left").join(raw, on="ticker", how="left")
         .with_columns(listed=pl.coalesce(pl.col("list_date").cast(pl.Utf8).str.slice(0, 10).str.to_date(strict=False), pl.col("first_bar"))))
    est = d.filter((pl.col("listed") <= five) & (pl.col("op") > 0) & (pl.col("eq") > 0) & (pl.col("raw_close") >= 5)
                   & pl.col("ticker").is_in(list(ix)))
    log(f"US universe {len(uni)} → {d.height} common stocks with a market cap → {est.height} established "
        f"(listed ≥ 5 years, operating income > 0, equity > 0, price ≥ $5)")

    tick = est["ticker"].to_list()
    col = np.array([ix[t] for t in tick])
    mc_now = est["market_cap"].to_numpy().astype(float)
    fixed = {"cons": (est["inv"].to_numpy().astype(float), False), "qual": (est["opprof"].to_numpy().astype(float), True)}
    with np.errstate(invalid="ignore", divide="ignore"):
        R = np.diff(np.log(P), axis=0)

        def sort_val(name: str, o: int) -> np.ndarray:   # the sleeve's sort variable for every established name at session −o
            if name in fixed:
                return fixed[name][0]
            a, b = {"strev": (21, 0), "mom": (252, 21)}[name]
            x0, x1 = P[-1 - a - o, col], P[-1 - b - o, col]
            return np.where((x0 > 0) & np.isfinite(x1), x1 / x0 - 1, np.nan)

    def sleeve(mask: np.ndarray, name: str, o: int = 0, crash: bool = False) -> dict[str, float]:
        """Value-weighted sleeve formed at session −o (o = 0: today) within the segment ``mask``; ``crash``: the
        momentum part is held as the market (SPY) instead."""
        if name == "mom" and crash:
            return {"SPY": 1.0}
        if name in BLENDS:
            out: dict[str, float] = {}
            for s_, w_ in BLENDS[name].items():
                for t, x in sleeve(mask, s_, o, crash).items():
                    out[t] = out.get(t, 0) + w_ * x
            return out
        v = sort_val(name, o)
        top = fixed[name][1] if name in fixed else name == "mom"
        ok = mask & np.isfinite(v)
        if ok.sum() < 10:
            return {}
        cut = np.quantile(v[ok], 0.7 if top else 0.3)
        pick = ok & ((v >= cut) if top else (v <= cut))
        mc = mc_now[pick] * P[-1 - o, col[pick]] / P[-1, col[pick]]   # market cap then ≈ today's × the price ratio
        mc = np.where(np.isfinite(mc), mc, 0)
        return {tick[i]: float(m / mc.sum()) for i, m in zip(np.flatnonzero(pick), mc) if m > 0}

    def held(w: dict[str, float], rows: slice) -> np.ndarray:
        W = np.array(list(w.values()))
        X = R[rows][:, [ix[t] for t in w]]
        ok = np.isfinite(X)
        return np.where(ok, X, 0) @ W / np.maximum(ok @ W, 1e-9)

    spy_r = np.diff(np.log(P[:, ix["SPY"]]))

    def series(mask: np.ndarray, name: str, crash: bool, n: int = 147) -> np.ndarray:
        """The sleeve's daily returns over the last ``n`` sessions, formed as the research did: price-sorted sleeves
        re-formed every 21 sessions with what was known then (so the formation month is not counted twice)."""
        if name == "mom" and crash:
            return spy_r[-n:]
        if name in BLENDS:
            return sum(w_ * series(mask, s_, crash, n) for s_, w_ in BLENDS[name].items())
        if name in fixed:
            return held(sleeve(mask, name), slice(-n, None))
        parts = []
        for o in range(n, 0, -21):
            w = sleeve(mask, name, o)
            parts.append(held(w, slice(-o, -o + 21 if o > 21 else None)) if w else np.zeros(min(21, o)))
        return np.concatenate(parts)[-n:]

    # market signals for the overlays (SPY; the volatility threshold from Ken French's market series)
    spy = P[:, ix["SPY"]]
    spy = spy[np.isfinite(spy)]
    lr = np.diff(np.log(spy))
    sig = {"below": bool(spy[-1] < spy[-200:].mean()), "bear": bool(lr[-504:].sum() < 0) if len(lr) >= 504 else False,
           "vol126": float(np.std(lr[-126:]) * math.sqrt(252)), "median_vol": _french_median_vol()}
    sig["hivol"] = sig["vol126"] > sig["median_vol"]
    sig["spy_vs_sma200"] = float(spy[-1] / spy[-200:].mean() - 1)
    sig["spy_24m"] = float(math.expm1(lr[-504:].sum())) if len(lr) >= 504 else None

    out = {"as_of": str(dates[-1]), "built": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "signals": sig, "segments": {}, "tracks": {}}
    for seg, (lo, hi) in SEGMENTS.items():
        mask = (mc_now >= lo) & (mc_now < hi)
        out["segments"][seg] = {"label": SEG_LABEL[seg], "established": int(mask.sum()),
                                "all": d.filter((pl.col("market_cap") >= lo) & (pl.col("market_cap") < hi)).height}
        for tr in TRACKS:
            c = _parse(codes[tr])
            crash = c["crash"] == "bear24v" and sig["bear"] and sig["hivol"]
            w = sleeve(mask, c["sleeve"], crash=crash)
            vol = _ewm_vol(series(mask, c["sleeve"], crash)) if w else float("nan")
            E, crash, notes = _exposure(c, vol, sig)
            key = f"{seg}-{tr}"
            out["tracks"][key] = {
                "segment": seg, "term": tr, "label": f"{SEG_LABEL[seg].split(' (')[0]} · {LABEL[tr]}", "code": codes[tr],
                "strategy": SLEEVE_TEXT.get(c["sleeve"], c["sleeve"]), "hz": HZ[tr],
                "rule": (f"Established US companies, {SEG_LABEL[seg][0].lower() + SEG_LABEL[seg][1:]}: {SLEEVE_TEXT.get(c['sleeve'], c['sleeve'])}; "
                         f"value-weighted. Exposure today {E:.0%}: " + "; ".join(notes)),
                "holding_period": HOLD[tr], "chosen_by": "walk-forward rule (RESEARCH_US_ENGINE §9; its 2024 choice)",
                "exposure": round(E, 4), "momentum_to_market": crash, "n_names": len(w), "evidence": _record(rep, tr),
                "weights": {t: round(x, 6) for t, x in sorted(w.items(), key=lambda kv: -kv[1])}}
            log(f"  {key:12s} {codes[tr]:42s} {len(w):4d} names · exposure {E:.0%}")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "latest.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, default=str))
    tmp.replace(path)
    log(f"US tracks → {path} ({time.time() - t0:.0f}s)")
    return path


def load() -> dict:
    f = OUT / "latest.json"
    return json.loads(f.read_text()) if f.exists() else {}
