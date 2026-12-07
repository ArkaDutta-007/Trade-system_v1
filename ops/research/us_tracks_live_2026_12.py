"""RESEARCH_US_ENGINE §10.1: does the stock-level build of the §9 sleeves (the alpha/us_tracks.py rules) track the
Ken French Big portfolios that carry the evidence? And each track's overlay applied identically to both.

Data: ohlcv_deep (1,000 of today's large names, 1995 →: survivors, so our return levels are biased up; co-movement is
the test), EDGAR annual fundamentals (filed 2009 →), market cap ≈ today's × the adjusted-price ratio.

    python ops/research/us_tracks_live_2026_12.py run     → reports/alpha/us_tracks_live.json
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "ops/research"))
from longrun_2026_11 import french  # noqa: E402

OUT = REPO / "reports/alpha/us_tracks_live.json"
VW = "Average Value Weighted Returns -- Daily"
FRENCH = {"qual": ("6_Portfolios_ME_OP_2x3_daily.csv", "Average Value Weighted Returns -- Monthly", "BIG HiOP"),
          "cons": ("6_Portfolios_ME_INV_2x3_daily.csv", VW, "BIG LoINV"),
          "mom": ("6_Portfolios_ME_Prior_12_2_Daily.csv", VW, "BIG HiPRIOR"),
          "strev": ("6_Portfolios_ME_Prior_1_0_Daily.csv", VW, "BIG LoPRIOR")}
CONFIGS = {"short": "strev/none/vt18-ewma21/L1/none/r5", "mid": "mom/bear24v/vt18-ewma21/L1.25/sma200h/r5",
           "long": "cons/none/vt18-ewma21/L1.25/none/r5", "mixed": "qcm/bear24v/vt18-ewma21/L1.5/sma200h/r5"}
BLEND = {"qcm": {"qual": 1 / 3, "cons": 1 / 3, "mom": 1 / 3}}


def load():
    p = (pl.scan_parquet(REPO / "data/bronze/massive/ohlcv_deep.parquet").filter(pl.col("date") >= pl.date(1990, 1, 1))
         .select("date", "ticker", "adj_close", raw="close").collect())
    P = p.pivot(on="ticker", index="date", values="adj_close").sort("date")
    R = p.pivot(on="ticker", index="date", values="raw").sort("date").select(P.columns)
    dates = P["date"].to_list()
    tick = [c for c in P.columns if c != "date"]
    A = P.select(tick).to_numpy().astype(float)
    RAW = R.select(tick).to_numpy().astype(float)
    det = pl.read_parquet(REPO / "data/bronze/massive/details.parquet", columns=["ticker", "market_cap"]).drop_nulls()
    mc = dict(det.iter_rows())
    last = np.array([A[np.flatnonzero(np.isfinite(A[:, j]))[-1], j] if np.isfinite(A[:, j]).any() else np.nan for j in range(len(tick))])
    MC = np.array([mc.get(t, np.nan) for t in tick])[None, :] * A / last[None, :]
    first = np.array([np.argmax(np.isfinite(A[:, j])) for j in range(len(tick))])
    return dates, tick, A, RAW, MC, first


def fundamentals(tick: list[str]) -> dict:
    f = (pl.scan_parquet(REPO / "data/bronze/edgar/financials.parquet")
         .filter((pl.col("timeframe") == "annual") & pl.col("ticker").is_in(tick))
         .select("ticker", "end_date", "filing_date", op="income_statement__operating_income_loss", eq="balance_sheet__equity",
                 assets="balance_sheet__assets").collect().unique(["ticker", "end_date"]).sort(["ticker", "end_date"]))
    f = f.with_columns(filed=pl.coalesce("filing_date", pl.col("end_date") + pl.duration(days=90)),
                       ap=pl.col("assets").shift(1).over("ticker"), ep=pl.col("end_date").shift(1).over("ticker"))
    f = f.with_columns(inv=pl.when((pl.col("end_date") - pl.col("ep")).dt.total_days().is_between(300, 430))
                       .then(pl.col("assets") / pl.col("ap") - 1), prof=pl.col("op") / pl.col("eq"))
    out = {}
    for (t,), g in f.partition_by("ticker", as_dict=True).items():
        out[t] = (g["filed"].to_numpy().astype("datetime64[D]"), g["op"].to_numpy().astype(float), g["eq"].to_numpy().astype(float),
                  g["inv"].to_numpy().astype(float), g["prof"].to_numpy().astype(float))
    return out


def at(fund: dict, tick: list[str], day) -> tuple[np.ndarray, ...]:
    """op, eq, inv, prof of the latest annual report filed by ``day`` (NaN if none)."""
    d = np.datetime64(day, "D")
    res = np.full((4, len(tick)), np.nan)
    for j, t in enumerate(tick):
        x = fund.get(t)
        if x is None:
            continue
        k = np.searchsorted(x[0], d, side="right") - 1
        if k >= 0:
            res[:, j] = [x[1][k], x[2][k], x[3][k], x[4][k]]
    return tuple(res)


def sleeve_returns(name: str, dates, tick, A, RAW, MC, first, fund) -> pd.Series:
    Af = pd.DataFrame(A).ffill().to_numpy()            # value a stopped name at its last price (held as cash)
    months = np.array([d.year * 12 + d.month for d in dates])
    ends = np.flatnonzero(np.diff(months, append=months[-1] + 1) != 0)
    if name in ("cons", "qual"):
        ends = np.array([i for i in ends if dates[i].month == 6 and dates[i].year >= 2010])
    else:
        ends = ends[[dates[i].year >= 1996 for i in ends]]
    out = {}
    for k, f in enumerate(ends):
        nxt = ends[k + 1] if k + 1 < len(ends) else len(dates) - 1
        if nxt <= f:
            continue
        ok = (f - first >= 1260) & (RAW[f] >= 5) & np.isfinite(MC[f]) & np.isfinite(A[f])
        if dates[f].year > 2010 or (dates[f].year == 2010 and dates[f].month >= 6):
            op, eq, inv, prof = at(fund, tick, dates[f])
            ok &= (op > 0) & (eq > 0)
        if name == "strev":
            v, top = A[f] / A[f - 21] - 1, False
        elif name == "mom":
            v, top = A[f - 21] / A[f - 252] - 1, True
        elif name == "cons":
            v, top = inv, False
        else:
            v, top = prof, True
        ok &= np.isfinite(v)
        if ok.sum() < 20:
            continue
        cut = np.quantile(v[ok], 0.7 if top else 0.3)
        pick = ok & ((v >= cut) if top else (v <= cut))
        cols = np.flatnonzero(pick)
        w = MC[f, cols] / MC[f, cols].sum()
        val = (Af[f:nxt + 1, cols] / Af[f, cols]) @ w      # buy-and-hold value, 1 at formation
        for i in range(1, len(val)):
            out[dates[f + i]] = val[i] / val[i - 1] - 1
    return pd.Series(out).sort_index()


def overlay(r: pd.DataFrame, mkt: pd.Series, code: str) -> pd.Series:
    """The track's overlay on a sleeve-component frame ``r`` (columns = components), no costs, exposure reset every
    ``reb`` sessions from the previous day's information."""
    sl, crash, tgt, cap, trend, reb = code.split("/")
    L, reb = float(cap[1:]), int(reb[1:])
    target = float(tgt.split("-")[0][2:]) / 100
    lm = np.log1p(mkt)
    bear = lm.rolling(504).sum() < 0
    mvol = mkt.rolling(126).std() * math.sqrt(252)
    hivol = mvol > mvol.expanding(252).median()
    below = (1 + mkt).cumprod() < (1 + mkt).cumprod().rolling(200).mean()
    wts = BLEND.get(sl, {sl: 1.0})
    st = (bear & hivol).astype(float) if crash == "bear24v" else pd.Series(0.0, index=mkt.index)
    B = sum(w * (r[c] * (1 - st) + mkt * st if c == "mom" else r[c]) for c, w in wts.items())
    vol = np.sqrt((B ** 2).ewm(com=21).mean() * 252).shift(1)
    E = (target / vol).clip(upper=L).fillna(1.0)
    if trend == "sma200h":
        E = E * np.where(below.shift(1).fillna(False), 0.5, 1.0)
    E = E.iloc[(np.arange(len(E)) // reb) * reb].set_axis(E.index)
    return E * B


def stats(x: pd.Series) -> dict:
    x = x.dropna()
    v = (1 + x).cumprod()
    yrs = len(x) / 252
    return {"cagr": float(v.iloc[-1] ** (1 / yrs) - 1), "vol": float(x.std() * math.sqrt(252)),
            "sharpe": float(x.mean() / x.std() * math.sqrt(252)), "maxdd": float((v / v.cummax() - 1).min()),
            "start": str(x.index[0].date()), "end": str(x.index[-1].date())}


def run() -> None:
    t0 = time.time()
    dates, tick, A, RAW, MC, first = load()
    fund = fundamentals(tick)
    print(f"{len(tick)} names, {len(dates)} sessions, fundamentals for {len(fund)} ({time.time() - t0:.0f}s)", flush=True)
    ff = french("F-F_Research_Data_Factors_daily.csv", None)
    mkt = ff["Mkt-RF"] + ff["RF"]
    ours, theirs, res = {}, {}, {"sleeves": {}, "tracks": {}}
    for s, (fn, sec, col) in FRENCH.items():
        ours[s] = sleeve_returns(s, dates, tick, A, RAW, MC, first, fund)
        ours[s].index = pd.to_datetime(ours[s].index)
        theirs[s] = french(fn, sec)[col]
        j = pd.concat({"ours": ours[s], "french": theirs[s], "mkt": mkt}, axis=1).dropna()
        mo = (1 + j).resample("ME").prod() - 1
        act = mo[["ours", "french"]].sub(mo["mkt"], axis=0)
        te = (j["ours"] - j["french"]).std() * math.sqrt(252)
        res["sleeves"][s] = {"french": col, "days": len(j), "start": str(j.index[0].date()), "end": str(j.index[-1].date()),
                             "corr_daily": float(j["ours"].corr(j["french"])), "corr_monthly_active": float(act["ours"].corr(act["french"])),
                             "tracking_error": float(te), "ours": stats(j["ours"]), "french_": stats(j["french"]), "market": stats(j["mkt"]),
                             "faithful": bool(act["ours"].corr(act["french"]) >= 0.6)}
        x = res["sleeves"][s]
        print(f"{s:6s} vs {col:12s} {x['start']}→{x['end']} | daily corr {x['corr_daily']:.3f} | monthly ACTIVE corr "
              f"{x['corr_monthly_active']:.3f} | TE {te:.1%} | ours {x['ours']['cagr']:+.1%} french {x['french_']['cagr']:+.1%} "
              f"mkt {x['market']['cagr']:+.1%} → {'faithful' if x['faithful'] else 'LOOSE proxy'}", flush=True)
    OS, FS = pd.DataFrame(ours), pd.DataFrame(theirs)
    for tr, code in CONFIGS.items():
        comps = list(BLEND.get(code.split("/")[0], {code.split("/")[0]: 1}))
        idx = OS[comps].dropna().index.intersection(FS[comps].dropna().index).intersection(mkt.index)
        a = overlay(OS.loc[idx, comps], mkt.loc[idx], code).iloc[252:]
        b = overlay(FS.loc[idx, comps], mkt.loc[idx], code).iloc[252:]
        res["tracks"][tr] = {"code": code, "ours": stats(a), "french": stats(b), "market": stats(mkt.loc[a.index]),
                             "corr_daily": float(a.corr(b))}
        z = res["tracks"][tr]
        print(f"track {tr:5s} {z['ours']['start']}→{z['ours']['end']} | ours {z['ours']['cagr']:+.1%} SR {z['ours']['sharpe']:.2f} DD "
              f"{z['ours']['maxdd']:.0%} | french {z['french']['cagr']:+.1%} SR {z['french']['sharpe']:.2f} DD {z['french']['maxdd']:.0%} | "
              f"mkt {z['market']['cagr']:+.1%} DD {z['market']['maxdd']:.0%} | corr {z['corr_daily']:.3f}", flush=True)
    OUT.write_text(json.dumps(res, indent=1))
    print(f"→ {OUT} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    {"run": run}[sys.argv[1]]()
