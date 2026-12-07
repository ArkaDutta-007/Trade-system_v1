"""US tracks on established large and mid caps (docs/RESEARCH_US_ENGINE.md §9, pre-registered 2026-12-06).

Sleeves are Ken French "Big" portfolios (above the NYSE median market cap, value-weighted, CRSP with delisting
returns): profitability, conservative investment, value, momentum, short- and long-term reversal, and blends.
The overlay engine is the one validated in us_engine_2026_12.py.

  python ops/research/us_tracks_2026_12.py grid          # 1,350 configurations, 1964–2024
  python ops/research/us_tracks_2026_12.py select        # balanced rule per track (fixed sample)
  python ops/research/us_tracks_2026_12.py walkforward   # real-time choice per track, 1985–2024 out of sample
  python ops/research/us_tracks_2026_12.py stats         # SPA, PBO, deflated Sharpe per track
  python ops/research/us_tracks_2026_12.py forward       # 1,000,000 ten-year paths per track pick
  python ops/research/us_tracks_2026_12.py holdout       # once: 2025-01 → 2026-09, ETFs → 2026-12-04
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
import us_engine_2026_12 as U  # noqa: E402
from longrun_2026_11 import french  # noqa: E402

REPO, DEV_ = U.REPO, U.DEV_
OUT = REPO / "data/gold/us_tracks"
OUT.mkdir(parents=True, exist_ok=True)
REP = REPO / "reports/alpha/us_tracks.json"
DEV = ("1964-01-01", "2024-12-31")
ERAS = {"E1": ("1964-01-01", "1981-12-31"), "E2": ("1982-01-01", "1999-12-31"),
        "E3": ("2000-01-01", "2014-12-31"), "E4": ("2015-01-01", "2024-12-31")}
HOLD = ("2025-01-01", "2026-09-30")
VW = "Average Value Weighted Returns -- Daily"
SRC = {"qual": ("6_Portfolios_ME_OP_2x3_daily.csv", "Average Value Weighted Returns -- Monthly", "BIG HiOP"),  # mislabelled daily file
       "cons": ("6_Portfolios_ME_INV_2x3_daily.csv", VW, "BIG LoINV"),
       "val": ("6_Portfolios_2x3_Daily.csv", VW, "BIG HiBM"),
       "mom": ("6_Portfolios_ME_Prior_12_2_Daily.csv", VW, "BIG HiPRIOR"),
       "strev": ("6_Portfolios_ME_Prior_1_0_Daily.csv", VW, "BIG LoPRIOR"),
       "ltrev": ("6_Portfolios_ME_Prior_60_13_Daily.csv", VW, "BIG LoPRIOR")}
COMPS = ["mkt", *SRC]
DRAG = {"mkt": 0.0003, "qual": 0.003, "cons": 0.003, "val": 0.003, "ltrev": 0.003, "mom": 0.006, "strev": 0.02}
SLEEVES = {"mkt": {"mkt": 1.0}, "qual": {"qual": 1.0}, "cons": {"cons": 1.0}, "val": {"val": 1.0}, "mom": {"mom": 1.0},
           "strev": {"strev": 1.0}, "ltrev": {"ltrev": 1.0}, "qc": {"qual": .5, "cons": .5}, "qm": {"qual": .5, "mom": .5},
           "qvm": {"qual": 1 / 3, "val": 1 / 3, "mom": 1 / 3}, "qcm": {"qual": 1 / 3, "cons": 1 / 3, "mom": 1 / 3}}
TRACKS = {"short": ["strev"], "mid": ["mom", "qm"], "long": ["qual", "cons", "val", "ltrev", "qc"], "mixed": ["qvm", "qcm"]}
TARGETS = [0.15, 0.18, None]
ESTS = ["ewma21", "blend"]
CAPS = [1.0, 1.25, 1.5]
TRENDS = ["none", "sma200", "sma200h"]
REBS = [5, 21]
MKT = dict(sleeve="mkt", crash="none", target=None, est=None, L=1.0, trend="none", reb=5)
COMBO = {"long": .5, "mid": .3, "short": .2}


def configs() -> list[dict]:
    rules = [(t, e) for t in TARGETS[:2] for e in ESTS] + [(None, None)]
    out = []
    for s, comp in SLEEVES.items():
        for cr in (["none", "bear24v"] if "mom" in comp else ["none"]):
            out += [dict(sleeve=s, crash=cr, target=t, est=e, L=L, trend=tr, reb=k)
                    for (t, e) in rules for L in CAPS for tr in TRENDS for k in REBS]
    return out


def name(c: dict) -> str:
    t = "static" if c["target"] is None else f"vt{int(c['target'] * 100)}-{c['est']}"
    return f"{c['sleeve']}/{c['crash']}/{t}/L{c['L']:g}/{c['trend']}/r{c['reb']}"


def key(c: dict) -> tuple:
    return (c["sleeve"], c["crash"], c["target"], c["est"], c["L"], c["trend"], c["reb"])


def track_of(sleeve: str) -> str | None:
    return next((t for t, ss in TRACKS.items() if sleeve in ss), None)


def load(end: str = DEV[1]) -> pd.DataFrame:
    ff = french("F-F_Research_Data_Factors_daily.csv", None)
    cols = {"mkt": ff["Mkt-RF"] + ff["RF"], "rf": ff["RF"]}
    for k, (f, sec, col) in SRC.items():
        cols[k] = french(f, sec)[col]
    df = pd.DataFrame(cols).dropna().loc[:end]
    df["dpy"] = df.groupby(df.index.year)["mkt"].transform("size").astype(float)
    yrs = sorted(set(df.index.year))
    if pd.Timestamp(end) < pd.Timestamp(f"{yrs[-1]}-12-24"):
        df.loc[df.index.year == yrs[-1], "dpy"] = float((df.index.year == yrs[-2]).sum())
    df.loc[df.index.year == yrs[0], "dpy"] = float((df.index.year == yrs[1]).sum())
    return df


def tensors(df: pd.DataFrame, dtype=torch.float64) -> dict:
    return {c: torch.tensor(df[c].to_numpy(), dtype=dtype, device=DEV_)[None, :] for c in [*COMPS, "rf", "dpy"]}


class Engine:
    """Multi-component version of us_engine_2026_12.Engine: the sleeve is a fixed blend of Big portfolios; the
    crash rule moves the momentum component's weight to the market in the bear-and-volatile state."""

    def __init__(self, X: dict, med):
        self.X = X
        self.sig = U.signals({"mkt": X["mkt"], "rf": X["rf"], "bighi": X["mom"], "dpy": X["dpy"]}, med)
        self.T = X["mkt"].shape[-1]
        self._a, self._v = {}, {}

    def alloc(self, sleeve: str, crash: str) -> dict:
        k = (sleeve, crash)
        if k not in self._a:
            M = self.X["mkt"]
            a = {c: torch.full_like(M, w) for c, w in SLEEVES[sleeve].items()}
            if crash == "bear24v" and "mom" in a:
                st = (self.sig["bear"] & self.sig["hivol"]).to(M.dtype)
                a["mkt"] = a.get("mkt", torch.zeros_like(M)) + a["mom"] * st
                a["mom"] = a["mom"] * (1 - st)
            self._a[k] = a
        return self._a[k]

    def net(self, c: str) -> torch.Tensor:
        return self.X[c] - DRAG[c] / self.X["dpy"]

    def vol(self, sleeve: str, crash: str, est: str) -> torch.Tensor:
        k = (sleeve, crash, est)
        if k not in self._v:
            B = sum(w * self.net(c) for c, w in self.alloc(sleeve, crash).items())
            r2 = B * B
            v = U.ewm(r2, 21) if est == "ewma21" else (U.ewm(r2, 5) + U.ewm(r2, 21) + U.ewm(r2, 126)) / 3
            v[..., :21] = float("nan")
            self._v[k] = U.lag((v * self.X["dpy"]).sqrt(), fill=float("nan"))
        return self._v[k]

    def returns(self, c: dict) -> torch.Tensor:
        X, s = self.X, self.sig
        M = X["mkt"]
        a = self.alloc(c["sleeve"], c["crash"])
        E = torch.full_like(M, c["L"]) if c["target"] is None else \
            torch.nan_to_num(c["target"] / self.vol(c["sleeve"], c["crash"], c["est"]), nan=1.0).clamp(max=c["L"])
        if c["trend"] == "sma200":
            E = E * (~s["below"]).to(M.dtype)
        elif c["trend"] == "sma200h":
            E = E * torch.where(s["below"], 0.5, 1.0).to(M.dtype)
        idx = (torch.arange(self.T, device=M.device) // c["reb"]) * c["reb"]
        E = E[..., idx]
        R = (1 - E) * X["rf"] - torch.relu(E - 1) * U.SPREAD / X["dpy"]
        for comp, w in a.items():
            x = E * w[..., idx]
            dx = torch.nn.functional.pad((x[..., 1:] - x[..., :-1]).abs(), (1, 0))
            R = R + x * self.net(comp) - U.TC * dx
        return R


def historical_engine(df: pd.DataFrame) -> Engine:
    X = tensors(df)
    mvol = U.rstd(X["mkt"], 126)[0].cpu().numpy()
    med = pd.Series(mvol).expanding(min_periods=252).median().to_numpy()
    return Engine(X, torch.tensor(med, dtype=torch.float64, device=DEV_)[None, :])


# ---------------------------------------------------------------- grid and the balanced rule

def grid():
    t0 = time.time()
    df = load()
    eng = historical_engine(df)
    cfgs = configs()
    i0 = df.index.searchsorted(pd.Timestamp(DEV[0]))
    lr = np.empty((len(cfgs), len(df) - i0), dtype=np.float32)
    for i, c in enumerate(cfgs):
        lr[i] = torch.log1p(eng.returns(c))[0, i0:].float().cpu().numpy()
    np.save(OUT / "grid_logret.npy", lr)
    dev = df.iloc[i0:]
    dev.to_parquet(OUT / "grid_rows.parquet")
    tab = U.table(lr, dev, cfgs, {"dev": DEV, **ERAS})
    tab["name"] = [name(c) for c in cfgs]
    tab["track"] = [track_of(c["sleeve"]) for c in cfgs]
    tab.to_parquet(OUT / "grid_metrics.parquet")
    print(f"grid: {len(cfgs)} configurations × {lr.shape[1]:,} sessions in {time.time() - t0:.0f}s")
    m = tab[tab.name == name(MKT)].iloc[0]
    print(f"market 1964–2024: CAGR {m.dev_cagr:.3f} vol {m.dev_vol:.3f} DD {m.dev_maxdd:.3f}; eras " +
          " ".join(f"{e} {m[f'{e}_cagr']:.3f}" for e in ERAS))
    plain = tab[(tab.target.isna()) & (tab.L == 1) & (tab.trend == "none") & (tab.crash == "none") & (tab.reb == 5)]
    print(plain[["name", "dev_cagr", "dev_vol", "dev_maxdd", "dev_sharpe", *[f"{e}_cagr" for e in ERAS]]].round(3).to_string())


def neighbours(c: dict, index: dict) -> list[int]:
    out = []

    def add(**ch):
        d = dict(c, **ch)
        if "mom" not in SLEEVES[d["sleeve"]]:
            d["crash"] = "none"
        if d["target"] is None:
            d["est"] = None
        k = key(d)
        if k in index and k != key(c):
            out.append(index[k])

    for s in TRACKS[track_of(c["sleeve"])] if track_of(c["sleeve"]) else []:
        add(sleeve=s)
    if "mom" in SLEEVES[c["sleeve"]]:
        add(crash="bear24v" if c["crash"] == "none" else "none")
    ti = TARGETS.index(c["target"])
    for j in (ti - 1, ti + 1):
        if 0 <= j < len(TARGETS):
            if TARGETS[j] is None:
                add(target=None)
            elif c["target"] is None:
                for e in ESTS:
                    add(target=TARGETS[j], est=e)
            else:
                add(target=TARGETS[j])
    if c["target"] is not None:
        for e in ESTS:
            add(est=e)
    for lst, f in ((CAPS, "L"), (REBS, "reb")):
        i = lst.index(c[f])
        for j in (i - 1, i + 1):
            if 0 <= j < len(lst):
                add(**{f: lst[j]})
    for tr in TRENDS:
        add(trend=tr)
    return sorted(set(out))


def balanced(ex: np.ndarray, dd_ok: np.ndarray, vol_ok: np.ndarray, era_ex: np.ndarray, members: list[int],
             nb: dict[int, list[int]]) -> int | None:
    """The balanced rule among ``members`` (one track): admissible = drawdown and volatility limits and ahead of
    the market in ≥ ceil(¾·eras) eras; objective = plateau mean of the excess (inadmissible neighbours count as
    min(excess, 0)). ``era_ex``: (K, n_eras) excess per available era."""
    need = math.ceil(0.75 * era_ex.shape[1])
    ok = dd_ok & vol_ok & ((era_ex > 0).sum(1) >= need)
    contrib = np.where(ok, ex, np.minimum(ex, 0.0))
    best, score = None, -np.inf
    for i in members:
        if ok[i]:
            s = contrib[[i] + nb[i]].mean()
            if s > score:
                best, score = i, s
    return best


def select():
    tab = pd.read_parquet(OUT / "grid_metrics.parquet")
    cfgs = configs()
    index = {key(c): i for i, c in enumerate(cfgs)}
    nb = {i: neighbours(c, index) for i, c in enumerate(cfgs)}
    m = tab[tab.name == name(MKT)].iloc[0]
    eras = list(ERAS)
    ex = (tab.dev_cagr - m.dev_cagr).to_numpy()
    dd_ok = np.all([(tab[f"{e}_maxdd"] >= m[f"{e}_maxdd"] - 1e-12).to_numpy() for e in eras], axis=0)
    vol_ok = (tab.dev_vol <= 1.1 * m.dev_vol).to_numpy()
    era_ex = np.stack([(tab[f"{e}_cagr"] - m[f"{e}_cagr"]).to_numpy() for e in eras], 1)
    rep = {}
    for tr in TRACKS:
        members = [i for i, c in enumerate(cfgs) if track_of(c["sleeve"]) == tr]
        i = balanced(ex, dd_ok, vol_ok, era_ex, members, nb)
        n_ok = int(sum(dd_ok[j] and vol_ok[j] and (era_ex[j] > 0).sum() >= 3 for j in members))
        if i is None:
            rep[tr] = {"pick": None, "n_admissible": 0, "n": len(members)}
            print(f"{tr:6s}: no admissible configuration of {len(members)}")
            continue
        r = tab.iloc[i]
        rep[tr] = {"pick": r["name"], "index": i, "n_admissible": n_ok, "n": len(members),
                   **{f"{s}_{q}": float(r[f"{s}_{q}"]) for s in ["dev", *eras] for q in ("cagr", "sharpe", "maxdd", "vol")}}
        eras_txt = " ".join(f"{r[e + '_cagr'] - m[e + '_cagr']:+.3f}" for e in eras)
        print(f"{tr:6s}: {r['name']:42s} CAGR {r.dev_cagr:.3f} (mkt {m.dev_cagr:.3f}) Sharpe {r.dev_sharpe:.2f} DD {r.dev_maxdd:.2f} "
              f"| eras {eras_txt} | admissible {n_ok}/{len(members)}")
    U_save(REP, "select", rep)


# ---------------------------------------------------------------- walk-forward

def prefix_stats(lr: np.ndarray, dates: pd.DatetimeIndex, eras: dict) -> dict:
    """Per configuration, at each year-end: cumulative log return, sums for volatility, and per era the running
    max drawdown and cumulative log return from the era's start (sampled at the year-end)."""
    years = sorted(set(dates.year))
    ie = np.array([np.flatnonzero(dates.year == y)[-1] for y in years])
    K = lr.shape[0]
    out = {"years": years, "ie": ie, "S1": np.empty((K, len(ie))), "CS": np.empty((K, len(ie))), "CS2": np.empty((K, len(ie))),
           "eS1": {e: np.empty((K, len(ie))) for e in eras}, "eDD": {e: np.empty((K, len(ie))) for e in eras}}
    t = torch.tensor(ie, device=DEV_)
    for lo in range(0, K, 500):
        x = torch.tensor(lr[lo:lo + 500], dtype=torch.float64, device=DEV_)
        cum = torch.cumsum(x, 1)
        simple = torch.expm1(x)
        out["S1"][lo:lo + 500] = cum[:, t].cpu().numpy()
        out["CS"][lo:lo + 500] = torch.cumsum(simple, 1)[:, t].cpu().numpy()
        out["CS2"][lo:lo + 500] = torch.cumsum(simple * simple, 1)[:, t].cpu().numpy()
        for e, (a, b) in eras.items():
            i0, i1 = dates.searchsorted(pd.Timestamp(a)), dates.searchsorted(pd.Timestamp(b), side="right")
            seg = torch.zeros_like(x)
            seg[:, i0:i1] = x[:, i0:i1]
            c = torch.cumsum(seg, 1)
            peak = torch.cummax(torch.cat([torch.zeros_like(c[:, :1]), c], 1), 1).values[:, 1:]
            dd = torch.cummin(c - peak, 1).values
            out["eS1"][e][lo:lo + 500] = c[:, t].cpu().numpy()
            out["eDD"][e][lo:lo + 500] = dd[:, t].cpu().numpy()
        del x, cum, simple
    return out


def walkforward(first: int = 1984, switch_cost: float = 0.002):
    lr = np.load(OUT / "grid_logret.npy")
    rows = pd.read_parquet(OUT / "grid_rows.parquet")
    dates = rows.index
    cfgs = configs()
    names = [name(c) for c in cfgs]
    index = {key(c): i for i, c in enumerate(cfgs)}
    nb = {i: neighbours(c, index) for i, c in enumerate(cfgs)}
    im = names.index(name(MKT))
    P = prefix_stats(lr, dates, ERAS)
    years, ie = P["years"], P["ie"]
    n = ie + 1.0
    span = np.array([((dates[j] - dates[0]).days + 1) / 365.25 for j in ie])
    cagr = np.expm1(P["S1"] / span)
    vol = np.sqrt(np.maximum(P["CS2"] / n - (P["CS"] / n) ** 2, 0) * n / (n - 1)) * np.sqrt(n / span)
    picks = {tr: {} for tr in TRACKS}
    for j, y in enumerate(years):
        if y < first:
            continue
        avail = [e for e, (a, b) in ERAS.items() if (min(pd.Timestamp(b), dates[ie[j]]) - pd.Timestamp(a)).days >= 5 * 365]
        era_ex = []
        dd_ok = np.ones(len(cfgs), bool)
        for e in avail:
            a, b = ERAS[e]
            end = min(pd.Timestamp(b), dates[ie[j]])
            yrs_e = ((end - pd.Timestamp(a)).days + 1) / 365.25
            g = np.expm1(P["eS1"][e][:, j] / yrs_e)
            era_ex.append(g - g[im])
            dd_ok &= P["eDD"][e][:, j] >= P["eDD"][e][im, j] - 1e-12
        era_ex = np.stack(era_ex, 1)
        vol_ok = vol[:, j] <= 1.1 * vol[im, j]
        ex = cagr[:, j] - cagr[im, j]
        for tr in TRACKS:
            members = [i for i, c in enumerate(cfgs) if track_of(c["sleeve"]) == tr]
            picks[tr][y] = balanced(ex, dd_ok, vol_ok, era_ex, members, nb)
    tracks = {}
    for tr, pk in picks.items():
        out = np.full(len(dates), np.nan)
        prev = None
        for y in range(first, years[-1]):
            d = np.flatnonzero(dates.year == y + 1)
            c = pk[y]
            out[d] = lr[c, d] if c is not None else np.log1p(rows["rf"].to_numpy()[d])   # no admissible pick → T-bills
            if prev is not None and c != prev:
                out[d[0]] += math.log(1 - switch_cost)
            prev = c
        tracks[tr] = out
    tracks["mkt"] = lr[im].astype(float)
    simple = {k: np.expm1(v) for k, v in tracks.items()}
    tracks["combo"] = np.log1p(sum(w * simple[k] for k, w in COMBO.items()))
    tracks["equal4"] = np.log1p(sum(simple[k] for k in TRACKS) / 4)
    rep = {"first_oos_year": first + 1, "spans": {}, "picks": {}, "tracks": {}}
    spans = {"oos": (f"{first + 1}-01-01", DEV[1]), "1985_1999": ("1985-01-01", "1999-12-31"), "E3": ERAS["E3"], "E4": ERAS["E4"]}
    keys = list(tracks)
    rf = torch.tensor(rows["rf"].to_numpy()[None, :], dtype=torch.float64, device=DEV_)
    full = torch.tensor(np.nan_to_num(np.stack([tracks[k] for k in keys])), dtype=torch.float64, device=DEV_)
    for sp, (a, b) in spans.items():
        m = U.metrics(full, rf, dates, a, b)
        rep["spans"][sp] = {k: {q: float(v[i]) for q, v in m.items()} for i, k in enumerate(keys)}
    ann = pd.DataFrame({k: pd.Series(v, index=dates) for k, v in tracks.items()}).loc[f"{first + 1}":].groupby(lambda d: d.year).sum()
    o, e4 = rep["spans"]["oos"], rep["spans"]["E4"]
    for k in [*TRACKS, "combo", "equal4"]:
        x = ann[k] - ann["mkt"]
        t = float(x.mean() / x.std(ddof=1) * math.sqrt(len(x))) if x.std() > 0 else 0.0
        exc = o[k]["cagr"] - o["mkt"]["cagr"]
        rep["tracks"][k] = {"excess_oos": exc, "t_annual": t, "share_years_ahead": float((x > 0).mean()),
                            "excess_2015_24": e4[k]["cagr"] - e4["mkt"]["cagr"],
                            "pass": bool(exc >= 0.02 and t >= 2.0 and o[k]["maxdd"] >= o["mkt"]["maxdd"]
                                         and e4[k]["cagr"] - e4["mkt"]["cagr"] >= -0.01)}
        if k in TRACKS:
            rep["tracks"][k]["pick_2024"] = names[picks[k][years[-1]]] if picks[k][years[-1]] is not None else None
            ch = [names[c] if c is not None else "T-bills" for c in picks[k].values()]
            rep["tracks"][k]["n_changes"] = int(sum(a != b for a, b in zip(ch[:-1], ch[1:])))
            rep["picks"][k] = {str(y): (names[c] if c is not None else None) for y, c in picks[k].items()}
    tab = pd.DataFrame({(sp, q): {k: v[q] for k, v in d.items()} for sp, d in rep["spans"].items() for q in ("cagr", "sharpe", "maxdd")})
    print(tab.round(3).to_string())
    for k, v in rep["tracks"].items():
        print(f"  {k:7s} {v}")
    U_save(REP, "walkforward", rep)


# ---------------------------------------------------------------- statistics, forward, holdout

def stats():
    from trading_system.forecast.selection import deflated_sharpe
    sel = load_rep()["select"]
    lr = torch.tensor(np.load(OUT / "grid_logret.npy"), device=DEV_)
    cfgs = configs()
    names = [name(c) for c in cfgs]
    im = names.index(name(MKT))
    rep = {}
    for tr in TRACKS:
        members = [i for i, c in enumerate(cfgs) if track_of(c["sleeve"]) == tr]
        d = (lr[members] - lr[im]).T.contiguous()
        r = {"spa_vs_mkt": U.spa(d), "pbo": U.pbo_fast(d)}
        r["spa_vs_mkt"]["best"] = names[members[r["spa_vs_mkt"]["best"]]]
        if sel[tr]["pick"]:
            sr = (d.mean(0) / d.std(0)).cpu().numpy()
            x = (lr[sel[tr]["index"]] - lr[im]).double().cpu().numpy()
            r["dsr_vs_mkt"] = deflated_sharpe(x, len(cfgs) + 6260, float(np.nanvar(sr)), h=1)
        rep[tr] = r
        print(f"{tr:6s} SPA p {r['spa_vs_mkt']['p']:.4f} (best {r['spa_vs_mkt']['best']}, t {r['spa_vs_mkt']['best_t']:.2f}) "
              f"PBO {r['pbo']['pbo']:.2f}" + (f" DSR {r['dsr_vs_mkt']['dsr']:.2f}" if "dsr_vs_mkt" in r else ""), flush=True)
    U_save(REP, "stats", rep)


def forward(n_paths: int = 1_000_000, years: int = 10, burn: int = 600, block: float = 252, batch: int = 5_000, seed: int = 2):
    rep_all = load_rep()
    wf = rep_all["walkforward"]["tracks"]
    rows = pd.read_parquet(OUT / "grid_rows.parquet")
    src = {c: torch.tensor(rows[c].to_numpy(), dtype=torch.float32, device=DEV_) for c in [*COMPS, "rf", "dpy"]}
    med = float(np.nanmedian(U.rstd(src["mkt"][None, :].double(), 126).cpu().numpy()))
    cfgs = configs()
    names = [name(c) for c in cfgs]
    run = {"mkt": MKT} | {tr: cfgs[names.index(wf[tr]["pick_2024"])] for tr in TRACKS if wf[tr].get("pick_2024")}
    L = years * 252 + burn
    gen = torch.Generator(device=DEV_).manual_seed(seed)
    W = {k: [] for k in run}
    DD = {k: [] for k in run}
    yrs = []
    t0 = time.time()
    for lo in range(0, n_paths, batch):
        idx = U.sb_index(batch, L, block, gen, n_src=len(rows))
        X = {c: v[idx] for c, v in src.items()}
        eng = Engine(X, med)
        R = {k: eng.returns(c)[:, burn:] for k, c in run.items()}
        R["combo"] = sum(w * R[k] for k, w in COMBO.items() if k in R) + sum(w * R["long"] for k, w in COMBO.items() if k not in R)
        for k, r in R.items():
            cum = torch.cumsum(torch.log1p(r), 1)
            W.setdefault(k, []).append(cum[:, -1].cpu())
            DD.setdefault(k, []).append(U.maxdd(cum).cpu())
        yrs.append((1 / X["dpy"][:, burn:]).sum(1).cpu())
        del X, eng, R
    yrs = torch.cat(yrs)
    Wc = {k: torch.cat(v) for k, v in W.items()}
    Dc = {k: torch.cat(v) for k, v in DD.items()}
    rep = {"n_paths": n_paths, "years": years, "block": block, "configs": {k: name(c) for k, c in run.items()}, "results": {}}
    for k in Wc:
        g = torch.expm1(Wc[k] / yrs)
        rep["results"][k] = {"cagr_median": float(g.median()), "cagr_p05": float(g.quantile(.05)), "cagr_p95": float(g.quantile(.95)),
                             "p_beat_mkt": float((Wc[k] > Wc["mkt"]).float().mean()), "maxdd_median": float(Dc[k].median()),
                             "maxdd_p05": float(Dc[k].quantile(.05))}
        print(f"  {k:6s} {rep['results'][k]}", flush=True)
    print(f"forward done in {time.time() - t0:.0f}s")
    U_save(REP, "forward", rep)


def holdout():
    rep = load_rep()
    if "holdout" in rep:
        raise SystemExit("holdout already run on " + rep["holdout"]["run_at"])
    wf = rep["walkforward"]["tracks"]
    cfgs = configs()
    names = [name(c) for c in cfgs]
    run = {tr: cfgs[names.index(wf[tr]["pick_2024"])] for tr in TRACKS if wf[tr].get("pick_2024")} | {"mkt": MKT}
    df = load(end=HOLD[1])
    eng = historical_engine(df)
    R = {k: eng.returns(c)[0] for k, c in run.items()}
    R["combo"] = sum(w * R[k] if k in R else w * R["long"] for k, w in COMBO.items())
    keys = list(R)
    lr = torch.stack([torch.log1p(R[k]) for k in keys])
    rf = torch.tensor(df["rf"].to_numpy(), dtype=torch.float64, device=DEV_)[None, :]
    m = U.metrics(lr, rf, df.index, *HOLD)
    out = {"run_at": time.strftime("%Y-%m-%d %H:%M"), "configs": {k: name(c) for k, c in run.items()},
           "clean": {k: "mom" not in SLEEVES[c["sleeve"]] for k, c in run.items()},
           "french": {k: {q: float(v[i]) for q, v in m.items()} for i, k in enumerate(keys)}}
    out["etf"] = etf_check(run)
    print(json.dumps(out, indent=1))
    U_save(REP, "holdout", out)


ETF = {"mkt": "SPY", "qual": "QUAL", "val": "RPV", "mom": "SPMO"}


def etf_check(run: dict) -> dict:
    """Each pick rebuilt with funds where every component has one (QUAL, RPV, SPMO, SPY; BIL cash; fees in prices)."""
    e = pd.read_parquet(REPO / "data/external/etf/etf_daily.parquet")
    px = e.pivot_table(index="date", columns="ticker", values="adj_close").sort_index()
    r = px[[*set(ETF.values()), "BIL"]].pct_change(fill_method=None)
    r.index = pd.to_datetime(r.index)
    r = r.loc["2007-06-01":].dropna(subset=["SPY", "BIL"])
    out = {}
    ok = {k: c for k, c in run.items() if all(comp in ETF for comp in SLEEVES[c["sleeve"]])}
    if not ok:
        return {"note": "no pick has fund proxies for all its components"}
    df = pd.DataFrame({"rf": r["BIL"].clip(lower=0), "dpy": 252.0} | {c: r[ETF.get(c, "SPY")].fillna(r["SPY"]) for c in COMPS})
    saved = dict(DRAG)
    DRAG.update({c: 0.0 for c in DRAG})
    try:
        eng = historical_engine(df)
        lr = torch.stack([torch.log1p(eng.returns(c))[0] for c in ok.values()])
    finally:
        DRAG.update(saved)
    rf = torch.tensor(df["rf"].to_numpy(), dtype=torch.float64, device=DEV_)[None, :]
    for span, (a, b) in {"2014_2024": ("2014-01-01", "2024-12-31"), "holdout_2025_2026_12": ("2025-01-01", "2026-12-31")}.items():
        m = U.metrics(lr, rf, df.index, a, b)
        out[span] = {k: {q: float(v[i]) for q, v in m.items()} for i, k in enumerate(ok)}
    out["through"] = str(df.index.max().date())
    return out


def load_rep() -> dict:
    return json.loads(REP.read_text()) if REP.exists() else {}


def U_save(path: Path, stage: str, obj: dict):
    rep = json.loads(path.read_text()) if path.exists() else {}
    rep[stage] = obj
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rep, indent=1, default=str))
    tmp.replace(path)


if __name__ == "__main__":
    {"grid": grid, "select": select, "walkforward": walkforward, "stats": stats, "forward": forward,
     "holdout": holdout}[sys.argv[1]]()
