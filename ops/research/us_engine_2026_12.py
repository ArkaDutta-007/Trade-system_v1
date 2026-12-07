"""US engine search, pre-registered in docs/RESEARCH_US_ENGINE.md: a managed large-cap momentum core, selected on
survivor-free Ken French daily data (CRSP, failed firms included), 1927–2024.

  python ops/research/us_engine_2026_12.py grid      # all 6,240 configurations (GPU); saves their daily log returns
  python ops/research/us_engine_2026_12.py select    # admissible set, plateau choice, leave-one-era-out, marks 1–2
  python ops/research/us_engine_2026_12.py stats     # SPA vs market and vs BigHi, deflated Sharpe, PBO (marks 3–5)
  python ops/research/us_engine_2026_12.py forward   # 1,000,000 ten-year bootstrap paths (mark 6)
  python ops/research/us_engine_2026_12.py holdout   # once, after selection: 2025-01 → 2026-09, then ETFs → 2026-12

One engine (``returns``) serves the historical grid (one path, many configurations) and the bootstrap (many
paths, few configurations), so the simulated strategy is the evaluated one.
"""
from __future__ import annotations

import itertools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(REPO / "src"))
from longrun_2026_11 import french  # noqa: E402

OUT = REPO / "data/gold/us_engine"
OUT.mkdir(parents=True, exist_ok=True)
REP = REPO / "reports/alpha/us_engine.json"
DEV = ("1927-01-01", "2024-12-31")
ERAS = {"E1": ("1927-01-01", "1962-12-31"), "E2": ("1963-01-01", "1999-12-31"),
        "E3": ("2000-01-01", "2014-12-31"), "E4": ("2015-01-01", "2024-12-31")}
HOLD = ("2025-01-01", "2026-09-30")

SLEEVES = ["mkt", "bighi", "hi10", "half"]
CRASH = ["none", "bear24", "bear24v", "bsc"]
TARGETS = [0.12, 0.15, 0.18, None]           # ordered; None = no scaling (E = L)
ESTS = ["ewma21", "ewma63", "blend"]
CAPS = [1.0, 1.25, 1.5, 2.0]
TRENDS = ["none", "sma200", "sma200h", "tsmom"]
REBS = [1, 5, 21]
DRAG = {"mkt": 0.0003, "bighi": 0.006, "hi10": 0.010}
SPREAD, TC, LAG = 0.01, 5e-4, 2
N_PRIOR_TRIALS = 20                           # November's market-timing and rotation rules
DEV_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MKT = dict(sleeve="mkt", crash="none", target=None, est=None, L=1.0, trend="none", reb=1)
BIGHI = dict(sleeve="bighi", crash="none", target=None, est=None, L=1.0, trend="none", reb=1)


def configs() -> list[dict]:
    pairs = [("mkt", "none")] + [(s, c) for s in ("bighi", "hi10", "half") for c in CRASH]
    rules = [(t, e) for t in TARGETS[:3] for e in ESTS] + [(None, None)]
    return [dict(sleeve=s, crash=c, target=t, est=e, L=L, trend=tr, reb=k)
            for (s, c) in pairs for (t, e) in rules for L in CAPS for tr in TRENDS for k in REBS]


def key(c: dict) -> tuple:
    return (c["sleeve"], c["crash"], c["target"], c["est"], c["L"], c["trend"], c["reb"])


def name(c: dict) -> str:
    t = "static" if c["target"] is None else f"vt{int(c['target'] * 100)}-{c['est']}"
    return f"{c['sleeve']}/{c['crash']}/{t}/L{c['L']:g}/{c['trend']}/r{c['reb']}"


# ---------------------------------------------------------------- data

def load(end: str = DEV[1]) -> pd.DataFrame:
    """Daily simple returns: market, T-bill, BigHi (large-cap winners) and the top momentum decile, plus each
    row's calendar-year row count (``dpy``; about 300 before 1952, when Saturdays traded)."""
    ff = french("F-F_Research_Data_Factors_daily.csv", None)
    six = french("6_Portfolios_ME_Prior_12_2_Daily.csv")
    ten = french("10_Portfolios_Prior_12_2_Daily.csv")
    df = pd.DataFrame({"mkt": ff["Mkt-RF"] + ff["RF"], "rf": ff["RF"], "bighi": six["BIG HiPRIOR"],
                       "hi10": ten["Hi PRIOR"]}).dropna().loc[:end]
    cnt = df.groupby(df.index.year)["mkt"].size()
    yrs = list(cnt.index)
    cnt.loc[yrs[0]] = cnt.loc[yrs[1]]                     # partial first and last years: use the neighbour's count
    cnt.loc[yrs[-1]] = cnt.loc[yrs[-2]] if pd.Timestamp(end) < pd.Timestamp(f"{yrs[-1]}-12-24") else cnt.loc[yrs[-1]]
    df["dpy"] = df.index.year.map(cnt).astype(float)
    return df


def tensors(df: pd.DataFrame, dtype=torch.float64) -> dict:
    return {c: torch.tensor(df[c].to_numpy(), dtype=dtype, device=DEV_)[None, :] for c in ("mkt", "rf", "bighi", "hi10", "dpy")}


# ---------------------------------------------------------------- rolling tools along the last axis

def lag(x: torch.Tensor, k: int = LAG, fill=0.0) -> torch.Tensor:
    return torch.cat([torch.full_like(x[..., :k], fill), x[..., :-k]], dim=-1)


def rsum(x: torch.Tensor, n: int) -> torch.Tensor:
    c = torch.cumsum(x, -1)
    out = c.clone()
    out[..., n:] = c[..., n:] - c[..., :-n]
    out[..., :n - 1] = float("nan")
    return out


def rstd(x: torch.Tensor, n: int) -> torch.Tensor:
    m, q = rsum(x, n) / n, rsum(x * x, n) / n
    return ((q - m * m).clamp_min(0) * n / (n - 1)).sqrt()


def ewm(x: torch.Tensor, com: float) -> torch.Tensor:
    """EWMA (pandas ``adjust=True``) by FFT convolution with a kernel truncated at 1e-10."""
    a = 1 / (1 + com)
    T = x.shape[-1]
    K = min(int(math.ceil(math.log(1e-10) / math.log(1 - a))), T)
    w = (1 - a) ** torch.arange(K, dtype=x.dtype, device=x.device)
    n = 1 << (T + K - 1).bit_length()
    num = torch.fft.irfft(torch.fft.rfft(x, n=n) * torch.fft.rfft(w, n=n), n=n)[..., :T]
    den = torch.cumsum(w, 0)
    den = torch.cat([den, den[-1:].expand(T - K)]) if T > K else den
    return num / den


# ---------------------------------------------------------------- the engine

def signals(X: dict, med) -> dict:
    """Market states, each lagged ``LAG`` sessions. ``med``: the market-volatility median that defines "high
    volatility" (an expanding median per date on the historical path; a constant on bootstrap paths)."""
    m, rf, bh, dpy = X["mkt"], X["rf"], X["bighi"], X["dpy"]
    lm = torch.log1p(m)
    mvol = rstd(m, 126)
    te = rstd(bh - m, 126) * dpy.sqrt()
    lvl = torch.exp(torch.cumsum(lm, -1))
    s = {"bear": rsum(lm, 504) < 0,
         "hivol": mvol > med,
         "below": lvl < rsum(lvl, 200) / 200,
         "tsm": rsum(lm - torch.log1p(rf), 252) < 0}
    s = {k: lag(v, fill=False) for k, v in s.items()}
    s["bscw"] = lag(torch.nan_to_num((0.12 / te).clamp(max=1.0), nan=1.0), fill=1.0)
    s["mvol"] = mvol
    return s


class Engine:
    """Caches the per-sleeve parts (weights, blended return, volatility forecasts) across configurations."""

    def __init__(self, X: dict, med):
        self.X, self.sig, self._p, self._v = X, signals(X, med), {}, {}
        self.T = X["mkt"].shape[-1]

    def parts(self, sleeve: str, crash: str):
        k = (sleeve, crash)
        if k not in self._p:
            X, s = self.X, self.sig
            M = X["mkt"] - DRAG["mkt"] / X["dpy"]
            if sleeve == "mkt":
                S, w = M, torch.zeros_like(M)
            else:
                S = X["hi10"] - DRAG["hi10"] / X["dpy"] if sleeve == "hi10" else X["bighi"] - DRAG["bighi"] / X["dpy"]
                one = torch.ones_like(M)
                w = {"none": one, "bear24": (~s["bear"]).to(M.dtype), "bear24v": (~(s["bear"] & s["hivol"])).to(M.dtype),
                     "bsc": s["bscw"].to(M.dtype)}[crash] * (0.5 if sleeve == "half" else 1.0)
            self._p[k] = (S, M, w, w * S + (1 - w) * M)
        return self._p[k]

    def vol(self, sleeve: str, crash: str, est: str) -> torch.Tensor:
        k = (sleeve, crash, est)
        if k not in self._v:
            B = self.parts(sleeve, crash)[3]
            r2 = B * B
            v = {"ewma21": lambda: ewm(r2, 21), "ewma63": lambda: ewm(r2, 63),
                 "blend": lambda: (ewm(r2, 5) + ewm(r2, 21) + ewm(r2, 126)) / 3}[est]()
            v[..., :21] = float("nan")
            self._v[k] = lag((v * self.X["dpy"]).sqrt(), fill=float("nan"))
        return self._v[k]

    def returns(self, c: dict) -> torch.Tensor:
        """Daily simple returns of one configuration on every path: (P, T)."""
        S, M, w, _ = self.parts(c["sleeve"], c["crash"])
        X, s = self.X, self.sig
        if c["target"] is None:
            E = torch.full_like(M, c["L"])
        else:
            E = torch.nan_to_num(c["target"] / self.vol(c["sleeve"], c["crash"], c["est"]), nan=1.0).clamp(max=c["L"])
        tm = {"none": None, "sma200": (~s["below"]).to(M.dtype), "sma200h": torch.where(s["below"], 0.5, 1.0).to(M.dtype),
              "tsmom": (~s["tsm"]).to(M.dtype)}[c["trend"]]
        if tm is not None:
            E = E * tm
        if c["reb"] > 1:
            idx = (torch.arange(self.T, device=M.device) // c["reb"]) * c["reb"]
            E, w = E[..., idx], w[..., idx]
        a, b = E * w, E * (1 - w)
        da = (a[..., 1:] - a[..., :-1]).abs()
        db = (b[..., 1:] - b[..., :-1]).abs()
        cost = torch.nn.functional.pad(da + db, (1, 0)) * TC
        return a * S + b * M + (1 - E) * X["rf"] - torch.relu(E - 1) * SPREAD / X["dpy"] - cost


def historical_engine(df: pd.DataFrame) -> Engine:
    X = tensors(df)
    mvol = rstd(X["mkt"], 126)[0].cpu().numpy()
    med = pd.Series(mvol).expanding(min_periods=252).median().to_numpy()
    return Engine(X, torch.tensor(med, dtype=torch.float64, device=DEV_)[None, :])


# ---------------------------------------------------------------- metrics

def metrics(lr: torch.Tensor, rf: torch.Tensor, dates: pd.DatetimeIndex, a: str, b: str) -> dict:
    """Per configuration (rows of ``lr``, daily log returns) over [a, b]: CAGR (calendar time), volatility and
    Sharpe (the era's rows per year), max drawdown."""
    i0, i1 = dates.searchsorted(pd.Timestamp(a)), dates.searchsorted(pd.Timestamp(b), side="right")
    x = lr[:, i0:i1]
    yrs = ((dates[i1 - 1] - dates[i0]).days + 1) / 365.25
    ppy = x.shape[1] / yrs
    simple = torch.expm1(x)
    ex = simple - rf[:, i0:i1]
    return {"cagr": torch.expm1(x.sum(1) / yrs), "vol": simple.std(1) * math.sqrt(ppy),
            "sharpe": ex.mean(1) / ex.std(1) * math.sqrt(ppy), "maxdd": maxdd(torch.cumsum(x, 1))}


def maxdd(cum: torch.Tensor) -> torch.Tensor:
    """Deepest fall from a running peak (the start counts as a peak) of cumulative log wealth, as a simple return."""
    peak = torch.cummax(torch.cat([torch.zeros_like(cum[:, :1]), cum], 1), 1).values[:, 1:]
    return torch.expm1((cum - peak).min(1).values)


def table(lr: np.ndarray, df: pd.DataFrame, cfgs: list[dict], spans: dict) -> pd.DataFrame:
    rows = [dict(c, name=name(c)) for c in cfgs]
    out = pd.DataFrame(rows)
    rf = torch.tensor(df["rf"].to_numpy(), dtype=torch.float64, device=DEV_)[None, :]
    for lo in range(0, len(cfgs), 1000):
        x = torch.tensor(lr[lo:lo + 1000], dtype=torch.float64, device=DEV_)
        for e, (a, b) in spans.items():
            for k, v in metrics(x, rf, df.index, a, b).items():
                out.loc[lo:lo + x.shape[0] - 1, f"{e}_{k}"] = v.cpu().numpy()
    return out


# ---------------------------------------------------------------- grid

def grid():
    t0 = time.time()
    df = load()
    eng = historical_engine(df)
    cfgs = configs()
    i0 = df.index.searchsorted(pd.Timestamp(DEV[0]))
    lr = np.empty((len(cfgs), len(df) - i0), dtype=np.float32)
    for i, c in enumerate(cfgs):
        lr[i] = torch.log1p(eng.returns(c))[0, i0:].float().cpu().numpy()
        if i % 1000 == 0:
            print(f"  {i:5d}/{len(cfgs)} {name(c)} ({time.time() - t0:.0f}s)", flush=True)
    np.save(OUT / "grid_logret.npy", lr)
    dev = df.iloc[i0:]
    dev.to_parquet(OUT / "grid_rows.parquet")
    tab = table(lr, dev, cfgs, {"dev": DEV, **ERAS})
    tab.to_parquet(OUT / "grid_metrics.parquet")
    print(f"grid: {len(cfgs)} configurations × {lr.shape[1]:,} sessions in {time.time() - t0:.0f}s", flush=True)
    b = tab[(tab.name == name(MKT)) | (tab.name == name(BIGHI))]
    print(b.filter(regex="name|cagr|maxdd|sharpe").T.to_string())


# ---------------------------------------------------------------- selection

def admissible(tab: pd.DataFrame, eras: list[str], span: str | None) -> pd.Series:
    """Max drawdown no deeper than the market's in every era of ``eras``; volatility over ``span`` (or the eras'
    average when ``span`` is None) no higher than the market's."""
    m = tab[tab.name == name(MKT)].iloc[0]
    ok = pd.Series(True, index=tab.index)
    for e in eras:
        ok &= tab[f"{e}_maxdd"] >= m[f"{e}_maxdd"] - 1e-12
    if span:
        ok &= tab[f"{span}_vol"] <= m[f"{span}_vol"] + 1e-12
    else:
        ok &= tab[[f"{e}_vol" for e in eras]].mean(1) <= m[[f"{e}_vol" for e in eras]].mean() + 1e-12
    return ok


def objective(tab: pd.DataFrame, eras: list[str]) -> pd.Series:
    m = tab[tab.name == name(MKT)].iloc[0]
    return pd.concat([tab[f"{e}_cagr"] - m[f"{e}_cagr"] for e in eras], axis=1).min(1)


def neighbours(c: dict, index: dict) -> list[int]:
    """Configurations one step away in one parameter (docs §5)."""
    out = []

    def add(**ch):
        d = dict(c, **ch)
        if d["sleeve"] == "mkt":
            d["crash"] = "none"
        if d["target"] is None:
            d["est"] = None
        k = key(d)
        if k in index and k != key(c):
            out.append(index[k])

    for s in SLEEVES:
        add(sleeve=s, crash=c["crash"] if s != "mkt" else "none")
    if c["sleeve"] != "mkt":
        for cr in CRASH:
            add(crash=cr)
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


def choose(tab: pd.DataFrame, cfgs: list[dict], eras: list[str], span: str | None) -> tuple[int, pd.DataFrame]:
    ok, obj = admissible(tab, eras, span), objective(tab, eras)
    contrib = np.where(ok, obj, np.minimum(obj, 0.0))
    index = {key(c): i for i, c in enumerate(cfgs)}
    plateau = np.full(len(cfgs), -np.inf)
    for i in np.flatnonzero(ok.to_numpy()):
        nb = [i] + neighbours(cfgs[i], index)
        plateau[i] = contrib[nb].mean()
    best = int(np.argmax(plateau))
    top = tab.assign(objective=obj, admissible=ok, plateau=plateau).sort_values("plateau", ascending=False).head(15)
    return best, top


def select():
    tab = pd.read_parquet(OUT / "grid_metrics.parquet")
    cfgs = configs()
    eras = list(ERAS)
    best, top = choose(tab, cfgs, eras, "dev")
    m, bh, c = (tab[tab.name == name(MKT)].iloc[0], tab[tab.name == name(BIGHI)].iloc[0], tab.iloc[best])
    ok = admissible(tab, eras, "dev")
    print(f"admissible: {int(ok.sum())} of {len(tab)}; chosen: {c['name']}")
    show = ["dev"] + eras
    rep = {"n_configs": len(tab), "n_admissible": int(ok.sum()), "chosen": c["name"], "chosen_index": best,
           "per_span": {s: {k: {"cfg": float(c[f"{s}_{k}"]), "mkt": float(m[f"{s}_{k}"]), "bighi": float(bh[f"{s}_{k}"])}
                            for k in ("cagr", "vol", "sharpe", "maxdd")} for s in show},
           "plateau_top": top[["name", "objective", "plateau", "dev_cagr", "dev_vol", "dev_maxdd", "dev_sharpe"]].to_dict("records")}
    print(top[["name", "objective", "plateau", "dev_cagr", "dev_vol", "dev_maxdd", "dev_sharpe"]].to_string())
    print(pd.DataFrame({s: [c[f"{s}_cagr"], m[f"{s}_cagr"], bh[f"{s}_cagr"], c[f"{s}_sharpe"], m[f"{s}_sharpe"], bh[f"{s}_sharpe"],
                            c[f"{s}_maxdd"], m[f"{s}_maxdd"], bh[f"{s}_maxdd"]] for s in show},
                       index=["cagr cfg", "cagr mkt", "cagr bighi", "sharpe cfg", "sharpe mkt", "sharpe bighi",
                              "dd cfg", "dd mkt", "dd bighi"]).round(3).to_string())
    # leave one era out: choose on three, score the fourth
    lo = {}
    for e in eras:
        rest = [x for x in eras if x != e]
        i, _ = choose(tab, cfgs, rest, None)
        lo[e] = {"chosen": tab.iloc[i]["name"], "excess_vs_mkt": float(tab.iloc[i][f"{e}_cagr"] - m[f"{e}_cagr"]),
                 "excess_vs_bighi": float(tab.iloc[i][f"{e}_cagr"] - bh[f"{e}_cagr"])}
        print(f"  LOEO {e}: {lo[e]}")
    rep["loeo"] = lo
    rep["loeo_pass"] = sum(v["excess_vs_mkt"] > 0 for v in lo.values()) >= 3
    rep["mark1"] = bool(c["dev_cagr"] >= m["dev_cagr"] + 0.03 and c["dev_cagr"] >= bh["dev_cagr"] + 0.01)
    rep["mark2"] = bool(all(c[f"{e}_sharpe"] > max(m[f"{e}_sharpe"], bh[f"{e}_sharpe"]) for e in eras))
    print(f"mark 1 (CAGR margins): {rep['mark1']}; mark 2 (Sharpe every era): {rep['mark2']}; LOEO ≥3/4: {rep['loeo_pass']}")
    save("select", rep)


# ---------------------------------------------------------------- statistics

def sb_index(B: int, n: int, block: float, gen: torch.Generator, n_src: int | None = None) -> torch.Tensor:
    """Politis–Romano stationary bootstrap: (B, n) indices into [0, n_src), circular, mean block ``block``."""
    n_src = n_src or n
    new = torch.rand(B, n, generator=gen, device=DEV_) < 1 / block
    new[:, 0] = True
    starts = torch.randint(0, n_src, (B, n), generator=gen, device=DEV_)
    pos = torch.arange(n, device=DEV_).expand(B, n)
    last = torch.where(new, pos, torch.zeros_like(pos)).cummax(1).values
    return (torch.gather(starts, 1, last) + pos - last) % n_src


def spa(d: torch.Tensor, B: int = 2000, block: float = 63, seed: int = 0, chunk: int = 100) -> dict:
    """Hansen (2005) SPA test, consistent version, of H0: no column of ``d`` (n × K performance differences
    vs the benchmark, higher is better) has a positive mean."""
    n, K = d.shape
    gen = torch.Generator(device=DEV_).manual_seed(seed)
    dbar = d.mean(0)
    boots = []
    for lo in range(0, B, chunk):
        b = min(chunk, B - lo)
        idx = sb_index(b, n, block, gen)
        cnt = torch.zeros(b, n, device=DEV_, dtype=d.dtype).scatter_add_(1, idx, torch.ones_like(idx, dtype=d.dtype))
        boots.append(cnt @ d / n)
    boot = torch.cat(boots)                                     # B × K
    omega = boot.std(0) * math.sqrt(n) + 1e-12
    t = math.sqrt(n) * dbar / omega
    stat = float(torch.clamp(t.max(), min=0))
    g = dbar * (t >= -math.sqrt(2 * math.log(math.log(n)))).to(d.dtype)
    tb = (math.sqrt(n) * (boot - g) / omega).max(1).values.clamp(min=0)
    return {"stat": stat, "p": float((tb >= stat).float().mean()), "B": B, "block": block,
            "best": int(torch.argmax(t)), "best_t": float(t.max())}


def pbo_fast(perf: torch.Tensor, S: int = 16) -> dict:
    """CSCV probability of backtest overfitting from per-block sufficient statistics (same result as
    forecast.selection.pbo, vectorised over the 12,870 splits)."""
    T, N = perf.shape
    blocks = torch.tensor_split(torch.arange(T, device=DEV_), S)
    s1 = torch.stack([perf[b].sum(0) for b in blocks])
    s2 = torch.stack([(perf[b] ** 2).sum(0) for b in blocks])
    nb = torch.tensor([len(b) for b in blocks], dtype=perf.dtype, device=DEV_)
    combos = torch.tensor(list(itertools.combinations(range(S), S // 2)), device=DEV_)
    Z = torch.zeros(len(combos), S, dtype=perf.dtype, device=DEV_).scatter_(1, combos, 1.0)

    def sr(z):
        n = z @ nb
        m = (z @ s1) / n[:, None]
        v = (z @ s2) / n[:, None] - m * m
        return m / v.clamp_min(1e-30).sqrt()

    lams = []
    for lo in range(0, len(combos), 1000):
        z = Z[lo:lo + 1000]
        i_sr, o_sr = sr(z), sr(1 - z)
        ob = o_sr.gather(1, i_sr.argmax(1)[:, None])
        w = ((o_sr < ob).sum(1).to(perf.dtype) + 1) / (N + 1)
        lams.append(torch.log(w / (1 - w)))
    lam = torch.cat(lams)
    return {"pbo": float((lam <= 0).float().mean()), "n_splits": len(combos), "median_logit": float(lam.median())}


def stats():
    from trading_system.forecast.selection import deflated_sharpe
    sel = load_rep()["select"]
    lr = torch.tensor(np.load(OUT / "grid_logret.npy"), device=DEV_)           # K × n, float32
    cfgs = configs()
    names = [name(c) for c in cfgs]
    i_m, i_b, i_c = names.index(name(MKT)), names.index(name(BIGHI)), sel["chosen_index"]
    rep = {}
    for bench, ib in (("mkt", i_m), ("bighi", i_b)):
        keep = [k for k in range(len(cfgs)) if k != ib]
        d = (lr[keep] - lr[ib]).T.contiguous()                              # n × K
        r = spa(d)
        r["best"] = names[keep[r["best"]]]
        rep[f"spa_vs_{bench}"] = r
        print(f"SPA vs {bench}: {r}", flush=True)
        del d
    keep = [k for k in range(len(cfgs)) if k != i_m]
    d = (lr[keep] - lr[i_m]).T.contiguous()
    sr = (d.mean(0) / d.std(0)).cpu().numpy()
    x = (lr[i_c] - lr[i_m]).double().cpu().numpy()
    rep["dsr_vs_mkt"] = deflated_sharpe(x, len(cfgs) + N_PRIOR_TRIALS, float(np.nanvar(sr)), h=1)
    print(f"DSR: {rep['dsr_vs_mkt']}", flush=True)
    rep["pbo"] = pbo_fast(d)
    print(f"PBO: {rep['pbo']}", flush=True)
    rep["mark3"] = bool(rep["spa_vs_mkt"]["p"] < 0.05 and rep["spa_vs_bighi"]["p"] < 0.05)
    rep["mark4"] = bool(rep["dsr_vs_mkt"]["dsr"] >= 0.95)
    rep["mark5"] = bool(rep["pbo"]["pbo"] < 0.25)
    print(f"mark 3 (SPA): {rep['mark3']}; mark 4 (DSR): {rep['mark4']}; mark 5 (PBO): {rep['mark5']}")
    save("stats", rep)


# ---------------------------------------------------------------- forward simulation

def forward(n_paths: int = 1_000_000, years: int = 10, burn: int = 600, block: float = 252, batch: int = 5_000,
            extra: int = 5, seed: int = 1):
    """Ten-year paths by a stationary block bootstrap of joint daily rows (1927–2024), every strategy recomputed
    on every path after a burn-in. "High volatility" uses the full-sample median (a constant)."""
    sel = load_rep()["select"]
    rows = pd.read_parquet(OUT / "grid_rows.parquet")
    src = {c: torch.tensor(rows[c].to_numpy(), dtype=torch.float32, device=DEV_) for c in ("mkt", "rf", "bighi", "hi10", "dpy")}
    med = float(np.nanmedian(rstd(src["mkt"][None, :].double(), 126).cpu().numpy()))
    cfgs = configs()
    names = [name(c) for c in cfgs]
    pick = [sel["chosen"]] + [r["name"] for r in sel["plateau_top"] if r["name"] != sel["chosen"]][:extra]
    tab = pd.read_parquet(OUT / "grid_metrics.parquet")
    best_dev = tab[admissible(tab, list(ERAS), "dev")].sort_values("dev_cagr", ascending=False)["name"].iloc[0]
    pick += [best_dev] if best_dev not in pick else []          # context only: the best admissible 1927–2024 CAGR
    run = {"mkt": MKT, "bighi": BIGHI} | {n: cfgs[names.index(n)] for n in pick}
    L = years * 252 + burn
    gen = torch.Generator(device=DEV_).manual_seed(seed)
    lw = {k: [] for k in run}
    dd = {k: [] for k in run}
    t0 = time.time()
    for lo in range(0, n_paths, batch):
        idx = sb_index(batch, L, block, gen, n_src=len(rows))
        X = {c: v[idx] for c, v in src.items()}
        eng = Engine(X, med)
        for k, c in run.items():
            x = torch.log1p(eng.returns(c)[:, burn:])
            cum = torch.cumsum(x, 1)
            lw[k].append(cum[:, -1].cpu())
            dd[k].append(maxdd(cum).cpu())
        yrs_path = (1 / X["dpy"][:, burn:]).sum(1).cpu()
        lw.setdefault("_years", []).append(yrs_path)
        if (lo // batch) % 10 == 0:
            print(f"  paths {lo + batch:,}/{n_paths:,} ({time.time() - t0:.0f}s)", flush=True)
        del X, eng
    yrs = torch.cat(lw.pop("_years"))
    W = {k: torch.cat(v) for k, v in lw.items()}
    D = {k: torch.cat(v) for k, v in dd.items()}
    cagr = {k: torch.expm1(W[k] / yrs) for k in W}
    rep = {"n_paths": n_paths, "years": years, "block": block, "configs": {}}
    for k in run:
        diff_m, diff_b = cagr[k] - cagr["mkt"], cagr[k] - cagr["bighi"]
        rep["configs"][k] = {
            "cagr_median": float(cagr[k].median()), "cagr_p05": float(cagr[k].quantile(.05)), "cagr_p95": float(cagr[k].quantile(.95)),
            "p_beat_mkt": float((W[k] > W["mkt"]).float().mean()), "p_beat_bighi": float((W[k] > W["bighi"]).float().mean()),
            "excess_vs_mkt_median": float(diff_m.median()), "excess_vs_bighi_median": float(diff_b.median()),
            "maxdd_median": float(D[k].median()), "maxdd_p05": float(D[k].quantile(.05)), "p_dd_worse_50": float((D[k] < -0.5).float().mean())}
        print(f"  {k}: {rep['configs'][k]}", flush=True)
    c = rep["configs"][sel["chosen"]]
    rep["mark6"] = bool(c["p_beat_mkt"] >= 0.75 and c["p_beat_bighi"] >= 0.60)
    print(f"mark 6 (forward): {rep['mark6']} ({time.time() - t0:.0f}s)")
    save("forward", rep)


# ---------------------------------------------------------------- walk-forward selection (§5b)

def walkforward(first: int = 1956, switch_cost: float = 0.002):
    """At each year-end Y, choose with data through Y only (WF1 best CAGR, WF2 plateau, WF3 plateau of the smaller
    of whole-history and last-20-year excess), hold in Y+1. Returns the out-of-sample track 1957–2024."""
    from scipy import sparse
    lr = np.load(OUT / "grid_logret.npy")
    rows = pd.read_parquet(OUT / "grid_rows.parquet")
    dates = rows.index
    cfgs = configs()
    names = [name(c) for c in cfgs]
    K = len(cfgs)
    i_m, i_b = names.index(name(MKT)), names.index(name(BIGHI))
    index = {key(c): i for i, c in enumerate(cfgs)}
    r_, c_ = [], []
    for i, c in enumerate(cfgs):
        nb = [i] + neighbours(c, index)
        r_ += [i] * len(nb)
        c_ += nb
    A = sparse.csr_matrix((np.ones(len(r_)), (r_, c_)), shape=(K, K))
    A = sparse.diags(1 / np.asarray(A.sum(1)).ravel()) @ A
    yrs_all = sorted(set(dates.year))
    ie = np.array([np.flatnonzero(dates.year == y)[-1] for y in yrs_all])
    S1, CS, CS2, DD = (np.empty((K, len(ie))) for _ in range(4))
    for lo in range(0, K, 1000):
        x = torch.tensor(lr[lo:lo + 1000], dtype=torch.float64, device=DEV_)
        cum = torch.cumsum(x, 1)
        simple = torch.expm1(x)
        peak = torch.cummax(torch.cat([torch.zeros_like(cum[:, :1]), cum], 1), 1).values[:, 1:]
        run = torch.cummin(cum - peak, 1).values
        t = torch.tensor(ie, device=DEV_)
        S1[lo:lo + 1000] = cum[:, t].cpu().numpy()
        CS[lo:lo + 1000] = torch.cumsum(simple, 1)[:, t].cpu().numpy()
        CS2[lo:lo + 1000] = torch.cumsum(simple * simple, 1)[:, t].cpu().numpy()
        DD[lo:lo + 1000] = run[:, t].cpu().numpy()
        del x, cum, simple, peak, run
    n = ie + 1.0
    span = np.array([((dates[j] - dates[0]).days + 1) / 365.25 for j in ie])
    cagr = np.expm1(S1 / span)
    vol = np.sqrt(np.maximum(CS2 / n - (CS / n) ** 2, 0) * n / (n - 1)) * np.sqrt(n / span)
    picks = {"WF1": {}, "WF2": {}, "WF3": {}}
    for j, y in enumerate(yrs_all):
        if y < first:
            continue
        ok = (DD[:, j] >= DD[i_m, j] - 1e-12) & (vol[:, j] <= vol[i_m, j] + 1e-12)
        ex = cagr[:, j] - cagr[i_m, j]
        j20 = yrs_all.index(y - 20)
        yrs20 = ((dates[ie[j]] - dates[ie[j20]]).days) / 365.25
        ex20 = np.expm1((S1[:, j] - S1[:, j20]) / yrs20)
        ex20 = ex20 - ex20[i_m]
        for wf, obj in (("WF1", None), ("WF2", ex), ("WF3", np.minimum(ex, ex20))):
            if obj is None:
                picks[wf][y] = int(np.argmax(np.where(ok, cagr[:, j], -np.inf)))
            else:
                contrib = np.where(ok, obj, np.minimum(obj, 0.0))
                pl_ = A @ contrib
                picks[wf][y] = int(np.argmax(np.where(ok, pl_, -np.inf)))
    tracks = {}
    for wf, pk in picks.items():
        out = np.full(len(dates), np.nan)
        prev = None
        for y in range(first, yrs_all[-1]):
            d = np.flatnonzero(dates.year == y + 1)
            c = pk[y]
            out[d] = lr[c, d]
            if prev is not None and c != prev:
                out[d[0]] += math.log(1 - switch_cost)
            prev = c
        tracks[wf] = out
    tracks["mkt"], tracks["bighi"] = lr[i_m].astype(float), lr[i_b].astype(float)
    rf = rows["rf"].to_numpy()
    rep = {"first_oos_year": first + 1, "spans": {}, "picks": {}}
    spans = {"oos": (f"{first + 1}-01-01", DEV[1]), "E2": ("1963-01-01", "1999-12-31"), "E3": ERAS["E3"], "E4": ERAS["E4"]}
    for sp, (a, b) in spans.items():
        i0, i1 = dates.searchsorted(pd.Timestamp(a)), dates.searchsorted(pd.Timestamp(b), side="right")
        M = torch.tensor(np.stack([tracks[k][i0:i1] for k in tracks]), dtype=torch.float64, device=DEV_)
        R = torch.tensor(rf[None, :], dtype=torch.float64, device=DEV_)
        full = torch.full((M.shape[0], len(dates)), 0.0, dtype=torch.float64, device=DEV_)
        full[:, i0:i1] = M
        m = metrics(full, R, dates, a, b)
        rep["spans"][sp] = {k: {q: float(v[i]) for q, v in m.items()} for i, k in enumerate(tracks)}
    ann = pd.DataFrame({k: pd.Series(v, index=dates) for k, v in tracks.items()}).loc[f"{first + 1}":].groupby(lambda d: d.year).sum()
    for wf in picks:
        xm, xb = ann[wf] - ann["mkt"], ann[wf] - ann["bighi"]
        rep[wf] = {"t_vs_mkt_annual": float(xm.mean() / xm.std(ddof=1) * math.sqrt(len(xm))),
                   "t_vs_bighi_annual": float(xb.mean() / xb.std(ddof=1) * math.sqrt(len(xb))),
                   "share_years_beat_mkt": float((xm > 0).mean()), "n_switches": int(sum(pk_ != pk__ for pk_, pk__ in zip(list(picks[wf].values())[:-1], list(picks[wf].values())[1:]))),
                   "pick_2024": names[picks[wf][yrs_all[-1]]]}
        o, e4 = rep["spans"]["oos"], rep["spans"]["E4"]
        rep[wf]["considerably_better"] = bool(o[wf]["cagr"] >= o["mkt"]["cagr"] + 0.03 and o[wf]["cagr"] >= o["bighi"]["cagr"] + 0.01
                                              and e4[wf]["cagr"] > e4["mkt"]["cagr"])
        rep["picks"][wf] = {str(y): names[c] for y, c in picks[wf].items()}
    tab = pd.DataFrame({(sp, q): {k: v[q] for k, v in d.items()} for sp, d in rep["spans"].items() for q in ("cagr", "sharpe", "maxdd")})
    print(tab.round(3).to_string())
    for wf in picks:
        print(wf, {k: v for k, v in rep[wf].items()})
        ch = pd.Series(rep["picks"][wf])
        print("   picks changed in:", [y for y, a, b in zip(ch.index[1:], ch.values[:-1], ch.values[1:]) if a != b][:30])
    save("walkforward", rep)


# ---------------------------------------------------------------- holdout

def holdout():
    rep = load_rep()
    if "holdout" in rep:
        raise SystemExit("holdout already run on " + rep["holdout"]["run_at"] + "; it runs once")
    sel, wf = rep["select"], rep["walkforward"]
    cfgs = configs()
    names = [name(c) for c in cfgs]
    run = {"chosen": cfgs[names.index(sel["chosen"])]} | {k: cfgs[names.index(wf[k]["pick_2024"])] for k in ("WF1", "WF2", "WF3")} \
        | {"mkt": MKT, "bighi": BIGHI}
    df = load(end=HOLD[1])
    eng = historical_engine(df)
    lr = torch.stack([torch.log1p(eng.returns(c))[0] for c in run.values()])
    rf = torch.tensor(df["rf"].to_numpy(), dtype=torch.float64, device=DEV_)[None, :]
    m = metrics(lr, rf, df.index, *HOLD)
    out = {"run_at": time.strftime("%Y-%m-%d %H:%M"), "configs": {k: name(c) for k, c in run.items()},
           "french": {k: {q: float(v[i]) for q, v in m.items()} for i, k in enumerate(run)}}
    i0 = df.index.searchsorted(pd.Timestamp(HOLD[0]))
    ks = list(run)
    for k in ("chosen", "WF1", "WF2", "WF3"):
        for b in ("mkt", "bighi"):
            d = (lr[ks.index(k), i0:] - lr[ks.index(b), i0:]).cpu().numpy()
            out["french"][k][f"excess_vs_{b}_ann"] = float(d.mean() * 252)
            out["french"][k][f"excess_vs_{b}_se_ann"] = float(d.std(ddof=1) * math.sqrt(252) / math.sqrt(len(d) / 252))
    out["etf"] = etf_check(run)
    print(json.dumps(out, indent=1))
    save("holdout", out)


def etf_check(run: dict) -> dict:
    """The same rules with the funds themselves: SPMO as the momentum sleeve, SPY as the market, BIL as cash, no
    extra drag (fees are in the prices). SPMO (the top 100 of the S&P 500 by momentum) also stands in for the top
    decile. Development part 2015-10 → 2024-12; holdout part 2025-01 → 2026-12-04."""
    e = pd.read_parquet(REPO / "data/external/etf/etf_daily.parquet")
    px = e.pivot_table(index="date", columns="ticker", values="adj_close").sort_index()
    r = px[["SPY", "SPMO", "BIL"]].pct_change(fill_method=None)
    r = r.loc["2007-06-01":].dropna(subset=["SPY", "BIL"])
    df = pd.DataFrame({"mkt": r["SPY"], "rf": r["BIL"].clip(lower=0), "bighi": r["SPMO"].fillna(r["SPY"]), "hi10": r["SPMO"].fillna(r["SPY"]),
                       "dpy": 252.0})
    df.index = pd.to_datetime(df.index)
    saved = dict(DRAG)
    DRAG.update({"mkt": 0.0, "bighi": 0.0, "hi10": 0.0})
    try:
        eng = historical_engine(df)
        lr = torch.stack([torch.log1p(eng.returns(c))[0] for c in run.values()])
    finally:
        DRAG.update(saved)
    rf = torch.tensor(df["rf"].to_numpy(), dtype=torch.float64, device=DEV_)[None, :]
    out = {}
    for span, (a, b) in {"dev_2015_10_2024": ("2015-10-12", "2024-12-31"), "holdout_2025_2026_12": ("2025-01-01", "2026-12-31")}.items():
        m = metrics(lr, rf, df.index, a, b)
        out[span] = {k: {q: float(v[i]) for q, v in m.items()} for i, k in enumerate(run)}
    out["through"] = str(df.index.max().date())
    return out


# ---------------------------------------------------------------- report file

def load_rep() -> dict:
    return json.loads(REP.read_text()) if REP.exists() else {}


def save(stage: str, obj: dict):
    rep = load_rep()
    rep[stage] = obj
    REP.parent.mkdir(parents=True, exist_ok=True)
    tmp = REP.with_suffix(".tmp")
    tmp.write_text(json.dumps(rep, indent=1, default=str))
    tmp.replace(REP)


if __name__ == "__main__":
    {"grid": grid, "select": select, "stats": stats, "forward": forward, "walkforward": walkforward,
     "holdout": holdout}[sys.argv[1]]()
