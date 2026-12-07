"""India: a large simulation for robust, high-return track choices (docs/RESEARCH_INDIA.md §8, pre-registered
2026-12-06). Point-in-time NSE panel, failed and delisted names included, 2011-01-03 → today.

  python ops/research/india_grid_2026_12.py validate     # GPU simulator vs alpha/sim.py on momentum-30 (L1)
  python ops/research/india_grid_2026_12.py grid         # 21,504 configurations × 4 tranches
  python ops/research/india_grid_2026_12.py select       # balanced / stable / exploratory picks per track
  python ops/research/india_grid_2026_12.py walkforward  # real-time choice per track, 2016 → today
  python ops/research/india_grid_2026_12.py stats        # PBO, SPA vs Nifty 500 and momentum-30, deflated Sharpe
  python ops/research/india_grid_2026_12.py forward      # 1,000,000 five-year paths

The simulator: decisions at a close, returns from the next session; positions drift between rebalances; 15 bps
per side on turnover; uninvested cash earns India's 3-month rate; four staggered tranches averaged.
"""
from __future__ import annotations

import itertools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).parent))
from trading_system.alpha import india as I  # noqa: E402
from trading_system.alpha import sim  # noqa: E402
from trading_system.config import get_config  # noqa: E402

DEV_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT = REPO / "data/gold/india_grid"
OUT.mkdir(parents=True, exist_ok=True)
REP = REPO / "reports/alpha/india_grid.json"
COST = I.COST_BPS / 1e4
SIGNALS = ["mom30", "mom12_1", "resmom", "mom6v", "high52", "trend", "lowvol", "model", "model_fn", "model63",
           "model_st", "mom30+lowvol", "mom30+model", "mom30+high52"]
FILTERS = ["F0", "F1", "F2"]
UNIS = [100, 200, 250, 500]
KS = [10, 20, 30, 50]
REBS = [5, 21, 63, 126]
WTS = ["ew", "risk"]
BUFS = [False, True]
OVS = [False, True]
TRACKS = {"short": [5], "mixed": [21], "long": [63, 126]}
OFFSETS = {5: (0, 1, 2, 3), 21: (0, 5, 10, 15), 63: (0, 15, 31, 47), 126: (0, 31, 63, 94)}
COMBO = {"long": .5, "mixed": .3, "short": .2}
CURRENT = {"short": "S2", "mixed": "M1", "long": "L5"}       # the §7 choices


def configs() -> list[dict]:
    return [dict(signal=s, filt=f, uni=u, k=k, reb=r, wt=w, buf=b, ov=o)
            for s in SIGNALS for r in REBS for u in UNIS for f in FILTERS for k in KS for w in WTS for b in BUFS for o in OVS]


def name(c: dict) -> str:
    return f"{c['signal']}/{c['filt']}/top{c['uni']}/k{c['k']}/r{c['reb']}/{c['wt']}" + ("/buf" if c["buf"] else "") + ("/trend" if c["ov"] else "")


def key(c: dict) -> tuple:
    return tuple(c[x] for x in ("signal", "filt", "uni", "k", "reb", "wt", "buf", "ov"))


def track_of(reb: int) -> str:
    return next(t for t, rs in TRACKS.items() if reb in rs)


# ---------------------------------------------------------------- data

def zcol(c: str) -> pl.Expr:
    return (pl.col(c) - pl.col(c).mean().over("date")) / (pl.col(c).std().over("date") + 1e-9)


def scores(cfg, pw: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """``signal → date, ticker, score`` (higher = buy), all known at the close of ``date``."""
    live = I.live_model(cfg)
    comp = {m: pl.read_parquet(I.root(cfg) / f"composite_{m}.parquet") for m in ("base", "fn")}
    wf = pl.read_parquet(I.root(cfg) / f"wf_{live}.parquet")
    p = pw.select("date", "ticker", "ret_126", "ret_252", "vol_252", "mom_12_1", "res_mom_12_1", "dist_52w_high", "sma_gap_200")
    p = p.with_columns(a=pl.col("ret_126") / pl.col("vol_252"), b=pl.col("ret_252") / pl.col("vol_252"))
    p = p.with_columns(mom30=(zcol("a") + zcol("b")) / 2, lowvol=-pl.col("vol_252"))
    m63 = wf.filter(pl.col("horizon") == 63).select("date", "ticker", score="score")
    st = (wf.filter(pl.col("horizon").is_in([5, 21])).with_columns(z=zcol("score").over("horizon"))
            .group_by("date", "ticker").agg(score=pl.col("z").mean()))
    model = comp[live].select("date", "ticker", m=pl.col("score"))
    j = p.join(model, on=["date", "ticker"], how="left")
    j = j.with_columns(zm=zcol("mom30"), zl=zcol("lowvol"), zh=zcol("dist_52w_high"), zmod=zcol("m"))
    one = lambda e: j.select("date", "ticker", score=e).drop_nulls("score").filter(pl.col("score").is_finite())  # noqa: E731
    return {"mom30": one(pl.col("mom30")), "mom12_1": one(pl.col("mom_12_1")), "resmom": one(pl.col("res_mom_12_1")),
            "mom6v": one(pl.col("a")), "high52": one(pl.col("dist_52w_high")), "trend": one(pl.col("sma_gap_200")),
            "lowvol": one(pl.col("lowvol")), "model": comp[live].select("date", "ticker", "score"),
            "model_fn": comp["fn" if live == "base" else "base"].select("date", "ticker", "score"),
            "model63": m63, "model_st": st, "mom30+lowvol": one(pl.col("zm") + pl.col("zl")),
            "mom30+model": one(pl.col("zm") + pl.col("zmod")), "mom30+high52": one(pl.col("zm") + pl.col("zh"))}


class Data:
    """Everything the simulator needs, as GPU tensors on the market's (date × ticker) grid."""

    def __init__(self, min_price: float = I.MIN_PRICE_INR):
        cfg = get_config(str(REPO / "configs/default.yaml"))
        self.cfg = cfg
        pw = I.load_panel(cfg)
        mk = I.market(cfg, pw)
        self.mk, self.dates, self.tickers = mk, mk.dates, mk.tickers
        T, N = len(self.dates), len(self.tickers)
        g = lambda a, dt=torch.float64: torch.tensor(a, dtype=dt, device=DEV_)  # noqa: E731
        self.R, self.trading, self.dvol, self.rf = g(mk.R), g(mk.trading, torch.bool), g(mk.dvol), g(mk.rf)
        liq = mk.matrix(pw, "liq_rank")
        close = mk.matrix(pw, "close")
        lock = mk.matrix(pw, "lock_dn_21")
        vol = mk.matrix(pw, "vol_252")
        px = I.load_prices(cfg).select("date", "ticker").sort("ticker", "date").with_columns(n=pl.int_range(pl.len()).over("ticker") + 1)
        hist = mk.matrix(px, "n", fill=0.0)
        base = np.isfinite(liq) & (np.nan_to_num(close) >= min_price)
        f1 = (hist >= 504) & (np.nan_to_num(close) >= 50) & (np.nan_to_num(lock, nan=99) == 0)
        masks = []
        for u in UNIS:
            inu = base & (np.nan_to_num(liq, nan=1e9) <= u)
            v = np.where(inu & np.isfinite(vol), vol, np.nan)
            q80 = np.nanquantile(np.where(np.isnan(v).all(1, keepdims=True), 0, v), 0.8, axis=1, keepdims=True)
            f2 = f1 & (np.nan_to_num(vol, nan=1e9) <= q80)
            masks += [inu, inu & f1, inu & f1 & f2]                    # order: (u, F0), (u, F1), (u, F2)
        self.mask = g(np.stack(masks, 1), torch.bool)                  # T × 12 × N
        self.uf_index = {(u, f): i for i, (u, f) in enumerate(itertools.product(UNIS, FILTERS))}
        self.scores = scores(cfg, pw)
        bm = pl.read_parquet(I.store(cfg).bronze / "benchmarks.parquet").filter(pl.col("ticker") == "^CRSLDX")
        self.b500 = sim.benchmark_returns(mk, bm, self.dates)
        lvl = np.cumprod(1 + self.b500)
        sma = np.convolve(lvl, np.ones(200) / 200, mode="full")[:T]
        below = (lvl < sma) & (np.arange(T) >= 199)
        self.below = np.concatenate([[False, False], below[:-2]])       # one session old when traded
        self.first = next(i for i, d in enumerate(self.dates) if d >= I.TRAIN_START_CUT)
        print(f"data: {T} sessions × {N} names, {len(self.scores)} signals", flush=True)

    def S(self, signal: str) -> torch.Tensor:
        return torch.tensor(self.mk.matrix(self.scores[signal], "score"), dtype=torch.float32, device=DEV_)


# ---------------------------------------------------------------- the simulator

def simulate(D: Data, S: torch.Tensor, reb: int, offset: int, rows: list[tuple], cost: float = COST,
             nobuy: torch.Tensor | None = None) -> torch.Tensor:
    """One tranche for a batch of portfolio rules on one signal. ``rows``: (uni, filt, k, wt, buf) per batch row.
    Returns daily returns (B × T); zeros before the tranche's first rebalance. ``nobuy`` (T × N): names that cannot
    be bought that day (an upper-circuit lock); held names are unaffected."""
    T, N = S.shape
    B = len(rows)
    uf = torch.tensor([D.uf_index[(u, f)] for u, f, _, _, _ in rows], device=DEV_)
    K = torch.tensor([k for _, _, k, _, _ in rows], device=DEV_, dtype=torch.float64)
    risk = torch.tensor([w == "risk" for _, _, _, w, _ in rows], device=DEV_)
    buf = torch.tensor([b for _, _, _, _, b in rows], device=DEV_)
    out = torch.zeros(B, T, dtype=torch.float64, device=DEV_)
    w = torch.zeros(B, N, dtype=torch.float64, device=DEV_)
    cash = torch.ones(B, dtype=torch.float64, device=DEV_)
    days = list(range(D.first + offset, T, reb))
    ar = torch.arange(N, device=DEV_)
    for j, r in enumerate(days):
        elig = D.mask[r][uf] & D.trading[r] & torch.isfinite(S[r])[None, :]
        if nobuy is not None:
            elig = elig & ~(nobuy[r][None, :] & (w <= 0))
        sc = torch.where(elig, S[r][None, :].expand(B, N), torch.tensor(-float("inf"), device=DEV_))
        rank = torch.empty_like(uf[:, None].expand(B, N))
        rank.scatter_(1, torch.argsort(sc, 1, descending=True), ar.expand(B, N))
        top = (rank < K[:, None]) & elig
        keep = (w > 0) & elig & (rank < 1.5 * K[:, None]) & buf[:, None]
        sc2 = torch.where(keep, torch.tensor(-float("inf"), device=DEV_), sc)
        rank2 = torch.empty_like(rank)
        rank2.scatter_(1, torch.argsort(sc2, 1, descending=True), ar.expand(B, N))
        add = (rank2 < (K - keep.sum(1))[:, None]) & elig & ~keep
        sel = torch.where(buf[:, None], keep | add, top)
        enough = elig.sum(1) >= torch.clamp(K / 4, min=3)
        n = sel.sum(1).clamp(min=1)
        ew = sel / n[:, None]
        iv = torch.where(sel, 1 / D.dvol[r].clamp(min=1e-4), torch.zeros((), dtype=torch.float64, device=DEV_))
        iv = iv / iv.sum(1, keepdim=True).clamp(min=1e-12)
        new = torch.where(risk[:, None], 0.5 * ew + 0.5 * iv, ew) * enough[:, None]
        tv = (new - w).abs().sum(1)
        out[:, r] -= tv * cost
        w = new
        cash = 1 - w.sum(1)
        end = days[j + 1] if j + 1 < len(days) else T - 1
        if end <= r:
            continue
        seg = D.R[r + 1:end + 1]
        G = torch.cumprod(1 + seg, 0)                               # L × N
        cg = torch.cumprod(1 + D.rf[r + 1:end + 1], 0)               # L
        V = w @ G.T + cash[:, None] * cg[None, :]                    # B × L
        prev = torch.cat([torch.ones(B, 1, dtype=V.dtype, device=DEV_), V[:, :-1]], 1)
        out[:, r + 1:end + 1] += V / prev - 1
        w = w * G[-1][None, :] / V[:, -1:]
        cash = cash * cg[-1] / V[:, -1]
    return out


def rows_all() -> list[tuple]:
    return [(u, f, k, wt, b) for u in UNIS for f in FILTERS for k in KS for wt in WTS for b in BUFS]


def overlay(D: Data, r: np.ndarray, cost: float = COST) -> np.ndarray:
    """Half exposure while the Nifty 500 is below its 200-day average (one session old), rest in cash."""
    e = np.where(D.below, 0.5, 1.0)
    de = np.abs(np.diff(e, prepend=1.0))
    rf = D.rf.cpu().numpy()
    return e * r + (1 - e) * rf - de * cost


# ---------------------------------------------------------------- stages

def validate():
    """Momentum-30 (L1): the GPU simulator against alpha/sim.py with the same offsets and universe."""
    D = Data(min_price=0.0)
    cfg = D.cfg
    pw = I.load_panel(cfg)
    sc, scfg, _ = I.strategy(cfg, "momentum30", pw)
    t0 = time.time()
    ref = sim.backtest(D.mk, sc, None, scfg)
    t_cpu = time.time() - t0
    S = torch.tensor(D.mk.matrix(sc, "score"), dtype=torch.float32, device=DEV_)
    D.mask = torch.isfinite(S)[:, None, :].expand(-1, 12, -1).contiguous()      # every scored name, as sim.py does
    t0 = time.time()
    runs = [simulate(D, S, 126, o, [(200, "F0", 30, "ew", False)])[0] for o in scfg.offsets]
    t_gpu = time.time() - t0
    mine = torch.stack(runs).mean(0).cpu().numpy()
    i0 = D.first
    a, b = sim.stats(mine[i0:]), sim.stats(np.asarray(ref["returns"]))
    print(f"GPU: CAGR {a['cagr']:.4f} Sharpe {a['sharpe']:.3f} DD {a['maxdd']:.3f} ({t_gpu:.1f}s) | "
          f"sim.py: CAGR {b['cagr']:.4f} Sharpe {b['sharpe']:.3f} DD {b['maxdd']:.3f} ({t_cpu:.1f}s)")
    x, y = mine[i0:], np.asarray(ref["returns"])
    n = min(len(x), len(y))
    print(f"daily returns: corr {np.corrcoef(x[-n:], y[-n:])[0, 1]:.5f}, max |diff| {np.abs(x[-n:] - y[-n:]).max():.2e}, n {n} vs {len(y)}")
    ok = abs(a["cagr"] - b["cagr"]) <= 0.01
    print("validation", "PASSED" if ok else "FAILED", "(|ΔCAGR| ≤ 1%/yr)")
    save("validate", {"gpu": a, "sim_py": b, "passed": ok, "t_gpu": t_gpu, "t_cpu": t_cpu})


def grid():
    t0 = time.time()
    D = Data()
    cfgs = configs()
    index = {key(c): i for i, c in enumerate(cfgs)}
    T = len(D.dates)
    i0 = D.first
    lr = np.zeros((len(cfgs), T - i0), dtype=np.float32)
    rows = rows_all()
    for s in SIGNALS:
        S = D.S(s)
        for reb in REBS:
            t1 = time.time()
            acc = sum(simulate(D, S, reb, o, rows) for o in OFFSETS[reb]) / len(OFFSETS[reb])
            acc = acc[:, i0:].cpu().numpy()
            for bi, (u, f, k, wt, b) in enumerate(rows):
                for ov in OVS:
                    r = overlay(D, np.concatenate([np.zeros(i0), acc[bi]]))[i0:] if ov else acc[bi]
                    lr[index[(s, f, u, k, reb, wt, b, ov)]] = np.log1p(r)
            print(f"  {s:13s} r{reb:<3d} {len(rows)} rules × {len(OFFSETS[reb])} tranches ({time.time() - t1:.1f}s, total {time.time() - t0:.0f}s)", flush=True)
        del S
    np.save(OUT / "grid_logret.npy", lr)
    dates = D.dates[i0:]
    meta = pl.DataFrame({"date": dates, "rf": D.rf.cpu().numpy()[i0:], "b500": D.b500[i0:]})
    meta.write_parquet(OUT / "grid_rows.parquet")
    tab = table(lr, meta, cfgs)
    tab.write_parquet(OUT / "grid_metrics.parquet")
    b = bench_stats(meta)
    print(f"grid: {len(cfgs)} configurations ({len(cfgs) * 4:,} simulations) in {time.time() - t0:.0f}s; Nifty 500 {b}")


def metrics_np(lr: np.ndarray, rf: np.ndarray, years: float) -> dict:
    x = torch.tensor(lr, dtype=torch.float64, device=DEV_)
    simple = torch.expm1(x)
    ex = simple - torch.tensor(rf, dtype=torch.float64, device=DEV_)[None, :]
    cum = torch.cumsum(x, 1)
    peak = torch.cummax(torch.cat([torch.zeros_like(cum[:, :1]), cum], 1), 1).values[:, 1:]
    ppy = x.shape[1] / years
    return {"cagr": torch.expm1(x.sum(1) / years).cpu().numpy(), "vol": (simple.std(1) * math.sqrt(ppy)).cpu().numpy(),
            "sharpe": (ex.mean(1) / ex.std(1) * math.sqrt(ppy)).cpu().numpy(), "maxdd": torch.expm1((cum - peak).min(1).values).cpu().numpy()}


def table(lr: np.ndarray, meta: pl.DataFrame, cfgs: list[dict]) -> pl.DataFrame:
    d = meta["date"].to_list()
    years = ((d[-1] - d[0]).days + 1) / 365.25
    cols = {k: [] for k in ("cagr", "vol", "sharpe", "maxdd")}
    for lo in range(0, len(cfgs), 2000):
        m = metrics_np(lr[lo:lo + 2000], meta["rf"].to_numpy(), years)
        for k in cols:
            cols[k].append(m[k])
    out = pl.DataFrame(cfgs).with_columns(name=pl.Series([name(c) for c in cfgs]), track=pl.Series([track_of(c["reb"]) for c in cfgs]))
    return out.with_columns(*[pl.Series(k, np.concatenate(v)) for k, v in cols.items()])


def bench_stats(meta: pl.DataFrame) -> dict:
    d = meta["date"].to_list()
    years = ((d[-1] - d[0]).days + 1) / 365.25
    m = metrics_np(np.log1p(meta["b500"].to_numpy())[None, :], meta["rf"].to_numpy(), years)
    return {k: round(float(v[0]), 4) for k, v in m.items()}


# ---------------------------------------------------------------- the balanced rule

def neighbours(c: dict, index: dict) -> list[int]:
    out = []

    def add(**ch):
        k = key(dict(c, **ch))
        if k in index and k != key(c):
            out.append(index[k])

    for s in SIGNALS:
        add(signal=s)
    for lst, f in ((FILTERS, "filt"), (UNIS, "uni"), (KS, "k"), (TRACKS[track_of(c["reb"])], "reb")):
        i = lst.index(c[f])
        for j in (i - 1, i + 1):
            if 0 <= j < len(lst):
                add(**{f: lst[j]})
    add(wt="risk" if c["wt"] == "ew" else "ew")
    add(buf=not c["buf"])
    add(ov=not c["ov"])
    return out


def pick(obj: np.ndarray, ok: np.ndarray, ex: np.ndarray, members: list[int], nb: dict) -> int | None:
    contrib = np.where(ok, obj, np.minimum(ex, 0.0))
    best, score = None, -np.inf
    for i in members:
        if ok[i]:
            s = contrib[[i] + nb[i]].mean()
            if s > score:
                best, score = i, s
    return best


def choose(m: dict, b: dict, members: list[int], nb: dict, mode: str = "balanced") -> int | None:
    """m: per-config metrics; b: the Nifty 500's. balanced: CAGR within DD/Sharpe limits; stable: Sharpe within
    the same limits; exploratory: CAGR with drawdown allowed 10 points deeper (Sharpe limit kept)."""
    ex = m["cagr"] - b["cagr"]
    if mode == "exploratory":
        ok = (m["maxdd"] >= b["maxdd"] - 0.10) & (m["sharpe"] >= b["sharpe"])
    else:
        ok = (m["maxdd"] >= b["maxdd"]) & (m["sharpe"] >= b["sharpe"])
    obj = m["sharpe"] if mode == "stable" else ex
    if mode == "stable":
        return pick(obj, ok, np.where(ok, 0.0, -1.0), members, nb)
    return pick(obj, ok, ex, members, nb)


def select():
    tab = pl.read_parquet(OUT / "grid_metrics.parquet")
    meta = pl.read_parquet(OUT / "grid_rows.parquet")
    b = bench_stats(meta)
    cfgs = configs()
    index = {key(c): i for i, c in enumerate(cfgs)}
    nb = {i: neighbours(c, index) for i, c in enumerate(cfgs)}
    m = {k: tab[k].to_numpy() for k in ("cagr", "vol", "sharpe", "maxdd")}
    rep = {"nifty500": b, "tracks": {}}
    print(f"Nifty 500 2011–today: {b}")
    for tr in TRACKS:
        members = [i for i, c in enumerate(cfgs) if track_of(c["reb"]) == tr]
        rep["tracks"][tr] = {}
        for mode in ("balanced", "stable", "exploratory"):
            i = choose(m, b, members, nb, mode)
            r = {k: float(m[k][i]) for k in m} | {"pick": tab["name"][i], "index": int(i)} if i is not None else {"pick": None}
            rep["tracks"][tr][mode] = r
            print(f"  {tr:6s} {mode:11s} {r.get('pick')}  " + (f"CAGR {r['cagr']:.3f} Sharpe {r['sharpe']:.2f} DD {r['maxdd']:.3f}" if i is not None else ""))
        ok = (m["maxdd"][members] >= b["maxdd"]) & (m["sharpe"][members] >= b["sharpe"])
        rep["tracks"][tr]["n_admissible"] = int(ok.sum())
        rep["tracks"][tr]["n"] = len(members)
    save("select", rep)


# ---------------------------------------------------------------- walk-forward

def walkforward(first: int = 2015, switch_cost: float = 2 * COST, max_uni: int | None = None, tag: str = "walkforward"):
    """Each year-end Y (2015 → last full year), each track chooses by the balanced rule with data 2011-01-03 → Y
    and holds the next year (the last year runs to today). ``max_uni`` limits the choice to the most traded
    ``max_uni`` names (post hoc, 2026-12-06: the established, more liquid variant)."""
    lr = np.load(OUT / "grid_logret.npy")
    meta = pl.read_parquet(OUT / "grid_rows.parquet")
    dates = meta["date"].to_list()
    yrs = np.array([d.year for d in dates])
    rf, b500 = meta["rf"].to_numpy(), meta["b500"].to_numpy()
    cfgs = configs()
    names = [name(c) for c in cfgs]
    index = {key(c): i for i, c in enumerate(cfgs)}
    nb = {i: neighbours(c, index) for i, c in enumerate(cfgs)}
    years = sorted(set(yrs))
    picks = {tr: {} for tr in TRACKS}
    for y in range(first, years[-1]):
        hi = int(np.flatnonzero(yrs == y)[-1]) + 1
        span = ((dates[hi - 1] - dates[0]).days + 1) / 365.25
        m = {}
        for lo in range(0, len(cfgs), 3000):
            part = metrics_np(lr[lo:lo + 3000, :hi], rf[:hi], span)
            for k, v in part.items():
                m.setdefault(k, []).append(v)
        m = {k: np.concatenate(v) for k, v in m.items()}
        bb = {k: float(v[0]) for k, v in metrics_np(np.log1p(b500[:hi])[None, :], rf[:hi], span).items()}
        for tr in TRACKS:
            members = [i for i, c in enumerate(cfgs) if track_of(c["reb"]) == tr and (max_uni is None or c["uni"] <= max_uni)]
            picks[tr][y] = choose(m, bb, members, nb, "balanced")
        print(f"  {y}: " + " · ".join(f"{tr} {names[picks[tr][y]] if picks[tr][y] is not None else 'cash'}" for tr in TRACKS), flush=True)
    tr_ret = {}
    for tr, pk in picks.items():
        out = np.full(len(dates), np.nan)
        prev = None
        for y in range(first, years[-1]):
            d = np.flatnonzero(yrs == y + 1)
            c = pk[y]
            out[d] = lr[c, d] if c is not None else np.log1p(rf[d])
            if prev is not None and c != prev:
                out[d[0]] += math.log(1 - switch_cost)
            prev = c
        tr_ret[tr] = out
    mom30 = index[("mom30", "F0", 200, 30, 126, "ew", False, False)]
    tr_ret["nifty500"] = np.log1p(b500)
    tr_ret["momentum30"] = lr[mom30].astype(float)
    simple = {k: np.expm1(v) for k, v in tr_ret.items()}
    tr_ret["combo"] = np.log1p(sum(w * simple[k] for k, w in COMBO.items()))
    tr_ret["equal3"] = np.log1p(sum(simple[k] for k in TRACKS) / 3)
    lo = int(np.flatnonzero(yrs == first + 1)[0])
    span = ((dates[-1] - dates[lo]).days + 1) / 365.25
    keys = list(tr_ret)
    m = metrics_np(np.stack([tr_ret[k][lo:] for k in keys]), rf[lo:], span)
    rep = {"oos": f"{dates[lo]} → {dates[-1]}", "metrics": {k: {q: float(v[i]) for q, v in m.items()} for i, k in enumerate(keys)},
           "picks": {tr: {str(y): (names[c] if c is not None else None) for y, c in pk.items()} for tr, pk in picks.items()},
           "current_pick": {tr: (names[pk[years[-2]]] if pk[years[-2]] is not None else None) for tr, pk in picks.items()}}
    ann = {k: np.array([v[yrs == y].sum() for y in range(first + 1, years[-1] + 1)]) for k, v in tr_ret.items()}
    rep["annual"] = {k: [float(x) for x in np.expm1(v)] for k, v in ann.items()}
    rep["vs"] = {}
    for k in [*TRACKS, "combo", "equal3"]:
        out = {}
        for bname in ("nifty500", "momentum30"):
            x = ann[k] - ann[bname]
            out[bname] = {"excess": rep["metrics"][k]["cagr"] - rep["metrics"][bname]["cagr"],
                          "t_annual": float(x.mean() / (x.std(ddof=1) + 1e-12) * math.sqrt(len(x))), "years_ahead": int((x > 0).sum()), "years": len(x)}
        rep["vs"][k] = out
    rep["current_section7"] = section7(range(first + 1, years[-1] + 1))
    print(f"out of sample {rep['oos']}:")
    for k in keys:
        v = rep["metrics"][k]
        print(f"  {k:10s} CAGR {v['cagr']:.3f} vol {v['vol']:.3f} Sharpe {v['sharpe']:.2f} DD {v['maxdd']:.3f}"
              + (f" | vs Nifty {rep['vs'][k]['nifty500']['excess']:+.3f} (t {rep['vs'][k]['nifty500']['t_annual']:.1f}, "
                 f"{rep['vs'][k]['nifty500']['years_ahead']}/{rep['vs'][k]['nifty500']['years']} yrs) vs mom30 {rep['vs'][k]['momentum30']['excess']:+.3f}"
                 if k in rep["vs"] else ""))
    print("  §7 choices over the same years:", rep["current_section7"])
    print("  current picks:", rep["current_pick"])
    save(tag, rep)


def split(cut: int = 2018):
    """The §7 split: each track and mode chooses with data 2011-01-03 → the end of ``cut`` and is judged on the
    rest (2019 → today), against the Nifty 500, momentum-30 and the §7 choices over the same years."""
    lr = np.load(OUT / "grid_logret.npy")
    meta = pl.read_parquet(OUT / "grid_rows.parquet")
    dates = meta["date"].to_list()
    yrs = np.array([d.year for d in dates])
    rf, b500 = meta["rf"].to_numpy(), meta["b500"].to_numpy()
    cfgs = configs()
    names = [name(c) for c in cfgs]
    index = {key(c): i for i, c in enumerate(cfgs)}
    nb = {i: neighbours(c, index) for i, c in enumerate(cfgs)}
    hi = int(np.flatnonzero(yrs == cut)[-1]) + 1
    span_in = ((dates[hi - 1] - dates[0]).days + 1) / 365.25
    span_out = ((dates[-1] - dates[hi]).days + 1) / 365.25
    m_in, m_out = {}, {}
    for lo in range(0, len(cfgs), 3000):
        for m, part in ((m_in, metrics_np(lr[lo:lo + 3000, :hi], rf[:hi], span_in)),
                        (m_out, metrics_np(lr[lo:lo + 3000, hi:], rf[hi:], span_out))):
            for k, v in part.items():
                m.setdefault(k, []).append(v)
    m_in = {k: np.concatenate(v) for k, v in m_in.items()}
    m_out = {k: np.concatenate(v) for k, v in m_out.items()}
    b_in = {k: float(v[0]) for k, v in metrics_np(np.log1p(b500[:hi])[None, :], rf[:hi], span_in).items()}
    b_out = {k: float(v[0]) for k, v in metrics_np(np.log1p(b500[hi:])[None, :], rf[hi:], span_out).items()}
    mom30 = index[("mom30", "F0", 200, 30, 126, "ew", False, False)]
    rep = {"in": f"{dates[0]} → {dates[hi - 1]}", "out": f"{dates[hi]} → {dates[-1]}", "nifty500_out": b_out,
           "momentum30_out": {k: float(v[mom30]) for k, v in m_out.items()},
           "section7_out": section7(range(cut + 1, int(yrs[-1]) + 1)), "tracks": {}}
    print(f"choose {rep['in']}, judge {rep['out']}: Nifty CAGR {b_out['cagr']:.3f} DD {b_out['maxdd']:.3f} · "
          f"mom30 {rep['momentum30_out']['cagr']:.3f} · §7 {rep['section7_out']}")
    for tr in TRACKS:
        members = [i for i, c in enumerate(cfgs) if track_of(c["reb"]) == tr]
        rep["tracks"][tr] = {}
        for mode in ("balanced", "stable", "exploratory"):
            i = choose(m_in, b_in, members, nb, mode)
            if i is None:
                rep["tracks"][tr][mode] = {"pick": None}
                continue
            pct = float((m_out["cagr"][members] < m_out["cagr"][i]).mean())
            r = {"pick": names[i], "in": {k: float(v[i]) for k, v in m_in.items()}, "out": {k: float(v[i]) for k, v in m_out.items()},
                 "out_rank_pct": pct}
            rep["tracks"][tr][mode] = r
            print(f"  {tr:6s} {mode:11s} {names[i]:45s} in {r['in']['cagr']:.3f} → out {r['out']['cagr']:.3f} "
                  f"(Sharpe {r['out']['sharpe']:.2f} DD {r['out']['maxdd']:.3f}, beats {pct:.0%} of the track)")
        rep["tracks"][tr]["out_median_cagr"] = float(np.median(m_out["cagr"][members]))
    save("split", rep)


def section7(years) -> dict:
    """CAGR of the §7 choices (S2, M1, L5 and their combined book) over the walk-forward years, from their recorded
    calendar-year returns (the current year is partial, as in the walk-forward)."""
    t = json.loads((REPO / "reports/alpha/india_tracks.json").read_text())
    out = {}
    for tr, code in CURRENT.items():
        by = t["candidates"][code].get("by_year") or t["candidates"][code]["full"].get("by_year", {})
        r = [by.get(str(y), by.get(y)) for y in years]
        if all(x is not None for x in r):
            out[f"{tr}:{code}"] = float(np.prod([1 + x for x in r]) ** (1 / len(r)) - 1)
    return out


# ---------------------------------------------------------------- stress tests of the walk-forward records

def run_config(D: Data, c: dict, S: torch.Tensor, cost: float = COST, nobuy=None) -> np.ndarray:
    """One configuration's daily returns from the first scored session (tranches averaged, overlay applied)."""
    acc = sum(simulate(D, S, c["reb"], o, [(c["uni"], c["filt"], c["k"], c["wt"], c["buf"])], cost, nobuy)
              for o in OFFSETS[c["reb"]]) / len(OFFSETS[c["reb"]])
    r = acc[0].cpu().numpy()
    return (overlay(D, r, cost) if c["ov"] else r)[D.first:]


def locked_up(D: Data) -> torch.Tensor:
    """Upper-circuit proxy on each day (alpha/india.py's definition): close at the high and up ≥ 4.5%."""
    px = I.load_prices(D.cfg).sort("ticker", "date").with_columns(
        r1=pl.col("close") / pl.col("close").shift(1).over("ticker") - 1)
    px = px.with_columns(up=((pl.col("close") >= pl.col("high") * 0.9995) & (pl.col("r1") >= 0.045)).cast(pl.Float64))
    return torch.tensor(np.nan_to_num(D.mk.matrix(px.select("date", "ticker", "up"), "up")) > 0, device=DEV_)


def stress():
    """Rebuild each track's walk-forward record under harder assumptions: costs 25 and 40 bps per side; the trade a
    session after the signal; no buying of names locked at the upper circuit; and all of these together."""
    wf = load_rep()["walkforward"]
    D = Data()
    cfgs = {name(c): c for c in configs()}
    yrs = np.array([d.year for d in D.dates[D.first:]])
    lock = locked_up(D)
    scen = {"base": dict(cost=COST, lag=0, lock=False), "cost25": dict(cost=25e-4, lag=0, lock=False),
            "cost40": dict(cost=40e-4, lag=0, lock=False), "lag1": dict(cost=COST, lag=1, lock=False),
            "no_locked_buys": dict(cost=COST, lag=0, lock=True), "all": dict(cost=25e-4, lag=1, lock=True)}
    meta = pl.read_parquet(OUT / "grid_rows.parquet")
    rf = meta["rf"].to_numpy()
    first_oos = int(wf["oos"][:4])
    lo = int(np.flatnonzero(yrs == first_oos)[0])
    span = ((D.dates[-1] - D.dates[D.first + lo]).days + 1) / 365.25
    Scache = {}
    rep = {}
    for sname, sc in scen.items():
        series = {}
        for tr, pk in wf["picks"].items():
            out = np.zeros(len(yrs))
            prev = None
            for y, nm in pk.items():
                d = np.flatnonzero(yrs == int(y) + 1)
                c = cfgs[nm]
                k = (c["signal"], sc["lag"])
                if k not in Scache:
                    S = D.S(c["signal"])
                    Scache[k] = torch.cat([torch.full_like(S[:1], float("nan")), S[:-1]]) if sc["lag"] else S
                r = run_config(D, c, Scache[k], sc["cost"], lock if sc["lock"] else None)
                out[d] = np.log1p(r[d])
                if prev is not None and nm != prev:
                    out[d[0]] += math.log(1 - 2 * sc["cost"])
                prev = nm
            series[tr] = out[lo:]
        simple = {k: np.expm1(v) for k, v in series.items()}
        series["combo"] = np.log1p(sum(w * simple[k] for k, w in COMBO.items()))
        keys = list(series)
        m = metrics_np(np.stack([series[k] for k in keys]), rf[lo:], span)
        rep[sname] = {k: {q: float(v[i]) for q, v in m.items()} for i, k in enumerate(keys)}
        print(f"{sname:15s} " + " · ".join(f"{k} {rep[sname][k]['cagr']:.3f} (DD {rep[sname][k]['maxdd']:.2f})" for k in keys), flush=True)
    b = metrics_np(np.log1p(meta["b500"].to_numpy()[lo:])[None, :], rf[lo:], span)
    rep["nifty500"] = {q: float(v[0]) for q, v in b.items()}
    print(f"Nifty 500 same window: CAGR {rep['nifty500']['cagr']:.3f}")
    save("stress", rep)


def controls():
    """Equal-weight holdings of every eligible name (no selection), monthly: how much of a pick's excess is the
    universe's size tilt rather than stock selection. Reported over the walk-forward window."""
    wf = load_rep()["walkforward"]
    D = Data()
    S = torch.where(D.trading, torch.zeros((), device=DEV_), torch.tensor(float("nan"), device=DEV_)).float()
    meta = pl.read_parquet(OUT / "grid_rows.parquet")
    rf = meta["rf"].to_numpy()
    yrs = np.array([d.year for d in D.dates[D.first:]])
    lo = int(np.flatnonzero(yrs == int(wf["oos"][:4]))[0])
    span = ((D.dates[-1] - D.dates[D.first + lo]).days + 1) / 365.25
    rep = {}
    for u in UNIS:
        for f in ("F0", "F2"):
            c = dict(signal="none", filt=f, uni=u, k=u, reb=21, wt="ew", buf=False, ov=False)
            r = run_config(D, c, S)
            m = metrics_np(np.log1p(r[lo:])[None, :], rf[lo:], span)
            rep[f"ew_top{u}_{f}"] = {q: float(v[0]) for q, v in m.items()}
            print(f"  equal weight top {u} {f}: CAGR {rep[f'ew_top{u}_{f}']['cagr']:.3f} Sharpe {rep[f'ew_top{u}_{f}']['sharpe']:.2f} "
                  f"DD {rep[f'ew_top{u}_{f}']['maxdd']:.3f}", flush=True)
    save("controls", rep)


# ---------------------------------------------------------------- statistics and forward paths

def stats():
    from trading_system.forecast.selection import deflated_sharpe
    sys.path.insert(0, str(Path(__file__).parent))
    import us_engine_2026_12 as U
    rep_all = load_rep()
    lr = np.load(OUT / "grid_logret.npy")
    meta = pl.read_parquet(OUT / "grid_rows.parquet")
    cfgs = configs()
    names = [name(c) for c in cfgs]
    index = {key(c): i for i, c in enumerate(cfgs)}
    b = torch.tensor(np.log1p(meta["b500"].to_numpy()), dtype=torch.float32, device=DEV_)
    mom30 = index[("mom30", "F0", 200, 30, 126, "ew", False, False)]
    rep = {}
    for tr in TRACKS:
        members = [i for i, c in enumerate(cfgs) if track_of(c["reb"]) == tr]
        X = torch.tensor(lr[members], device=DEV_)
        r = {}
        for bname, ref in (("nifty500", b), ("momentum30", torch.tensor(lr[mom30], device=DEV_))):
            d = (X - ref[None, :]).T.contiguous()
            keep = d.std(0) > 0
            s = U.spa(d[:, keep])
            s["best"] = names[[m for m, k in zip(members, keep.tolist()) if k][s["best"]]]
            r[f"spa_vs_{bname}"] = s
        d = (X - b[None, :]).T.contiguous()
        r["pbo"] = U.pbo_fast(d)
        bal = rep_all["select"]["tracks"][tr]["balanced"]
        if bal.get("pick"):
            sr = (d.mean(0) / d.std(0)).cpu().numpy()
            x = (lr[bal["index"]] - np.log1p(meta["b500"].to_numpy())).astype(float)
            r["dsr_vs_nifty500"] = deflated_sharpe(x, len(cfgs), float(np.nanvar(sr)), h=1)
        rep[tr] = r
        print(f"{tr:6s} SPA vs Nifty p {r['spa_vs_nifty500']['p']:.4f} (best {r['spa_vs_nifty500']['best']}) · vs mom30 p {r['spa_vs_momentum30']['p']:.4f} "
              f"(best {r['spa_vs_momentum30']['best']}) · PBO {r['pbo']['pbo']:.2f}" + (f" · DSR {r['dsr_vs_nifty500']['dsr']:.2f}" if "dsr_vs_nifty500" in r else ""), flush=True)
        del X, d
    save("stats", rep)


def forward(n_paths: int = 1_000_000, years: int = 5, block: float = 63, batch: int = 10_000, seed: int = 3):
    """Five-year paths by a stationary bootstrap of the joint daily returns of (a) the walk-forward records
    (out of sample) and (b) the current balanced picks over 2011 → today (in sample, so optimistic)."""
    sys.path.insert(0, str(Path(__file__).parent))
    import us_engine_2026_12 as U
    rep_all = load_rep()
    wf, sel = rep_all["walkforward"], rep_all["select"]
    lr = np.load(OUT / "grid_logret.npy")
    meta = pl.read_parquet(OUT / "grid_rows.parquet")
    cfgs = configs()
    index = {key(c): i for i, c in enumerate(cfgs)}
    mom30 = index[("mom30", "F0", 200, 30, 126, "ew", False, False)]
    dates = meta["date"].to_list()
    lo = next(i for i, d in enumerate(dates) if str(d) >= wf["oos"][:10])
    b500 = np.log1p(meta["b500"].to_numpy())
    # (a) out-of-sample records, rebuilt from the picks (same as walkforward)
    yrs = np.array([d.year for d in dates])
    names = [name(c) for c in cfgs]
    series_a = {}
    for tr in TRACKS:
        out = np.zeros(len(dates))
        for y, nm in wf["picks"][tr].items():
            d = np.flatnonzero(yrs == int(y) + 1)
            out[d] = lr[names.index(nm), d] if nm else np.log1p(meta["rf"].to_numpy()[d])
        series_a[tr] = out[lo:]
    series_a["combo"] = np.log1p(sum(w * np.expm1(series_a[k]) for k, w in COMBO.items()))
    series_a["nifty500"], series_a["momentum30"] = b500[lo:], lr[mom30, lo:].astype(float)
    series_b = {tr: lr[sel["tracks"][tr]["balanced"]["index"]].astype(float) for tr in TRACKS if sel["tracks"][tr]["balanced"].get("pick")}
    series_b["combo"] = np.log1p(sum(w * np.expm1(series_b[k]) for k, w in COMBO.items() if k in series_b))
    series_b["nifty500"], series_b["momentum30"] = b500, lr[mom30].astype(float)
    rep = {"n_paths": n_paths, "years": years, "block": block}
    gen = torch.Generator(device=DEV_).manual_seed(seed)
    for label, ser in (("out_of_sample", series_a), ("in_sample", series_b)):
        keys = list(ser)
        Xs = torch.tensor(np.stack([ser[k] for k in keys]), dtype=torch.float32, device=DEV_)
        n_src, L = Xs.shape[1], years * 252
        W, DD = [], []
        for _ in range(0, n_paths, batch):
            idx = U.sb_index(batch, L, block, gen, n_src=n_src)
            x = Xs[:, idx]                                            # K × batch × L
            cum = torch.cumsum(x, 2)
            W.append(cum[:, :, -1].cpu())
            peak = torch.cummax(torch.cat([torch.zeros_like(cum[:, :, :1]), cum], 2), 2).values[:, :, 1:]
            DD.append(torch.expm1((cum - peak).min(2).values).cpu())
        W, DD = torch.cat(W, 1), torch.cat(DD, 1)
        res = {}
        for i, k in enumerate(keys):
            g = torch.expm1(W[i] / years)
            res[k] = {"cagr_median": float(g.median()), "cagr_p05": float(g.quantile(.05)), "cagr_p95": float(g.quantile(.95)),
                      "p_beat_nifty500": float((W[i] > W[keys.index("nifty500")]).float().mean()),
                      "p_beat_momentum30": float((W[i] > W[keys.index("momentum30")]).float().mean()),
                      "maxdd_median": float(DD[i].median()), "p_dd_worse_30": float((DD[i] < -0.30).float().mean())}
            print(f"  {label:13s} {k:10s} " + " ".join(f"{q} {v:.3f}" for q, v in res[k].items()), flush=True)
        rep[label] = res
    save("forward", rep)


def load_rep() -> dict:
    return json.loads(REP.read_text()) if REP.exists() else {}


def save(stage: str, obj: dict):
    rep = load_rep()
    rep[stage] = obj
    tmp = REP.with_suffix(".tmp")
    tmp.write_text(json.dumps(rep, indent=1, default=str))
    tmp.replace(REP)


if __name__ == "__main__":
    {"validate": validate, "grid": grid, "select": select, "walkforward": walkforward, "walkforward250": lambda: walkforward(max_uni=250, tag="walkforward_top250"), "split": split, "stress": stress, "controls": controls, "stats": stats,
     "forward": forward}[sys.argv[1]]()
