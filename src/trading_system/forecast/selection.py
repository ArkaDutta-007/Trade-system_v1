"""Selection statistics promised in docs/RESEARCH_FORECAST.md §4, applied to the per-date loss series the stages save
(data/gold/forecast/losses/): Holm across horizons, Hansen's model confidence set, the probability of backtest
overfitting (combinatorially symmetric cross-validation) and the deflated Sharpe ratio of the chosen variant.

A variant's daily "performance" is the reduction of its cross-sectional squared error against a baseline on the
same stock-days, so these statistics ask the question the forecaster is judged on: is the chosen location better
than the alternatives by more than the search over alternatives would produce by luck?
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import polars as pl
from scipy import stats


def holm(p: dict[str, float]) -> dict[str, float]:
    """Holm–Bonferroni adjusted p-values (step-down, monotone)."""
    items = sorted(((v, k) for k, v in p.items() if v == v), key=lambda x: x[0])
    m, out, run = len(items), {}, 0.0
    for i, (v, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * v))
        out[k] = run
    return out


def aligned(losses: dict[str, pl.DataFrame]) -> tuple[list, np.ndarray]:
    """Dates common to every series and the (T × N) loss matrix, columns in ``losses`` order."""
    names = list(losses)
    j = None
    for n in names:
        f = losses[n].select("date", pl.col("loss").alias(n))
        j = f if j is None else j.join(f, on="date", how="inner")
    j = j.sort("date").drop_nulls()
    return j["date"].to_list(), j.select(names).to_numpy()


def _block_index(T: int, b: int, rng: np.random.Generator) -> np.ndarray:
    """Moving-block bootstrap: indices of ⌈T/b⌉ blocks of length b, cut to T."""
    starts = rng.integers(0, T - b + 1, size=math.ceil(T / b))
    return (starts[:, None] + np.arange(b)[None, :]).ravel()[:T]


def mcs(L: np.ndarray, names: list[str], h: int, alpha: float = 0.10, B: int = 1000, seed: int = 0) -> dict:
    """Hansen–Lunde–Nason model confidence set with the T_max statistic and a moving-block bootstrap (block ≥ 2h).
    Returns the surviving set and each eliminated model's p-value (the MCS p-value)."""
    rng = np.random.default_rng(seed)
    T = L.shape[0]
    b = max(2 * h, 10)
    idx = [_block_index(T, b, rng) for _ in range(B)]
    alive = list(range(L.shape[1]))
    pvals, running = {}, 0.0
    while len(alive) > 1:
        X = L[:, alive]
        d = X - X.mean(axis=1, keepdims=True)                   # loss relative to the set's average
        dbar = d.mean(axis=0)
        boot = np.stack([d[i].mean(axis=0) for i in idx])        # B × k
        se = boot.std(axis=0) + 1e-18
        t = dbar / se
        tmax = t.max()
        tb = ((boot - dbar) / se).max(axis=1)
        p = float((tb >= tmax).mean())
        running = max(running, p)
        if running >= alpha:
            break
        worst = alive[int(np.argmax(t))]
        pvals[names[worst]] = running
        alive.remove(worst)
    for k in alive:
        pvals[names[k]] = 1.0
    return {"alpha": alpha, "block": b, "superior_set": [names[k] for k in alive], "mcs_p": pvals}


def pbo(perf: np.ndarray, S: int = 16) -> dict:
    """Probability of backtest overfitting by CSCV (Bailey, Borwein, López de Prado & Zhu 2017): split the T dates
    into S blocks; for every half/half split pick the in-sample best variant (by mean/sd) and record its
    out-of-sample rank. PBO = share of splits where it lands in the bottom half."""
    T, N = perf.shape
    if N < 2:
        return {"pbo": float("nan"), "n_splits": 0}
    blocks = np.array_split(np.arange(T), S)
    def sr(x: np.ndarray) -> np.ndarray:
        return x.mean(axis=0) / (x.std(axis=0) + 1e-18)

    lam = []
    for ins in itertools.combinations(range(S), S // 2):
        i_idx = np.concatenate([blocks[k] for k in ins])
        o_idx = np.concatenate([blocks[k] for k in range(S) if k not in ins])
        best = int(np.argmax(sr(perf[i_idx])))
        o = sr(perf[o_idx])
        w = (stats.rankdata(o)[best]) / (N + 1)
        lam.append(math.log(w / (1 - w)))
    lam = np.array(lam)
    return {"pbo": float((lam <= 0).mean()), "n_splits": len(lam), "median_logit": float(np.median(lam))}


def deflated_sharpe(x: np.ndarray, n_trials: int, sr_var: float, h: int = 1) -> dict:
    """Deflated Sharpe ratio (Bailey & López de Prado 2014) of a daily series ``x``: the probability that its true
    Sharpe exceeds the maximum expected from ``n_trials`` unskilled variants whose Sharpe estimates vary by
    ``sr_var``. Skew and kurtosis enter through the Sharpe's standard error. ``h``: the series is built from
    overlapping h-session outcomes, so it carries about T/h independent observations."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    T = len(x) / max(h, 1)
    sr = x.mean() / (x.std(ddof=1) + 1e-18)
    g3, g4 = stats.skew(x), stats.kurtosis(x, fisher=False)
    e = 0.5772156649
    N = max(n_trials, 2)
    sr0 = math.sqrt(max(sr_var, 0.0)) * ((1 - e) * stats.norm.ppf(1 - 1 / N) + e * stats.norm.ppf(1 - 1 / (N * math.e)))
    denom = math.sqrt(max(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2, 1e-12))
    return {"sr_daily": float(sr), "sr0_daily": float(sr0), "n_trials": N, "T_effective": round(T, 1),
            "dsr": float(stats.norm.cdf((sr - sr0) * math.sqrt(T - 1) / denom))}
