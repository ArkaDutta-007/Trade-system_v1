"""Trigger-based Monte Carlo of one setup on one stock.

Paths are a stationary block bootstrap of the stock's own last two years of daily log returns (keeps its volatility,
fat tails and short-range dependence), re-centred on a chosen drift (the forecast layer's expected return, the
stock's historical mean, or zero). On each path, from today's close: wait up to ``wait`` sessions for a close beyond
the trigger line (skipped if the setup has already triggered); after the entry, exit at the first close at or beyond
the target or the stop, or after ``hold`` sessions. The same algorithm runs in the browser (web/app.js) so the site
can re-run it with other levels.
"""
from __future__ import annotations

import numpy as np


def log_drift(expected: float | None, h: int, r: np.ndarray) -> float:
    """The daily log drift that makes the bootstrap's mean h-session SIMPLE return equal ``expected`` (the forecast's
    E[r]): log(1 + E)/h − ½σ², σ² the daily variance of ``r``. Using log(1 + E)/h alone would add ½σ² a day —
    about 8%/yr for a 40%-volatility stock (RESEARCH_TECHNICAL §3.1)."""
    if expected is None or not np.isfinite(expected):
        return 0.0
    r = r[np.isfinite(r)]
    return float(np.log1p(expected) / h - 0.5 * (r.var() if len(r) > 1 else 0.0))


def paths(r: np.ndarray, n: int, steps: int, drift: float, block: float = 5.0, seed: int = 0) -> np.ndarray:
    """``n × steps`` cumulative log returns."""
    rng = np.random.default_rng(seed)
    r = r[np.isfinite(r)]
    r = r - r.mean() + drift
    T = len(r)
    idx = np.empty((n, steps), np.int64)
    idx[:, 0] = rng.integers(0, T, n)
    jump = rng.random((n, steps)) < 1 / block
    fresh = rng.integers(0, T, (n, steps))
    for k in range(1, steps):
        idx[:, k] = np.where(jump[:, k], fresh[:, k], (idx[:, k - 1] + 1) % T)
    return np.cumsum(r[idx], axis=1)


def trigger_sim(r: np.ndarray, price: float, d: int, trigger: tuple[float, float] | None, stop: float, target: float,
                wait: int = 20, hold: int = 63, drift: float = 0.0, n: int = 4000, seed: int = 0) -> dict:
    """``trigger``: (level today, slope per session) or None if already in the trade at ``price``. Vectorised over
    paths: column ``k`` of the path matrix is session ``k + 1``."""
    steps = (wait if trigger else 0) + hold
    P = price * np.exp(paths(r, n, steps, drift, seed=seed))
    if trigger:
        hit = d * (P[:, :wait] - (trigger[0] + trigger[1] * np.arange(1, wait + 1))) > 0
        trig = hit.any(1)
        t_in = np.where(trig, hit.argmax(1) + 1, 0)            # the session whose close was the entry
    else:
        trig, t_in = np.ones(n, bool), np.zeros(n, np.int64)
    rows = np.arange(n)
    entry = np.where(t_in > 0, P[rows, np.maximum(t_in - 1, 0)], price)
    seg = np.take_along_axis(P, np.minimum(t_in[:, None] + np.arange(hold), steps - 1), axis=1)   # the holding window
    first = lambda m: np.where(m.any(1), m.argmax(1), hold)  # noqa: E731 — first session at/beyond a level
    j_t, j_s = first(d * (seg - target) >= 0), first(d * (seg - stop) <= 0)
    out = np.where(j_t < j_s, 0, np.where(j_s < hold, 1, 2))          # 0 target, 1 stop (also on a tie), 2 time
    j = np.where(out == 0, j_t, np.where(out == 1, j_s, hold - 1))
    ret = (d * (seg[rows, j] / entry - 1))[trig]
    out, days, k = out[trig], (j + 1)[trig], int(trig.sum())
    risk = abs(price - stop) / price if not trigger else abs(trigger[0] - stop) / trigger[0]
    res = {"paths": n, "p_trigger": float(trig.mean()) if trigger else 1.0,
           "median_wait": float(np.median(t_in[trig])) if trigger and k else 0.0}
    if k:
        res |= {"p_target": float((out == 0).mean()), "p_stop": float((out == 1).mean()), "p_time": float((out == 2).mean()),
                "mean_ret": float(ret.mean()), "median_ret": float(np.median(ret)), "p_profit": float((ret > 0).mean()),
                "exp_R": float(ret.mean() / risk) if risk > 0 else None, "median_days": float(np.median(days))}
    return res
