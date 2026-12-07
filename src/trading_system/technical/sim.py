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
    """``trigger``: (level today, slope per session) or None if already in the trade at ``price``."""
    steps = (wait if trigger else 0) + hold
    P = price * np.exp(paths(r, n, steps, drift, seed=seed))
    t_in = np.zeros(n, np.int64)
    if trigger:
        lvl = trigger[0] + trigger[1] * np.arange(1, wait + 1)
        hit = d * (P[:, :wait] - lvl) > 0
        trig = hit.any(1)
        t_in = np.where(trig, hit.argmax(1) + 1, -1)
    else:
        trig = np.ones(n, bool)
    out = np.full(n, "none", dtype=object)
    ret = np.full(n, np.nan)
    days = np.full(n, np.nan)
    for i in np.flatnonzero(trig):
        e = t_in[i]
        entry = P[i, e - 1] if e > 0 else price
        seg = P[i, e:e + hold]
        tg = np.flatnonzero(d * (seg - target) >= 0)
        sp = np.flatnonzero(d * (seg - stop) <= 0)
        j_t, j_s = (tg[0] if len(tg) else hold), (sp[0] if len(sp) else hold)
        if j_t < j_s:
            out[i], x, days[i] = "target", seg[j_t], j_t + 1
        elif j_s < hold:
            out[i], x, days[i] = "stop", seg[j_s], j_s + 1
        else:
            out[i], x, days[i] = "time", seg[-1], len(seg)
        ret[i] = d * (x / entry - 1)
    k = trig.sum()
    risk = abs(price - stop) / price if not trigger else abs(trigger[0] - stop) / trigger[0]
    res = {"paths": n, "p_trigger": float(trig.mean()) if trigger else 1.0,
           "median_wait": float(np.median(t_in[trig])) if trigger and k else 0.0}
    if k:
        res |= {"p_target": float((out == "target").sum() / k), "p_stop": float((out == "stop").sum() / k),
                "p_time": float((out == "time").sum() / k), "mean_ret": float(np.nanmean(ret)),
                "median_ret": float(np.nanmedian(ret)), "p_profit": float((ret[trig] > 0).mean()),
                "exp_R": float(np.nanmean(ret) / risk) if risk > 0 else None, "median_days": float(np.nanmedian(days))}
    return res
