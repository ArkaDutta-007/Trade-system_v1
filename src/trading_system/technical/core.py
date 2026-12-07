"""Indicators, zigzag swing pivots and support/resistance levels.

Causality: a swing pivot at bar ``i`` is only *confirmed* at a later bar ``conf`` — once price has moved ``k``·ATR
away from it. Everything that walks bars (the pattern study, ``levels(..., upto=t)``) uses only pivots with
``conf <= t``, so nothing is known before it was knowable.
"""
from __future__ import annotations

import numpy as np
from numba import njit


def atr(h: np.ndarray, lo: np.ndarray, c: np.ndarray, n: int = 14) -> np.ndarray:
    """Wilder's average true range (NaN until ``n`` bars exist)."""
    pc = np.concatenate([[c[0]], c[:-1]])
    tr = np.maximum(h - lo, np.maximum(np.abs(h - pc), np.abs(lo - pc)))
    return _wilder(tr, n)


@njit(cache=True)
def _wilder(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    if len(x) < n:
        return out
    s = 0.0
    for i in range(n):
        s += x[i]
    out[n - 1] = s / n
    for i in range(n, len(x)):
        out[i] = out[i - 1] + (x[i] - out[i - 1]) / n
    return out


def sma(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    if len(x) >= n:
        cs = np.cumsum(np.insert(x, 0, 0.0))
        out[n - 1:] = (cs[n:] - cs[:-n]) / n
    return out


def rsi(c: np.ndarray, n: int = 14) -> np.ndarray:
    d = np.diff(c, prepend=c[0])
    up, dn = _wilder(np.maximum(d, 0.0), n), _wilder(np.maximum(-d, 0.0), n)
    with np.errstate(divide="ignore", invalid="ignore"):
        return 100 - 100 / (1 + up / dn)


@njit(cache=True)
def zigzag(h: np.ndarray, lo: np.ndarray, a: np.ndarray, k: float):
    """Alternating swing highs/lows that reversed by at least ``k``·ATR. Returns (bar, price, kind ±1, confirmed_at)
    arrays plus the unconfirmed running extreme (bar, price, kind) of the current swing."""
    n = len(h)
    idx = np.empty(n, np.int64)
    pr = np.empty(n)
    kind = np.empty(n, np.int8)
    conf = np.empty(n, np.int64)
    m = 0
    trend = 0
    hi_i, hi_p, lo_i, lo_p = 0, h[0], 0, lo[0]
    for i in range(1, n):
        thr = k * a[i]
        if trend >= 0 and h[i] > hi_p:
            hi_i, hi_p = i, h[i]
        if trend <= 0 and lo[i] < lo_p:
            lo_i, lo_p = i, lo[i]
        if not (thr > 0):
            continue
        if trend >= 0 and hi_i < i and hi_p - lo[i] >= thr:
            idx[m], pr[m], kind[m], conf[m] = hi_i, hi_p, 1, i
            m += 1
            trend = -1
            lo_i, lo_p = i, lo[i]
        elif trend <= 0 and lo_i < i and h[i] - lo_p >= thr:
            idx[m], pr[m], kind[m], conf[m] = lo_i, lo_p, -1, i
            m += 1
            trend = 1
            hi_i, hi_p = i, h[i]
    if trend == 1:
        ext = (hi_i, hi_p, 1)
    elif trend == -1:
        ext = (lo_i, lo_p, -1)
    else:
        ext = (n - 1, h[n - 1], 0)
    return idx[:m], pr[:m], kind[:m], conf[:m], ext


class Pivots:
    """Confirmed pivots of one series (arrays sorted by bar)."""

    def __init__(self, h: np.ndarray, lo: np.ndarray, a: np.ndarray, k: float = 2.0):
        self.i, self.p, self.kind, self.conf, self.ext = zigzag(h, lo, a, k)

    def upto(self, t: int) -> int:
        """Number of pivots confirmed by bar ``t`` (they are confirmed in bar order)."""
        return int(np.searchsorted(self.conf, t, side="right"))


def levels(piv: Pivots, c: np.ndarray, a: np.ndarray, t: int, lookback: int = 504, tol_atr: float = 0.6,
           min_touch: int = 2, max_levels: int = 6) -> list[dict]:
    """Support/resistance at bar ``t``: confirmed pivots of the last ``lookback`` bars clustered within
    ``tol_atr``·ATR. A level's strength = touches, recency-weighted. Below today's close = support."""
    m = piv.upto(t)
    sel = np.flatnonzero((piv.i[:m] >= t - lookback))
    if len(sel) == 0 or not np.isfinite(a[t]):
        return []
    tol = tol_atr * a[t]
    order = sel[np.argsort(piv.p[sel])]
    clusters, cur = [], [order[0]]
    for j in order[1:]:
        if piv.p[j] - np.mean(piv.p[cur]) <= tol:
            cur.append(j)
        else:
            clusters.append(cur)
            cur = [j]
    clusters.append(cur)
    out = []
    for cl in clusters:
        cl = np.array(cl)
        if len(cl) < min_touch:
            continue
        w = 0.5 ** ((t - piv.i[cl]) / 252)
        price = float(np.average(piv.p[cl], weights=w))
        out.append({"price": price, "touches": int(len(cl)), "strength": float(w.sum()), "last": int(piv.i[cl].max()),
                    "first": int(piv.i[cl].min()), "kind": "support" if price < c[t] else "resistance"})
    out.sort(key=lambda x: -x["strength"])
    return out[:max_levels]


def swing_beyond(piv: Pivots, c: np.ndarray, t: int, lookback: int = 504) -> tuple[float | None, float | None]:
    """The nearest single confirmed swing point below and above today's close in the last ``lookback`` bars: what a
    chart reader uses when no level (≥ 2 touches) lies on that side. Display only — not a model input."""
    m = piv.upto(t)
    p = piv.p[:m][piv.i[:m] >= t - lookback]
    lo, hi = p[p < c[t]], p[p >= c[t]]
    return (float(lo.max()) if len(lo) else None), (float(hi.min()) if len(hi) else None)


def nearest(lv: list[dict], price: float) -> tuple[dict | None, dict | None]:
    sup = max((x for x in lv if x["price"] < price), key=lambda x: x["price"], default=None)
    res = min((x for x in lv if x["price"] >= price), key=lambda x: x["price"], default=None)
    return sup, res
