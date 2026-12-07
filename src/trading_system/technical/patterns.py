"""Classical chart patterns as tradeable *setups*: a trigger line, a direction, a stop and a measured-move target.

The engine walks bars in order. At bar ``t`` it (1) resolves the active setups — triggered when the close crosses
the trigger line in the setup's direction, dropped when invalidated or expired — and (2) looks for new setups
using only pivots confirmed by ``t`` and bars up to ``t``. The same engine drives the live chart and the
historical study (docs/RESEARCH_TECHNICAL.md), so what the site shows is what was tested.

Patterns: head & shoulders and its inverse, double top/bottom, ascending/descending/symmetrical triangles, rising
and falling wedges, rectangles, bull/bear flags and pennants, cup & handle. Geometry is in ATR units, so the same
thresholds work for a ₹50 stock and a $900 one.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .core import Pivots

NAMES = {
    "head_shoulders": "head & shoulders", "inv_head_shoulders": "inverse head & shoulders",
    "double_top": "double top", "double_bottom": "double bottom",
    "asc_triangle": "ascending triangle", "desc_triangle": "descending triangle", "sym_triangle": "symmetrical triangle",
    "rising_wedge": "rising wedge", "falling_wedge": "falling wedge", "rectangle": "rectangle",
    "bull_flag": "bull flag", "bear_flag": "bear flag", "bull_pennant": "bull pennant", "bear_pennant": "bear pennant",
    "cup_handle": "cup & handle",
}
# the direction the textbook expects; 0 = either (two setups, one per side)
BIAS = {"head_shoulders": -1, "inv_head_shoulders": 1, "double_top": -1, "double_bottom": 1, "asc_triangle": 1,
        "desc_triangle": -1, "sym_triangle": 0, "rising_wedge": -1, "falling_wedge": 1, "rectangle": 0,
        "bull_flag": 1, "bear_flag": -1, "bull_pennant": 1, "bear_pennant": -1, "cup_handle": 1}


@dataclass
class Setup:
    type: str
    dir: int                      # +1: buy on an upside break; −1: sell on a downside break
    found: int                    # bar at which the pattern became knowable
    b0: int                       # trigger line: value p0 at bar b0, slope per bar
    p0: float
    slope: float
    height: float                 # measured move added to the trigger level on the break
    stop: float
    invalid: float                # a close beyond this (against dir) kills the setup before it triggers
    expiry: int
    quality: float
    points: list = field(default_factory=list)      # [(bar, price)] defining points, for drawing
    lines: list = field(default_factory=list)       # [((bar, price), (bar, price))] trendlines, for drawing

    def level(self, t: int) -> float:
        return self.p0 + self.slope * (t - self.b0)

    @property
    def key(self) -> tuple:
        return (self.type, self.dir)


def _line(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Least-squares line → (slope, intercept, max |residual|)."""
    if len(x) == 1 or np.ptp(x) == 0:
        return 0.0, float(y.mean()), float(np.abs(y - y.mean()).max())
    s, b = np.polyfit(x.astype(float), y, 1)
    return float(s), float(b), float(np.abs(y - (s * x + b)).max())


# ── pivot-based detectors (run when a pivot is confirmed) ─────────────────────
def head_shoulders(B, P, K, t, a) -> list[Setup]:
    out = []
    if len(B) < 5:
        return out
    i, p, k = B[-5:], P[-5:], K[-5:]
    for sgn, name in ((1, "head_shoulders"), (-1, "inv_head_shoulders")):
        if not np.array_equal(k, sgn * np.array([1, -1, 1, -1, 1])):
            continue
        x = sgn * p                       # mirror the inverse pattern so one test covers both
        s1, h, s2, n1, n2 = x[0], x[2], x[4], x[1], x[3]
        sl = (n2 - n1) / (i[3] - i[1])
        neck = lambda b: n1 + sl * (b - i[1])  # noqa: E731
        hh = h - neck(i[2])
        if hh < 2 * a or h - max(s1, s2) < 0.4 * a:
            continue
        if min(s1 - neck(i[0]), s2 - neck(i[4])) < 0.35 * hh or abs(s1 - s2) > 0.5 * hh:
            continue
        d1, d2 = i[2] - i[0], i[4] - i[2]
        if not 0.4 <= d1 / d2 <= 2.5 or abs(sl) * (i[3] - i[1]) > 0.6 * hh:
            continue
        q = 1 - 0.5 * abs(s1 - s2) / (0.5 * hh) - 0.5 * abs(np.log(d1 / d2)) / np.log(2.5)
        dirn = -sgn
        out.append(Setup(name, dirn, t, int(i[1]), float(p[1]), float(sgn * sl), float(hh), float(p[4] + sgn * 0.25 * a),
                         float(p[4]), t + max(20, int(d2)), float(q), list(zip(i.tolist(), p.tolist())),
                         [((int(i[1]), float(p[1])), (int(i[3]), float(p[3])))]))
    return out


def double_top_bottom(B, P, K, t, a) -> list[Setup]:
    out = []
    if len(B) < 3:
        return out
    i, p, k = B[-3:], P[-3:], K[-3:]
    for sgn, name in ((1, "double_top"), (-1, "double_bottom")):
        if not np.array_equal(k, sgn * np.array([1, -1, 1])):
            continue
        x = sgn * p
        top, mid = max(x[0], x[2]), x[1]
        if abs(x[0] - x[2]) > 1.0 * a or top - mid < 2.5 * a or i[2] - i[0] < 10:
            continue
        q = 1 - abs(x[0] - x[2]) / a
        out.append(Setup(name, -sgn, t, int(i[1]), float(p[1]), 0.0, float(top - mid), float(sgn * (top + 0.25 * a)),
                         float(sgn * top), t + max(20, int(i[2] - i[0])), float(q), list(zip(i.tolist(), p.tolist())),
                         [((int(i[0]), float(p[1])), (int(t), float(p[1])))]))
    return out


def triangles(B, P, K, t, a) -> list[Setup]:
    """Triangles, wedges and rectangles from the last 5 or 6 alternating pivots."""
    for n in (6, 5):
        if len(B) < n:
            continue
        i, p, k = B[-n:], P[-n:], K[-n:]
        span = i[-1] - i[0]
        if span < 15 or span > 300:
            continue
        hi, lo = k == 1, k == -1
        sh, bh, rh = _line(i[hi], p[hi])
        sl, bl, rl = _line(i[lo], p[lo])
        if max(rh, rl) > 0.6 * a:
            continue
        w0 = (sh * i[0] + bh) - (sl * i[0] + bl)
        w1 = (sh * t + bh) - (sl * t + bl)
        if w0 < 2 * a or w1 <= 0.3 * a:
            continue
        rh_, rl_ = sh * span / a, sl * span / a            # total rise of each line across the pattern, in ATRs
        flat = lambda r: abs(r) < 1.0  # noqa: E731
        conv = w1 < 0.8 * w0
        if flat(rh_) and rl_ >= 1.0 and conv:
            typ = "asc_triangle"
        elif rh_ <= -1.0 and flat(rl_) and conv:
            typ = "desc_triangle"
        elif rh_ <= -1.0 and rl_ >= 1.0 and conv:
            typ = "sym_triangle"
        elif rh_ >= 1.0 and rl_ >= 1.0 and conv and sl > sh:
            typ = "rising_wedge"
        elif rh_ <= -1.0 and rl_ <= -1.0 and conv and sh < sl:
            typ = "falling_wedge"
        elif flat(rh_) and flat(rl_) and abs(w1 - w0) <= 0.25 * w0:
            typ = "rectangle"
        else:
            continue
        apex = int(i[0] + w0 / (sl - sh)) if sl != sh else t + span
        expiry = min(max(apex, t + 5), t + span) if typ != "rectangle" else t + span // 2 + 10
        q = 1 - max(rh, rl) / (0.6 * a) * 0.5
        lines = [((int(i[0]), float(sh * i[0] + bh)), (int(t), float(sh * t + bh))),
                 ((int(i[0]), float(sl * i[0] + bl)), (int(t), float(sl * t + bl)))]
        pts = list(zip(i.tolist(), p.tolist()))
        last_lo, last_hi = float(p[lo][-1]), float(p[hi][-1])
        dirs = [BIAS[typ]] if BIAS[typ] else [1, -1]
        out = []
        for d in dirs:
            if d == 1:
                out.append(Setup(typ, 1, t, int(t), float(sh * t + bh), float(sh), float(w0), last_lo - 0.25 * a,
                                 float(sl * t + bl) - 0.25 * a, expiry, float(q), pts, lines))
            else:
                out.append(Setup(typ, -1, t, int(t), float(sl * t + bl), float(sl), float(w0), last_hi + 0.25 * a,
                                 float(sh * t + bh) + 0.25 * a, expiry, float(q), pts, lines))
        # a setup's invalidation for one-sided patterns: the opposite line (a break there kills it)
        return out
    return []


def cup_handle(B, P, K, t, a, h, lo, c) -> list[Setup]:
    """Right rim = the last confirmed swing high (its confirmation is the start of the handle)."""
    if len(B) < 2 or K[-1] != 1:
        return []
    iR, pR = int(B[-1]), float(P[-1])
    for j in range(len(B) - 2, -1, -1):
        if K[j] != 1:
            continue
        iL, pL = int(B[j]), float(P[j])
        w = iR - iL
        if w < 30:
            continue
        if w > 250:
            break
        if not (0.95 * pL <= pR <= 1.03 * pL) or h[iL:iR + 1].max() > max(pL, pR) + 0.25 * a:
            continue
        seg = lo[iL:iR + 1]
        b = int(np.argmin(seg))
        bot = float(seg[b])
        d = min(pL, pR) - bot
        if not (0.12 <= d / pL <= 0.50) or d < 3 * a or not 0.2 <= b / w <= 0.8:
            continue
        near_bottom = float((seg <= bot + d / 3).mean())
        if near_bottom < 0.2:
            continue
        hl = float(lo[iR + 1:t + 1].min()) if t > iR else pR
        if hl < pR - 0.5 * d or t - iR > 40:
            continue
        q = min(1.0, near_bottom / 0.4) * (1 - abs(pR - pL) / (0.05 * pL) * 0.5)
        return [Setup("cup_handle", 1, t, t, pR, 0.0, d, hl - 0.25 * a, pR - 0.5 * d, iR + 40, float(q),
                      [(iL, pL), (iL + b, bot), (iR, pR)], [((iL, pL), (iR, pR))])]
    return []


# ── bar-based detector (run every bar) ────────────────────────────────────────
def flag(h, lo, c, a, t) -> list[Setup]:
    out = []
    if t < 45 or not a > 0:
        return out
    for sgn in (1, -1):
        H, L = (h, lo) if sgn == 1 else (-lo, -h)       # mirror: a bear flag is a bull flag of −price
        win = H[t - 25:t - 4]
        j = t - 25 + int(np.argmax(win))
        s0 = max(j - 15, 0)
        s = s0 + int(np.argmin(L[s0:j - 2])) if j - 2 > s0 else s0
        pole = H[j] - L[s]
        if pole < 4.5 * a or j - s > 15 or pole / abs(L[s]) < 0.07:      # ≥ 4.5 ATR and ≥ 7% within 15 bars
            continue
        ch, cl = H[j + 1:t + 1], L[j + 1:t + 1]
        if len(ch) < 5 or ch.max() >= H[j] + 0.1 * a or cl.min() < H[j] - 0.5 * pole or ch.max() - cl.min() > 0.6 * pole:
            continue
        x = np.arange(j + 1, t + 1)
        shh, bhh, _ = _line(x, ch)
        sll, bll, _ = _line(x, cl)
        up = shh * x + bhh
        dn = sll * x + bll
        off_u, off_l = float((ch - up).max()), float((dn - cl).max())
        if shh < 0 and sll > 0:
            typ = "bull_pennant" if sgn == 1 else "bear_pennant"
        elif shh <= 0.05 * a and sll <= 0.05 * a and abs(shh - sll) <= 0.15 * a:
            typ = "bull_flag" if sgn == 1 else "bear_flag"
        else:
            continue
        lvl = shh * t + bhh + off_u
        stop = float(cl.min()) - 0.25 * a
        q = 1 - min(1.0, (ch.max() - cl.min()) / (0.6 * pole))
        lines = [((j + 1, sgn * float(up[0] + off_u)), (t, sgn * float(lvl))),
                 ((j + 1, sgn * float(dn[0] - off_l)), (t, sgn * float(sll * t + bll - off_l)))]
        out.append(Setup(typ, sgn, t, t, sgn * float(lvl), sgn * float(shh), float(pole), sgn * stop, sgn * float(cl.min()),
                         t + 10, float(q), [(s, sgn * float(L[s])), (j, sgn * float(H[j]))], lines))
    return out


# ── the engine ────────────────────────────────────────────────────────────────
def walk(h: np.ndarray, lo: np.ndarray, c: np.ndarray, a: np.ndarray, piv: Pivots, t0: int, t1: int,
         flags: bool = True) -> tuple[list[dict], list[Setup], dict]:
    """Bars ``t0 … t1`` inclusive. Returns (triggered events, setups still active after ``t1``, counts of setups
    that expired or were invalidated per (type, dir))."""
    active: dict[tuple, Setup] = {}
    events, dead = [], {}
    pc = 0
    while pc < len(piv.conf) and piv.conf[pc] < t0:
        pc += 1
    for t in range(t0, t1 + 1):
        # 1. resolve
        for key, s in list(active.items()):
            if key not in active:                 # its twin triggered earlier in this loop
                continue
            lvl = s.level(t)
            if s.dir * (c[t] - lvl) > 0 and t > s.found:
                events.append({"type": s.type, "dir": s.dir, "found": s.found, "entry": t, "price": float(c[t]),
                               "trigger": float(lvl), "stop": s.stop, "target": float(lvl + s.dir * s.height),
                               "height": s.height, "quality": s.quality, "setup": s})
                del active[key]
                twin = (s.type, -s.dir)
                if BIAS[s.type] == 0 and twin in active and active[twin].found == s.found:
                    del active[twin]
            elif s.dir * (c[t] - s.invalid) < 0 or t > s.expiry:
                dead[key] = dead.get(key, 0) + 1
                del active[key]
        # 2. detect
        if not a[t] > 0:
            continue
        new = []
        if pc < len(piv.conf) and piv.conf[pc] == t:
            while pc < len(piv.conf) and piv.conf[pc] == t:
                pc += 1
            m0 = max(0, pc - 8)
            B, P, K = piv.i[m0:pc], piv.p[m0:pc], piv.kind[m0:pc]
            new += head_shoulders(B, P, K, t, a[t]) + double_top_bottom(B, P, K, t, a[t]) + triangles(B, P, K, t, a[t])
            m1 = max(0, pc - 40)
            new += cup_handle(piv.i[m1:pc], piv.p[m1:pc], piv.kind[m1:pc], t, a[t], h, lo, c)
        if flags:
            new += flag(h, lo, c, a[t], t)
        for s in new:
            if s.key not in active or active[s.key].found < s.found:
                active[s.key] = s
    return events, list(active.values()), dead


def resolve(c: np.ndarray, e: dict, horizon: int = 63) -> dict:
    """Close-based outcome of a triggered setup: target first, stop first, or time exit after ``horizon`` bars."""
    d, t, n = e["dir"], e["entry"], len(c)
    end = min(n - 1, t + horizon)
    for j in range(t + 1, end + 1):
        if d * (c[j] - e["target"]) >= 0:
            return {"outcome": "target", "bars": j - t, "exit": float(c[j])}
        if d * (c[j] - e["stop"]) <= 0:
            return {"outcome": "stop", "bars": j - t, "exit": float(c[j])}
    return {"outcome": "time" if end == t + horizon else "open", "bars": end - t, "exit": float(c[end])}
