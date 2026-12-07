"""Chart-pattern engine on synthetic paths: each textbook shape is found, triggers in its direction on the break,
and nothing is known before its pivots were confirmed."""
import numpy as np

from trading_system.technical import core as C
from trading_system.technical import patterns as PT


def path(points: list[tuple[int, float]], noise: float = 0.15, seed: int = 0):
    """Piecewise-linear closes through (bar, price) waypoints, bars ±1 (so ATR ≈ 1–1.5)."""
    rng = np.random.default_rng(seed)
    xs, ys = zip(*points)
    c = np.interp(np.arange(xs[-1] + 1), xs, ys) + rng.normal(0, noise, xs[-1] + 1)
    h, lo = c + 0.6, c - 0.6
    return h, lo, c


def run(points, **kw):
    h, lo, c = path(points, **kw)
    a = C.atr(h, lo, c)
    piv = C.Pivots(h, lo, a, 2.0)
    return PT.walk(h, lo, c, a, piv, 20, len(c) - 1), c


def types(ev):
    return {(e["type"], e["dir"]) for e in ev}


def test_head_and_shoulders_triggers_short():
    pts = [(0, 80), (30, 100), (45, 90), (70, 112), (95, 90), (120, 100), (140, 90.5), (160, 75)]
    (ev, _, _), _ = run(pts)
    assert ("head_shoulders", -1) in types(ev)
    e = next(e for e in ev if e["type"] == "head_shoulders")
    assert e["target"] < e["trigger"] < e["stop"]


def test_inverse_head_and_shoulders_triggers_long():
    pts = [(0, 120), (30, 100), (45, 110), (70, 88), (95, 110), (120, 100), (140, 109.5), (160, 125)]
    (ev, _, _), _ = run(pts)
    assert ("inv_head_shoulders", 1) in types(ev)


def test_double_bottom():
    pts = [(0, 120), (30, 100), (50, 112), (75, 100.3), (100, 125)]
    (ev, _, _), _ = run(pts)
    assert ("double_bottom", 1) in types(ev)


def test_ascending_triangle_breaks_up():
    pts = [(0, 90), (20, 110), (35, 96), (50, 110), (62, 101), (74, 110), (82, 105), (90, 110), (110, 122)]
    (ev, _, _), _ = run(pts, noise=0.05)
    assert ("asc_triangle", 1) in types(ev)


def test_bull_flag():
    pts = [(0, 100), (40, 100), (50, 118), (62, 114), (66, 116), (80, 125)]
    (ev, _, _), _ = run(pts, noise=0.05)
    assert any(t in types(ev) for t in [("bull_flag", 1), ("bull_pennant", 1)])


def test_cup_and_handle():
    pts = [(0, 80), (30, 100), (55, 85), (75, 80), (95, 85), (120, 100), (130, 95), (138, 99), (150, 112)]
    (ev, _, _), _ = run(pts, noise=0.05)
    assert ("cup_handle", 1) in types(ev)


def test_no_lookahead():
    """Truncating the series after bar t cannot change anything found by t."""
    pts = [(0, 80), (30, 100), (45, 90), (70, 112), (95, 90), (120, 100), (140, 90.5), (160, 75), (200, 95)]
    h, lo, c = path(pts)
    a = C.atr(h, lo, c)
    full = PT.walk(h, lo, c, a, C.Pivots(h, lo, a, 2.0), 20, len(c) - 1)[0]
    t = 150
    cut = PT.walk(h[:t + 1], lo[:t + 1], c[:t + 1], a[:t + 1], C.Pivots(h[:t + 1], lo[:t + 1], a[:t + 1], 2.0), 20, t)[0]
    key = lambda e: (e["type"], e["dir"], e["entry"], round(e["trigger"], 6))  # noqa: E731
    assert {key(e) for e in cut} == {key(e) for e in full if e["entry"] <= t}


def test_levels_split_support_and_resistance():
    pts = [(0, 100), (20, 110), (40, 100), (60, 110), (80, 100), (100, 105)]
    h, lo, c = path(pts, noise=0.05)
    a = C.atr(h, lo, c)
    lv = C.levels(C.Pivots(h, lo, a, 2.0), c, a, len(c) - 1)
    sup, res = C.nearest(lv, c[-1])
    assert sup and res and abs(sup["price"] - 99.4) < 1.5 and abs(res["price"] - 110.6) < 1.5
