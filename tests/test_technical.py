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


# ── trigger simulator ────────────────────────────────────────────────────────
from trading_system.technical import sim as SM  # noqa: E402


def _reference_sim(r, price, d, trigger, stop, target, wait, hold, drift, n, seed):
    """The original per-path loop, kept as the specification of the vectorised version."""
    steps = (wait if trigger else 0) + hold
    P = price * np.exp(SM.paths(r, n, steps, drift, seed=seed))
    if trigger:
        hit = d * (P[:, :wait] - (trigger[0] + trigger[1] * np.arange(1, wait + 1))) > 0
        trig = hit.any(1)
        t_in = np.where(trig, hit.argmax(1) + 1, -1)
    else:
        trig, t_in = np.ones(n, bool), np.zeros(n, np.int64)
    out, ret, days = [], [], []
    for i in np.flatnonzero(trig):
        e = t_in[i]
        entry = P[i, e - 1] if e > 0 else price
        seg = P[i, e:e + hold]
        tg, sp = np.flatnonzero(d * (seg - target) >= 0), np.flatnonzero(d * (seg - stop) <= 0)
        jt, js = (tg[0] if len(tg) else hold), (sp[0] if len(sp) else hold)
        o, j = ("target", jt) if jt < js else ("stop", js) if js < hold else ("time", len(seg) - 1)
        out.append(o), ret.append(d * (seg[j] / entry - 1)), days.append(j + 1)
    out = np.array(out)
    return {"p_trigger": float(trig.mean()) if trigger else 1.0, "p_target": float((out == "target").mean()),
            "p_stop": float((out == "stop").mean()), "p_time": float((out == "time").mean()), "mean_ret": float(np.mean(ret)),
            "median_days": float(np.median(days))}


def test_vectorised_sim_matches_the_loop():
    rng = np.random.default_rng(1)
    r = rng.standard_t(4, 500) * 0.015
    cases = [(100.0, 1, None, 92.0, 115.0, 20, 63, 0.0), (100.0, -1, None, 108.0, 85.0, 20, 40, 0.0003),
             (100.0, 1, (103.0, 0.05), 96.0, 118.0, 25, 63, 0.0002), (50.0, -1, (48.0, -0.02), 52.5, 41.0, 10, 30, -0.0001)]
    for price, d, trig, stop, tgt, wait, hold, drift in cases:
        a = SM.trigger_sim(r, price, d, trig, stop, tgt, wait=wait, hold=hold, drift=drift, n=1500, seed=7)
        b = _reference_sim(r, price, d, trig, stop, tgt, wait, hold, drift, 1500, 7)
        for k, v in b.items():
            assert abs(a[k] - v) < 1e-12, (k, a[k], v)


def test_sim_probabilities_are_coherent():
    r = np.random.default_rng(2).normal(0, 0.02, 500)
    s = SM.trigger_sim(r, 100.0, 1, None, 100 / 1.1, 110.0, hold=63, n=4000, seed=3)
    assert abs(s["p_target"] + s["p_stop"] + s["p_time"] - 1) < 1e-12
    # levels symmetric in log terms, zero drift: target-first and stop-first about equally likely
    assert abs(s["p_target"] - s["p_stop"]) < 0.05
    wide = SM.trigger_sim(r, 100.0, 1, None, 70.0, 130.0, hold=63, n=4000, seed=3)
    assert wide["p_time"] > s["p_time"]


def test_log_drift_makes_paths_carry_the_forecast_expected_return():
    rng = np.random.default_rng(2)
    r = rng.normal(0, 0.025, 503)                                    # ~40%/yr volatility
    for e in (0.0, 0.01, 0.03, -0.02):
        d = SM.log_drift(e, 21, r)
        sim_e = float(np.mean(np.exp(SM.paths(r, 40_000, 21, d, block=1.0, seed=1)[:, -1])) - 1)
        assert abs(sim_e - e) < 0.003, (e, sim_e)
        assert d < np.log1p(e) / 21                                  # the naive drift is higher by ½σ²
    assert SM.log_drift(None, 21, r) == 0.0 and SM.log_drift(float("nan"), 21, r) == 0.0


def test_swing_fallback_names_the_nearest_single_pivot_when_no_level():
    # one high at 130, then a slide to ~100: no price above turned the stock twice, so no resistance level
    h, lo, c = path([(0, 100), (30, 130), (60, 112), (90, 100)], noise=0.05)
    a = C.atr(h, lo, c)
    piv, t = C.Pivots(h, lo, a, 2.0), len(c) - 1
    _, res = C.nearest(C.levels(piv, c, a, t), c[t])
    below, above = C.swing_beyond(piv, c, t)
    assert res is None and above is not None and 125 < above < 135
    from trading_system.technical import view as V
    x = {"c": list(c), "sup": None, "res": None, "sw": [below, above]}
    txt = V._no_level(x, 1, "above", "$")
    assert txt.startswith("no level above") and f"${above:.4g}" in txt and "undefined" not in txt
    assert "no swing point below" in V._no_level({"c": [1.0], "sw": [None, None]}, 0, "below")
