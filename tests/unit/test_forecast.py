"""The multi-horizon forecaster (docs/RESEARCH_FORECAST.md): estimators, the holdout lock, and causality —
a forecast for session s must not change when outcomes that matured after s change."""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl

from trading_system.forecast import evaluate as E
from trading_system.forecast import model as M


def _panel(n_days=400, n_names=60, seed=0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    d0 = date(2010, 1, 1)
    rows = []
    for t in range(n_names):
        lv = rng.normal(-8, 0.5)
        for i in range(n_days):
            rows.append((d0 + timedelta(days=i), f"T{t:03d}", i, lv + rng.normal(0, 0.2)))
    p = pl.DataFrame(rows, schema=["date", "ticker", "di", "lv"], orient="row")
    p = p.with_columns(*[(pl.col("lv") + rng.normal(0, 0.1)).alias(f) for f in M.SCALE_FEATS])
    return p.with_columns(rv_5=(pl.col("lv").exp() * 5 * pl.Series(rng.chisquare(5, p.height) / 5)))


def test_qlike_fit_recovers_the_conditional_mean_even_with_zero_proxies():
    rng = np.random.default_rng(1)
    X = rng.normal(-8, 1, (100_000, 2))
    b = np.array([1.0, 0.6, 0.3])
    y = np.exp(b[0] + X @ b[1:]) * rng.chisquare(1, len(X))
    y[rng.random(len(X)) < 0.05] = 0.0
    got = M._qlike_fit(X, y)
    assert np.allclose(got[1:], b[1:], atol=0.03)
    assert abs(got[0] - (b[0] + np.log(0.95))) < 0.1


def test_window_drops_dev_forecasts_whose_outcome_ends_in_the_holdout():
    dates = [date(2024, 12, 1) + timedelta(days=i) for i in range(60)]
    df = pl.DataFrame({"date": dates, "x": range(60)})
    hold = sum(d < E.HOLDOUT for d in dates)                 # sessions before 2025-01-01
    out = E.window(df, final=False, start=date(2024, 1, 1), h=5, dates=dates)
    assert out["date"].max() == dates[hold - 1 - 5]
    assert E.window(df, final=True, start=date(2024, 1, 1), h=5, dates=dates).height == 60


def test_scale_forecast_ignores_outcomes_that_matured_after_the_refit():
    p = _panel(n_names=100)
    s = 300
    a = M.scale_walkforward(p, 5, refit=50, start_di=s, thin=1)
    late = (pl.col("di") + 5 > s)                         # outcomes not yet known at s
    p2 = p.with_columns(rv_5=pl.when(late).then(pl.col("rv_5") * 50).otherwise(pl.col("rv_5")))
    b = M.scale_walkforward(p2, 5, refit=50, start_di=s, thin=1)
    first = lambda x: x.join(p.select("date", "ticker", "di"), on=["date", "ticker"]).filter(pl.col("di") < s + 50).sort(["date", "ticker"])
    assert first(a).height == 50 * 100                    # the block was actually forecast (training minimum met)
    assert np.allclose(first(a)["var_h"].to_numpy(), first(b)["var_h"].to_numpy())


def test_location_slopes_use_only_matured_dates_and_fixed_coefficients_need_no_fit():
    rng = np.random.default_rng(2)
    rows = [(date(2010, 1, 1) + timedelta(days=i), f"T{t}", i, rng.normal(), 0.0) for i in range(1200) for t in range(40)]
    d = pl.DataFrame(rows, schema=["date", "ticker", "di", "x", "base"], orient="row")
    d = d.with_columns(r=0.05 * pl.col("x") + pl.Series(rng.normal(0, 1, d.height)))
    s = 1000
    a = M.location_walkforward(d, ["x"], 21, refit=100, start_di=s, offset="base")
    d2 = d.with_columns(r=pl.when(pl.col("di") + 21 > s).then(-pl.col("r") * 10).otherwise(pl.col("r")))
    b = M.location_walkforward(d2, ["x"], 21, refit=100, start_di=s, offset="base")
    blk = lambda x: x.join(d.select("date", "ticker", "di"), on=["date", "ticker"]).filter(pl.col("di") < s + 100).sort(["date", "ticker"])
    assert np.allclose(blk(a)["alpha"].to_numpy(), blk(b)["alpha"].to_numpy())
    assert 0.0 < float(blk(a)["coef_x"][0]) < 0.15
    f = M.location_walkforward(d, ["x"], 21, start_di=s, fixed={"x": 1.0})
    one = f.join(d.select("date", "ticker", "x"), on=["date", "ticker"]).filter(pl.col("date") == f["date"][0])
    assert np.allclose(one["alpha"].to_numpy(), (one["x"] - one["x"].mean()).to_numpy())


def test_shape_quantiles_come_from_matured_residuals_only():
    rng = np.random.default_rng(3)
    rows = [(date(2010, 1, 1) + timedelta(days=i), f"T{t}", i, "a", rng.normal()) for i in range(1000) for t in range(30)]
    d = pl.DataFrame(rows, schema=["date", "ticker", "di", "g", "z"], orient="row")
    s = 800
    a = M.shape_walkforward(d, 5, refit=21, start_di=s, window=500, group="g")
    d2 = d.with_columns(z=pl.when(pl.col("di") + 5 > s).then(pl.col("z") * 100).otherwise(pl.col("z")))
    b = M.shape_walkforward(d2, 5, refit=21, start_di=s, window=500, group="g")
    blk = lambda x: x.join(d.select("date", "ticker", "di"), on=["date", "ticker"]).filter(pl.col("di") < s + 21).sort(["date", "ticker"])
    assert np.allclose(blk(a)["z_90"].to_numpy(), blk(b)["z_90"].to_numpy())
    assert abs(float(blk(a)["z_90"][0]) - 1.2816) < 0.05


def test_centred_shape_removes_each_groups_mean_and_keeps_its_dispersion():
    """RESEARCH_FORECAST §7: with ``centre`` the shape's training mean is 0 per group, so the location alone sets
    E[log return]; the spread between quantiles is unchanged."""
    rng = np.random.default_rng(5)
    n = 1000 * 30
    g = np.where(np.arange(n) % 2 == 0, "a", "b")
    z = np.where(g == "a", rng.normal(0.4, 1.0, n), rng.normal(-0.3, 2.0, n))
    d = pl.DataFrame({"date": [date(2010, 1, 1) + timedelta(days=i // 30) for i in range(n)], "ticker": [f"T{i % 30}" for i in range(n)],
                      "di": np.arange(n) // 30, "g": g, "z": z})
    kw = dict(refit=100, start_di=900, window=800, group="g")
    raw, cen = M.shape_walkforward(d, 5, **kw), M.shape_walkforward(d, 5, centre=True, **kw)
    gg = d.select("date", "ticker", "g")
    raw, cen = raw.join(gg, on=["date", "ticker"]), cen.join(gg, on=["date", "ticker"])
    for grp, mu, sd in (("a", 0.4, 1.0), ("b", -0.3, 2.0)):
        r, c = raw.filter(pl.col("g") == grp), cen.filter(pl.col("g") == grp)
        assert abs(float(r["z_50"].mean()) - mu) < 0.1 * sd
        assert abs(float(c["z_50"].mean())) < 0.05 * sd                                   # symmetric: median ≈ mean = 0
        assert np.allclose((r["z_90"] - r["z_10"]).to_numpy(), (c["z_90"] - c["z_10"]).to_numpy())
        assert abs(float((c["z_90"] - c["z_10"]).mean()) - 2 * 1.2816 * sd) < 0.1 * sd


def test_term_structure_and_horizon_picks(monkeypatch):
    from trading_system.api.markets import View
    v = object.__new__(View)
    v.row = {"AAA": 0, "BBB": 1}
    term = pl.DataFrame({"ticker": ["AAA", "BBB", "AAA", "BBB"], "h": [21, 21, 252, 252], "label": ["1M", "1M", "1Y", "1Y"],
                         "exp_simple": [0.02, 0.01, 0.1, 0.1], "q05_simple": [-0.1] * 4, "q10_simple": [-0.08] * 4,
                         "q25_simple": [-0.03] * 4, "q50_simple": [0.01] * 4, "q75_simple": [0.04] * 4, "q90_simple": [0.09] * 4,
                         "q95_simple": [0.12] * 4, "sig": [0.08, 0.09, 0.3, 0.3], "alpha": [0.01, -0.01, 0.0, 0.0],
                         "ir_rank": [1, 2, 1, 2]}).with_columns(pl.col("h").cast(pl.Int16))
    v.term = term
    v.term_meta = {"as_of": "2026-12-04", "horizons": {"21": {"stock_specific_view": True, "dev_r2_xs": 0.004},
                                                         "252": {"stock_specific_view": False}}}
    ts = v.term_structure("AAA")
    assert [h["horizon"] for h in ts["horizons"]] == ["1M", "1Y"]
    assert ts["horizons"][0]["rank"] == 1 and ts["horizons"][1]["rank"] is None
    monkeypatch.setattr(View, "forecast", lambda self, t, k=5: {"ticker": t})
    hp = v.horizon_picks(21, top=5)
    assert [p["ticker"] for p in hp["picks"]] == ["AAA", "BBB"]
    assert v.horizon_picks(252)["picks"] == [] and v.horizon_picks(252)["stock_specific_view"] is False


def test_targets_span_exact_sessions_and_tell_delistings_from_renames(monkeypatch):
    from trading_system.forecast import data as D
    monkeypatch.setattr(D, "_rf_daily", lambda market: pl.DataFrame({"date": [date(2019, 1, 1)], "rate": [0.0]}))
    days = [date(2020, 1, 1) + timedelta(days=i) for i in range(200)]
    rows = []
    for i, d in enumerate(days):
        rows.append((d, "FULL", 100 * 1.001 ** i, False))
        if not 40 <= i < 60:
            rows.append((d, "GAP", 100 * 1.001 ** i, False))       # 20 sessions without rows
        if i < 50:
            rows.append((d, "DEAD", 100 * 0.99 ** i, False))       # stops trading for good
            rows.append((d, "OLDNAME", 50.0, True))                # continues under another symbol
    df = pl.DataFrame(rows, schema=["date", "ticker", "adj_close", "continues"], orient="row")
    df = df.with_columns(open=pl.col("adj_close"), high=pl.col("adj_close"), low=pl.col("adj_close"), close=pl.col("adj_close"), liq_rank=pl.lit(1))
    t = D.targets(D._common(df, "us", liq_col=None), horizons=(5,), segments=())
    g = lambda tk, i: t.filter((pl.col("ticker") == tk) & (pl.col("date") == days[i]))["y_5"][0]
    assert abs(g("FULL", 10) - 5 * np.log(1.001)) < 1e-9
    assert g("GAP", 37) is None                    # window would run across the gap
    assert abs(g("GAP", 30) - 5 * np.log(1.001)) < 1e-9
    assert abs(g("DEAD", 47) - 2 * np.log(0.99)) < 1e-9   # scored at its last price
    assert g("OLDNAME", 47) is None                # renamed, not dead: no fake outcome
    assert g("GAP", 60) is not None and abs(g("GAP", 60) - 5 * np.log(1.001)) < 1e-9


def test_selection_statistics_behave_on_known_cases():
    from trading_system.forecast import selection as S
    adj = S.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert abs(adj["a"] - 0.03) < 1e-12 and abs(adj["c"] - 0.06) < 1e-12 and abs(adj["b"] - 0.06) < 1e-12
    rng = np.random.default_rng(0)
    base = rng.normal(1.0, 0.2, 1500)
    L = np.column_stack([base + rng.normal(0, 0.05, 1500), base + rng.normal(0, 0.05, 1500), base + 0.05 + rng.normal(0, 0.05, 1500)])
    out = S.mcs(L, ["good1", "good2", "bad"], h=1, B=300)
    assert "bad" not in out["superior_set"] and set(out["superior_set"]) <= {"good1", "good2"}
    noise = rng.normal(0, 1, (1600, 20))
    assert 0.25 < S.pbo(noise, S=8)["pbo"] < 0.75                 # no skill: the in-sample winner is a coin flip
    skilled = noise.copy(); skilled[:, 3] += 0.3
    assert S.pbo(skilled, S=8)["pbo"] < 0.05
    hi = S.deflated_sharpe(rng.normal(0.2, 1, 2000), n_trials=10, sr_var=0.001)["dsr"]
    lo = S.deflated_sharpe(rng.normal(0.0, 1, 2000), n_trials=10, sr_var=0.001)["dsr"]
    assert hi > 0.95 and lo < hi
