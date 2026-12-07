"""The forecaster's layers (docs/RESEARCH_FORECAST.md §3): scale, location, shape — all walk-forward and causal.

Indexing convention: ``di`` is the session index of a date in the market's calendar. A forecast for date index s is
fitted only on rows with ``di + h ≤ s`` (their h-session outcome was known at the close of s).
"""
from __future__ import annotations

import numpy as np
import polars as pl

COMS = (1, 5, 25, 125, 250)           # EWMA centres of mass of the daily variance proxy (Bollerslev et al. 2018)
SCALE_FEATS = [f"lv_{c}" for c in COMS] + ["lv_mkt5", "lv_mkt25", "lv_rel25", "liq"]
TAUS = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)


def calendar(p: pl.DataFrame) -> tuple[list, pl.DataFrame]:
    dates = sorted(p["date"].unique().to_list())
    idx = pl.DataFrame({"date": dates, "di": np.arange(len(dates), dtype=np.int32)})
    return dates, p.join(idx, on="date", how="left")


# ── scale ────────────────────────────────────────────────────────────────────

def scale_features(p: pl.DataFrame, ctx: pl.Expr | None = None) -> pl.DataFrame:
    """Log EWMAs of the daily variance proxy, the market's level, the stock's level relative to the market, size.
    ``ctx``: the rows that define "the market" each day (the point-in-time universe; default all rows)."""
    T = "ticker"
    p = p.sort([T, "date"])
    v = pl.col("var_d").clip(1e-8, None)
    p = p.with_columns(*[(v.ewm_mean(com=c, min_samples=min(c, 20), adjust=True).over(T)).log().alias(f"lv_{c}") for c in COMS])
    inm = (lambda c: pl.col(c).filter(ctx)) if ctx is not None else pl.col
    p = p.with_columns(lv_mkt5=inm("lv_5").mean().over("date"), lv_mkt25=inm("lv_25").mean().over("date"))
    return p.with_columns(lv_rel25=pl.col("lv_25") - pl.col("lv_mkt25"),
                          liq=pl.col("liq_rank").fill_null(2000).clip(1, 2000).cast(pl.Float64).log())


def _ols(X: np.ndarray, y: np.ndarray, ridge: float = 1e-3) -> np.ndarray:
    Xa = np.column_stack([np.ones(len(X)), X])
    A = Xa.T @ Xa
    A[np.diag_indices_from(A)] += ridge * len(X)
    A[0, 0] -= ridge * len(X)
    return np.linalg.solve(A, Xa.T @ y)


def _qlike_fit(X: np.ndarray, y: np.ndarray, ridge: float = 1e-4, iters: int = 50) -> np.ndarray:
    """Gamma-GLM / QLIKE M-estimator with log link: minimises mean(y·e^{−η} + η), η = [1 X]·b, by Fisher scoring.
    Its fitted value e^{η} estimates the conditional *mean* of y (the variance we want), so no retransformation
    correction is needed — unlike OLS on log y, whose mean correction breaks when log y is heavy-tailed or
    heteroskedastic (Patton 2011: QLIKE is the robust loss for noisy variance proxies; zero proxies are fine)."""
    Xa = np.column_stack([np.ones(len(X)), X])
    mu, sd = Xa[:, 1:].mean(0), Xa[:, 1:].std(0) + 1e-12
    Z = Xa.copy()
    Z[:, 1:] = (Z[:, 1:] - mu) / sd
    A = Z.T @ Z / len(Z)
    A[np.diag_indices_from(A)] += ridge
    A[0, 0] -= ridge
    Ainv = np.linalg.inv(A)
    b = np.zeros(Z.shape[1])
    b[0] = np.log(max(y.mean(), 1e-12))
    for _ in range(iters):
        eta = np.clip(Z @ b, -30, 5)
        g = Z.T @ (y * np.exp(-eta) - 1) / len(Z)
        step = Ainv @ g
        b = b + step
        if np.max(np.abs(step)) < 1e-7:
            break
    # back to the unstandardised parameterisation
    slope = b[1:] / sd
    return np.concatenate([[b[0] - slope @ mu], slope])


def scale_walkforward(p: pl.DataFrame, h: int, refit: int = 63, start_di: int = 504, thin: int = 5,
                      method: str = "qlike") -> pl.DataFrame:
    """Per-day variance forecast over the next h sessions: a pooled model of rv_h/h on SCALE_FEATS, refit every
    ``refit`` sessions on an expanding, purged window (rows thinned to every ``thin``-th session to limit overlap).
    ``method``: "qlike" (Gamma GLM, log link — default since 2026-12-06) or "logols" (OLS on log rv with a
    log-normal mean correction — the first stage-2 run; biased at h=1 where rv_1 = r² is often ~0).
    Returns ``date, ticker, var_h`` (variance of the h-session log return)."""
    d = p.select("date", "ticker", "di", *SCALE_FEATS, pl.col(f"rv_{h}").alias("rv")).drop_nulls(SCALE_FEATS)
    d = d.with_columns(y=pl.col("rv").clip(0, None) / h)
    last = int(d["di"].max())
    out = []
    for s in range(start_di, last + 1, refit):
        tr = d.filter((pl.col("di") + h <= s) & (pl.col("di") % thin == 0)).drop_nulls("y")
        te = d.filter((pl.col("di") >= s) & (pl.col("di") < s + refit))
        if tr.height < 20_000 or te.height == 0:
            continue
        X, y = tr.select(SCALE_FEATS).to_numpy(), tr["y"].to_numpy()
        Xt = np.column_stack([np.ones(te.height), te.select(SCALE_FEATS).to_numpy()])
        if method == "qlike":
            pred = Xt @ _qlike_fit(X, y)
        else:
            ly = np.log(np.clip(y, 1e-10, None))
            b = _ols(X, ly)
            s2 = float((ly - np.column_stack([np.ones(len(X)), X]) @ b).var())
            pred = Xt @ b + 0.5 * s2
        out.append(te.select("date", "ticker").with_columns(var_h=pl.Series(np.exp(np.clip(pred, -30, 5)) * h)))
    return pl.concat(out)


def qlike(rv: np.ndarray, var: np.ndarray) -> float:
    x = np.clip(rv, 1e-10, None) / np.clip(var, 1e-10, None)
    return float(np.mean(x - np.log(x) - 1))


# ── location ─────────────────────────────────────────────────────────────────

def drift(ex: pl.DataFrame, window: int = 2520, prior: float = 0.04, tau: float = 0.025) -> pl.DataFrame:
    """``date, pi_d``: the market's expected daily excess log return as known on each date. The trailing 10-year
    mean of a survivor-free index's daily excess log return is combined with a long-run prior (4%/yr, Dimson–Marsh–
    Staunton) by precision: the sample mean's standard error (σ/√years ≈ 5%/yr) against the prior's uncertainty
    (``tau`` 2.5%/yr), so a decade of data moves the estimate about a fifth of the way. Floored at zero
    (Campbell–Thompson). ``ex``: date, ex (index daily log return minus the daily risk-free).
    Also returns ``ivar_d``, the index's trailing daily variance: a stock with the index's arithmetic expected return
    but variance σ² has expected log return π + ½·ivar − ½·σ² (the base level in pipeline.base_frame)."""
    e = ex.sort("date").with_columns(
        ivar_d=pl.col("ex").rolling_var(window, min_samples=60).fill_null(strategy="backward"),
        m=pl.col("ex").rolling_mean(window, min_samples=500) * 252,
        se=pl.col("ex").rolling_std(window, min_samples=500) * 252 / pl.col("ex").is_not_null().cast(pl.Float64)
             .rolling_sum(window, min_samples=500).sqrt())
    w = tau ** 2 / (tau ** 2 + pl.col("se") ** 2)
    return e.with_columns(pi_d=(pl.when(pl.col("m").is_not_null()).then(w * pl.col("m") + (1 - w) * prior).otherwise(prior))
                          .clip(0, None) / 252).select("date", "pi_d", "ivar_d")


def location_walkforward(d: pl.DataFrame, comps: list[str], h: int, refit: int = 63, start_di: int = 756,
                         window: int = 1260, floor: bool = True, offset: str | None = None,
                         fixed: dict[str, float] | None = None) -> pl.DataFrame:
    """Calibrated stock-specific forecast: per-date (Fama–MacBeth) regressions of the date-demeaned outcome on the
    date-demeaned components, averaged over the trailing ``window`` sessions of matured dates, slopes floored at 0.
    ``offset``: a structural part of the location (e.g. the Jensen drag) taken out of the outcome before fitting.
    ``fixed``: use these coefficients instead of estimating (e.g. {"iso": 1.0}: a forecast already in return units).
    ``d``: date, ticker, di, r (outcome), comps. Returns ``date, ticker, alpha`` (+ the slopes used, per date)."""
    y = pl.col("r") - (pl.col(offset) if offset else 0)
    dm = d.with_columns(*[(pl.col(c) - pl.col(c).mean().over("date")).alias(c) for c in comps],
                        rd=y - y.mean().over("date"))
    if fixed is not None:
        coef = np.array([fixed[c] for c in comps], float)
        a = dm.select(comps).to_numpy() @ coef
        return dm.filter(pl.col("di") >= start_di).select("date", "ticker").with_columns(
            alpha=pl.Series(np.nan_to_num(a[(dm["di"] >= start_di).to_numpy()])), **{f"coef_{c}": pl.lit(float(v)) for c, v in zip(comps, coef)})
    # per-date slopes on matured rows (one multivariate cross-sectional OLS per date): the normal equations' sums
    # come from one grouped aggregation, then a batched pseudo-inverse — the same solution as a per-date lstsq
    k = len(comps)
    pairs = [(i, j) for i in range(k) for j in range(i, k)]
    G = (dm.drop_nulls(["rd", *comps]).group_by("di")
           .agg(pl.len().alias("_n"), *[(pl.col(comps[i]) * pl.col(comps[j])).sum().alias(f"_xx{i}_{j}") for i, j in pairs],
                *[(pl.col(c) * pl.col("rd")).sum().alias(f"_xy{i}") for i, c in enumerate(comps)])
           .filter(pl.col("_n") >= 30).sort("di"))
    XX = np.zeros((G.height, k, k))
    for i, j in pairs:
        XX[:, i, j] = XX[:, j, i] = G[f"_xx{i}_{j}"].to_numpy()
    XY = np.stack([G[f"_xy{i}"].to_numpy() for i in range(k)], axis=1)
    coefs = (np.linalg.pinv(XX) @ XY[:, :, None])[:, :, 0]
    B = pl.DataFrame({"di": G["di"].to_numpy(), **{f"b_{c}": coefs[:, i] for i, c in enumerate(comps)}})
    bd = B["di"].to_numpy()
    bm = B.drop("di").to_numpy()
    last = int(dm["di"].max())
    out = []
    for s in range(start_di, last + 1, refit):
        sel = (bd + h <= s) & (bd > s - window - h)
        if sel.sum() < 100:
            continue
        coef = bm[sel].mean(axis=0)
        if floor:
            coef = np.clip(coef, 0, None)
        te = dm.filter((pl.col("di") >= s) & (pl.col("di") < s + refit))
        a = te.select(comps).to_numpy() @ coef
        out.append(te.select("date", "ticker").with_columns(alpha=pl.Series(np.nan_to_num(a)),
                                                            **{f"coef_{c}": pl.lit(float(v)) for c, v in zip(comps, coef)}))
    return pl.concat(out)


# ── shape ────────────────────────────────────────────────────────────────────

def shape_walkforward(d: pl.DataFrame, h: int, refit: int = 21, start_di: int = 756, window: int | None = 756,
                      group: str = "vol_terc", centre: bool = False) -> pl.DataFrame:
    """Quantiles of the standardised residual z = (r − m)/σ, pooled over matured rows in the trailing ``window``
    sessions (``None``: all matured history — long horizons, where three years hold one or two independent draws),
    separately per ``group``. ``centre``: subtract each group's training mean of z first, so the shape carries
    dispersion only and E[log return] stays the location (§7). Returns ``date, ticker, z_05 … z_95``."""
    zc = [f"z_{int(t * 100):02d}" for t in TAUS]
    last = int(d["di"].max())
    out = []
    for s in range(start_di, last + 1, refit):
        keep = (pl.col("di") + h <= s) if window is None else (pl.col("di") + h <= s) & (pl.col("di") > s - window - h)
        tr = d.filter(keep).drop_nulls("z")
        te = d.filter((pl.col("di") >= s) & (pl.col("di") < s + refit))
        if tr.height < 5000 or te.height == 0:
            continue
        q = tr.group_by(group).agg(*[pl.col("z").quantile(t, "linear").alias(c) for t, c in zip(TAUS, zc)],
                                   pl.col("z").filter(pl.col("z").is_finite()).mean().alias("zbar"))
        q = q.with_columns(*[pl.col(c) - pl.col("zbar") for c in zc]) if centre else q
        q = q.drop("zbar")
        out.append(te.select("date", "ticker", group).join(q, on=group, how="left").drop(group))
    return pl.concat(out)


def track(qf: pl.DataFrame, h: int, gamma: float = 0.005, span: int = 63) -> pl.DataFrame:
    """Online quantile tracking (pooled): each τ's standardised quantile is shifted by an offset θ_τ updated daily
    from the cross-sectional hit rate of forecasts that matured that day (made h sessions earlier):
    θ ← θ + γ·(τ − hit) / τ(1−τ)-scaled, using an EWMA of hit rates so one crash day does not swing it.
    ``qf``: date, di, hit_05 … (1 if r ≤ q_τ) per row. Returns ``date, off_05 …`` to add to z_τ."""
    zc = [f"{int(t * 100):02d}" for t in TAUS]
    hr = qf.group_by("di").agg(*[pl.col(f"hit_{c}").mean() for c in zc]).sort("di")
    di = hr["di"].to_numpy()
    H = hr.select([f"hit_{c}" for c in zc]).to_numpy()
    last = int(qf["di"].max())
    pos = {int(x): i for i, x in enumerate(di)}
    theta = np.zeros(len(TAUS))
    ew = np.array(TAUS, float)
    a = 2 / (span + 1)
    rows = []
    for s in range(int(di.min()), last + 1):
        j = pos.get(s - h)                         # forecasts made at s − h matured at s
        if j is not None and np.all(np.isfinite(H[j])):
            ew = (1 - a) * ew + a * H[j]
            theta += gamma * (np.array(TAUS) - ew) / np.sqrt(np.array(TAUS) * (1 - np.array(TAUS)))
        rows.append((s, *theta))
    return pl.DataFrame(rows, schema=["di", *[f"off_{c}" for c in zc]], orient="row")
