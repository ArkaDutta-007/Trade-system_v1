"""Forecast evaluation harness — the yardstick fixed in docs/RESEARCH_FORECAST.md §4.

All functions take a long frame with ``date, ticker`` and named columns. Conventions:
- ``r``: realised excess log return over the horizon; forecasts in the same units.
- Daily cross-sections are the unit of dependence: statistics are built from one value per date, then tested with
  Newey–West (Bartlett) using ``lags(h)`` = max(h−1, ⌈1.5h⌉) lags, because h-day labels overlap.
- Development window 2014-01-01 → 2024-12-31. Dates ≥ 2025-01-01 are the holdout: ``window`` refuses them
  unless ``final=True``.
"""
from __future__ import annotations

import json
import math
import subprocess
import time
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

DEV_START = date(2014, 1, 1)
HOLDOUT = date(2025, 1, 1)
QUANTS = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
BANDS = {50: (0.25, 0.75), 80: (0.10, 0.90), 90: (0.05, 0.95)}
REPO = Path(__file__).resolve().parents[3]
REGISTRY = REPO / "reports/alpha/forecast_trials.jsonl"


def lags(h: int) -> int:
    return max(h - 1, math.ceil(1.5 * h))


def window(df: pl.DataFrame, final: bool = False, start: date = DEV_START, h: int = 0, dates: list | None = None) -> pl.DataFrame:
    """Development window, or development + holdout when ``final`` (run once, after the design is frozen).
    With ``h`` and the market's session calendar ``dates``, development forecasts whose h-session outcome would
    end in the holdout are dropped too — otherwise a 2-year forecast made in 2024 is scored on 2025–26 returns
    and the holdout leaks into design choices."""
    d = df.filter(pl.col("date") >= start)
    if final:
        return d
    d = d.filter(pl.col("date") < HOLDOUT)
    if h and dates:
        import bisect
        last = bisect.bisect_left(dates, HOLDOUT) - 1 - h          # last forecast date whose outcome ends ≤ 2024-12-31
        d = d.filter(pl.col("date") <= dates[max(last, 0)])
    return d


def nw(x: np.ndarray, L: int) -> tuple[float, float]:
    """Mean and Newey–West (Bartlett, ``L`` lags) t-statistic of a time series."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 20:
        return float("nan"), float("nan")
    e = x - x.mean()
    v = e @ e / n
    for k in range(1, min(L, n - 1) + 1):
        v += 2 * (1 - k / (L + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean()), float(x.mean() / math.sqrt(v / n)) if v > 0 else float("nan")


def non_overlapping(x: np.ndarray, h: int) -> dict:
    """Mean and plain t of the series sampled every h dates, averaged over the h possible start offsets."""
    x = np.asarray(x, float)
    if h <= 1:
        m, t = nw(x, 0)
        return {"mean": m, "t": t, "n": int(np.isfinite(x).sum())}
    ms, ts, ns = [], [], []
    for k in range(min(h, len(x))):
        s = x[k::h]
        s = s[np.isfinite(s)]
        if len(s) >= 3 and s.std(ddof=1) > 0:
            ms.append(s.mean())
            ts.append(s.mean() / (s.std(ddof=1) / math.sqrt(len(s))))
            ns.append(len(s))
    if not ms:
        return {"mean": float("nan"), "t": float("nan"), "n": 0}
    return {"mean": float(np.mean(ms)), "t": float(np.mean(ts)), "n": int(np.mean(ns))}


def daily(df: pl.DataFrame, f: str, r: str = "r", min_n: int = 20) -> pl.DataFrame:
    """Per-date statistics. The rank IC is null when either side has no cross-sectional variation (a constant
    forecast carries no ranking information — the 2026-12-06 baseline harness scored one at |t| 4.5)."""
    d = df.drop_nulls([f, r]).with_columns(
        rd=pl.col(r) - pl.col(r).mean().over("date"), fd=pl.col(f) - pl.col(f).mean().over("date"))
    g = d.group_by("date").agg(
        n=pl.len(),
        sd_f=pl.col(f).std(), sd_r=pl.col(r).std(),
        ic_raw=pl.corr(pl.col(f).rank("average"), pl.col(r).rank("average")),
        rf=(pl.col(r) * pl.col(f)).mean(),                     # Clark–West vs zero: f_t = 2·r·r̂
        rf_xs=(pl.col("rd") * pl.col("fd")).mean(),            # … on date-demeaned returns (stock selection)
        fd2=(pl.col("fd") ** 2).mean(),
        se=((pl.col(r) - pl.col(f)) ** 2).mean(), s0=(pl.col(r) ** 2).mean(),
        se_xs=((pl.col("rd") - pl.col("fd")) ** 2).mean(), s0_xs=(pl.col("rd") ** 2).mean(),
    ).sort("date")
    ok = (pl.col("n") >= min_n) & (pl.col("sd_f") > 1e-12) & (pl.col("sd_r") > 1e-12)
    return g.with_columns(ic=pl.when(ok).then(pl.col("ic_raw")), slope=pl.when(ok).then(pl.col("rf_xs") / pl.col("fd2")))


def point(df: pl.DataFrame, f: str, h: int, r: str = "r") -> dict:
    """Point-forecast accuracy of column ``f`` for realised ``r`` at horizon ``h``."""
    g = daily(df, f, r)
    L = lags(h)
    n = g["n"].to_numpy().astype(float)
    w = n / n.sum()
    out = {"n_obs": int(n.sum()), "n_dates": g.height,
           "r2_zero": float(1 - (g["se"] * w).sum() / (g["s0"] * w).sum()),
           "r2_xs": float(1 - (g["se_xs"] * w).sum() / (g["s0_xs"] * w).sum())}
    _, out["cw_t"] = nw(g["rf"].to_numpy(), L)
    _, out["cw_xs_t"] = nw(g["rf_xs"].to_numpy(), L)
    ic = g["ic"].to_numpy().astype(float)
    if np.isfinite(ic).sum() >= 20:
        out["rank_ic"], out["rank_ic_t"] = nw(ic, L)
        no = non_overlapping(ic, h)
        out |= {"rank_ic_nonoverlap_t": no["t"], "n_independent": no["n"]}
    sl = g["slope"].to_numpy().astype(float)
    if np.isfinite(sl).sum() >= 20:
        out["slope"], _ = nw(sl, L)
        _, out["slope_t_vs1"] = nw(sl - 1, L)
    out["xs_sd_r"] = float(g["sd_r"].median())
    out["xs_sd_f"] = float(g["sd_f"].median() or 0.0)
    return out


def pinball(r: np.ndarray, q: np.ndarray, tau: float) -> np.ndarray:
    u = r - q
    return np.maximum(tau * u, (tau - 1) * u)


def distribution(df: pl.DataFrame, qcols: dict[float, str], h: int, r: str = "r", by: list[str] | None = None) -> dict:
    """Quantile-forecast accuracy: pinball per quantile, CRPS ≈ 2·mean pinball over the quantile grid, and
    coverage/width of the 50/80/90% bands — pooled and by each column in ``by``."""
    need = [r, *qcols.values()]
    d = df.drop_nulls(need)
    rr = d[r].to_numpy()
    out = {"n_obs": d.height}
    pb = {}
    for tau, c in qcols.items():
        pb[tau] = pinball(rr, d[c].to_numpy(), tau)
        out[f"pinball_{int(round(tau * 100)):02d}"] = float(pb[tau].mean())
    out["crps"] = float(2 * np.mean([v.mean() for v in pb.values()]))
    for b, (lo, hi) in BANDS.items():
        if lo in qcols and hi in qcols:
            lo_, hi_ = d[qcols[lo]].to_numpy(), d[qcols[hi]].to_numpy()
            out[f"cov{b}"] = float(((rr >= lo_) & (rr <= hi_)).mean())
            out[f"width{b}"] = float(np.median(hi_ - lo_))
    for col in by or []:
        if col not in d.columns:
            continue
        rows = {}
        lo, hi = qcols.get(0.10), qcols.get(0.90)
        if lo is None or hi is None:
            continue
        g = d.with_columns(_in=(pl.col(r) >= pl.col(lo)) & (pl.col(r) <= pl.col(hi))).group_by(col).agg(
            cov80=pl.col("_in").mean(), n=pl.len()).sort(col)
        for row in g.iter_rows(named=True):
            rows[str(row[col])] = {"cov80": round(float(row["cov80"]), 4), "n": int(row["n"])}
        out[f"cov80_by_{col}"] = rows
    # daily mean pinball over the grid (for Diebold–Mariano comparisons)
    return out


def daily_loss(df: pl.DataFrame, kind: str, cols, r: str = "r") -> pl.DataFrame:
    """Per-date cross-sectional mean loss: ``kind`` = "se_xs" (point, date-demeaned), "se" (point, raw) or
    "pinball" (``cols`` = {tau: column})."""
    if kind == "pinball":
        d = df.drop_nulls([r, *cols.values()])
        e = sum(pl.max_horizontal(tau * (pl.col(r) - pl.col(c)), (tau - 1) * (pl.col(r) - pl.col(c))) for tau, c in cols.items()) / len(cols)
        return d.group_by("date").agg(loss=e.mean()).sort("date")
    d = df.drop_nulls([r, cols])
    if kind == "se_xs":
        d = d.with_columns(rd=pl.col(r) - pl.col(r).mean().over("date"), fd=pl.col(cols) - pl.col(cols).mean().over("date"))
        return d.group_by("date").agg(loss=((pl.col("rd") - pl.col("fd")) ** 2).mean()).sort("date")
    return d.group_by("date").agg(loss=((pl.col(r) - pl.col(cols)) ** 2).mean()).sort("date")


def dm(loss_a: pl.DataFrame, loss_b: pl.DataFrame, h: int) -> dict:
    """Panel Diebold–Mariano (Gu–Kelly–Xiu form): test the daily cross-sectional mean of loss_a − loss_b.
    Negative statistic ⇒ A has lower loss. Harvey–Leybourne–Newbold small-sample correction, t(T−1) p-value."""
    from scipy import stats
    j = loss_a.join(loss_b, on="date", suffix="_b").drop_nulls()
    d = (j["loss"] - j["loss_b"]).to_numpy()
    T = len(d)
    m, t = nw(d, lags(h))
    if not np.isfinite(t):
        return {"diff": m, "dm": t, "p_a_better": float("nan"), "T": T}
    k = math.sqrt(max((T + 1 - 2 * h + h * (h - 1) / T) / T, 1e-9))
    t_hln = t * k
    return {"diff": m, "rel": float(m / j["loss_b"].mean()), "dm": t_hln, "p_a_better": float(stats.t.cdf(t_hln, T - 1)), "T": T}


def register(trial: dict) -> None:
    """Append one evaluated variant to the trial registry (every variant counts toward overfitting corrections)."""
    try:
        commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        commit = ""
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    with REGISTRY.open("a") as fh:
        fh.write(json.dumps({"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "commit": commit, **trial}, default=str) + "\n")
