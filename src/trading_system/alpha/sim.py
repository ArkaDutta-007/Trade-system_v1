"""Simulation core shared by the research tests and the API: a book backtester and a Monte Carlo of a portfolio.

Book backtester (``backtest``) — the production book rules on any score stream, one market at a time:
  · decide at the close of a rebalance day with that day's scores, earn returns from the next session on
  · rank on score / daily-vol^0.5, top ``top_k``, ½ equal + ½ inverse-vol, 8% cap, 25% vol brake, half gross when
    the market is below its 200-day trend (``regime``), partial trading toward target (rate 0.35)
  · costs: ``cost_bps`` per side on every unit of turnover (all-in: fees, taxes, spread)
  · a name that stops trading keeps its last price until the next rebalance sells it (as the forecast ledger
    scores it), so failures cost what they cost
  · ``offsets``: run the same rules starting on several rebalance days and report their mean ("tranches") plus
    the spread across them, because a 21-day book's result depends on which day of the month it trades

Monte Carlo (``monte_carlo``) — forward distribution of a fixed-weight portfolio by a stationary block bootstrap
of the holdings' joint daily returns (keeps their correlation and fat tails); the drift can be the history's own,
zero, or the model's calibrated expected returns.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date

import numpy as np
import polars as pl

from .portfolio import BookConfig, partial_rebalance, target_weights

_ANN = 252.0


@dataclass
class SimConfig:
    top_k: int = 20
    rebalance: int = 21
    offsets: tuple[int, ...] = (0, 5, 10, 15)
    cost_bps: float = 10.0
    trade_rate: float = 0.35
    regime_overlay: bool = True
    cash_interest: bool = False      # credit uninvested cash with the market's short rate (Market.set_cash)
    book: BookConfig = field(default_factory=lambda: BookConfig(min_price=0.0, min_dollar_volume=0.0, max_per_sector=1000))


def stats(r: np.ndarray, dates: list[date] | None = None) -> dict:
    r = np.asarray(r, dtype=float)
    if len(r) < 2:
        return {"days": int(len(r))}
    eq = np.cumprod(1 + r)
    yrs = len(r) / _ANN
    sd = r.std()
    out = {"days": int(len(r)), "total": float(eq[-1] - 1), "cagr": float(eq[-1] ** (1 / yrs) - 1) if eq[-1] > 0 else -1.0,
           "vol": float(sd * np.sqrt(_ANN)), "sharpe": float(r.mean() / (sd + 1e-12) * np.sqrt(_ANN)),
           "maxdd": float((eq / np.maximum.accumulate(eq) - 1).min())}
    if dates is not None and len(dates) == len(r):
        yrs_ = np.array([d.year for d in dates])
        out["by_year"] = {int(y): float(np.prod(1 + r[yrs_ == y]) - 1) for y in np.unique(yrs_)}
    return out


def excess_ci(r: np.ndarray, b: np.ndarray, n_boot: int = 500, block: float = 21.0, seed: int = 0) -> dict:
    """Yearly excess return of ``r`` over ``b`` with a stationary-bootstrap 95% interval."""
    d = np.asarray(r, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    n = len(d)
    t = np.arange(n)
    means = np.empty(n_boot)
    for k in range(n_boot):                       # stationary bootstrap, vectorised: blocks restart with prob 1/block
        restart = rng.random(n) < 1.0 / block
        restart[0] = True
        last = np.maximum.accumulate(np.where(restart, t, 0))
        starts = rng.integers(n, size=n)
        means[k] = d[(starts[last] + t - last) % n].mean()
    return {"excess": float(d.mean() * _ANN), "lo": float(np.quantile(means, .025) * _ANN), "hi": float(np.quantile(means, .975) * _ANN),
            "p_gt_0": float((means > 0).mean())}


class Market:
    """Wide daily matrices for one market: returns, daily vol, eligibility, regime — built once, reused."""

    def __init__(self, prices: pl.DataFrame, start: date | None = None, end: date | None = None,
                 regime: dict | None = None):
        px = prices.select("date", "ticker", "adj_close").drop_nulls().sort(["ticker", "date"])
        px = px.with_columns(r=pl.col("adj_close") / pl.col("adj_close").shift(1).over("ticker") - 1)
        if start:
            px = px.filter(pl.col("date") >= start)
        if end:
            px = px.filter(pl.col("date") <= end)
        self.dates = sorted(px["date"].unique().to_list())
        self.tickers = sorted(px["ticker"].unique().to_list())
        self.di = {d: i for i, d in enumerate(self.dates)}
        self.ti = {t: i for i, t in enumerate(self.tickers)}
        T, N = len(self.dates), len(self.tickers)
        self.R = np.zeros((T, N))
        di = np.array([self.di[d] for d in px["date"].to_list()])
        ti = np.array([self.ti[t] for t in px["ticker"].to_list()])
        r = px["r"].fill_null(0.0).to_numpy()
        self.R[di, ti] = np.clip(np.nan_to_num(r), -0.95, 5.0)
        self.trading = np.zeros((T, N), dtype=bool)
        self.trading[di, ti] = True
        lr = np.log1p(self.R)
        # 63-day daily vol, strictly backward-looking (row t uses returns up to t)
        csum = np.cumsum(lr, 0)
        csq = np.cumsum(lr ** 2, 0)
        n = 63
        s1 = csum - np.vstack([np.zeros((n, N)), csum[:-n]]) if T > n else csum
        s2 = csq - np.vstack([np.zeros((n, N)), csq[:-n]]) if T > n else csq
        k = np.minimum(np.arange(1, T + 1), n)[:, None]
        self.dvol = np.sqrt(np.maximum(s2 / k - (s1 / k) ** 2, 1e-10))
        self.rf = np.zeros(T)                                     # daily short rate for cash (0 unless set_cash)
        self.regime = np.ones(T, dtype=bool)
        if regime:
            self.regime = np.array([bool(regime.get(d, True)) for d in self.dates])

    def set_cash(self, annual: pl.DataFrame) -> None:
        """``date, rate`` (annual, decimal) → a daily rate on every session (forward-filled; earlier sessions take
        the first value)."""
        a = annual.sort("date")
        ds, rs = a["date"].to_list(), a["rate"].to_list()
        j, out = 0, []
        for d in self.dates:
            while j + 1 < len(ds) and ds[j + 1] <= d:
                j += 1
            out.append(rs[j] if ds and (ds[j] <= d or j == 0) else 0.0)
        self.rf = (1 + np.asarray(out, dtype=float)) ** (1 / 252) - 1

    def matrix(self, df: pl.DataFrame, col: str, fill: float = np.nan) -> np.ndarray:
        M = np.full((len(self.dates), len(self.tickers)), fill)
        f = df.filter(pl.col("date").is_in(self.dates) & pl.col("ticker").is_in(self.tickers))
        if f.height:
            M[[self.di[d] for d in f["date"].to_list()], [self.ti[t] for t in f["ticker"].to_list()]] = f[col].to_numpy()
        return M


def _one(mk: Market, S: np.ndarray, E: np.ndarray, cfg: SimConfig, offset: int, first: int) -> tuple[np.ndarray, list[dict], float]:
    T, N = S.shape
    book = replace(cfg.book, top_k=cfg.top_k, trade_rate=cfg.trade_rate)
    w = np.zeros(N)
    rets = np.zeros(T - first)
    log, turn = [], 0.0
    reb = set(range(first + offset, T, cfg.rebalance))
    for t in range(first, T):
        if t > first:                                     # weights are fractions of equity; cash earns the short rate if set
            cash = max(0.0, 1.0 - float(w.sum())) * (mk.rf[t] if cfg.cash_interest else 0.0)
            pr = float(w @ mk.R[t]) + cash
            rets[t - first] = pr
            w = w * (1 + mk.R[t]) / max(1 + pr, 1e-9)
        if t in reb:
            s = np.where(E[t] & np.isfinite(S[t]), S[t], np.nan)
            ok = np.isfinite(s)
            if ok.sum() >= max(3, cfg.top_k // 4):
                tgt = np.zeros(N)
                tgt[ok] = target_weights(s[ok], {"dvol": mk.dvol[t, ok]}, book,
                                         regime_on=bool(mk.regime[t]) or not cfg.regime_overlay)
                new = partial_rebalance(w, tgt, book) if w.sum() > 0 else tgt
                tv = float(np.abs(new - w).sum())
                turn += tv
                rets[t - first] -= tv * cfg.cost_bps / 1e4
                w = new
                held = np.argsort(-w)[: cfg.top_k]
                log.append({"date": str(mk.dates[t]), "holdings": {mk.tickers[j]: round(float(w[j]), 4) for j in held if w[j] > 0},
                            "turnover": round(tv, 3)})
    return rets, log, turn


def backtest(mk: Market, scores: pl.DataFrame, eligible: pl.DataFrame | None = None, cfg: SimConfig | None = None,
             start: date | None = None) -> dict:
    """Production book on ``scores`` (``date, ticker, score``) within ``eligible`` (``date, ticker``; default:
    every scored name). Returns the tranche-averaged daily returns, per-start-day results and holdings logs."""
    cfg = cfg or SimConfig()
    S = mk.matrix(scores, "score")
    E = np.isfinite(S) & mk.trading
    if eligible is not None:
        E &= np.isfinite(mk.matrix(eligible.with_columns(one=pl.lit(1.0)), "one"))
    have = np.where(np.isfinite(S).any(1))[0]
    if len(have) == 0:
        return {"error": "no scores inside the price window"}
    first = int(have[0])
    if start:
        first = max(first, next((i for i, d in enumerate(mk.dates) if d >= start), first))
    runs = [_one(mk, S, E, cfg, off, first) for off in cfg.offsets]
    dates = mk.dates[first:]
    tr = np.mean([r for r, _, _ in runs], axis=0)
    yrs = len(tr) / _ANN
    return {"dates": dates, "returns": tr, "stats": stats(tr, dates),
            "by_start_day": [stats(r)["cagr"] for r, _, _ in runs],
            "turnover_per_year": float(np.mean([t for _, _, t in runs]) / max(yrs, 1e-9)),
            "holdings": runs[0][1]}


def benchmark_returns(mk: Market, prices: pl.DataFrame, dates: list[date]) -> np.ndarray:
    """Daily returns of a single series (``date, adj_close``) on ``dates`` (0 where it did not trade)."""
    s = prices.sort("date").with_columns(r=pl.col("adj_close") / pl.col("adj_close").shift(1) - 1).drop_nulls("r")
    m = dict(zip(s["date"].to_list(), s["r"].to_list()))
    covered = sum(d in m for d in dates)
    if not dates or covered < 0.8 * len(dates):
        raise ValueError(f"benchmark series covers {covered} of {len(dates)} dates — refusing to score it as 0% "
                         "(re-fetch it: `ts india honest` calls benchmarks())")
    return np.array([float(m.get(d, 0.0)) for d in dates])


def monte_carlo(R: np.ndarray, w: np.ndarray, horizon: int, n_paths: int = 5000, block: int = 10,
                drift: np.ndarray | None = None, seed: int = 0) -> dict:
    """``R``: (T, N) joint daily returns of the holdings (rows = history days). ``w``: weights (sum ≤ 1, the
    rest in cash at 0). ``drift``: per-holding daily mean to impose (None keeps the history's own)."""
    rng = np.random.default_rng(seed)
    R = np.asarray(R, float)
    T, N = R.shape
    if drift is not None:
        R = R - R.mean(0, keepdims=True) + np.asarray(drift, float)[None, :]
    p = 1.0 / block
    out = np.empty(n_paths)
    dd = np.empty(n_paths)
    for k in range(n_paths):
        i = rng.integers(T)
        eq, peak, mdd = 1.0, 1.0, 0.0
        hold = np.asarray(w, float).copy()
        cash = 1.0 - hold.sum()
        for _ in range(horizon):
            if rng.random() < p:
                i = rng.integers(T)
            hold = hold * (1 + R[i])
            eq = hold.sum() + cash
            peak = max(peak, eq)
            mdd = min(mdd, eq / peak - 1)
            i = (i + 1) % T
        out[k] = eq - 1
        dd[k] = mdd
    q = np.quantile(out, [0.05, 0.10, 0.25, 0.5, 0.75, 0.90, 0.95])
    var = -q[0]
    cvar = -float(out[out <= q[0]].mean())
    return {"horizon_days": horizon, "paths": n_paths, "mean": float(out.mean()), "p_loss": float((out < 0).mean()),
            "quantiles": {"p05": float(q[0]), "p10": float(q[1]), "p25": float(q[2]), "p50": float(q[3]), "p75": float(q[4]),
                          "p90": float(q[5]), "p95": float(q[6])},
            "var95": float(var), "cvar95": cvar, "max_drawdown_median": float(np.median(dd)), "max_drawdown_p05": float(np.quantile(dd, 0.05))}
