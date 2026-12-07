"""Stock-specific location models for 1, 5, 21 and 63 sessions (docs/RESEARCH_FORECAST.md §5 step 3).

What differs from the engines behind today's scores (alpha/model.py, alpha/india.py):

- **Label.** The market-relative excess log return divided by the stock's own forecast volatility σ̂_h (from the
  scale model, known at t), winsorised at ±5. It is continuous and roughly homoskedastic, so the model learns
  magnitudes relative to risk instead of a per-date Gaussian rank. A forecast z then maps to a return as
  coef · z · σ̂ (Grinold–Kahn: α = IC · σ · score), with coef the walk-forward Fama–MacBeth slope.
- **Ensemble.** Three XGBoost seeds plus a ridge regression on the same features, blended with equal weight after
  per-date standardisation.
- **Recency.** Training rows are weighted by a 5-year half-life.
- **A 1-session model**, which today's engines do not have.

Features are the existing engines' own stock-level feature sets, unchanged, so a comparison with today's scores
isolates the modelling. One fixed configuration — no tuning on the development window.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[3]
STRIDE = {1: 2, 5: 2, 21: 5, 63: 10}          # training rows: every k-th session (overlapping labels add little)
XGB = {"objective": "reg:squarederror", "max_depth": 6, "eta": 0.05, "subsample": 0.7, "colsample_bytree": 0.6,
       "min_child_weight": 500.0, "lambda": 10.0, "tree_method": "hist", "max_bin": 128, "verbosity": 0}
ROUNDS = 300
SEEDS = (0, 1, 2)
HALF_LIFE = 1260                               # sessions


def feature_names(market: str) -> list[str]:
    if market == "us":
        from ..alpha.panel import MODEL_FEATURES
        return list(MODEL_FEATURES)
    from ..alpha.india import FEATURES
    return list(FEATURES)


def load_features(market: str) -> pl.DataFrame:
    """``date, ticker`` + the market's feature columns, each turned into a per-date centred rank in [−½, ½]
    (missing → 0, the cross-sectional middle)."""
    path = REPO / ("data/gold/alpha_panel.parquet" if market == "us" else "data/gold/india/panel.parquet")
    have = set(pl.read_parquet_schema(path))
    feats = [f for f in feature_names(market) if f in have]
    df = pl.read_parquet(path, columns=["date", "ticker", *feats])
    return df.with_columns(*[(((pl.col(f).rank("average").over("date") - 0.5) / pl.col(f).count().over("date")) - 0.5)
                             .fill_null(0.0).fill_nan(0.0).cast(pl.Float32).alias(f) for f in feats])


def label(d: pl.DataFrame, h: int) -> pl.Expr:
    """Vol-scaled market-relative outcome; ``d`` has ``r`` (h-session excess log return) and ``sig`` (σ̂_h)."""
    return ((pl.col("r") - pl.col("r").mean().over("date")) / pl.col("sig")).clip(-5, 5)


def _ridge(X: np.ndarray, y: np.ndarray, w: np.ndarray, lam: float = 1.0, device: str = "cuda") -> np.ndarray:
    """Weighted ridge (intercept unpenalised) via the normal equations, accumulated in float64 chunks — on the GPU
    when one is available (PyTorch), else NumPy."""
    k = X.shape[1] + 1
    A, b = np.zeros((k, k)), np.zeros(k)
    W = w / w.sum()
    try:
        import torch
        dev = torch.device("cuda") if device == "cuda" and torch.cuda.is_available() else None
    except ImportError:
        dev = None
    for i in range(0, len(X), 1_000_000):
        xs, ys, ws = X[i:i + 1_000_000], y[i:i + 1_000_000], W[i:i + 1_000_000]
        if dev is not None:
            Xa = torch.cat([torch.ones(len(xs), 1, dtype=torch.float64, device=dev), torch.from_numpy(xs).to(dev, torch.float64)], 1)
            Wt = torch.from_numpy(ws).to(dev, torch.float64)[:, None]
            A += (Xa * Wt).T.matmul(Xa).cpu().numpy()
            b += (Xa * Wt).T.matmul(torch.from_numpy(ys).to(dev, torch.float64)).cpu().numpy()
        else:
            Xa = np.column_stack([np.ones(len(xs)), xs]).astype(np.float64)
            A += (Xa * ws[:, None]).T @ Xa
            b += (Xa * ws[:, None]).T @ ys
    A[np.diag_indices_from(A)] += lam / len(X)
    A[0, 0] -= lam / len(X)
    return np.linalg.solve(A, b)


def walkforward(d: pl.DataFrame, feats: list[str], h: int, start_di: int, refit: int = 126,
                device: str = "cuda", log=print) -> pl.DataFrame:
    """``d``: date, ticker, di, lab (label, null when unknown) and ``feats``. Returns ``date, ticker, ml_gbm,
    ml_ridge`` for every row from ``start_di`` on; each refit uses only rows whose label matured (di + h ≤ s).
    The frame is converted to arrays once; each refit slices them with masks (the GPU does the boosting and the
    ridge's normal equations, so the CPU work per refit is a mask and a copy)."""
    import xgboost as xgb
    d = d.sort(["di", "ticker"])
    di = d["di"].to_numpy()
    X = d.select(feats).to_numpy().astype(np.float32)
    lab = d["lab"].cast(pl.Float32).fill_null(float("nan")).to_numpy()
    ok = np.isfinite(lab)
    keys = d.select("date", "ticker")
    last = int(di.max())
    stride = STRIDE[h]
    out = []
    for s in range(start_di, last + 1, refit):
        t0 = time.time()
        tr = ok & (di + h <= s) & (di % stride == 0)
        te = (di >= s) & (di < s + refit)
        if tr.sum() < 50_000 or not te.any():
            continue
        Xtr, y = X[tr], lab[tr]
        w = (0.5 ** ((s - di[tr]) / HALF_LIFE)).astype(np.float32)
        dm = xgb.QuantileDMatrix(Xtr, label=y, weight=w, max_bin=XGB["max_bin"])
        Xte = X[te]
        g = np.mean([xgb.train({**XGB, "device": device, "seed": sd}, dm, ROUNDS).inplace_predict(Xte) for sd in SEEDS], axis=0)
        bcoef = _ridge(Xtr, y, w, device=device)
        r = Xte.astype(np.float64) @ bcoef[1:] + bcoef[0]
        out.append(keys.filter(pl.Series(te)).with_columns(ml_gbm=pl.Series(np.asarray(g, dtype=np.float64)), ml_ridge=pl.Series(r)))
        log(f"      h={h} refit {s} train {int(tr.sum()):,} rows → {int(te.sum()):,} ({time.time() - t0:.1f}s)")
    return pl.concat(out)


def blend(df: pl.DataFrame) -> pl.DataFrame:
    """Equal-weight blend of the per-date standardised GBM and ridge predictions, each clipped at ±3 sd."""
    def z(c: str) -> pl.Expr:
        return ((pl.col(c) - pl.col(c).mean().over("date")) / pl.col(c).std().over("date")).clip(-3, 3)

    return df.with_columns(ml_blend=0.5 * z("ml_gbm").fill_nan(0) + 0.5 * z("ml_ridge").fill_nan(0))


def first_refit(dates: list) -> int:
    """The first refit session of the research walk-forward (ops/research/forecast_v3_2026_12.py stage 3)."""
    import bisect
    from datetime import date
    return max(756, bisect.bisect_left(dates, date(2008, 1, 2)))


def predictions(d: pl.DataFrame, market: str, h: int, dates: list, refit: int = 126, log=print) -> pl.DataFrame:
    """Walk-forward predictions (``date, ticker, ml_gbm, ml_ridge, ml_blend``) for the rows of ``d`` (a
    pipeline.base_frame): read from the research cache and extended to sessions after it with the refit the
    research schedule calls for (first_refit + k·refit), so live numbers come from the evaluated procedure. The
    cache is rewritten with the new rows. GPU when available, else CPU."""
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cache = REPO / f"data/gold/forecast/ml_{market}_{h}.parquet"
    have = pl.read_parquet(cache) if cache.exists() else None
    new = d if have is None else d.filter(pl.col("date") > have["date"].max())
    if new.height:
        feats_df = load_features(market)
        feats = [c for c in feats_df.columns if c not in ("date", "ticker")]
        s0 = first_refit(dates)
        s = s0 if have is None else s0 + max(0, (int(new["di"].min()) - s0) // refit) * refit
        x = (d.select("date", "ticker", "di", "r", "sig").with_columns(lab=label(d, h))
              .join(feats_df, on=["date", "ticker"], how="inner"))
        log(f"  ML {market} h={h}: {new['date'].n_unique()} new session(s), refit from session {s} on {device}")
        ml = blend(walkforward(x, feats, h, s, refit=refit, device=device, log=log))
        if have is not None:
            ml = ml.filter(pl.col("date") > have["date"].max()).select(have.columns)
            have = pl.concat([have, ml])
        else:
            have = ml
        tmp = cache.with_suffix(".tmp")
        have.write_parquet(tmp)
        tmp.replace(cache)
    return have
