"""India engine: the Nifty-500-like universe, point in time, with its own model, honest test, forecasts and book.

Built on the NSE archive (``ingestion/nse.py``), so every company that was ever among the 500 most traded is in
the data on the days it was — failures included. Same machinery as the US engine, adapted where India differs:

  universe   each day's 500 most traded common stocks (trailing 63-day median turnover, close ≥ ₹10, ≥ 40 sessions);
             liquidity rank 1-100 = "large", 101-250 = "mid", 251-500 = "small" (point in time; the current Nifty
             index lists are used only to label today's names)
  features   the 31 price/volume features of the US model, the residual momentum and seasonality candidates, and
             four India-specific ones: delivery share (5-day level and change against its 63-day norm — the share of
             traded volume actually delivered, published by NSE) and circuit-lock counts (days in the last 21 that
             closed locked at the high or low after a ≥ 4.5% move: the lottery-like behaviour of India's price bands).
             No sector features: sectors are only known for today's listed names, which would leak survival.
  labels     forward 5/21/63-session returns; a name that stops trading is scored at its last price (not dropped),
             ranked within that day's universe
  model      XGBoost on those features (production settings), refit every 63 sessions, plus a factor-neutral twin
  book       the production rules (top-20, ½ equal + ½ inverse-vol, 8% cap, vol brake, half gross below the 200-day
             trend, partial trading 0.35) without a sector cap, in the large+mid universe; costs 15 bps per side
             (≈ 11 bps of STT, stamp duty and exchange fees + spread)

Honest test (``honest``), every setting fixed before the first run — see docs/RESEARCH_INDIA.md.
State: data/gold/india/ (panel, models, scores, calibration), data/ledger/india_forecasts.parquet,
reports/alpha/india_honest.json, ~/trade-ops/portfolio/india/ (paper books).
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from ..utils import get_logger
from . import ledger as L
from . import model as M
from . import panel as P
from . import sim
from .portfolio import BookConfig, market_regime_on, partial_rebalance, target_weights

logger = get_logger(__name__)

H = (5, 21, 63)
TOP, MID_CUT, LARGE_CUT = 500, 250, 100
MIN_PRICE_INR = 10.0
COST_BPS = 15.0
INDIA_EXTRA = ["deliv_5", "deliv_chg", "lock_up_21", "lock_dn_21"]
FEATURES = tuple(P.PRICE_FEATURES + ["res_mom_12_1", "seas_21_1_5"] + INDIA_EXTRA)
RISK = ("beta_63", "vol_63", "log_dv_21", "mom_12_1", "ret_21")      # factor-neutral target (no size: no PIT caps)
BENCH = {"^CRSLDX": "Nifty 500", "^NSEI": "Nifty 50", "NIFTYBEES.NS": "Nifty 50 ETF (NIFTYBEES)"}
TRAIN_START_CUT = date(2011, 1, 3)


def root(cfg) -> Path:
    d = cfg.path("data_gold") / "india"
    d.mkdir(parents=True, exist_ok=True)
    return d


def ledger_path(cfg) -> Path:
    return cfg.path("data_bronze").parent / "ledger" / "india_forecasts.parquet"


def honest_path(cfg) -> Path:
    return cfg.path("reports") / "alpha" / "india_honest.json"


def store(cfg):
    from ..ingestion.nse import NSEStore
    return NSEStore(cfg)


def load_prices(cfg) -> pl.DataFrame:
    return pl.read_parquet(store(cfg).prices_path)


def spec(label: str = "y") -> M.TrainSpec:
    return M.TrainSpec(horizons=H, features=FEATURES, label=label)


# ── universe and panel ────────────────────────────────────────────────────────

def pit_universe(px: pl.DataFrame, top: int = TOP) -> pl.DataFrame:
    """``date, ticker, liq_rank``: each day's ``top`` most traded names (63-day median turnover)."""
    return (px.sort(["ticker", "date"])
              .with_columns(med=pl.col("turnover").rolling_median(63, min_samples=40).over("ticker"))
              .filter(pl.col("close") >= MIN_PRICE_INR, pl.col("med").is_not_null(), pl.col("series").is_in(["EQ", "BE"]),
                      ~pl.col("isin").fill_null("").str.starts_with("INF"))   # no ETFs or fund units (INF…): company shares only
              .with_columns(liq_rank=pl.col("med").rank(descending=True, method="ordinal").over("date").cast(pl.Int32))
              .filter(pl.col("liq_rank") <= top).select("date", "ticker", "liq_rank"))


def segment_expr() -> pl.Expr:
    return (pl.when(pl.col("liq_rank") <= LARGE_CUT).then(pl.lit("large"))
              .when(pl.col("liq_rank") <= MID_CUT).then(pl.lit("mid")).otherwise(pl.lit("small")))


def india_features(f: pl.DataFrame) -> pl.DataFrame:
    """Delivery and circuit-lock features, and the two price features recomputed on split-adjusted OHLC."""
    T = "ticker"
    dp = pl.when(pl.col("series").is_in(["BE", "BZ"])).then(100.0).otherwise(pl.col("deliv_pct"))   # trade-for-trade: all delivered
    r1 = pl.col("close") / pl.col("close").shift(1).over(T) - 1
    up = ((pl.col("close") >= pl.col("high") * 0.9995) & (r1 >= 0.045)).cast(pl.Float64)
    dn = ((pl.col("close") <= pl.col("low") * 1.0005) & (r1 <= -0.045)).cast(pl.Float64)
    f = f.with_columns(_dp=dp, _up=up, _dn=dn,
                       _ovn=(pl.col("open_a") / pl.col("adj_close").shift(1).over(T)).log())
    f = f.with_columns(
        deliv_5=pl.col("_dp").rolling_mean(5, min_samples=3).over(T),
        lock_up_21=pl.col("_up").rolling_sum(21, min_samples=10).over(T),
        lock_dn_21=pl.col("_dn").rolling_sum(21, min_samples=10).over(T),
        overnight_21=pl.col("_ovn").rolling_sum(21, min_samples=10).over(T),
        range_pos_21=((pl.col("adj_close") - pl.col("low_a").rolling_min(21, min_samples=10).over(T))
                      / (pl.col("high_a").rolling_max(21, min_samples=10).over(T) - pl.col("low_a").rolling_min(21, min_samples=10).over(T) + 1e-9)))
    f = f.with_columns(deliv_chg=pl.col("deliv_5") - pl.col("_dp").rolling_mean(63, min_samples=30).over(T))
    return f.drop("_dp", "_up", "_dn", "_ovn")


def forward_returns(px: pl.DataFrame, horizons=H) -> pl.DataFrame:
    """``fwd_h``; a name that stops trading for good before ``h`` sessions is scored at its last price."""
    end = px["date"].max()
    T = "ticker"
    out = px.sort([T, "date"]).with_columns(_last=pl.col("adj_close").last().over(T), _ld=pl.col("date").last().over(T))
    gone = pl.col("_ld") < end - timedelta(days=21)          # stopped printing well before the data end
    for h in horizons:
        f = pl.col("adj_close").shift(-h).over(T) / pl.col("adj_close") - 1
        out = out.with_columns(pl.when(f.is_not_null()).then(f).when(gone).then(pl.col("_last") / pl.col("adj_close") - 1).alias(f"fwd_{h}"))
    return out.drop("_last", "_ld")


def rank_labels(pw: pl.DataFrame, horizons=H) -> pl.DataFrame:
    for h in horizons:
        f = pl.col(f"fwd_{h}")
        pw = pw.with_columns(((f.rank("average").over("date") - 0.5) / f.count().over("date")).alias(f"_u{h}"))
        pw = pw.with_columns(pl.Series(f"y_{h}", P._norm_ppf(pw[f"_u{h}"].to_numpy()), dtype=pl.Float32).fill_nan(None)).drop(f"_u{h}")
    return pw


def build_panel(cfg, px: pl.DataFrame | None = None) -> pl.DataFrame:
    t0 = time.time()
    px = px if px is not None else load_prices(cfg)
    uni = pit_universe(px)
    names = uni["ticker"].unique().to_list()
    p = px.filter(pl.col("ticker").is_in(names))
    p = P.sanitize_prices(p)
    f = P.price_features(p.sort(["ticker", "date"]))
    f = india_features(f)
    f = forward_returns(f)
    f = f.with_columns(sector=pl.lit("IN"))
    # residual momentum and seasonality need each name's unbroken history: compute them before the universe filter
    f = P.candidate_features(f).rename({"res_mom_12_1": "_rm", "seas_21_1_5": "_ss"})
    pw = f.join(uni, on=["date", "ticker"], how="inner")
    pw = P.market_features(pw)                                  # equal-weight market of the universe; mkt_trend_200
    pw = pw.with_columns(res_mom_12_1=pl.col("_rm"), seas_21_1_5=pl.col("_ss")).drop("_rm", "_ss")
    pw = rank_labels(pw)
    feats = [c for c in FEATURES if c in pw.columns]
    keep = (["date", "ticker", "close", "adj_close", "volume", "turnover", "liq_rank", "series", "sector"] + feats
            + ["mkt_trend_200", "mkt_ret_21"] + [f"fwd_{h}" for h in H] + [f"y_{h}" for h in H])
    pw = (pw.select([c for c in keep if c in pw.columns]).with_columns([pl.col(c).cast(pl.Float32) for c in feats])
            .with_columns(segment=segment_expr()).sort(["date", "ticker"]))
    pw.write_parquet(root(cfg) / "panel.parquet", compression="zstd")
    logger.info(f"india panel: {pw.height:,} rows · {pw['ticker'].n_unique():,} names · {pw['date'].min()} → {pw['date'].max()} · "
                f"{len(feats)} features · {time.time() - t0:.0f}s")
    return pw


def load_panel(cfg) -> pl.DataFrame:
    return pl.read_parquet(root(cfg) / "panel.parquet")


def neutral(pw: pl.DataFrame) -> pl.DataFrame:
    """``yn_h``: gaussian rank of each day's forward return after removing what beta, 63-day volatility,
    liquidity, 12-1 momentum and the last month's return explain (per-day least squares)."""
    from scipy.stats import rankdata

    def z(c: str) -> pl.Expr:
        x = pl.when(pl.col(c).is_finite()).then(pl.col(c))
        return ((x - x.mean().over("date")) / (x.std().over("date") + 1e-9)).clip(-3, 3).fill_null(0.0)

    ex = pw.select("date", "ticker", *[z(c).alias("x_" + c) for c in RISK], *[f"fwd_{h}" for h in H])
    parts = []
    for g in ex.partition_by("date"):
        X = np.column_stack([np.ones(g.height), g.select(["x_" + c for c in RISK]).to_numpy().astype(np.float64)])
        cols = {"date": g["date"], "ticker": g["ticker"]}
        for h in H:
            y = g[f"fwd_{h}"].to_numpy().astype(np.float64)
            ok, r = np.isfinite(y), np.full(len(y), np.nan)
            if ok.sum() >= 50:
                res = y[ok] - X[ok] @ np.linalg.lstsq(X[ok], y[ok], rcond=None)[0]
                r[ok] = P._norm_ppf((rankdata(res) - 0.5) / ok.sum())
            cols[f"yn_{h}"] = r
        parts.append(pl.DataFrame(cols))
    lab = pl.concat(parts).with_columns([pl.col(f"yn_{h}").cast(pl.Float32).fill_nan(None) for h in H])
    return pw.drop([c for c in pw.columns if c.startswith("yn_")]).join(lab, on=["date", "ticker"], how="left")


# ── walk-forward (honest) scores ──────────────────────────────────────────────

def walk(pw: pl.DataFrame, label: str = "y", refit: int = 63, start_cut: date = TRAIN_START_CUT, progress=None,
         existing: pl.DataFrame | None = None) -> pl.DataFrame:
    """Causal scores: refit every ``refit`` sessions on rows whose labels matured before the cut (purged, embargoed).
    With ``existing`` scores, only the folds from the last one they cover onward are recomputed (weekly extension:
    the fold grid is fixed by ``start_cut`` and ``refit``, so earlier folds would come out the same)."""
    sp = spec(label)
    wf, rcols = M.prepare(pw, sp.features)
    cal = sorted(wf["date"].unique().to_list())
    first = next(i for i, d in enumerate(cal) if d >= start_cut)
    cuts = cal[first::refit]
    keep = None
    if existing is not None and existing.height:
        done = existing["date"].max()
        redo = [c for c in cuts if c <= done][-1:]                 # the fold that was still open
        keep = existing.filter(pl.col("date") < redo[0]) if redo else existing
        cuts = [c for c in cuts if not redo or c >= redo[0]]
    wd = wf.select("date", "didx").unique().sort("didx")
    parts = []
    t0 = time.time()
    for i, cut in enumerate(cuts):
        nxt = cuts[i + 1] if i + 1 < len(cuts) else date(2100, 1, 1)
        ci = int(wd.filter(pl.col("date") <= cut)["didx"][-1])
        blk = wf.filter((pl.col("date") >= cut) & (pl.col("date") < nxt))
        X = blk.select(rcols).to_numpy().astype(np.float32)
        cols = {"date": blk["date"], "ticker": blk["ticker"]}
        for h in H:
            tr = M.training_rows(wf, h, ci, sp)
            Xt, yt = M._xy(tr, rcols, h, label)
            cols[f"s{h}"] = np.asarray(M.AlphaGBM(sp, h, rcols).fit(Xt, yt, M.sample_weights(tr, ci, sp)).predict(X), dtype=np.float64)
        parts.append(pl.DataFrame(cols))
        if progress and (i + 1) % 8 == 0:
            progress(f"india walk {label}: {i + 1}/{len(cuts)} folds · {(time.time() - t0) / 60:.1f} min")
    s = pl.concat(parts).unpivot(index=["date", "ticker"], on=[f"s{h}" for h in H], variable_name="horizon", value_name="score")
    s = s.with_columns(pl.col("horizon").str.slice(1).cast(pl.Int32), model_id=pl.lit(f"india_wf_{label}"))
    return s if keep is None else pl.concat([keep.select(s.columns), s], how="vertical_relaxed").sort(["date", "ticker", "horizon"])


def composite_walked(cfg, scores: pl.DataFrame, pw: pl.DataFrame, px: pl.DataFrame, mode: str) -> tuple[pl.DataFrame, list]:
    """Score → India ledger (mode ``backtest_<model>``) → tally → horizon weights walked forward → composite."""
    from .backtest import causal_composite, scores_to_ledger_rows
    lp = ledger_path(cfg)
    rows = scores_to_ledger_rows(scores, pw, mode=mode)
    L.upsert(lp, rows)
    L.tally(lp, px.select("date", "ticker", "adj_close"))
    led = L.load(lp).filter(pl.col("mode") == mode)
    comp, log = causal_composite(led, H, refit_every=63)
    return comp.rename({"composite": "score"}), log


# ── honest test ───────────────────────────────────────────────────────────────

def benchmarks(cfg, start: str = "2005-01-01") -> pl.DataFrame:
    """Index and ETF closes from Yahoo (price indices: no dividends, like our price-return book)."""
    import warnings

    import yfinance as yf
    warnings.filterwarnings("ignore")
    path = store(cfg).bronze / "benchmarks.parquet"
    schema = {"date": pl.Date, "ticker": pl.Utf8, "adj_close": pl.Float64}
    old = pl.read_parquet(path) if path.exists() else pl.DataFrame(schema=schema)
    rows = []
    for attempt in range(3):
        try:
            x = yf.download(list(BENCH), start=start, auto_adjust=True, progress=False)["Close"]
            rows = [(d.date(), t, float(v)) for t in x.columns for d, v in x[t].dropna().items()]
        except Exception as e:  # noqa: BLE001 — Yahoo fails intermittently; fall back to what we have
            logger.warning("benchmark download failed (attempt %d): %s", attempt + 1, e)
        if rows:
            break
        time.sleep(5 * (attempt + 1))
    new = pl.DataFrame(rows, schema=schema, orient="row")
    # never lose history: a failed or partial download keeps the stored series (2026-12-05 the file was emptied)
    out = pl.concat([old.join(new, on=["date", "ticker"], how="anti"), new]).sort("ticker", "date")
    if out.height < old.height or out.filter(pl.col("ticker") == "^CRSLDX").height == 0:
        logger.error("benchmark download incomplete (%d rows vs %d stored): keeping the stored file", out.height, old.height)
        return old if old.height else out
    out.write_parquet(path)
    return out


def mom30(pw: pl.DataFrame) -> pl.DataFrame:
    """Nifty200 Momentum 30 style score (no caps): within the 200 most traded, the mean of the z-scores of 6- and
    12-month return each divided by 1-year volatility. Fed to the book as a score; ``honest`` holds it 30-wide,
    equal weight, rebalanced every 126 sessions."""
    u = pw.filter(pl.col("liq_rank") <= 200).with_columns(a=pl.col("ret_126") / pl.col("vol_252"), b=pl.col("ret_252") / pl.col("vol_252"))
    z = lambda c: (pl.col(c) - pl.col(c).mean().over("date")) / (pl.col(c).std().over("date") + 1e-9)
    return u.select("date", "ticker", score=(z("a") + z("b")) / 2).drop_nulls("score")


# ── strategy library (backtests, API replays, paper books) ────────────────────

def cash_rates(cfg, refresh: bool = False) -> pl.DataFrame:
    """India's 3-month interbank rate (FRED INDIR3TIB01STM, monthly, 2011-11 →) as ``date, rate`` (decimal).
    Cached in data/bronze/nse/rf.parquet; the FRED key comes from the environment and is never logged."""
    p = store(cfg).bronze / "rf.parquet"
    if p.exists() and not refresh and time.time() - p.stat().st_mtime < 7 * 86400:
        return pl.read_parquet(p)
    import requests
    key = os.environ.get("FRED_API_KEY", "")
    try:
        r = requests.get("https://api.stlouisfed.org/fred/series/observations",
                         params={"series_id": "INDIR3TIB01STM", "api_key": key, "file_type": "json"}, timeout=30)
        obs = [o for o in r.json().get("observations", []) if o["value"] not in (".", "")]
        out = pl.DataFrame({"date": [date.fromisoformat(o["date"]) for o in obs], "rate": [float(o["value"]) / 100 for o in obs]})
        if out.height:
            out.write_parquet(p)
            return out
    except Exception as e:  # noqa: BLE001 — cash credit is an enrichment
        logger.warning(f"india cash rate unavailable: {str(e)[:100]}")
    return pl.read_parquet(p) if p.exists() else pl.DataFrame({"date": [date(2008, 1, 1)], "rate": [0.065]})


# momentum-30 trades every 126 sessions: its tranches start across the whole cycle (until 2026-12-04 they covered only
# the first half, 0-63, which read +20.3%/yr against +19.3% over the full cycle)
MOM30_OFFSETS = (0, 21, 42, 63, 84, 105)
EW_BOOK = BookConfig(min_price=0.0, min_dollar_volume=0.0, max_per_sector=1000, inv_vol_blend=0.0, max_weight=1.0, vol_target=None)
STRATEGIES = {
    "model": ("India model (live model, production book rules)", "large+mid"),
    "model_fn": ("Factor-neutral India model (production book rules)", "large+mid"),
    "momentum30": ("Nifty200 Momentum 30 style: 30 names, equal weight, every 126 sessions", "top200"),
    "momentum12_1": ("12-1 momentum, top-20, production book rules", "all"),
    "low_volatility": ("Lowest 1-year volatility, top-20, production book rules", "large+mid"),
    "blend": ("50/50 blend of the model and the momentum-30 score (post hoc, see RESEARCH_INDIA §6)", "large+mid"),
    "equal_weight": ("Equal weight of the whole large+mid universe, monthly (control)", "large+mid"),
}


def strategy(cfg, name: str, pw: pl.DataFrame | None = None) -> tuple[pl.DataFrame, sim.SimConfig, str]:
    """``(scores: date, ticker, score; SimConfig; default universe)`` for a named strategy (see STRATEGIES)."""
    pw = pw if pw is not None else load_panel(cfg)
    z = lambda c: (pl.col(c) - pl.col(c).mean().over("date")) / (pl.col(c).std().over("date") + 1e-9)
    prod = sim.SimConfig(cost_bps=COST_BPS)
    if name in ("model", "model_fn"):
        m = live_model(cfg) if name == "model" else "fn"
        sc = pl.read_parquet(root(cfg) / f"composite_{m}.parquet").select("date", "ticker", "score")
        return sc, prod, STRATEGIES[name][1]
    if name == "momentum30":
        return mom30(pw), sim.SimConfig(top_k=30, rebalance=126, offsets=MOM30_OFFSETS, cost_bps=COST_BPS, trade_rate=1.0,
                                        regime_overlay=False, book=replace(EW_BOOK, top_k=30)), "top200"
    if name == "momentum12_1":
        return pw.select("date", "ticker", score=pl.col("mom_12_1").cast(pl.Float64)).drop_nulls("score"), prod, "all"
    if name == "low_volatility":
        return pw.select("date", "ticker", score=-pl.col("vol_252").cast(pl.Float64)).drop_nulls("score"), prod, "large+mid"
    if name == "blend":
        mdl = pl.read_parquet(root(cfg) / f"composite_{live_model(cfg)}.parquet").select("date", "ticker", m="score")
        mo = mom30(pw).rename({"score": "mo"})
        j = mdl.join(mo, on=["date", "ticker"], how="left").with_columns(pl.col("mo").fill_null(pl.col("mo").min().over("date")))
        return j.select("date", "ticker", score=0.5 * z("m") + 0.5 * z("mo")).drop_nulls("score"), prod, "large+mid"
    if name == "equal_weight":
        e = pw.filter(pl.col("liq_rank") <= MID_CUT).select("date", "ticker", score=pl.lit(1.0))
        return e, sim.SimConfig(top_k=MID_CUT, cost_bps=COST_BPS, trade_rate=1.0, regime_overlay=False, offsets=(0,),
                                book=replace(EW_BOOK, top_k=MID_CUT)), "large+mid"
    raise KeyError(name)


# ── three parallel tracks (RESEARCH_INDIA §7, pre-registered) ─────────────────
SHORT_OFFSETS = (0, 1, 2, 3, 4)
CANDIDATES = {
    "S1": ("short", "5-day model forecast"), "S2": ("short", "5- and 21-day model forecasts"),
    "S3": ("short", "1-week reversal"), "S4": ("short", "1-week continuation"), "S5": ("short", "accumulation: delivery up + price up"),
    "S6": ("short", "breakout: volume, range position, 50-day trend"), "S7": ("short", "near the 52-week high"),
    "L1": ("long", "momentum-30"), "L2": ("long", "momentum-30 + trend overlay"), "L3": ("long", "low-volatility momentum-30"),
    "L4": ("long", "momentum-30, risk-weighted"), "L5": ("long", "63-day model, quarterly"), "L6": ("long", "12-1 momentum-30"),
    "M1": ("mixed", "India model, monthly"), "M2": ("mixed", "blend: model + momentum-30, monthly"),
}

_W = "½ equal + ½ inverse-volatility weights, 8% cap per name, half gross while the Nifty 500 is below its 200-day average"
_EW = "equal weight, fully invested whatever the market trend"
TRACK_RULE = {
    "S1": f"the 20 large+mid names with the highest 5-session model forecast (ranked after dividing by volatility^0.5); {_W}; rebuilt every 5 sessions",
    "S2": f"the 20 large+mid names with the highest average of the 5- and 21-session model forecasts, each standardised across stocks "
          f"(ranked after dividing by volatility^0.5); {_W}; rebuilt every 5 sessions",
    "S3": f"the 20 large+mid names that fell most over the last 5 sessions; {_W}; rebuilt every 5 sessions",
    "S4": f"the 20 large+mid names that rose most over the last 5 sessions; {_W}; rebuilt every 5 sessions",
    "S5": f"the 20 large+mid names with delivery share above normal and a rising price over 5 sessions; {_W}; rebuilt every 5 sessions",
    "S6": f"the 20 large+mid names with a volume surge, a close near the top of the month's range and price above the 50-day average; {_W}; rebuilt every 5 sessions",
    "S7": f"the 20 large+mid names closest to their 52-week high; {_W}; rebuilt every 5 sessions",
    "L1": f"the 30 names among the 200 most traded with the best 6- and 12-month risk-adjusted returns (momentum-30); {_EW}; held 126 sessions",
    "L2": "momentum-30 (30 names, equal weight, held 126 sessions), at half gross while the Nifty 500 is below its 200-day average",
    "L3": f"momentum-30 restricted to names with 1-year volatility below the median of the 200 most traded; {_EW}; held 126 sessions",
    "L4": "momentum-30 with ½ equal + ½ inverse-volatility weights, 8% cap; held 126 sessions",
    "L5": f"the 30 large+mid names with the highest 63-session model forecast (ranked after dividing by volatility^0.5); {_W}; rebuilt every 63 sessions (quarterly)",
    "L6": f"the 30 names among the 200 most traded with the best 12-month return excluding the last month; {_EW}; held 126 sessions",
    "M1": f"the production India book: the 20 large+mid names with the highest combined 5/21/63-session model forecast "
          f"(ranked after dividing by volatility^0.5); {_W}; checked at each month's first session, trading part of the way to target",
    "M2": f"the production book rules on a 50/50 blend of the model forecast and the momentum-30 score; {_W}; monthly, partial trading",
}
def track_hold(code: str | None) -> str:
    if not code:
        return "none (cash)"
    return {"S": "about a week (5 sessions)", "M": "about a month"}.get(code[0]) or \
        ("about a quarter (63 sessions)" if code == "L5" else "about six months (126 sessions)")


def _z(c: str) -> pl.Expr:
    x = pl.when(pl.col(c).is_finite()).then(pl.col(c))
    return ((x - x.mean().over("date")) / (x.std().over("date") + 1e-9)).clip(-3, 3)


def candidate(cfg, code: str, pw: pl.DataFrame | None = None, wf: pl.DataFrame | None = None) -> tuple[pl.DataFrame, sim.SimConfig, str]:
    """``(scores, SimConfig, universe)`` for a §7 candidate. ``wf``: walk-forward model scores (``date, ticker,
    horizon, score``); in live use pass today's model scores in the same shape."""
    pw = pw if pw is not None else load_panel(cfg)
    lm = live_model(cfg)
    if wf is None and code in ("S1", "S2", "L5"):
        wf = pl.read_parquet(root(cfg) / f"wf_{lm}.parquet")
    short = sim.SimConfig(top_k=20, rebalance=5, offsets=SHORT_OFFSETS, cost_bps=COST_BPS, trade_rate=1.0, regime_overlay=True)
    long_ew = sim.SimConfig(top_k=30, rebalance=126, offsets=MOM30_OFFSETS, cost_bps=COST_BPS, trade_rate=1.0, regime_overlay=False,
                            book=replace(EW_BOOK, top_k=30))
    f = lambda h: wf.filter(pl.col("horizon") == h).select("date", "ticker", pl.col("score").alias(f"s{h}"))
    sel = lambda e: pw.select("date", "ticker", score=e).drop_nulls("score")
    if code == "S1":
        return f(5).rename({"s5": "score"}), short, "large+mid"
    if code == "S2":
        j = f(5).join(f(21), on=["date", "ticker"])
        return j.select("date", "ticker", score=(_z("s5") + _z("s21")) / 2).drop_nulls("score"), short, "large+mid"
    if code == "S3":
        return sel(-pl.col("ret_5").cast(pl.Float64)), short, "large+mid"
    if code == "S4":
        return sel(pl.col("ret_5").cast(pl.Float64)), short, "large+mid"
    if code == "S5":
        return sel(_z("deliv_chg") + _z("ret_5")), short, "large+mid"
    if code == "S6":
        return sel(_z("vol_ratio_5_63") + _z("range_pos_21") + _z("sma_gap_50")), short, "large+mid"
    if code == "S7":
        return sel(pl.col("dist_52w_high").cast(pl.Float64)), short, "large+mid"
    if code == "L1":
        return mom30(pw), long_ew, "top200"
    if code == "L2":
        return mom30(pw), replace(long_ew, regime_overlay=True), "top200"
    if code == "L3":
        lv = (pw.filter(pl.col("liq_rank") <= 200).with_columns(m=pl.col("vol_252").median().over("date"))
                .filter(pl.col("vol_252") < pl.col("m")).select("date", "ticker"))
        return mom30(pw).join(lv, on=["date", "ticker"], how="semi"), long_ew, "top200"
    if code == "L4":
        return mom30(pw), replace(long_ew, book=BookConfig(min_price=0.0, min_dollar_volume=0.0, max_per_sector=1000, top_k=30,
                                                          inv_vol_blend=0.5, max_weight=0.08, vol_target=None)), "top200"
    if code == "L5":
        return (f(63).rename({"s63": "score"}),
                sim.SimConfig(top_k=30, rebalance=63, offsets=(0, 21, 42), cost_bps=COST_BPS, trade_rate=1.0, regime_overlay=True), "large+mid")
    if code == "L6":
        u = pw.filter(pl.col("liq_rank") <= 200).select("date", "ticker", score=pl.col("mom_12_1").cast(pl.Float64)).drop_nulls("score")
        return u, long_ew, "top200"
    if code == "M1":
        return strategy(cfg, "model", pw)
    if code == "M2":
        return strategy(cfg, "blend", pw)
    raise KeyError(code)


def tracks(cfg) -> dict:
    """The live choice per track from the last §7 run (reports/alpha/india_tracks.json); defaults until it exists."""
    p = cfg.path("reports") / "alpha" / "india_tracks.json"
    if p.exists():
        return json.loads(p.read_text()).get("chosen", {})
    return {"long": "L1", "short": None, "mixed": "M1"}


TRACK_OVERRIDE = "track_overrides.json"          # data/gold/india/: {"long": "L1"} replaces the rule's pick (Arka's call)


def live_tracks(cfg) -> dict:
    """Track → candidate code actually run live: the §7 rule's choice, unless overridden by Arka."""
    t = dict(tracks(cfg))
    p = root(cfg) / TRACK_OVERRIDE
    if p.exists():
        t.update(json.loads(p.read_text()))
    return t


def track_targets(cfg, code: str | None, pw_last: pl.DataFrame, xs: pl.DataFrame, meta: dict) -> pl.DataFrame:
    """Today's target weights (``ticker, target_weight, rule_score``) for a §7 candidate, on today's live scores."""
    if code is None:
        return pl.DataFrame(schema={"ticker": pl.Utf8, "target_weight": pl.Float64, "rule_score": pl.Float64})
    if code == "M1":
        return targets(xs, meta).select("ticker", "target_weight", rule_score=pl.col("composite"))
    if code == "M2":
        sx = today_scores(xs, pw_last)
        return targets(sx.with_columns(composite=pl.col("blend")), meta).select("ticker", "target_weight", rule_score=pl.col("blend"))
    lm = live_model(cfg)
    d = pw_last["date"].max()
    wf_today = pl.concat([xs.select("ticker", score=pl.col(f"score_{h}_{lm}")).with_columns(date=pl.lit(d), horizon=pl.lit(h, dtype=pl.Int32))
                          for h in H if f"score_{h}_{lm}" in xs.columns]).select("date", "ticker", "horizon", "score")
    sc, scfg, uni = candidate(cfg, code, pw_last, wf_today)
    sc = sc.filter(pl.col("date") == d)
    if uni != "top200":
        sc = sc.join(universe_rows(pw_last, uni), on=["date", "ticker"], how="semi")
    u = sc.join(pw_last.select("ticker", "vol_63", "close"), on="ticker").drop_nulls(["score", "vol_63"]).sort("ticker")
    if u.height == 0:
        return pl.DataFrame(schema={"ticker": pl.Utf8, "target_weight": pl.Float64, "rule_score": pl.Float64})
    bk = replace(scfg.book, top_k=scfg.top_k)
    w = target_weights(u["score"].to_numpy(), {"dvol": (u["vol_63"] / 252 ** 0.5).to_numpy()}, bk,
                       regime_on=meta["regime_on"] or not scfg.regime_overlay)
    return u.with_columns(target_weight=pl.Series(w), rule_score=pl.col("score")).filter(pl.col("target_weight") > 0) \
            .select("ticker", "target_weight", "rule_score").sort("target_weight", descending=True)


def universe_rows(pw: pl.DataFrame, universe: str) -> pl.DataFrame:
    cut = {"large": LARGE_CUT, "top200": 200, "large+mid": MID_CUT, "all": TOP}[universe]
    return pw.filter(pl.col("liq_rank") <= cut, pl.col("close") >= MIN_PRICE_INR).select("date", "ticker")


def market(cfg, pw: pl.DataFrame | None = None, px: pl.DataFrame | None = None) -> sim.Market:
    """The simulation market for India: prices of every name ever in the universe, the regime and the cash rate."""
    pw = pw if pw is not None else load_panel(cfg)
    px = px if px is not None else load_prices(cfg)
    regime = {d: market_regime_on(v) for d, v in pw.group_by("date").agg(pl.col("mkt_trend_200").first()).iter_rows()}
    mk = sim.Market(px.filter(pl.col("ticker").is_in(pw["ticker"].unique().to_list())), start=TRAIN_START_CUT, regime=regime)
    mk.set_cash(cash_rates(cfg))
    return mk


def honest(cfg, progress=print) -> dict:
    """The pre-registered honest test (docs/RESEARCH_INDIA.md §3). Writes reports/alpha/india_honest.json."""
    t0 = time.time()
    px = load_prices(cfg)
    pw = load_panel(cfg)
    bm = benchmarks(cfg)
    out_dir = root(cfg)
    scores = {}
    for name, label, frame in (("base", "y", pw), ("fn", "yn", None)):
        p = out_dir / f"wf_{name}.parquet"
        old = pl.read_parquet(p) if p.exists() else None
        if old is not None and old["date"].max() >= pw["date"].max():
            scores[name] = old
            continue
        fr = frame if frame is not None else neutral(pw)
        s = walk(fr, label, progress=progress, existing=old)
        s.write_parquet(p)
        scores[name] = s
    comps, logs = {}, {}
    for name, s in scores.items():
        comps[name], logs[name] = composite_walked(cfg, s, pw, px, f"backtest_{name}")
        comps[name].write_parquet(out_dir / f"composite_{name}.parquet")
    # non-learned scores from the literature, signs fixed in advance
    lit = {"momentum 12-1": ("mom_12_1", 1), "low volatility": ("vol_252", -1), "short-term reversal": ("ret_21", -1),
           "delivery change": ("deliv_chg", 1), "no circuit lottery": ("lock_up_21", -1)}
    for k, (c, sgn) in lit.items():
        comps[k] = pw.select("date", "ticker", score=pl.col(c).cast(pl.Float64) * sgn).drop_nulls("score")
    comps["momentum-30 style"] = mom30(pw)
    # IC by year (21 and 63 days) and top-decile value
    labels = pw.select("date", "ticker", "fwd_21", "fwd_63")
    res = {"run": str(date.today()), "settings": {"universe": "point-in-time top-500 by 63-day median turnover", "book_universe": "large+mid (liquidity rank ≤ 250)",
                                                  "cost_bps_per_side": COST_BPS, "rebalance_days": 21, "tranches": [0, 5, 10, 15], "top_k": 20,
                                                  "first_cut": str(TRAIN_START_CUT)}, "ic": {}, "books": {}, "calibration_log": logs}
    for k, c in comps.items():
        j = c.join(labels, on=["date", "ticker"]).drop_nulls("score")
        g = j.drop_nulls("fwd_21").group_by("date").agg(ic=pl.corr("score", "fwd_21", method="spearman"), n=pl.len()).filter(pl.col("n") >= 30).sort("date")
        g63 = j.drop_nulls("fwd_63").group_by("date").agg(ic=pl.corr("score", "fwd_63", method="spearman"), n=pl.len()).filter(pl.col("n") >= 30).sort("date")
        x = g["ic"].to_numpy()[::21]
        dec = (j.drop_nulls("fwd_21").with_columns(d=((pl.col("score").rank("ordinal").over("date") - 1) * 10 // pl.col("score").count().over("date")),
                                                   rx=pl.col("fwd_21") - pl.col("fwd_21").mean().over("date"))
                .filter(pl.col("d") == 9).group_by("date").agg(rx=pl.col("rx").mean()).sort("date"))
        res["ic"][k] = {"ic21": float(g["ic"].mean()), "t21": float(x.mean() / (x.std(ddof=1) + 1e-12) * np.sqrt(len(x))) if len(x) > 3 else None,
                        "ic63": float(g63["ic"].mean()) if g63.height else None,
                        "by_year21": {int(y): float(v) for y, v in g.group_by(pl.col("date").dt.year()).agg(pl.col("ic").mean()).sort("date").iter_rows()},
                        "top_decile_21d": float(dec["rx"].to_numpy()[::21].mean()) if dec.height else None}
    # books
    regime = {d: market_regime_on(v) for d, v in pw.group_by("date").agg(pl.col("mkt_trend_200").first()).iter_rows()}
    mk = sim.Market(px.filter(pl.col("ticker").is_in(pw["ticker"].unique().to_list())), start=TRAIN_START_CUT, regime=regime)
    elig = {"large+mid": pw.filter(pl.col("liq_rank") <= MID_CUT, pl.col("close") >= MIN_PRICE_INR).select("date", "ticker"),
            "all 500": pw.filter(pl.col("close") >= MIN_PRICE_INR).select("date", "ticker")}
    cfg_book = sim.SimConfig(cost_bps=COST_BPS)
    series = {}
    for k, c in comps.items():
        for u, e in elig.items():
            if k == "momentum-30 style":
                if u != "large+mid":
                    continue
                cb = sim.SimConfig(top_k=30, rebalance=126, offsets=MOM30_OFFSETS, cost_bps=COST_BPS, trade_rate=1.0, regime_overlay=False,
                                   book=BookConfig(min_price=0.0, min_dollar_volume=0.0, max_per_sector=1000, inv_vol_blend=0.0, max_weight=1.0, vol_target=None, top_k=30))
                r = sim.backtest(mk, c, None, cb)
            else:
                r = sim.backtest(mk, c, e, cfg_book)
            if "error" in r:
                continue
            series[f"{k} · {u}"] = r
            res["books"][f"{k} · {u}"] = {**r["stats"], "by_start_day": r["by_start_day"], "turnover_per_year": r["turnover_per_year"]}
    # equal-weight large+mid universe (the honest "own-universe" control) and the indices
    ew = sim.backtest(mk, elig["large+mid"].with_columns(score=pl.lit(1.0)), elig["large+mid"],
                      replace(cfg_book, top_k=MID_CUT, trade_rate=1.0, regime_overlay=False,
                              book=BookConfig(min_price=0.0, min_dollar_volume=0.0, max_per_sector=1000, top_k=MID_CUT, inv_vol_blend=0.0, max_weight=1.0, vol_target=None)))
    dates = series[next(iter(series))]["dates"]
    res["books"]["equal-weight large+mid universe"] = {**ew["stats"], "turnover_per_year": ew["turnover_per_year"]}
    series["equal-weight large+mid universe"] = ew
    bench = {}
    for t, name in BENCH.items():
        b = bm.filter(pl.col("ticker") == t)
        if b.height:
            bench[name] = sim.benchmark_returns(mk, b, dates)
            res["books"][f"index: {name}"] = sim.stats(bench[name], dates)
    ref = bench.get("Nifty 500")
    if ref is not None:
        res["excess_vs_nifty500"] = {k: sim.excess_ci(v["returns"][-len(ref):], ref[-len(v["returns"]):], n_boot=300)
                                     for k, v in series.items()}
    res["window"] = [str(dates[0]), str(dates[-1])]
    res["minutes"] = round((time.time() - t0) / 60, 1)
    # model choice for live, the rule fixed in advance: the learned model with the higher tranched Sharpe in large+mid
    sb = res["books"].get("base · large+mid", {}).get("sharpe", -9)
    sf = res["books"].get("fn · large+mid", {}).get("sharpe", -9)
    res["live_model"] = "fn" if sf > sb else "base"
    honest_path(cfg).parent.mkdir(parents=True, exist_ok=True)
    honest_path(cfg).write_text(json.dumps(res, indent=1, default=str))
    return res


# ── live: train, score, calibrate, book ───────────────────────────────────────

def train(cfg, pw: pl.DataFrame | None = None) -> dict:
    pw = pw if pw is not None else load_panel(cfg)
    out = {"trained_through": str(pw["date"].max()), "models": {}}
    for name, label, frame in (("base", "y", pw), ("fn", "yn", None)):
        fr = frame if frame is not None else neutral(pw)
        sp = spec(label)
        wf, rcols = M.prepare(fr, sp.features)
        ci = int(wf["didx"].max())
        for h in H:
            tr = M.training_rows(wf, h, ci, sp)
            Xt, yt = M._xy(tr, rcols, h, label)
            m = M.AlphaGBM(sp, h, rcols).fit(Xt, yt, M.sample_weights(tr, ci, sp))
            m.trained_through, m.n_rows = out["trained_through"], int(len(yt))
            m.save(root(cfg) / "models" / name / f"{h}d")
        out["models"][name] = {"rows": int(len(yt))}
    (root(cfg) / "models" / "manifest.json").write_text(json.dumps(out, indent=1))
    return out


def load_models(cfg, name: str) -> dict[int, M.AlphaGBM]:
    return {h: M.AlphaGBM.load(root(cfg) / "models" / name / f"{h}d") for h in H}


def calibrator(cfg, name: str) -> L.Calibrator:
    p = root(cfg) / f"calibration_{name}.json"
    return L.Calibrator.load(p) if p.exists() else L.Calibrator()


def calibrate(cfg, name: str) -> L.Calibrator:
    led = L.load(ledger_path(cfg))
    led = led.filter(pl.col("mode").is_in([f"backtest_{name}", f"live_{name}"]))
    cal = L.Calibrator.fit(led, H, window_days=365 * 3)
    cal.save(root(cfg) / f"calibration_{name}.json")
    return cal


def score(cfg, pw: pl.DataFrame, days: int = 1) -> pl.DataFrame:
    """Score the last ``days`` dates with both models; record live rows in the India ledger; return the latest
    cross-section with calibrated expectations per horizon and the composites."""
    dates = sorted(pw["date"].unique().to_list())[-days:]
    out = None
    lp = ledger_path(cfg)
    for name in ("base", "fn"):
        models = load_models(cfg, name)
        sc = M.predict_dates(pw, models, dates).with_columns(model_id=pl.lit(f"india_{name}_" + json.loads((root(cfg) / "models" / "manifest.json").read_text())["trained_through"]))
        cal = calibrator(cfg, name)
        sc = cal.apply(sc) if cal.horizons else sc.with_columns(exp_ret=pl.lit(None, pl.Float32), q10=pl.lit(None, pl.Float32), q90=pl.lit(None, pl.Float32))
        rows = sc.join(pw.select("date", "ticker", entry_price=pl.col("adj_close").cast(pl.Float32)), on=["date", "ticker"], how="left").with_columns(mode=pl.lit(f"live_{name}"))
        L.upsert(lp, rows)
        w = cal.skill_weights(H) if cal.horizons else {h: 1 / len(H) for h in H}
        comp = L.composite_score(sc.select("date", "ticker", "horizon", "score"), w).rename({"composite": f"comp_{name}"})
        wide = sc.pivot(values=["score", "exp_ret", "q10", "q90"], index=["date", "ticker"], on="horizon")
        wide = wide.rename({c: f"{c}_{name}" for c in wide.columns if c not in ("date", "ticker")})
        part = comp.join(wide, on=["date", "ticker"], how="left")
        out = part if out is None else out.join(part, on=["date", "ticker"], how="full", coalesce=True)
    p = root(cfg) / "scores.parquet"
    allp = pl.concat([pl.read_parquet(p).filter(~pl.col("date").is_in(dates)), out], how="diagonal_relaxed") if p.exists() else out
    allp.sort(["date", "ticker"]).write_parquet(p, compression="zstd")
    return out.filter(pl.col("date") == dates[-1])


def live_model(cfg) -> str:
    h = json.loads(honest_path(cfg).read_text()) if honest_path(cfg).exists() else {}
    return h.get("live_model", "base")


def cross_section(cfg, pw: pl.DataFrame | None = None) -> tuple[pl.DataFrame, dict]:
    """Latest scored names with context: liquidity segment, industry and index membership, risk columns."""
    pw = pw if pw is not None else load_panel(cfg)
    sc = pl.read_parquet(root(cfg) / "scores.parquet")
    last = sc["date"].max()
    xs = sc.filter(pl.col("date") == last)
    ctx = pw.filter(pl.col("date") == last).select("ticker", "close", "liq_rank", "segment", "vol_63", "ret_21", "ret_252", "mom_12_1",
                                                   "deliv_5", "deliv_chg", "lock_up_21", "log_dv_21", "mkt_trend_200")
    xs = xs.join(ctx, on="ticker", how="left")
    up = store(cfg).universe_path
    if up.exists():
        xs = xs.join(pl.read_parquet(up).select("ticker", "name", "industry", nifty_segment="segment"), on="ticker", how="left")
    lm = live_model(cfg)
    trend = xs["mkt_trend_200"].drop_nulls()
    meta = {"as_of": str(last), "live_model": lm, "regime_on": market_regime_on(float(trend[0]) if len(trend) else None),
            "mkt_trend_200": float(trend[0]) if len(trend) else None, "names": xs.height}
    return xs.with_columns(composite=pl.col(f"comp_{lm}")), meta


def targets(xs: pl.DataFrame, meta: dict, universe: str = "large+mid", top_k: int = 20) -> pl.DataFrame:
    """Today's book on the live composite: the production rules, no sector cap, within the chosen universe."""
    cut = {"large": LARGE_CUT, "large+mid": MID_CUT, "all": TOP}[universe]
    u = xs.filter(pl.col("liq_rank") <= cut, pl.col("close") >= MIN_PRICE_INR).drop_nulls(["composite", "vol_63"]).sort("ticker")
    bk = BookConfig(top_k=top_k, min_price=0.0, min_dollar_volume=0.0, max_per_sector=1000)
    w = target_weights(u["composite"].to_numpy(), {"dvol": (u["vol_63"] / 252 ** 0.5).to_numpy()}, bk, regime_on=meta["regime_on"])
    key = (u["composite"].to_numpy() - u["composite"].mean()) / np.maximum((u["vol_63"] / 252 ** 0.5).to_numpy(), 1e-4) ** bk.vol_power
    return u.with_columns(target_weight=pl.Series(w), rank_key=pl.Series(key)).filter(pl.col("target_weight") > 0).sort("target_weight", descending=True)


# ── paper books (INR, marked on NSE sessions) ─────────────────────────────────

def books_dir() -> Path:
    d = Path(os.environ.get("TS_OPS", str(Path.home() / "trade-ops"))) / "portfolio" / "india"
    d.mkdir(parents=True, exist_ok=True)
    return d


BOOKS = {"in_top20": "top-20 India model book (large+mid, production rules)", "in_ew250": "equal-weight large+mid universe (control)",
         "in_nifty50": "Nifty 50 ETF (NIFTYBEES)",
         "in_mom30": "momentum-30 rule (30 names, equal weight, rebalanced every 126 sessions)",
         "in_blend": "50/50 model + momentum blend, top-20 production rules (post hoc: on trial)",
         "in_long": "LONG-TERM track (RESEARCH_INDIA §7)", "in_short": "SHORT-TERM track (§7)", "in_mixed": "MIXED track (§7)"}
REBALANCE_EVERY = {"in_mom30": 126}             # other books: the first session of each month
TRACK_BOOKS = {"in_long": "long", "in_short": "short", "in_mixed": "mixed"}


def _load_book(name: str) -> dict:
    p = books_dir() / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else {"name": name, "created": None, "cash": 1_000_000.0, "holdings": {}, "equity_log": [], "trades": []}


def _save_book(b: dict) -> None:
    (books_dir() / f"{b['name']}.json").write_text(json.dumps(b, indent=1, default=str))


def today_scores(xs: pl.DataFrame, pw_last: pl.DataFrame) -> pl.DataFrame:
    """Today's momentum-30 score and the 50/50 blend score next to the live composite."""
    mo = mom30(pw_last).select("ticker", mom30="score")
    j = xs.join(mo, on="ticker", how="left")
    z = lambda c: (pl.col(c) - pl.col(c).mean()) / (pl.col(c).std() + 1e-9)
    return j.with_columns(blend=0.5 * z("composite") + 0.5 * z("mom30").fill_null(pl.col("mom30").min()))


def run_books(cfg, xs: pl.DataFrame, meta: dict, prices: pl.DataFrame, pw_last: pl.DataFrame | None = None) -> list[str]:
    """Seed / rebalance / mark the India books. Monthly books trade on the first session of a month (partial trading
    0.35 after seeding for the model books); in_mom30 trades every 126 sessions. Prices are the NSE archive's."""
    last = prices["date"].max()
    p = dict(prices.filter(pl.col("date") == last).select("ticker", "adj_close").iter_rows())
    sx = today_scores(xs, pw_last) if pw_last is not None else xs.with_columns(mom30=pl.lit(None, pl.Float64), blend=pl.col("composite"))
    top30 = sx.filter(pl.col("liq_rank") <= 200).drop_nulls("mom30").sort("mom30", descending=True).head(30)["ticker"].to_list()
    tg = {"in_top20": {r["ticker"]: r["target_weight"] for r in targets(xs, meta).iter_rows(named=True)},
          "in_ew250": {t: 1 / k for k in [xs.filter(pl.col("liq_rank") <= MID_CUT).height] for t in xs.filter(pl.col("liq_rank") <= MID_CUT)["ticker"].to_list()},
          "in_nifty50": {"NIFTYBEES.NS": 1.0},
          "in_mom30": {t: 1 / len(top30) for t in top30} if top30 else {},
          "in_blend": {r["ticker"]: r["target_weight"] for r in targets(sx.with_columns(composite=pl.col("blend")), meta).iter_rows(named=True)}}
    lt = live_tracks(cfg)
    every = dict(REBALANCE_EVERY)
    for book, track in TRACK_BOOKS.items():
        code = lt.get(track)
        tt = track_targets(cfg, code, pw_last, xs, meta) if pw_last is not None else None
        tg[book] = dict(tt.select("ticker", "target_weight").iter_rows()) if tt is not None and tt.height else {}
        if code:
            every[book] = {"S": 5, "L": 126 if code != "L5" else 63}.get(code[0])
            if every[book] is None:
                every.pop(book)
        BOOKS[book] = f"{track.upper()} track: {code} {CANDIDATES[code][1]}" if code else f"{track.upper()} track: cash (no candidate qualified)"
    lines = []
    for name in BOOKS:
        b = _load_book(name)
        eq = b["cash"] + sum(q * p.get(t, b.get("last_px", {}).get(t, 0.0)) for t, q in b["holdings"].items())
        if name in every:
            last_trade = b["trades"][-1]["date"] if b["trades"] else None
            month_start = last_trade is None or sum(1 for e in b["equity_log"] if e["date"] > last_trade) >= every[name]
        else:
            month_start = not b["equity_log"] or b["equity_log"][-1]["date"][:7] != str(last)[:7]
        if (b["created"] is None or month_start) and tg[name]:
            cur = {t: q * p.get(t, 0.0) / eq for t, q in b["holdings"].items()} if eq > 0 else {}
            names = sorted(set(cur) | set(tg[name]))
            cw = np.array([cur.get(t, 0.0) for t in names])
            tw = np.array([tg[name].get(t, 0.0) for t in names])
            nw = tw if (b["created"] is None or name not in ("in_top20", "in_blend") and not (name == "in_mixed" and lt.get("mixed") in ("M1", "M2"))) \
                else partial_rebalance(cw, tw, BookConfig())
            tv = float(np.abs(nw - cw).sum())
            eq -= eq * tv * COST_BPS / 1e4
            b["holdings"] = {t: float(nw[i] * eq / p[t]) for i, t in enumerate(names) if nw[i] > 1e-6 and p.get(t)}
            b["cash"] = float(eq - sum(q * p[t] for t, q in b["holdings"].items()))
            b["trades"].append({"date": str(last), "turnover": round(tv, 3), "names": len(b["holdings"])})
            b["created"] = b["created"] or str(last)
        b["last_px"] = {t: p.get(t, b.get("last_px", {}).get(t, 0.0)) for t in b["holdings"]}
        eq = b["cash"] + sum(q * b["last_px"][t] for t, q in b["holdings"].items())
        if b["equity_log"] and b["equity_log"][-1]["date"] == str(last):
            b["equity_log"][-1]["equity"] = round(eq, 2)
        else:
            b["equity_log"].append({"date": str(last), "equity": round(eq, 2)})
        _save_book(b)
        e0 = b["equity_log"][0]["equity"]
        lines.append(f"{name:<11} ₹{eq:>12,.0f}  {eq / e0 - 1:+6.1%} since {b['created']}  ({len(b['holdings'])} names) — {BOOKS[name]}")
    lines.append(_combo(last))
    return lines


def _combo(last) -> str:
    """in_combo: equal thirds of the three track books, drifting with them, reset to thirds each month."""
    c = _load_book("in_combo")
    eqs = {}
    for book in TRACK_BOOKS:
        lg = _load_book(book)["equity_log"]
        if lg:
            eqs[book] = lg[-1]["equity"]
    if len(eqs) < len(TRACK_BOOKS):
        return "in_combo    waiting for all three track books"
    st = c.get("state")
    if st is None:
        c.update(created=str(last), state={"w": {k: 1 / 3 for k in eqs}, "ref": eqs, "equity": 1_000_000.0})
        st = c["state"]
    else:
        g = {k: eqs[k] / st["ref"][k] - 1 for k in eqs}
        r = sum(st["w"][k] * g[k] for k in eqs)
        st["equity"] *= 1 + r
        st["w"] = {k: st["w"][k] * (1 + g[k]) / (1 + r) for k in eqs}
        if c["equity_log"] and c["equity_log"][-1]["date"][:7] != str(last)[:7]:
            st["w"] = {k: 1 / 3 for k in eqs}
        st["ref"] = eqs
    if c["equity_log"] and c["equity_log"][-1]["date"] == str(last):
        c["equity_log"][-1]["equity"] = round(st["equity"], 2)
    else:
        c["equity_log"].append({"date": str(last), "equity": round(st["equity"], 2)})
    _save_book(c)
    e0 = c["equity_log"][0]["equity"]
    return f"in_combo    ₹{st['equity']:>12,.0f}  {st['equity'] / e0 - 1:+6.1%} since {c['created']}  — equal thirds of the three tracks, reset monthly"


def daily(cfg, retrain: bool = False, progress=print) -> dict:
    """The daily India job: new NSE sessions → prices → panel → (weekly) refit → score → book → paper books."""
    st = store(cfg)
    s = st.fetch(date.today() - timedelta(days=10), progress=progress)
    if s["fetched"] or not st.bhav_path.exists():
        st.build_bhav()
        st.build_prices()
    pw = build_panel(cfg)
    man = root(cfg) / "models" / "manifest.json"
    if retrain or not man.exists():
        train(cfg, pw)
        for name in ("base", "fn"):
            calibrate(cfg, name)
    xs = score(cfg, pw)
    xs, meta = cross_section(cfg, pw)
    lines = run_books(cfg, xs, meta, load_prices(cfg), pw.filter(pl.col("date") == pw["date"].max()))
    return {"as_of": meta["as_of"], "fetched": s["fetched"], "names": meta["names"], "books": lines, "meta": meta}
