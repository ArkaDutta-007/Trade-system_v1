"""One view per market (US, India): today's scored universe, models, calibration, book and evidence, cached and
rebuilt when the files behind them change. Everything the API returns comes from here.

US  — production model (survivor-trained, the one on the picks card) with its calibrated expectations and book;
      challenger (point-in-time) scores and the factor-neutral score as second opinions; recent news headlines,
      the local model's screen verdict and the earnings-guidance reading where they exist.
IN  — the India engine (alpha/india.py): point-in-time model, calibrated expectations, large+mid book, delivery
      and price-band context, Nifty segment and industry for today's names.
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl

from ..alpha import explain as X
from ..alpha import model as M
from ..config import get_config

CFG_PATH = "configs/default.yaml"
MARKETS = {"us": "United States (NYSE/Nasdaq)", "in": "India (NSE)"}


def _mtimes(paths: list[Path]) -> tuple:
    return tuple(p.stat().st_mtime if p.exists() else 0.0 for p in paths)


@dataclass
class View:
    market: str
    as_of: date
    xs: pl.DataFrame                 # one row per ticker: composite, rank, percentile, exp_ret_h/q10_h/q90_h, context
    feats: list[str]                 # model input names (raw columns) in model order
    X: np.ndarray                    # (n, F) model inputs (cross-sectional ranks) aligned with xs rows
    raw: pl.DataFrame                # raw feature values aligned with xs rows
    models: dict
    weights: dict
    sd: dict
    book: pl.DataFrame               # today's targets: ticker, target_weight (+ partial-traded weight for US)
    meta: dict
    evidence: dict
    model_name: str
    currency: str
    extras: dict = field(default_factory=dict)
    effects: np.ndarray | None = None
    row: dict = field(default_factory=dict)
    term: pl.DataFrame | None = None     # forecast/live.py: one row per (ticker, horizon), 1 session → 2 years
    term_meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.row = {t: i for i, t in enumerate(self.xs["ticker"].to_list())}
        self.effects, _ = X.composite_effects(self.models, self.X, self.weights, self.sd)

    # ── per ticker ──
    def resolve(self, ticker: str) -> str | None:
        t = ticker.strip().upper()
        if self.market == "in" and not t.endswith(".NS"):
            t = t + ".NS"
        return t if t in self.row else None

    def forecast(self, ticker: str, k: int = 5) -> dict:
        t = self.resolve(ticker)
        if t is None:
            raise KeyError(ticker)
        i = self.row[t]
        r = self.xs.row(i, named=True)
        raw = self.raw.row(i, named=True)
        pct = {f: float(self.X[i, j]) if np.isfinite(self.X[i, j]) else None for j, f in enumerate(self.feats)}
        hz = {}
        for h in self.weights:
            e = r.get(f"exp_ret_{h}")
            hz[str(h)] = {"exp_ret": None if e is None else float(e), "q10": _f(r.get(f"q10_{h}")), "q90": _f(r.get(f"q90_{h}")),
                          "score_percentile": _f(r.get(f"pct_{h}")), "weight": round(float(self.weights[h]), 3)}
        bk = self.book.filter(pl.col("ticker") == t)
        in_book = bk.height > 0
        book = {"in_book": in_book, "weight": float(bk["target_weight"][0]) if in_book else 0.0,
                "risk_adjusted_rank": _i(r.get("risk_rank")),
                "rule": "the book holds the top names by score ÷ volatility^0.5 that pass the price, liquidity and volatility gates; "
                        "½ equal weight + ½ inverse volatility, 8% cap, half gross below the market's 200-day trend",
                "book_size": self.book.height, "regime": "risk-on" if self.meta.get("regime_on", True) else "risk-off (market below its 200-day trend: half gross)"}
        if not in_book:
            book["why_not"] = self._why_not(r)
        tracks = {tr: {"code": d["code"], "weight": float(d["weights"][t])} for tr, d in self.extras.get("tracks", {}).items() if t in d["weights"]}
        out = {"ticker": t, "market": self.market, "as_of": str(self.as_of), "model": self.model_name,
               "name": r.get("name"), "sector": r.get("industry") or r.get("sector"), "segment": r.get("segment"),
               "price": _f(r.get("price")), "currency": self.currency,
               "forecast": {"composite": float(r["composite"]), "rank": int(r["rank"]), "universe_size": self.xs.height,
                            "percentile": float(r["percentile"]), "horizons": hz},
               "drivers": X.drivers(self.effects[i], self.feats, raw, pct, k, self.currency),
               "risk": {"vol_annual": _f(raw.get("vol_63")), "beta": _f(raw.get("beta_63")), "from_52w_high": _f(raw.get("dist_52w_high")),
                        "max_daily_loss_1m": _f(raw.get("min_ret_21")), "liquidity": X.fmt("log_dv_21", raw.get("log_dv_21"), self.currency),
                        "liquidity_rank": _i(r.get("liq_rank"))},
               "book": book, "second_opinions": self.extras.get("opinions", lambda t: {})(t),
               "context": self.extras.get("context", lambda t: {})(t), "evidence": self.evidence}
        if "tracks" in self.extras:
            out["tracks_holding"] = tracks
        ts = self.term_structure(t)
        if ts:
            out["term_structure"] = ts
        out["summary"] = X.summary(out, self.currency)
        out["caveats"] = self.evidence.get("caveats", [])
        return out

    def term_structure(self, t: str) -> dict | None:
        """Expected return and calibrated ranges for 1 day … 2 years (total simple returns), with each horizon's
        development-window record. Horizons without a stock-specific view give every name the same expected
        simple return; their ranges are still stock-specific."""
        if self.term is None:
            return None
        rows = self.term.filter(pl.col("ticker") == t).sort("h")
        if rows.height == 0:
            return None
        hz = self.term_meta.get("horizons", {})
        n = self.term.group_by("h").agg(pl.len()).to_dict(as_series=False)
        size = dict(zip(n["h"], n["len"]))
        out = []
        for r in rows.iter_rows(named=True):
            ev = hz.get(str(r["h"]), {})
            view = bool(ev.get("stock_specific_view"))
            out.append({"horizon": r["label"], "sessions": int(r["h"]), "expected": _f(r["exp_simple"]), "median": _f(r["q50_simple"]),
                        "range50": [_f(r["q25_simple"]), _f(r["q75_simple"])], "range80": [_f(r["q10_simple"]), _f(r["q90_simple"])],
                        "range90": [_f(r["q05_simple"]), _f(r["q95_simple"])], "volatility": _f(r["sig"]),
                        "stock_specific_view": view, "relative_to_market": _f(r["alpha"]) if view else None,
                        "rank": int(r["ir_rank"]) if view else None, "of": size.get(r["h"]),
                        "evidence": {k: ev.get(k) for k in ("dev_r2_xs", "dev_rank_ic", "dev_cov80", "variant")}})
        return {"as_of": self.term_meta.get("as_of"), "units": "total simple return over the horizon, risk-free included",
                "horizons": out,
                "note": "ranges are calibrated on 2014–2024 (an 80% range held the outcome ~80% of the time in every volatility "
                        "decile); a horizon without a stock-specific view forecasts the market drift for every name"}

    def horizon_picks(self, h: int, top: int = 20, k: int = 5) -> dict:
        """Top names for one horizon by expected return relative to the market ÷ forecast volatility."""
        if self.term is None:
            raise LookupError("no term-structure forecasts built yet (forecast/live.py)")
        ev = self.term_meta.get("horizons", {}).get(str(h), {})
        if not ev.get("stock_specific_view"):
            return {"horizon": h, "stock_specific_view": False, "picks": [], "evidence": ev,
                    "note": "no stock-specific view at this horizon: nothing tested beat a market-drift forecast on 2014–2024, "
                            "so names are not ranked (ranges are still available per ticker)"}
        rows = self.term.filter((pl.col("h") == h) & pl.col("ticker").is_in(list(self.row))).sort("ir_rank").head(top)
        picks = []
        for r in rows.iter_rows(named=True):
            rec = self.forecast(r["ticker"], k)
            rec["horizon_pick"] = {"horizon": r["label"], "rank": int(r["ir_rank"]), "relative_to_market": _f(r["alpha"]),
                                   "expected": _f(r["exp_simple"]), "range80": [_f(r["q10_simple"]), _f(r["q90_simple"])]}
            picks.append(rec)
        return {"horizon": h, "stock_specific_view": True, "evidence": ev, "picks": picks}

    def _why_not(self, r: dict) -> str:
        if r.get("rank", 10 ** 9) > 3 * max(self.book.height, 1):
            return f"ranked {r['rank']} — only the top of the risk-adjusted ranking is held"
        if self.market == "in" and (r.get("liq_rank") or 999) > 250:
            return "outside the large+mid universe the India book holds (liquidity rank > 250)"
        return "near the top, but another name ranked higher once ranks are divided by volatility, or it failed a gate (price, liquidity, volatility)"

    def picks(self, top: int = 20, k: int = 5, track: str | None = None) -> list[dict]:
        if track is None:
            b = self.book.sort("target_weight", descending=True).head(top)
            return [self.forecast(t, k) for t in b["ticker"].to_list()]
        d = self.extras.get("tracks", {})[track]          # KeyError → unknown track
        out = []
        for i, (t, w) in enumerate(sorted(d["weights"].items(), key=lambda x: -x[1])[:top], 1):
            if self.resolve(t) is None:
                continue
            rec = self.forecast(t, k)
            rec["track"] = {"track": track, "code": d["code"], "strategy": d["strategy"], "weight": w, "rank_in_track": i,
                            "rule": d["rule"], "holding_period": d["holding_period"]}
            lab = d.get("label") or (f"{track.upper()}-TERM" if track != "mixed" else "MIXED")
            rec["summary"] = f"{lab} track ({d['code']}): #{i} at {w:.1%} of the sleeve. " + rec["summary"]
            out.append(rec)
        return out

    def tracks(self) -> dict:
        return {tr: {k: v for k, v in d.items() if k != "weights"} | {"holdings": [{"ticker": t, "weight": w} for t, w in
                sorted(d["weights"].items(), key=lambda x: -x[1])]} for tr, d in self.extras.get("tracks", {}).items()}

    def search(self, q: str, limit: int = 20) -> list[dict]:
        q = q.strip().upper()
        cols = [c for c in ("ticker", "name", "segment", "percentile") if c in self.xs.columns]
        f = self.xs.filter(pl.col("ticker").str.contains(q, literal=True) | (pl.col("name").str.to_uppercase().str.contains(q, literal=True) if "name" in self.xs.columns else pl.lit(False)))
        return f.select(cols).head(limit).to_dicts()


def _f(v):
    return None if v is None or (isinstance(v, float) and not np.isfinite(v)) else float(v)


def _i(v):
    return None if v is None else int(v)


def _rank_cols(xs: pl.DataFrame, horizons) -> pl.DataFrame:
    xs = xs.with_columns(rank=pl.col("composite").rank("ordinal", descending=True).cast(pl.Int32),
                         percentile=100 * (pl.col("composite").rank("average") - 0.5) / pl.col("composite").count())
    vol = pl.col("vol") if "vol" in xs.columns else pl.col("vol_63")
    key = (pl.col("composite") - pl.col("composite").mean()) / (vol / 252 ** 0.5).clip(1e-4).pow(0.5)
    xs = xs.with_columns(risk_rank=key.rank("ordinal", descending=True).cast(pl.Int32))
    for h in horizons:
        c = f"score_{h}"
        if c in xs.columns:
            xs = xs.with_columns((100 * (pl.col(c).rank("average") - 0.5) / pl.col(c).count()).alias(f"pct_{h}"))
    return xs.sort("rank")


def _inputs(slice_: pl.DataFrame, models: dict) -> tuple[list[str], np.ndarray, pl.DataFrame, dict, pl.DataFrame]:
    """Model inputs for one date (ranks within that date, as in training), raw values, per-horizon scores and sd."""
    m0 = next(iter(models.values()))
    feats = [f.removesuffix(M.RANK_SUFFIX) for f in m0.feature_names]
    fr, rcols = M.prepare(slice_, feats)
    Xm = fr.select(m0.feature_names).to_numpy().astype(np.float32)
    raw = fr.select([pl.col(f) if f in fr.columns else pl.lit(None).alias(f) for f in feats])
    scores = {h: np.asarray(m.predict(Xm), dtype=np.float64) for h, m in models.items()}
    sd = {int(h): float(np.std(s)) for h, s in scores.items()}
    sc = pl.DataFrame({"ticker": fr["ticker"], **{f"score_{h}": s for h, s in scores.items()}})
    return feats, Xm, raw.with_columns(ticker=fr["ticker"]), sd, sc


def _honest_us(cfg) -> dict:
    p = cfg.path("reports") / "alpha" / "honest_latest.json"
    h = json.loads(p.read_text()) if p.exists() else {}
    pt, spy, td = h.get("production_top20", {}), h.get("spy", {}), h.get("production_top_decile_21d", {})
    txt = None
    if pt:
        txt = (f"Evidence: on the honest test with failed stocks included ({h['window'][0]} → {h['window'][1]}) the production top-20 book made "
               f"{pt.get('cagr', 0):+.1%}/yr against SPY's {spy.get('cagr', 0):+.1%}; its top-decile picks beat the average stock by "
               f"{td.get('all', 0):+.2%} per 21 days. Treat the expectations as optimistic.")
    return {"text": txt, "honest_test": {k: h.get(k) for k in ("window", "production_top20", "challenger_top20", "challenger_top20_fn", "index_minus", "control", "spy", "production_top_decile_21d")},
            "caveats": ["Expected returns are calibrated on a survivor-only backtest and are likely too high.",
                        "Paper research system: not investment advice, never places trades."]}


def _honest_in(cfg) -> dict:
    from ..alpha import india as I
    p = I.honest_path(cfg)
    h = json.loads(p.read_text()) if p.exists() else {}
    lm = h.get("live_model", "base")
    b = h.get("books", {})
    book, n500 = b.get(f"{lm} · large+mid", {}), b.get("index: Nifty 500", {})
    ic = h.get("ic", {}).get(lm, {})
    txt = None
    if book:
        txt = (f"Evidence: on the honest test with failed stocks included ({h['window'][0]} → {h['window'][1]}) this model's large+mid top-20 book made "
               f"{book.get('cagr', 0):+.1%}/yr against the Nifty 500's {n500.get('cagr', 0):+.1%}; its top-decile picks beat the average stock by "
               f"{(ic.get('top_decile_21d') or 0):+.2%} per 21 days (rank IC {ic.get('ic21', 0):+.3f}).")
        m30 = b.get("momentum-30 style · large+mid", {})
        ex = (h.get("excess_vs_nifty500") or {}).get("momentum-30 style · large+mid", {})
        if m30 and m30.get("cagr", -9) > book.get("cagr", 9):            # pre-registered (RESEARCH_INDIA §3): say so when momentum wins
            txt += (f" A plain momentum rule (Nifty200 Momentum 30 style) did better: {m30['cagr']:+.1%}/yr, beating the Nifty 500 by "
                    f"{ex.get('excess', 0):+.1%}/yr (95% interval {ex.get('lo', 0):+.1%} to {ex.get('hi', 0):+.1%}), at twice the drawdown "
                    f"({m30.get('maxdd', 0):+.0%} vs the model book's {book.get('maxdd', 0):+.0%}).")
    return {"text": txt, "honest_test": {"window": h.get("window"), "live_model": lm, "book_large_mid": book, "nifty500": n500,
                                         "momentum30": b.get("momentum-30 style · large+mid"), "ic": ic},
            "caveats": ["Returns are price returns (dividends not included), as is the Nifty 500 benchmark used.",
                        "Paper research system: not investment advice, never places trades."]}


class Registry:
    """Builds and caches the views; rebuilds a market when any of its source files changed."""

    def __init__(self, cfg_path: str = CFG_PATH):
        self.cfg = get_config(cfg_path)
        self._views: dict[str, tuple[tuple, View]] = {}
        self._lock = threading.Lock()

    def sources(self, market: str) -> list[Path]:
        c = self.cfg
        if market == "us":
            from ..alpha.model import models_dir
            from ..alpha.panel import panel_path
            return [panel_path(c), models_dir(c) / "manifest.json", models_dir(c) / "calibration.json",
                    c.path("data_bronze").parent / "ledger" / "alpha_forecasts.parquet", c.path("data_gold") / "challenger" / "scores.parquet",
                    *_term_paths(market)]
        from ..alpha import india as I
        return [I.root(c) / "scores.parquet", I.root(c) / "panel.parquet", I.root(c) / "models" / "manifest.json", I.honest_path(c),
                *_term_paths(market)]

    def get(self, market: str) -> View:
        if market not in MARKETS:
            raise KeyError(market)
        key = _mtimes(self.sources(market))
        with self._lock:
            hit = self._views.get(market)
            if hit and hit[0] == key:
                return hit[1]
            v = self._build_us() if market == "us" else self._build_in()
            try:
                from ..forecast import live as FL
                got = FL.load(market)
                if got is not None:
                    v.term, v.term_meta = got
            except Exception:  # noqa: BLE001  (the term structure is optional; the rest of the view stands)
                pass
            self._views[market] = (key, v)
            return v

    # ── US ──
    def _build_us(self) -> View:
        from ..alpha import live
        from ..alpha.model import load_production, models_dir
        from ..alpha.panel import panel_path
        cfg = self.cfg
        last = pl.scan_parquet(panel_path(cfg)).select(pl.col("date").max()).collect().item()
        sl = pl.scan_parquet(panel_path(cfg)).filter(pl.col("date") == last).collect()
        models = load_production(models_dir(cfg))
        xs, meta = live.latest_cross_section(cfg, panel=sl)
        feats, Xm, raw, sd, sc = _inputs(sl, models)
        xs = xs.join(sc, on="ticker", how="left")
        xs = _rank_cols(xs, models)
        order = {t: i for i, t in enumerate(raw["ticker"].to_list())}
        idx = [order[t] for t in xs["ticker"].to_list()]
        books = Path.home() / "trade-ops" / "portfolio" / "books" / "alpha_v2.json"
        prev = None
        try:
            b = json.loads(books.read_text())
            px = dict(sl.select("ticker", "adj_close").iter_rows())
            eq = b["cash"] + sum(q * px.get(t, 0.0) for t, q in b["holdings"].items())
            prev = {t: q * px.get(t, 0.0) / eq for t, q in b["holdings"].items()} if eq > 0 else None
        except Exception:  # noqa: BLE001
            pass
        book, _ = live.latest_targets(cfg, 20, prev=prev, panel=sl)
        book = book.filter(pl.col("target_weight") > 0).select("ticker", "target_weight")
        xs = xs.rename({"price": "price"}) if "price" in xs.columns else xs
        weights = {int(h): float(w) for h, w in meta["weights"].items()}
        ext = _us_extras(cfg)
        from ..alpha import us_tracks as UT
        ext["tracks"] = UT.load().get("tracks", {})   # large/mid × short/mid/long/mixed research tracks (RESEARCH_US_ENGINE §9)
        return View("us", last, xs, feats, Xm[idx], raw[idx], models, weights, sd, book,
                    {"regime_on": meta.get("regime_on", True), "mkt_trend_200": meta.get("mkt_trend_200"), "source": meta.get("source")},
                    _honest_us(cfg), "production model (survivor-trained)", "$", ext)

    # ── India ──
    def _build_in(self) -> View:
        from ..alpha import india as I
        cfg = self.cfg
        pw_last = pl.scan_parquet(I.root(cfg) / "panel.parquet").select(pl.col("date").max()).collect().item()
        sl = pl.scan_parquet(I.root(cfg) / "panel.parquet").filter(pl.col("date") == pw_last).collect()
        xs, meta = I.cross_section(cfg, sl)
        lm = meta["live_model"]
        tracks = _tracks_in(cfg, sl, xs, meta)
        models = I.load_models(cfg, lm)
        cal = I.calibrator(cfg, lm)
        weights = cal.skill_weights(I.H) if cal.horizons else {h: 1 / len(I.H) for h in I.H}
        feats, Xm, raw, sd, _ = _inputs(sl, models)
        ren = {f"{c}_{h}_{lm}": f"{c}_{h}" for c in ("exp_ret", "q10", "q90", "score") for h in I.H}
        xs = xs.rename({k: v for k, v in ren.items() if k in xs.columns}).with_columns(price=pl.col("close"))
        xs = _rank_cols(xs, I.H)
        order = {t: i for i, t in enumerate(raw["ticker"].to_list())}
        xs = xs.filter(pl.col("ticker").is_in(list(order)))
        idx = [order[t] for t in xs["ticker"].to_list()]
        book = I.targets(xs, meta).select("ticker", "target_weight")
        other = "fn" if lm == "base" else "base"
        mo = I.mom30(sl).sort("score", descending=True).with_columns(mrank=pl.int_range(1, pl.len() + 1))
        mrank = dict(mo.select("ticker", "mrank").iter_rows())

        def opinions(t):
            o = {}
            r = xs.filter(pl.col("ticker") == t)
            if r.height and f"comp_{other}" in xs.columns and r[f"comp_{other}"][0] is not None:
                v = r[f"comp_{other}"][0]
                o[f"{'factor-neutral' if other == 'fn' else 'base'} model percentile"] = float((xs[f"comp_{other}"] < v).mean() * 100)
            k = mrank.get(t)
            o["momentum-30 rule (the best-tested India strategy)"] = (f"rank {k} of {len(mrank)} among the 200 most traded — "
                                                                       + ("IN its 30-name list" if k <= 30 else "not in its 30-name list")) if k else "outside the 200 most traded: not eligible"
            return o

        def context(t):
            r = xs.filter(pl.col("ticker") == t)
            if r.height == 0:
                return {}
            r = r.row(0, named=True)
            return {"liquidity_segment_today": r.get("segment"), "nifty_index_today": r.get("nifty_segment"), "industry": r.get("industry"),
                    "delivery_share_5d": _f(r.get("deliv_5")), "delivery_vs_norm": _f(r.get("deliv_chg")),
                    "upper_band_locks_1m": _f(r.get("lock_up_21"))}

        return View("in", pw_last, xs, feats, Xm[idx], raw[idx], models, {int(h): float(w) for h, w in weights.items()}, sd, book,
                    meta, _honest_in(cfg), f"India point-in-time model ({lm})", "₹", {"opinions": opinions, "context": context, "tracks": tracks})


def _term_paths(market: str) -> list[Path]:
    from ..forecast.live import OUT
    return [OUT / f"term_{market}.parquet", OUT / f"term_{market}.json"]


def _tracks_in(cfg, sl: pl.DataFrame, xs: pl.DataFrame, meta: dict) -> dict:
    """The three parallel India tracks (RESEARCH_INDIA §7): today's holdings, the rule, and the honest evidence for each."""
    from ..alpha import india as I
    rp = cfg.path("reports") / "alpha" / "india_tracks.json"
    res = json.loads(rp.read_text()) if rp.exists() else {}
    rule_pick = res.get("chosen", {})
    out = {}
    for tr, code in I.live_tracks(cfg).items():
        b = I.track_targets(cfg, code, sl, xs, meta)
        c = res.get("candidates", {}).get(code, {}) if code else {}
        ev = None
        if c:
            f, s2 = c["full"], c["second_half"]
            ev = {"full": {k: f[k] for k in ("cagr", "sharpe", "maxdd")}, "turnover_per_year": c.get("turnover_per_year"),
                  "2019_on": {"cagr": s2["cagr"], "nifty500": s2["nifty500"], "excess": s2["vs_nifty500"]["excess"],
                              "ci90": [s2["vs_nifty500"]["lo"], s2["vs_nifty500"]["hi"]]},
                  "text": (f"{res.get('window', ['2011', ''])[0][:4]}–today, failed stocks included, 15 bps a side: {f['cagr']:+.1%}/yr, Sharpe {f['sharpe']:.2f}, "
                           f"worst drawdown {f['maxdd']:.0%}. Chosen on 2011–2018 only; since 2019 (out of sample for the choice) "
                           f"{s2['cagr']:+.1%}/yr vs the Nifty 500's {s2['nifty500']:+.1%}, excess {s2['vs_nifty500']['excess']:+.1%} "
                           f"(90% interval {s2['vs_nifty500']['lo']:+.1%} to {s2['vs_nifty500']['hi']:+.1%}"
                           + (": not distinguishable from zero)." if s2["vs_nifty500"]["lo"] < 0 < s2["vs_nifty500"]["hi"] else ")."))}
        out[tr] = {"code": code, "strategy": I.CANDIDATES[code][1] if code else "cash — no candidate passed the gate",
                   "rule": I.TRACK_RULE.get(code, "holds cash"), "holding_period": I.track_hold(code),
                   "chosen_by": "pre-registered rule (RESEARCH_INDIA §7)" if rule_pick.get(tr) == code else "Arka's override",
                   "why": res.get("why", {}).get(tr), "evidence": ev,
                   "weights": dict(b.select("ticker", "target_weight").iter_rows()) if b.height else {}}
    if "combined" in res:
        cb = res["combined"]
        out_c = {"sleeves": cb["sleeves"], "cagr": cb["full"]["cagr"], "sharpe": cb["full"]["sharpe"], "maxdd": cb["full"]["maxdd"],
                 "2019_on_cagr": cb["second_half"]["cagr"], "correlation": cb["correlation"]}
        for d in out.values():
            d["combined"] = out_c
    return out


def _us_extras(cfg) -> dict:
    """Second opinions and context for US names (challenger scores, local-model screen, guidance, headlines)."""
    ch = cfg.path("data_gold") / "challenger" / "scores.parquet"
    chs = None
    if ch.exists():
        s = pl.read_parquet(ch)
        s = s.filter(pl.col("date") == s["date"].max())
        chs = s.with_columns(*[(100 * (pl.col(c).rank("average") - 0.5) / pl.col(c).count()).alias(f"p_{c}") for c in ("comp", "comp_fn") if c in s.columns])
    tev = cfg.path("data_bronze").parent / "ledger" / "tev1_judgments.parquet"
    tv = pl.read_parquet(tev).filter(pl.col("kind") == "screen") if tev.exists() else None
    gpath = cfg.path("data_silver") / "guidance" / "readings.jsonl"
    guid = {}
    if gpath.exists():
        for line in gpath.open():
            try:
                j = json.loads(line)
            except ValueError:
                continue
            if j["fdate"] >= guid.get(j["ticker"], {}).get("fdate", ""):
                guid[j["ticker"]] = j
    news_p = cfg.path("data_bronze") / "massive" / "news.parquet"

    def opinions(t):
        o = {}
        if chs is not None:
            r = chs.filter(pl.col("ticker") == t)
            if r.height:
                o["challenger percentile (point-in-time model)"] = _f(r["p_comp"][0]) if "p_comp" in r.columns else None
                o["factor-neutral percentile"] = _f(r["p_comp_fn"][0]) if "p_comp_fn" in r.columns else None
        if tv is not None:
            r = tv.filter(pl.col("subject") == t).sort("asof")
            if r.height:
                x = r.row(-1, named=True)
                o["local language model screen"] = {"as_of": str(x["asof"]), "verdict": x["verdict"] or "no news"}
        g = guid.get(t)
        if g:
            o["last earnings release (LLM reading, name hidden)"] = {"filed": g["fdate"], "guidance": g["guidance"], "results": g["results"]}
        return o

    def context(t):
        if not news_p.exists():
            return {}
        since = datetime.now(timezone.utc) - timedelta(days=7)
        n = (pl.scan_parquet(news_p).filter(pl.col("ticker") == t, pl.col("published_utc") >= since)
               .select("published_utc", "title", "publisher").sort("published_utc", descending=True).head(5).collect())
        return {"headlines_7d": [{"time": str(r[0])[:16], "title": r[1]} for r in n.iter_rows()]}

    return {"opinions": opinions, "context": context}
