"""HTTP API for forecasts, reasoned picks and simulations — US and India, callable from any device.

Run: ``ts api serve`` (HTTPS with the self-signed certificate made by ``ts api init``). Every route except
``/v1/health`` needs ``Authorization: Bearer <token>`` (token in ~/trade-ops/private/api_token, never logged).
Interactive docs: ``/docs``. Read-only research service: it never places or changes trades.

  GET  /v1/health                         liveness (no token)
  GET  /v1/markets                        markets, data dates, model names
  GET  /v1/status/{market}                freshness, honest-test summary, book size, regime
  GET  /v1/picks/{market}?top=&k=         today's book with full reasoning per pick
  GET  /v1/forecast/{market}/{ticker}     per-ticker forecast with reasoning (any name in the model's universe)
       ?narrative=true                    + a short written explanation by a language model, from that record only
       ?live=true                         + a delayed live quote and the move since the close the forecast used
  GET  /v1/search/{market}?q=             find tickers / company names
  POST /v1/simulate/portfolio             Monte Carlo of a portfolio (or today's picks) over a horizon
  POST /v1/simulate/backtest              replay the book rules on the honest walk-forward scores
"""
from __future__ import annotations

import hmac
import json
import os
import threading
import time
from datetime import date
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from ..alpha import sim
from .markets import MARKETS, Registry

TOKEN_PATH = Path(os.environ.get("TS_API_TOKEN_FILE", str(Path.home() / "trade-ops" / "private" / "api_token")))
_heavy = threading.Semaphore(2)               # at most two simulations at a time
_bearer = HTTPBearer(auto_error=False)


# The public site (GitHub Pages) and local development pages may call the API from a browser.
ORIGINS = ["https://trade.duttaarka.com", "http://localhost:8080", "http://127.0.0.1:8080"]
LIMITS = {"default": 120, "heavy": 12}       # requests per minute per client
_hits: dict[tuple[str, str], list[float]] = {}
_fails: dict[str, list[float]] = {}
_rl_lock = threading.Lock()


def _token() -> str:
    return TOKEN_PATH.read_text().strip() if TOKEN_PATH.exists() else ""


def client_ip(request: Request) -> str:
    """The caller's address. Behind the Cloudflare tunnel every request arrives from localhost, so the edge's
    CF-Connecting-IP header is the real client; it is trusted only on those local connections."""
    peer = request.client.host if request.client else "?"
    if peer in ("127.0.0.1", "::1"):
        return request.headers.get("cf-connecting-ip") or peer
    return peer


def _window(store: dict, key, limit: int, now: float, span: float = 60.0) -> bool:
    q = [t for t in store.get(key, []) if now - t < span]
    ok = len(q) < limit
    if ok:
        q.append(now)
    store[key] = q
    return ok


def auth(request: Request, cred: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> None:
    ip, now = client_ip(request), time.time()
    with _rl_lock:
        if len([t for t in _fails.get(ip, []) if now - t < 600]) >= 20:       # 20 wrong tokens in 10 min → locked out
            raise HTTPException(429, "too many failed attempts; try again later")
    tok = _token()
    if not tok or cred is None or not hmac.compare_digest(cred.credentials.encode(), tok.encode()):
        with _rl_lock:
            _fails.setdefault(ip, []).append(now)
        raise HTTPException(401, "missing or wrong token")
    kind = "heavy" if (request.url.path.startswith("/v1/simulate") or request.query_params.get("narrative") in ("true", "1")) else "default"
    with _rl_lock:
        if not _window(_hits, (ip, kind), LIMITS[kind], now):
            raise HTTPException(429, f"rate limit: {LIMITS[kind]} {kind} requests per minute")


app = FastAPI(title="Trade-system research API", version="1.1",
              description="Forecasts, reasoned picks and simulations for US and Indian stocks. Paper research only — not advice, no trading.")
app.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_methods=["GET", "POST"], allow_headers=["Authorization", "Content-Type"],
                   max_age=3600)
REG: Registry | None = None


def reg() -> Registry:
    global REG
    if REG is None:
        REG = Registry()
    return REG


def view(market: str):
    if market not in MARKETS:
        raise HTTPException(404, f"unknown market '{market}' — use one of {list(MARKETS)}")
    try:
        return reg().get(market)
    except FileNotFoundError as e:
        raise HTTPException(503, f"{market} data not ready: {e}") from e


@app.exception_handler(Exception)
async def _err(request: Request, exc: Exception):
    return JSONResponse(status_code=500, content={"error": type(exc).__name__, "detail": str(exc)[:300]})


@app.get("/v1/health")
def health():
    return {"ok": True, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}


@app.get("/v1/markets", dependencies=[Depends(auth)])
def markets():
    out = {}
    for m, name in MARKETS.items():
        try:
            v = reg().get(m)
            out[m] = {"name": name, "as_of": str(v.as_of), "model": v.model_name, "universe_size": v.xs.height, "book_size": v.book.height}
        except Exception as e:  # noqa: BLE001
            out[m] = {"name": name, "error": str(e)[:200]}
    return out


@app.get("/v1/status/{market}", dependencies=[Depends(auth)])
def status(market: str):
    v = view(market)
    return {"market": market, "as_of": str(v.as_of), "model": v.model_name, "universe_size": v.xs.height, "book_size": v.book.height,
            "horizon_weights": v.weights, "regime": v.meta, "evidence": v.evidence}


@app.get("/v1/picks/{market}", dependencies=[Depends(auth)])
def picks(market: str, top: int = Query(20, ge=1, le=60), k: int = Query(5, ge=1, le=12)):
    v = view(market)
    return {"market": market, "as_of": str(v.as_of), "model": v.model_name, "regime": v.meta, "evidence": v.evidence,
            "picks": v.picks(top, k)}


@app.get("/v1/forecast/{market}/{ticker}", dependencies=[Depends(auth)])
def forecast(market: str, ticker: str, k: int = Query(6, ge=1, le=15), narrative: bool = False, live: bool = False):
    v = view(market)
    try:
        r = v.forecast(ticker, k)
    except KeyError:
        raise HTTPException(404, f"{ticker} is not in today's {market} model universe ({v.xs.height} names) — try /v1/search/{market}?q=")
    if live:
        r["live"] = quote(market, r["ticker"], r.get("price"))
    if narrative:
        r["narrative"] = narrate(r)
    return r


@app.get("/v1/search/{market}", dependencies=[Depends(auth)])
def search(market: str, q: str = Query(..., min_length=1, max_length=40)):
    return view(market).search(q)


# ── live quotes (delayed; cached 60 s) ────────────────────────────────────────
_quotes: dict[str, tuple[float, dict]] = {}


def quote(market: str, ticker: str, close_used: float | None) -> dict:
    hit = _quotes.get(ticker)
    if hit and time.time() - hit[0] < 60:
        q = hit[1]
    else:
        try:
            import yfinance as yf
            fi = yf.Ticker(ticker).fast_info
            q = {"last": float(fi["last_price"]), "previous_close": float(fi["previous_close"]), "currency": fi.get("currency")}
        except Exception as e:  # noqa: BLE001
            q = {"error": f"quote unavailable: {str(e)[:100]}"}
        _quotes[ticker] = (time.time(), q)
    if "last" in q and close_used:
        q = {**q, "move_since_forecast_close": q["last"] / close_used - 1,
             "note": "delayed quote; the forecast is from the last close and is not re-scored intraday"}
    return q


# ── written explanation (language model, cached per ticker and day) ───────────
def narrate(r: dict) -> dict:
    cfg = reg().cfg
    cache = cfg.path("data_gold") / "api_cache" / "narratives" / f"{r['market']}_{r['ticker']}_{r['as_of']}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    import requests
    from ..ingestion.llm_config import llm_api_key, llm_base_url, llm_extra_params
    key, url = llm_api_key(), llm_base_url()
    if not key:
        return {"error": "no language-model key configured"}
    if not url.rstrip("/").endswith("chat/completions"):
        url = url.rstrip("/") + "/chat/completions"
    facts = {k: r[k] for k in ("ticker", "name", "market", "as_of", "model", "price", "currency", "forecast", "drivers", "risk", "book", "second_opinions", "evidence", "caveats") if k in r}
    facts = json.loads(json.dumps(facts, default=str))
    facts["forecast"]["horizons"] = {f"{h} trading days ahead": v for h, v in facts["forecast"]["horizons"].items()}
    sysmsg = ("You explain a quantitative model's view of one stock to an investor. Use ONLY the JSON facts given. Do not add facts, "
              "news, price targets or advice. 150-220 words, plain English, no headings. Cover: where it ranks and the expected return "
              "with its band, the 3-4 inputs that drove the score and what each value was, what holds it back, the main risks, whether it is "
              "in the model's book, and how much the model's track record supports trusting this (quote the evidence). Effects are in "
              "standard deviations of the score ('σ').")
    payload = {"model": "qwen3.7-flash", "temperature": 0.2, "max_tokens": 450,
               "messages": [{"role": "system", "content": sysmsg}, {"role": "user", "content": json.dumps(facts, default=str)[:12000]}], **llm_extra_params()}
    try:
        res = requests.post(url, headers={"Authorization": f"Bearer {key}"}, json=payload, timeout=60)
        res.raise_for_status()
        j = res.json()
        out = {"text": j["choices"][0]["message"]["content"].strip(), "model": "qwen3.7-flash", "usage": j.get("usage")}
    except Exception as e:  # noqa: BLE001
        return {"error": f"narrative unavailable: {str(e)[:150]}"}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out))
    return out


# ── simulations ───────────────────────────────────────────────────────────────
class PortfolioSim(BaseModel):
    market: Literal["us", "in"]
    holdings: dict[str, float] | Literal["picks"] = Field("picks", description="{ticker: weight} (weights ≤ 1 in total; the rest is cash) or 'picks' for today's book")
    horizon_days: int = Field(21, ge=1, le=252)
    paths: int = Field(5000, ge=200, le=20000)
    drift: Literal["model", "historical", "zero"] = Field("model", description="model = calibrated expected returns; historical = each name's own past mean; zero")
    history_days: int = Field(756, ge=126, le=2520)
    block_days: int = Field(10, ge=1, le=63)
    seed: int = 0


class BacktestSim(BaseModel):
    market: Literal["us", "in"]
    model: Literal["production", "challenger", "factor_neutral", "base", "fn"] = Field("challenger", description="us: production|challenger|factor_neutral; in: base|fn")
    universe: Literal["top300", "all", "large", "large+mid"] = Field("large+mid", description="us: top300|all; in: large|large+mid|all")
    top_k: int = Field(20, ge=5, le=100)
    rebalance_days: int = Field(21, ge=5, le=126)
    cost_bps: float = Field(10.0, ge=0, le=200, description="per side, all-in")
    start: date | None = None
    end: date | None = None
    tranches: int = Field(4, ge=1, le=8)
    regime_overlay: bool = True


def _prices(market: str, tickers: list[str] | None, days: int | None = None) -> pl.DataFrame:
    cfg = reg().cfg
    if market == "us":
        p = cfg.path("data_bronze") / "massive" / "ohlcv_all.parquet"
    else:
        from ..alpha import india as I
        p = I.store(cfg).prices_path
    lf = pl.scan_parquet(p).select("date", "ticker", "adj_close")
    if tickers is not None:
        lf = lf.filter(pl.col("ticker").is_in(tickers))
    df = lf.collect()
    if days:
        cal = sorted(df["date"].unique().to_list())[-days - 1:]
        df = df.filter(pl.col("date") >= cal[0])
    return df


@app.post("/v1/simulate/portfolio", dependencies=[Depends(auth)])
def simulate_portfolio(req: PortfolioSim):
    v = view(req.market)
    if req.holdings == "picks":
        hold = dict(v.book.select("ticker", "target_weight").iter_rows())
    else:
        hold = {}
        for t, w in req.holdings.items():
            u = t.strip().upper()
            tt = v.resolve(u) or (u if req.market == "us" or u.endswith(".NS") else u + ".NS")
            hold[tt] = float(w)
    if not hold or sum(hold.values()) > 1.0001 or min(hold.values()) < 0:
        raise HTTPException(422, "holdings must be non-negative weights that sum to at most 1")
    with _heavy:
        px = _prices(req.market, list(hold), req.history_days)
        wide = px.sort("date").pivot(values="adj_close", index="date", on="ticker").sort("date")
        missing = [t for t in hold if t not in wide.columns]
        if missing:
            raise HTTPException(422, f"no price history for {missing}")
        cols = list(hold)
        P = wide.select(cols).to_numpy().astype(float)
        R = P[1:] / P[:-1] - 1
        R = R[np.isfinite(R).mean(1) >= 0.8]             # days when at least 80% of the holdings traded
        R = np.nan_to_num(R, nan=0.0)                     # a holding that did not trade that day: flat
        if len(R) < 60:
            raise HTTPException(422, "fewer than 60 common trading days in the history window")
        drift = None
        used = {}
        if req.drift == "zero":
            drift = np.zeros(len(cols))
        elif req.drift == "model":
            dd = []
            for t in cols:
                e = None
                if t in v.row:
                    r = v.xs.row(v.row[t], named=True)
                    for h in (21, 63, 5):
                        if r.get(f"exp_ret_{h}") is not None:
                            e = float(r[f"exp_ret_{h}"]) / h
                            break
                dd.append(e if e is not None else 0.0)
                used[t] = None if e is None else e * 252
            drift = np.array(dd)
        res = sim.monte_carlo(R, np.array([hold[t] for t in cols]), req.horizon_days, req.paths, req.block_days, drift, req.seed)
    res.update({"market": req.market, "as_of": str(v.as_of), "holdings": hold, "drift": req.drift, "history_days_used": int(len(R)),
                "model_drift_annualised": used or None,
                "note": "block bootstrap of the holdings' joint daily returns; 'model' drift uses calibrated expected returns, which are likely optimistic"})
    return res


_markets_cache: dict[str, tuple[float, sim.Market, pl.DataFrame]] = {}


def _backtest_inputs(market: str, model: str, universe: str):
    cfg = reg().cfg
    if market == "us":
        names = {"production": "production", "challenger": "challenger", "factor_neutral": "factor_neutral"}
        if model not in names:
            raise HTTPException(422, "us models: production | challenger | factor_neutral")
        sp = cfg.path("data_gold") / "honest" / f"{names[model]}.parquet"
        from ..alpha import challenger as C
        panel = C.load_panel(cfg).select("date", "ticker", "log_dv_21", "close", "mkt_trend_200")
        panel = panel.with_columns(liq_rank=pl.col("log_dv_21").rank(descending=True, method="ordinal").over("date"))
        cut = {"top300": 300, "all": 10 ** 6}.get(universe)
        if cut is None:
            raise HTTPException(422, "us universes: top300 | all")
    else:
        from ..alpha import india as I
        if model not in ("base", "fn"):
            raise HTTPException(422, "in models: base | fn")
        sp = I.root(cfg) / f"composite_{model}.parquet"
        panel = I.load_panel(cfg).select("date", "ticker", "liq_rank", "close", "mkt_trend_200")
        cut = {"large": I.LARGE_CUT, "large+mid": I.MID_CUT, "all": I.TOP}.get(universe)
        if cut is None:
            raise HTTPException(422, "in universes: large | large+mid | all")
    if not sp.exists():
        raise HTTPException(503, f"walk-forward scores for {market}/{model} not built yet")
    scores = pl.read_parquet(sp)
    scores = scores.rename({"composite": "score"}) if "composite" in scores.columns else scores
    elig = panel.filter(pl.col("liq_rank") <= cut, pl.col("close") >= 5).select("date", "ticker")
    from ..alpha.portfolio import market_regime_on
    regime = {d: market_regime_on(x) for d, x in panel.group_by("date").agg(pl.col("mkt_trend_200").first()).iter_rows()}
    key = f"{market}"
    hit = _markets_cache.get(key)
    if hit and time.time() - hit[0] < 3600:
        mk = hit[1]
    else:
        mk = sim.Market(_prices(market, panel["ticker"].unique().to_list()), start=scores["date"].min(), regime=regime)
        _markets_cache[key] = (time.time(), mk, panel)
    return mk, scores.select("date", "ticker", "score"), elig


@app.post("/v1/simulate/backtest", dependencies=[Depends(auth)])
def simulate_backtest(req: BacktestSim):
    with _heavy:
        mk, scores, elig = _backtest_inputs(req.market, req.model, req.universe)
        if req.end:
            scores = scores.filter(pl.col("date") <= req.end)
        offs = tuple(int(i * req.rebalance_days / req.tranches) for i in range(req.tranches))
        cfg = sim.SimConfig(top_k=req.top_k, rebalance=req.rebalance_days, offsets=offs, cost_bps=req.cost_bps, regime_overlay=req.regime_overlay)
        r = sim.backtest(mk, scores, elig, cfg, start=req.start)
        if "error" in r:
            raise HTTPException(422, r["error"])
        dates, rets = r["dates"], r["returns"]
        if req.end:
            keep = [i for i, d in enumerate(dates) if d <= req.end]
            dates, rets = [dates[i] for i in keep], rets[keep]
        bench = None
        if req.market == "us":
            b = _prices("us", ["SPY"])
            bench = ("SPY", sim.benchmark_returns(mk, b, dates))
        else:
            from ..alpha import india as I
            bp = I.store(reg().cfg).bronze / "benchmarks.parquet"
            if bp.exists():
                b = pl.read_parquet(bp).filter(pl.col("ticker") == "^CRSLDX")
                bench = ("Nifty 500", sim.benchmark_returns(mk, b, dates))
        eq = np.cumprod(1 + rets)
        step = max(1, len(eq) // 250)
        out = {"request": req.model_dump(mode="json"), "window": [str(dates[0]), str(dates[-1])], "stats": sim.stats(rets, dates),
               "by_start_day_cagr": r["by_start_day"], "turnover_per_year": r["turnover_per_year"],
               "equity_curve": [[str(dates[i]), round(float(eq[i]), 4)] for i in range(0, len(eq), step)],
               "last_holdings": r["holdings"][-1] if r["holdings"] else None,
               "note": "walk-forward scores: each date was scored by a model trained only on earlier data; universes are point in time, failed stocks included"}
        if bench is not None:
            out["benchmark"] = {"name": bench[0], **sim.stats(bench[1], dates)}
            out["excess_vs_benchmark"] = sim.excess_ci(rets, bench[1], n_boot=300)
            be = np.cumprod(1 + bench[1])
            out["benchmark_curve"] = [[str(dates[i]), round(float(be[i]), 4)] for i in range(0, len(be), step)]
    return out
