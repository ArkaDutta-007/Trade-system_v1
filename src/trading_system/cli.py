"""Top-level CLI: `ts <command>`."""
from __future__ import annotations

from pathlib import Path

import typer
from rich import print as rprint

from .backtesting import compute_metrics, run_vectorized_backtest, summarize
from .backtesting.slippage import CostModel
from .config import get_config
from .decision import analyze_symbol, analyze_all
from .decision.explain import explain_report
from .ingestion.llm_config import llm_api_key, llm_provider
from .features import build_feature_matrix
from .ingestion import ingest_universe, fetch_news, compute_apprehension_scores
from .models.shap_analysis import compute_shap_summary
from .models.train import FeatureSpec, train_walk_forward
from .pipeline import run_daily_pipeline
from .quality import run_ohlcv_checks
from .strategies import (
    BuyAndHold,
    MeanReversionAfterDrop,
    MLRankerStrategy,
    MomentumRotation,
    MovingAverageCrossover,
)
import polars as pl

app = typer.Typer(add_completion=False, help="Trading-system CLI.")

STRATS = {
    "buy_and_hold": lambda: BuyAndHold(),
    "ma_crossover": lambda: MovingAverageCrossover(),
    "momentum_rotation": lambda: MomentumRotation(),
    "mean_reversion": lambda: MeanReversionAfterDrop(),
}

UNIVERSE_OPT = typer.Option(
    "", "--universe", "-u",
    help="Universe to use: core (default, from portfolio JSON) | master | 100 | path to YAML",
)


@app.command()
def ingest(
    config: str = "configs/default.yaml",
    universe: str = UNIVERSE_OPT,
    workers: int = typer.Option(8, help="concurrent fetch workers (TS_INGEST_WORKERS)"),
    source: str = typer.Option("", help="yfinance | massive | auto (default: data.source in config)"),
    news: bool = typer.Option(True, "--news/--no-news",
                              help="also fetch per-ticker news + LLM apprehension scores (silver/events, "
                                   "silver/apprehension_scores) — inputs of the legacy engine only, retired "
                                   "2026-10-09; the alpha engine reads Massive news from the crawler"),
):
    """Ingest the configured universe to bronze parquet (threaded, with progress)."""
    cfg = get_config(config).use_universe(universe)
    out = ingest_universe(cfg, workers=workers, source=source or None)
    rprint(f"[green]Wrote {out}[/green]")
    if not news:
        return

    # Fetch news and append to silver/events.parquet
    silver = cfg.path("data_silver")
    silver.mkdir(parents=True, exist_ok=True)
    events_path = silver / "events.parquet"
    try:
        tickers = cfg["universe"]["tickers"]
        news_cfg = cfg.get("news", {}) or {}
        rprint(f"[dim]fetching news ({len(tickers)} tickers, backends: "
               f"{news_cfg.get('backends', ['finnhub','newsdata','google_news','newsapi'])})…[/dim]")
        new_events = fetch_news(
            tickers,
            backends=news_cfg.get("backends"),
            cache_dir=silver / "news_cache",
            cache_hours=float(news_cfg.get("cache_hours", 6.0)),
            dedup_cosine=float(news_cfg.get("dedup_cosine", 0.90)),
            max_per_ticker=int(news_cfg.get("max_per_ticker", 25)),
        )
        if not new_events.is_empty():
            if events_path.exists():
                existing = pl.read_parquet(events_path)
                combined = pl.concat([existing, new_events], how="diagonal")
                cutoff = combined["known_at"].max() - pl.duration(days=90)
                combined = (
                    combined
                    .unique(subset=["event_id"], keep="first")
                    .filter(pl.col("known_at") >= cutoff)
                )
                combined.write_parquet(events_path, compression="zstd")
            else:
                new_events.write_parquet(events_path, compression="zstd")
            rprint(f"[green]News events: {len(new_events)} new rows → {events_path}[/green]")
        else:
            rprint("[yellow]No news fetched (NEWSAPI_KEY not set or no results)[/yellow]")
    except Exception as e:
        rprint(f"[yellow]News fetch failed (non-fatal): {e}[/yellow]")

    # Compute apprehension scores and save to silver/apprehension_scores.parquet
    apprehension_path = silver / "apprehension_scores.parquet"
    try:
        if events_path.exists():
            all_events = pl.read_parquet(events_path)
            new_app = compute_apprehension_scores(all_events)
            if not new_app.is_empty():
                if apprehension_path.exists():
                    existing_app = pl.read_parquet(apprehension_path)
                    new_app = (
                        pl.concat([existing_app, new_app], how="diagonal")
                        .unique(subset=["date", "ticker"], keep="last")
                        .sort(["ticker", "date"])
                    )
                new_app.write_parquet(apprehension_path, compression="zstd")
                rprint(f"[green]Apprehension scores: {len(new_app)} tickers → {apprehension_path}[/green]")
    except Exception as e:
        rprint(f"[yellow]Apprehension scoring failed (non-fatal): {e}[/yellow]")


@app.command()
def quality(config: str = "configs/default.yaml"):
    """Run data-quality checks on bronze OHLCV."""
    cfg = get_config(config)
    df = pl.read_parquet(cfg.path("data_bronze") / "ohlcv_daily.parquet")
    res = run_ohlcv_checks(df)
    rprint(res)


@app.command()
def features(
    config: str = "configs/default.yaml",
    universe: str = UNIVERSE_OPT,
    deep: bool = typer.Option(False, help="also compute the heavy nonlinear tier "
                                          "(sample entropy, Lyapunov, RQA, 0-1 chaos, LPPLS)"),
    jobs: int = typer.Option(0, help="parallel workers for nonlinear features (0 = auto: cores-1)"),
    no_parallel: bool = typer.Option(False, "--no-parallel", help="compute nonlinear features serially"),
    text: bool = typer.Option(False, "--text", help="add FinBERT news-sentiment features (needs .[text] + events)"),
):
    """Build the feature matrix (technical + extended + macro + events + nonlinear) → gold."""
    from trading_system.features.context import build_macro_inputs
    from trading_system.features.reserve import reserve_report

    cfg = get_config(config).use_universe(universe)
    df = pl.read_parquet(cfg.path("data_bronze") / "ohlcv_daily.parquet")

    # Optional silver inputs (present once `ts daily` / news ingestion has run)
    silver = cfg.path("data_silver")
    events = pl.read_parquet(silver / "events.parquet") if (silver / "events.parquet").exists() else None
    appr_p = silver / "apprehension_scores.parquet"
    apprehension = pl.read_parquet(appr_p) if appr_p.exists() else None
    gdelt_p = silver / "gdelt_history.parquet"
    gdelt = pl.read_parquet(gdelt_p) if gdelt_p.exists() else None
    if gdelt is not None:
        rprint(f"[cyan]GDELT news history:[/cyan] {gdelt.height:,} ticker-days "
               f"({gdelt['date'].min()} → {gdelt['date'].max()})")
    sec_p = silver / "sec_history.parquet"
    sec = pl.read_parquet(sec_p) if sec_p.exists() else None
    if sec is not None:
        rprint(f"[cyan]SEC filing history:[/cyan] {sec.height:,} filings "
               f"({sec['date'].min()} → {sec['date'].max()})")
    wiki_p = silver / "wiki_history.parquet"
    wiki = pl.read_parquet(wiki_p) if wiki_p.exists() else None
    if wiki is not None:
        rprint(f"[cyan]Wiki pageview history:[/cyan] {wiki.height:,} ticker-days "
               f"({wiki['date'].min()} → {wiki['date'].max()})")

    macro_features, econ_cal, earnings_cal = build_macro_inputs(
        cfg, tickers=list(cfg["universe"]["tickers"]), with_earnings=True
    )
    feat = build_feature_matrix(
        df,
        events=events,
        apprehension=apprehension,
        economic_calendar=econ_cal,
        earnings_calendar=earnings_cal,
        macro_features=macro_features,
        benchmark=cfg["universe"]["benchmark"],
        nonlinear_deep=deep,
        nonlinear_parallel=not no_parallel,
        nonlinear_jobs=(jobs or None),
        add_text_features=text,
        text_cache_dir=(silver / "finbert_cache") if text else None,
        gdelt=gdelt,
        sec=sec,
        wiki=wiki,
    )
    out = cfg.path("data_gold") / "features.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    feat.write_parquet(out, compression="zstd")
    rprint(f"[green]Wrote {len(feat)} rows × {feat.width} cols to {out}[/green]")
    rep = reserve_report(feat)
    rprint(f"[cyan]feature reserve present: {rep['_total']['present']}/"
           f"{rep['_total']['reserve_size']}[/cyan] "
           + " · ".join(f"{g}:{i['present']}/{i['defined']}"
                        for g, i in rep.items() if not g.startswith('_')))


@app.command("backfill-news")
def backfill_news(
    config: str = "configs/default.yaml",
    universe: str = UNIVERSE_OPT,
    start: str = typer.Option("2017-01-01", help="history start (GDELT floor is 2017)"),
    workers: int = typer.Option(4, help="concurrent GDELT fetchers (rate-limited; keep low)"),
):
    """Backfill / update GDELT daily news tone + volume → silver/gdelt_history.parquet.

    Persistent per-ticker store, updated **incrementally**: the first run pulls the
    full history (2017→now); every later run fetches only the recent tail (new days
    + GDELT's late-indexed articles) and fills an older gap if you extend --start.
    Re-run it daily/weekly to keep news current; `ts features` reads it as the
    `news_*` trained features.
    """
    from trading_system.ingestion.gdelt_news import collect_gdelt_history

    cfg = get_config(config).use_universe(universe)
    tickers = list(cfg["universe"]["tickers"])
    silver = cfg.path("data_silver")
    silver.mkdir(parents=True, exist_ok=True)
    rprint(f"[cyan]GDELT backfill:[/cyan] {len(tickers)} tickers from {start} "
           f"(cache: {silver}/gdelt_cache/)")
    df = collect_gdelt_history(
        tickers, start=start, cache_dir=silver / "gdelt_cache", workers=workers,
    )
    if df.is_empty():
        rprint("[yellow]No GDELT history fetched.[/yellow]")
        raise typer.Exit(1)
    out = silver / "gdelt_history.parquet"
    df.write_parquet(out, compression="zstd")
    rprint(f"[green]Wrote {df.height:,} ticker-days ({df['ticker'].n_unique()} tickers, "
           f"{df['date'].min()} → {df['date'].max()}) → {out}[/green]")


# ─────────────────────────────────────────────────────────────────────────────
# ts massive … — Massive (ex-Polygon.io) whole-market EOD + reference data
# ─────────────────────────────────────────────────────────────────────────────
massive_app = typer.Typer(add_completion=False, help="Massive (ex-Polygon) API: whole-market EOD bars, "
                          "corporate actions, fundamentals, news. Free tier = 5 req/min, 2y history.")
app.add_typer(massive_app, name="massive")

data_app = typer.Typer(add_completion=False, help="Dataset inventory and freshness.")
app.add_typer(data_app, name="data")


@data_app.command("status")
def data_status(json_out: bool = typer.Option(False, "--json", help="machine-readable output")):
    """Every dataset: rows, tickers, span, sessions behind, verdict; crawler budget; disk."""
    import json as _json
    from rich.table import Table
    from .config import find_project_root
    from .datastatus import collect
    st = collect(find_project_root())
    if json_out:
        print(_json.dumps(st, indent=1, default=str)); return
    t = Table(title=f"Data status · last session {st['last_session']}")
    for c in ("store", "rows", "tickers", "first", "last", "behind", "age", "status"):
        t.add_column(c, justify="left" if c in ("store", "status") else "right")
    colour = {"ok": "green", "reference": "dim", "stale": "yellow", "STALE": "red", "missing": "red"}
    for r in st["stores"]:
        stt = r["status"]
        t.add_row(r["store"], f"{r['rows']:,}" if r["rows"] is not None else "—", f"{r['tickers']:,}" if r["tickers"] else "—",
                  r["first"] or "—", r["last"] or "—", "—" if r["lag"] is None else str(r["lag"]),
                  "—" if r["age_h"] is None else f"{r['age_h']:.0f}h", f"[{colour.get(stt, 'red')}]{stt}[/]")
    rprint(t)
    c = st["crawler"]
    rprint(f"crawler {'[green]running[/green]' if c.get('alive') else '[red]DOWN[/red]'} · now {c.get('current') or 'idle'} · "
           f"parked {c.get('blocked') or 'none'} · failing {len(c.get('failing') or [])} · calls/day "
           + ", ".join(f"{k[4:6]}/{k[6:]} {v:,}" for k, v in c.get("calls_by_day", {}).items()))
    d = st["disk"]
    rprint(f"disk: data/ {d['data_gb']} GB · {d['free_gb']} GB free ({d['used_pct']}% used)")


@data_app.command("fundamentals")
def data_fundamentals(config: str = "configs/default.yaml", full: bool = typer.Option(False, help="refetch every company"),
                      extra_top: int = typer.Option(1500, help="also cover the top-N names by current $volume (whole market)")):
    """Fundamentals from SEC EDGAR XBRL (as first reported) ⊕ Massive history → data/bronze/edgar/financials.parquet."""
    import polars as pl
    from .config import get_config
    from .ingestion.edgar_fundamentals import store
    cfg = get_config(config)
    tickers: set[str] = set()
    gold = cfg.path("data_gold") / "alpha_panel.parquet"
    if gold.exists():
        tickers |= set(pl.scan_parquet(gold).select("ticker").unique().collect()["ticker"].to_list())
    cfg_l = get_config(config).use_universe("liquid")
    tickers |= set(cfg_l["universe"]["tickers"])
    allp = cfg.path("data_bronze") / "massive" / "ohlcv_all.parquet"
    if allp.exists() and extra_top:
        lf = pl.scan_parquet(allp)
        last = lf.select(pl.col("date").max()).collect().item()
        top = (lf.filter(pl.col("date") > pl.lit(last) - pl.duration(days=95), ~pl.col("otc"), pl.col("close") >= 5)
                 .group_by("ticker").agg(dv=(pl.col("close") * pl.col("volume")).median())
                 .sort("dv", descending=True).head(extra_top).collect())
        tickers |= set(top["ticker"].to_list())
        # every name that was top-1000 at any point in the bar window, so point-in-time tests see the
        # fundamentals of names that later dropped out (not only of today's survivors)
        from .ingestion.massive import pit_members
        tickers |= set(pit_members(allp, cfg.path("data_bronze") / "massive" / "tickers.parquet"))
    tickers = {t for t in tickers if "~" not in t}
    st = store(cfg)
    res = st.update(sorted(tickers), full=full)
    rprint(f"[green]edgar:[/green] {res}")
    df = st.build(cfg.path("data_bronze") / "massive" / "financials.parquet")
    src = df.group_by("source").len().to_dicts() if df.height else []
    rprint(f"[green]fundamentals:[/green] {df.height:,} rows · {df['ticker'].n_unique() if df.height else 0:,} tickers · "
           f"latest filing {df['filing_date'].max() if df.height else None} · by source {src}")


@data_app.command("insiders")
def data_insiders(config: str = "configs/default.yaml", download: bool = typer.Option(True, help="fetch new quarters first")):
    """SEC Form 4 insider trades (2006 →) → data/bronze/sec/insider_trades.parquet (routine vs opportunistic)."""
    import json as _json
    import time as _time
    import requests
    from .config import get_config
    from .ingestion.edgar_fundamentals import store
    from .ingestion.sec_insider import build_trades, trades_path
    cfg = get_config(config)
    raw = cfg.path("data_raw") / "sec_insider"
    raw.mkdir(parents=True, exist_ok=True)
    st = store(cfg)
    if download:
        page = requests.get("https://www.sec.gov/data-research/sec-markets-data/insider-transactions-data-sets",
                            headers=st.ua, timeout=60).text
        import re
        for u in sorted(set(re.findall(r'/files/[^"]*form345\.zip', page))):
            f = raw / u.rsplit("/", 1)[-1]
            recent = f.name[:4] >= str(__import__("datetime").date.today().year - 1)
            if f.exists() and f.stat().st_size > 0 and not recent:
                continue
            r = requests.get("https://www.sec.gov" + u, headers=st.ua, timeout=300)
            if r.ok:
                f.write_bytes(r.content)
            _time.sleep(0.5)
    cmap = {cik: t for t, cik in st.cik_map().items()}
    df = build_trades(raw, trades_path(cfg), cmap)
    rprint(f"[green]insiders:[/green] {df.height:,} open-market trades · {df['ticker'].n_unique():,} tickers · "
           f"{df['filing_date'].min()} → {df['filing_date'].max()} · opportunistic {1 - df['routine'].mean():.0%}")


from .alpha.cli import alpha_app  # noqa: E402  — `ts alpha …` (alpha engine v2)
app.add_typer(alpha_app, name="alpha")
from .india_cli import api_app, forecast_app, india_app, technical_app, us_tracks_app  # noqa: E402
app.add_typer(india_app, name="india")
app.add_typer(api_app, name="api")
app.add_typer(forecast_app, name="forecast")
app.add_typer(technical_app, name="technical")
app.add_typer(us_tracks_app, name="us-tracks")


def _crawler_alive(M, store, fresh_s: float = 900.0) -> int | None:
    """PID of a running crawler whose state file was written in the last ``fresh_s`` seconds, else None."""
    import os
    from datetime import datetime, timezone
    st = M.crawler_state(store) or {}
    try:
        pid = int(st.get("pid") or 0)
        age = (datetime.now(timezone.utc) - datetime.fromisoformat(st["ts"])).total_seconds()
        if pid and age <= fresh_s:
            os.kill(pid, 0)
            return pid
    except (KeyError, ValueError, TypeError, ProcessLookupError, PermissionError):
        pass
    return None


def _massive_store(config: str, universe: str):
    from .ingestion.massive import MassiveStore
    cfg = get_config(config).use_universe(universe)
    return cfg, MassiveStore.from_config(cfg)


@massive_app.command("status")
def massive_status(config: str = "configs/default.yaml", universe: str = UNIVERSE_OPT,
                   quiet: bool = typer.Option(False, help="exit code only: 0 = configured")):
    """Show key presence, cached grouped days, bronze tables and today's call budget."""
    from .config import _load_dotenv, find_project_root
    from .ingestion.massive import is_configured
    _load_dotenv(find_project_root())
    if quiet:
        raise typer.Exit(code=0 if is_configured() else 1)
    cfg, store = _massive_store(config, universe)
    st = store.status()
    nk = st.get("keys", 0)
    rprint(f"[bold]Massive[/bold] keys: {('[green]%d set[/green]' % nk) if nk else '[red]MISSING — add MASSIVE_API_KEY to .env[/red]'}"
           f" · calls today: {st['calls_today']} (budget {5 * max(nk, 1)}/min ≈ {7200 * max(nk, 1):,}/day)")
    rprint(f"grouped days cached: {st['grouped_days']} ({st['first_day']} → {st['last_day']}) · "
           f"pending: {st['pending_days']} · window start: {st['history_start']}")
    core = ("ohlcv_all", "splits", "dividends", "tickers", "details", "financials", "news")
    for k in core + tuple(sorted(x for x in st if isinstance(st[x], dict) and x not in core and x != "bars_minute")):
        v = st[k]
        rprint(f"  {k:<24} " + (f"{v['rows']:>10,} rows · {v['age_h']}h old" if v else "[dim]—[/dim]"))
    mb = st.get("bars_minute")
    if mb:
        rprint(f"  {'bars_minute (universe)':<24} {mb['rows']:>10,} rows · {mb['tickers']} tickers · "
               f"{mb.get('first')} → {mb.get('last')} UTC · {mb.get('age_h')}h old")
    rprint(f"[dim]raw cache: {st['raw_dir']} · bronze: {st['bronze_dir']}[/dim]")
    from .ingestion.massive import crawler_state, adjustment_qa
    cs = crawler_state(store)
    if cs:
        alive = (Path("/proc") / str(cs.get("pid", 0))).exists()
        rprint(f"[bold]crawler[/bold] {'[green]running[/green]' if alive else '[red]not running[/red]'} · "
               f"last tick {cs['ts']} · {'idle' if cs.get('idle') else cs.get('current')} · "
               f"session calls {cs['calls_session']} (by tier {cs['tier_calls']}; by key {cs.get('key_calls')}) · "
               f"keys live {cs.get('keys_live')}/{cs.get('keys')} · extended top-{cs.get('extended_top')} · uptime {cs['uptime_h']}h")
        if cs.get("blocked"):
            rprint(f"  [yellow]parked (403, not in plan): {', '.join(cs['blocked'])}[/yellow]")
    else:
        rprint("[dim]crawler: never run (systemctl --user start massive-crawler)[/dim]")
    qa = adjustment_qa(store)
    if qa is not None and qa.height:
        worst = qa.sort("max_abs_dev", descending=True).head(3)
        rprint(f"[bold]adjustment QA[/bold] {qa.height} tickers vs Massive adjusted bars · median max-dev "
               f"{qa['max_abs_dev'].median()*100:.3f}% · worst: " +
               ", ".join(f"{r['ticker']} {r['max_abs_dev']*100:.2f}%" for r in worst.iter_rows(named=True)))


@massive_app.command("backfill")
def massive_backfill(
    config: str = "configs/default.yaml", universe: str = UNIVERSE_OPT,
    what: str = typer.Option("grouped,actions,tickers,details,financials,news",
                             help="comma list: grouped (all-market EOD), actions (splits+dividends), tickers, "
                                  "details (SIC/mcap per universe ticker), financials, news (per universe ticker)"),
    years: float = typer.Option(2.0, help="history depth (free tier caps at 2)"),
    max_calls: int = typer.Option(0, help="stop after N network calls (0 = unlimited); resumable"),
    delisted: bool = typer.Option(False, help="also crawl the delisted-ticker directory (~40 calls)"),
):
    """Crawl EVERYTHING the plan allows, resumably, at 5 req/min. Re-runs only do missing work.

    Budget (universe liquid, 374 names): grouped ≈ 520 calls · actions ≈ 50 · tickers ≈ 12
    · details 374 · financials 374 · news ≈ 400 → ~1 700 calls ≈ 6 h. Leave it in tmux
    or pass --max-calls to do it in slices; `ts massive update` then keeps it current.
    """
    import time as _time
    from datetime import timedelta
    from .ingestion.massive import MassiveAuthError
    cfg, store = _massive_store(config, universe)
    want = {w.strip() for w in what.split(",") if w.strip()}
    tickers = list(cfg["universe"]["tickers"])
    budget = max_calls or None
    start = store.today - timedelta(days=int(365 * years) - 7)
    t0 = _time.time()

    def left():
        return None if budget is None else max(budget - store.client.calls, 0)

    try:
        if "grouped" in want and (left() is None or left() > 0):
            pend = len(store.missing_days(start))
            rprint(f"[cyan]grouped:[/cyan] {pend} business days missing since {start} (≈{pend/5:.0f} min)")
            done = {"n": 0}
            def _prog(d, n):
                done["n"] += 1
                if done["n"] % 10 == 0 or n == 0:
                    rprint(f"  {d}: {n:,} bars · {done['n']}/{pend} · {(_time.time()-t0)/60:.1f} min")
            s = store.crawl_grouped(start, max_calls=left(), progress=_prog)
            rprint(f"[green]grouped: fetched {s.fetched_days} days ({s.empty_days} holidays/empty), {s.pending_days} pending[/green]")
        if "actions" in want and (left() is None or left() > 0):
            n = store.crawl_corporate_actions(start); rprint(f"[green]actions: {n} calls[/green]")
        if "tickers" in want and (left() is None or left() > 0):
            n = store.crawl_tickers(include_delisted=delisted); rprint(f"[green]tickers: {n} calls[/green]")
        if "details" in want and (left() is None or left() > 0):
            n = store.crawl_details(tickers, max_calls=left()); rprint(f"[green]details: {n} calls[/green]")
        if "financials" in want and (left() is None or left() > 0):
            n = store.crawl_financials(tickers, max_calls=left()); rprint(f"[green]financials: {n} calls[/green]")
        if "news" in want and (left() is None or left() > 0):
            n = store.crawl_news_backfill(tickers, start, max_calls=left()); rprint(f"[green]news: {n} calls[/green]")
    except MassiveAuthError as e:
        rprint(f"[red]auth error: {e}[/red]"); raise typer.Exit(code=2)
    except KeyboardInterrupt:
        rprint("[yellow]interrupted — progress is cached; re-run to resume[/yellow]")
    rprint(f"[dim]{store.client.calls} network calls · {store.client.cache_hits} cache hits · "
           f"{(_time.time()-t0)/60:.1f} min[/dim]")
    massive_build(config=config, universe=universe)


@massive_app.command("update")
def massive_update(config: str = "configs/default.yaml", universe: str = UNIVERSE_OPT,
                   max_calls: int = typer.Option(-1, help="call budget (default data.massive.update_max_calls)"),
                   strict: bool = typer.Option(False, help="exit non-zero when the key is missing"),
                   force: bool = typer.Option(False, help="run even while the crawler service is running")):
    """Daily incremental: new grouped days + recent corp actions + market news → rebuild tables.

    A fallback for when the crawler is down: while ``massive-crawler`` runs it fetches all of this itself
    and rebuilds the same parquet files, so a second writer is refused unless ``--force``."""
    from .config import _load_dotenv, find_project_root
    from .ingestion import massive as M
    # .env must be read BEFORE the key check: until 2026-11-10 this checked first, so the daily step
    # printed "not set — skipping" every day since it was added while the key sat in .env.
    _load_dotenv(find_project_root())
    if not M.is_configured():
        rprint("[yellow]MASSIVE_API_KEY not set — skipping (add it to .env; see `ts massive status`)[/yellow]")
        raise typer.Exit(code=1 if strict else 0)
    cfg = get_config(config).use_universe(universe)
    live = _crawler_alive(M, M.MassiveStore.from_config(cfg))
    if live and not force:
        rprint(f"[dim]crawler running (pid {live}) — it keeps these tables current; skipping so two writers never "
               f"rebuild the same files (--force to override)[/dim]")
        return
    try:
        res = M.update(cfg, cfg["universe"]["tickers"], max_calls=None if max_calls < 0 else max_calls,
                       progress=lambda s: rprint(f"[dim]{s}[/dim]"))
    except M.MassiveAuthError as e:
        rprint(f"[red]auth error: {e}[/red]"); raise typer.Exit(code=2)
    rprint(f"[green]massive update:[/green] {res['calls']} calls · tables {res['tables']} · "
           f"{res['pending_days']} grouped days still pending")


@massive_app.command("crawl")
def massive_crawl(config: str = "configs/default.yaml", universe: str = UNIVERSE_OPT,
                  once: bool = typer.Option(False, help="drain tiers 0-5 (through extended depth) then exit"),
                  max_calls: int = typer.Option(0, help="stop after N network calls (0 = run forever)"),
                  idle_sleep: float = typer.Option(60.0, help="seconds to sleep when nothing is due")):
    """Continuous prioritised crawl that keeps the 5 req/min budget busy (see `ts massive status`).

    Runs forever (systemd unit `massive-crawler.service`): newest bars first, then the
    2-year backfill, directory/corp actions, universe depth (every article, full corp-action
    and short-interest/volume history), universe 1-minute bars, extended depth, whole-market
    depth by liquidity, and an adjustment-maths QA pass; re-reads .env every minute until
    the key appears. SIGTERM stops cleanly after the current call.
    """
    import time as _time
    from .config import _load_dotenv, find_project_root
    from .ingestion import massive as M
    cfg = get_config(config).use_universe(universe)
    while not M.is_configured():
        rprint("[yellow]MASSIVE_API_KEY not set — waiting (re-reading .env every 60 s)[/yellow]")
        if once:
            raise typer.Exit(code=0)
        _time.sleep(60)
        _load_dotenv(find_project_root())
    store = M.MassiveStore.from_config(cfg)
    m = (cfg.get("data", {}) or {}).get("massive", {}) or {}
    crawler = M.Crawler(store, cfg["universe"]["tickers"], extended_top=int(m.get("extended_top", 1000)),
                        deep_start=str(m.get("deep_start", "1970-01-01")),
                        log=lambda m: rprint(f"[dim]{_time.strftime('%H:%M:%S')}[/dim] {m}"))
    rprint(f"[dim]{len(store.client.keys)} key(s) → {5 * len(store.client.keys)} req/min · extended top-{crawler.extended_top}[/dim]")
    try:
        n = crawler.run(once=once, max_calls=max_calls or None, idle_sleep=idle_sleep)
    except M.MassiveAuthError as e:
        rprint(f"[red]auth error: {e}[/red]"); raise typer.Exit(code=2)
    rprint(f"[green]crawl: {n} network calls[/green] · waited {store.client.waited_s/60:.1f} min on the limiter")


@massive_app.command("build")
def massive_build(config: str = "configs/default.yaml", universe: str = UNIVERSE_OPT):
    """Rebuild bronze/massive/*.parquet from the local cache only (no network)."""
    from .ingestion.massive import MassiveNotReady
    cfg, store = _massive_store(config, universe)
    try:
        df = store.build_ohlcv_all()
        rprint(f"[green]ohlcv_all:[/green] {df.height:,} rows · {df['ticker'].n_unique():,} tickers · "
               f"{df['date'].min()} → {df['date'].max()}")
    except MassiveNotReady as e:
        rprint(f"[yellow]{e}[/yellow]")
    ref = store.build_reference(cfg["universe"]["tickers"])
    rprint(f"[green]reference tables:[/green] {ref or 'none cached yet'}")
    mb = store.build_minute_bars()
    if mb:
        rprint(f"[green]minute bars:[/green] {len(mb)} tickers rebuilt · {sum(mb.values()):,} rows")


@massive_app.command("universe")
def massive_universe(config: str = "configs/default.yaml", universe: str = UNIVERSE_OPT,
                     top: int = typer.Option(600), min_price: float = typer.Option(5.0),
                     min_dollar_vol: float = typer.Option(20e6, help="trailing-63d median $ volume"),
                     out: str = typer.Option("configs/universe_massive.yaml")):
    """Rank the WHOLE market by liquidity → a survivorship-free universe YAML (needs ohlcv_all)."""
    import yaml
    from .ingestion.massive import build_liquid_universe
    cfg, store = _massive_store(config, universe)
    df = build_liquid_universe(store, min_price=min_price, min_dollar_vol=min_dollar_vol, top=top)
    doc = {"name": "universe_massive", "benchmark": "SPY",
           "description": f"Top {top} US common stocks/ADRs by trailing-63d median dollar volume "
                          f"(≥${min_dollar_vol/1e6:.0f}M/d, ≥${min_price}), from Massive grouped bars as of "
                          f"{store.today}. Regenerate with `ts massive universe`.",
           "required": df["ticker"].to_list(), "additions": []}
    Path(out).write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True))
    rprint(f"[green]{df.height} tickers → {out}[/green] (median $vol of #{df.height}: ${df['dollar_vol'].min()/1e6:.0f}M)")


@app.command("backfill-history")
def backfill_history(
    config: str = "configs/default.yaml",
    universe: str = UNIVERSE_OPT,
    sources: str = typer.Option("gdelt,sec,wiki", help="which historical sources to backfill"),
    start: str = typer.Option("2010-01-01", help="history start (clamped to each source's floor)"),
    workers: int = typer.Option(8, help="concurrent fetchers per source"),
    min_coverage: float = typer.Option(0.9, help="keep retrying uncovered tickers until this fraction has data"),
    max_rounds: int = typer.Option(8, help="max retry rounds per source (stops early on a plateau)"),
):
    """Backfill ALL deep-history sources for training → silver/{gdelt,sec,wiki}_history.parquet.

    One command to fetch every point-in-time signal with real historical depth:

      * gdelt — daily media tone + article volume (2017+);
      * sec   — EDGAR filing events: all-forms / 8-K / Form-4 intensity (deep);
      * wiki  — English-Wikipedia daily pageviews as a retail-attention proxy (2015+).

    **Coverage-driven**: each source retries its still-uncovered tickers round after
    round until ``--min-coverage`` of them have data (or coverage plateaus, meaning
    the rest genuinely have none). Safe to leave running in tmux. All sources are
    cached per ticker and incremental, so a re-run only does the missing work.
    ``ts features`` reads whichever tables are present as trained features (news_* /
    sec_* / wiki_*, densified with per-source presence flags).

    Note: ``--min-coverage`` is **ticker** coverage, not panel-row coverage — GDELT
    (2017+) and Wiki (2015+) can't fill pre-floor rows on a 2010→now panel.
    """
    cfg = get_config(config).use_universe(universe)
    tickers = list(cfg["universe"]["tickers"])
    silver = cfg.path("data_silver"); silver.mkdir(parents=True, exist_ok=True)
    want = {s.strip().lower() for s in sources.split(",") if s.strip()}
    names = None
    cov = dict(min_coverage=min_coverage, max_rounds=max_rounds, workers=workers)
    rprint(f"[cyan]backfill-history:[/cyan] {len(tickers)} tickers · target ≥{min_coverage:.0%} "
           f"ticker-coverage · ≤{max_rounds} rounds · {workers} workers")

    if "gdelt" in want:
        from trading_system.ingestion.gdelt_news import collect_gdelt_history, company_names
        names = company_names()
        rprint(f"[cyan]GDELT backfill:[/cyan] {len(tickers)} tickers")
        g = collect_gdelt_history(tickers, start=start, cache_dir=silver / "gdelt_cache",
                                  names=names, **cov)
        if not g.is_empty():
            g.write_parquet(silver / "gdelt_history.parquet", compression="zstd")
            rprint(f"[green]  gdelt → {g.height:,} ticker-days, {g['ticker'].n_unique()}/{len(tickers)} tickers[/green]")

    if "sec" in want:
        from trading_system.ingestion.sec_history import collect_sec_history
        rprint(f"[cyan]SEC backfill:[/cyan] {len(tickers)} tickers")
        s = collect_sec_history(tickers, cache_dir=silver / "sec_cache", **cov)
        if not s.is_empty():
            s.write_parquet(silver / "sec_history.parquet", compression="zstd")
            rprint(f"[green]  sec → {s.height:,} filings, {s['ticker'].n_unique()}/{len(tickers)} tickers[/green]")

    if "wiki" in want:
        from trading_system.ingestion.wiki_pageviews import collect_wiki_history
        if names is None:
            from trading_system.ingestion.gdelt_news import company_names
            names = company_names()
        rprint(f"[cyan]Wiki backfill:[/cyan] {len(tickers)} tickers")
        w = collect_wiki_history(tickers, names=names, start=start,
                                 cache_dir=silver / "wiki_cache", **cov)
        if not w.is_empty():
            w.write_parquet(silver / "wiki_history.parquet", compression="zstd")
            rprint(f"[green]  wiki → {w.height:,} ticker-days, {w['ticker'].n_unique()}/{len(tickers)} tickers[/green]")

    rprint("[green]backfill-history complete — run `ts features` to fold these into the matrix.[/green]")


@app.command()
def backtest(
    strategy: str = typer.Argument("momentum_rotation"),
    config: str = "configs/default.yaml",
    universe: str = UNIVERSE_OPT,
):
    """Backtest a named strategy on the gold features.

    ``ml_ranker`` backtests the trained model itself: it loads the walk-forward
    OOS predictions written by ``ts train`` (data/gold/predictions.parquet) and
    trades top-k by score — the model's actual equity curve, not just its IC.
    """
    if strategy != "ml_ranker" and strategy not in STRATS:
        raise typer.BadParameter(
            f"Unknown strategy: {strategy}. Options: {list(STRATS) + ['ml_ranker']}")
    cfg = get_config(config).use_universe(universe)
    ohlcv = pl.read_parquet(cfg.path("data_bronze") / "ohlcv_daily.parquet")
    feats_path = cfg.path("data_gold") / "features.parquet"
    feat = pl.read_parquet(feats_path) if feats_path.exists() else build_feature_matrix(ohlcv)

    if strategy == "ml_ranker":
        preds_path = cfg.path("data_gold") / "predictions.parquet"
        if not preds_path.exists():
            raise typer.BadParameter(
                "ml_ranker needs data/gold/predictions.parquet — run `ts train` first.")
        strat = MLRankerStrategy(predictions=pl.read_parquet(preds_path))
    else:
        strat = STRATS[strategy]()
    weights = strat.generate_signals(feat)
    cost = CostModel(
        commission_bps=cfg["backtest"]["commission_bps"],
        slippage_bps=cfg["backtest"]["slippage_bps"],
        spread_bps=cfg["backtest"]["spread_bps"],
        impact_coeff_bps=cfg["backtest"].get("impact_coeff_bps", 0.0),
    )
    res = run_vectorized_backtest(
        ohlcv, weights, cost=cost,
        signal_delay_days=cfg["backtest"]["signal_delay_days"],
        initial_cash=cfg["backtest"]["initial_cash"],
        max_position_weight=cfg["backtest"]["max_position_weight"],
        max_gross_exposure=cfg["backtest"]["max_gross_exposure"],
        benchmark=cfg["universe"]["benchmark"],
    )
    metrics = compute_metrics(
        res.daily["net_ret"].to_numpy(),
        turnover=res.daily["turnover"].to_numpy(),
        benchmark=res.benchmark_ret["ret"].to_numpy() if res.benchmark_ret is not None else None,
    )
    rprint(summarize(metrics))


@app.command()
def train(config: str = "configs/default.yaml"):
    """Walk-forward train 14-model ensemble over the feature matrix."""
    from rich.table import Table
    from rich.console import Console
    import json as _json
    import time as _time

    from trading_system.models.model_registry import save_model as _save_model, save_ensemble_report

    cfg = get_config(config)
    feat = pl.read_parquet(cfg.path("data_gold") / "features.parquet")

    _BASE14 = [
        "mom_5d", "mom_20d", "mom_60d", "mom_120d", "mom_12m1m",
        "vol_20d", "vol_60d", "rsi_14", "rel_vol_20",
        "sma_gap_50", "sma_gap_200", "breakout_20", "dd_from_high_60",
        "excess_ret_1d",
    ]
    # Columns that must never be features: identifiers, raw price/level fields
    # (non-stationary), and the forward-return targets.
    _NON_FEATURES = {
        "date", "ticker", "open", "high", "low", "close", "adj_close", "volume",
        "forward_return_5d", "forward_return_20d",
        "sma_10", "sma_20", "sma_50", "sma_200", "atr_14",
        "avg_dollar_volume_20", "bench_ret_1d",
    }
    feat_cfg = cfg["model"].get("feature_columns", "base14")
    if feat_cfg == "wide":
        cols = [c for c, dt in zip(feat.columns, feat.dtypes)
                if c not in _NON_FEATURES and dt.is_numeric()]
    elif isinstance(feat_cfg, list):
        cols = feat_cfg
    else:
        cols = _BASE14
    spec = FeatureSpec(
        feature_columns=cols,
        target=cfg["model"]["target"],
        xsec_neutralize=bool(cfg["model"].get("xsec_neutralize", False)),
    )
    spec.feature_columns = [c for c in spec.feature_columns if c in feat.columns]
    wf = cfg["model"]["walk_forward"]

    fold_records, oos, metrics_df = train_walk_forward(
        feat, spec,
        train_years=wf["train_years"],
        test_years=wf["test_years"],
        step_years=wf["step_years"],
        purge_days=wf.get("purge_days", 5),
        embargo_days=wf.get("embargo_days", 5),
    )

    # Save OOS predictions
    out = cfg.path("data_gold") / "predictions.parquet"
    oos.write_parquet(out, compression="zstd")
    rprint(f"[green]Wrote {len(oos)} OOS predictions to {out}[/green]")

    if not fold_records:
        rprint("[yellow]No folds completed — check feature data range.[/yellow]")
        return

    # ── Aggregate metrics across folds ──────────────────────────────────
    agg = (
        metrics_df
        .group_by("model")
        .agg([
            pl.col("ic").mean().alias("ic_mean"),
            pl.col("ic").std().alias("ic_std"),
            pl.col("mae").mean().alias("mae_mean"),
            pl.col("r2").mean().alias("r2_mean"),
            pl.col("weight").mean().alias("weight_mean"),
        ])
        .sort("ic_mean", descending=True)
    )

    # ── Rich comparative table ──────────────────────────────────────────
    console = Console()
    table = Table(title="Model Comparison (averaged across walk-forward folds)", show_lines=True)
    table.add_column("Model", style="cyan", no_wrap=True)
    table.add_column("IC (mean)", justify="right")
    table.add_column("IC (std)", justify="right")
    table.add_column("MAE", justify="right")
    table.add_column("R²", justify="right")
    table.add_column("Blend Weight", justify="right")

    for row in agg.to_dicts():
        ic = row["ic_mean"]
        color = "green" if ic > 0.02 else ("yellow" if ic > 0 else "red")
        is_ensemble = row["model"].startswith("ensemble_")
        style = "bold" if is_ensemble else ""
        table.add_row(
            f"{'★ ' if is_ensemble else ''}{row['model']}",
            f"[{color}]{ic:+.4f}[/{color}]",
            f"{row['ic_std']:.4f}" if row["ic_std"] else "—",
            f"{row['mae_mean']:.6f}",
            f"{row['r2_mean']:+.4f}",
            f"{row['weight_mean']:.4f}" if row["weight_mean"] else "—",
            style=style,
        )
    console.print(table)

    # ── Save ensemble + best individual to registry ──────────────────────
    last_fold = fold_records[-1]
    ensemble = last_fold["ensemble"]
    reg_path = cfg.path("reports") / "models"
    stamp = int(_time.time())

    # Save full ensemble object
    ensemble_name = f"ensemble_{stamp}"
    _save_model(
        ensemble,
        name=ensemble_name,
        feature_columns=spec.feature_columns,
        target=spec.target,
        metadata={
            "model_type": "ensemble",
            "n_folds": len(fold_records),
            "best_variant": last_fold["best_variant"],
            "oos_rows": len(oos),
            "blend_weights": last_fold["blend_weights"],
        },
        registry=reg_path,
    )
    rprint(f"[green]Ensemble saved -> {reg_path / ensemble_name}[/green]")

    # Save comparative report
    metrics_rows = metrics_df.to_dicts()
    agg_rows = agg.to_dicts()
    report_path = save_ensemble_report(
        {"per_fold": metrics_rows, "aggregated": agg_rows},
        cfg.path("reports") / "model_comparison.json",
    )
    rprint(f"[green]Model comparison -> {report_path}[/green]")

    # SHAP summary from best tree model (lgbm in ensemble)
    lgbm_model = ensemble._models.get("lgbm")
    if lgbm_model is not None:
        try:
            sh = compute_shap_summary(lgbm_model, feat, spec.feature_columns)
            sh_out = cfg.path("reports") / "shap_summary.csv"
            sh_out.parent.mkdir(parents=True, exist_ok=True)
            sh.write_csv(sh_out)
            rprint(f"SHAP summary -> {sh_out}")
        except Exception as e:
            rprint(f"[yellow]SHAP summary skipped: {e}[/yellow]")


@app.command("train-intervals")
def train_intervals(config: str = "configs/default.yaml"):
    """Train conformalized quantile models for multi-horizon price bounds."""
    from trading_system.models.intervals import train_interval_models

    cfg = get_config(config)
    feat = pl.read_parquet(cfg.path("data_gold") / "features.parquet")
    feature_columns = [c for c in [
        "mom_5d", "mom_20d", "mom_60d", "mom_120d", "mom_12m1m",
        "vol_20d", "vol_60d", "rsi_14", "rel_vol_20",
        "sma_gap_50", "sma_gap_200", "breakout_20", "dd_from_high_60",
        "excess_ret_1d",
        # macro levels now available to the bound models too
        "macro_ust_10y", "macro_yield_curve", "macro_vix", "macro_hy_oas",
        "macro_vix_z_252", "macro_hy_oas_z_252",
    ] if c in feat.columns]

    bcfg = cfg.get("bounds", {}) or {}
    bundle = train_interval_models(
        feat, feature_columns,
        horizons=tuple(bcfg.get("horizons_days", (5, 21, 63, 126, 252))),
        quantiles=tuple(bcfg.get("quantiles", (0.05, 0.25, 0.5, 0.75, 0.95))),
        alpha=float(bcfg.get("conformal_alpha", 0.10)),
    )
    out = bundle.save(cfg.path("reports") / "models" / "intervals")
    rprint(f"[green]Interval bundle saved -> {out}[/green]")
    rprint("[bold]Out-of-sample coverage (target "
           f"{1 - bundle.alpha:.0%}):[/bold]")
    for h in bundle.horizons:
        cov = bundle.coverage.get(h)
        if cov is None:
            continue
        color = "green" if abs(cov - (1 - bundle.alpha)) < 0.05 else "yellow"
        rprint(f"  {h:>3}d: [{color}]{cov:.1%}[/{color}]  (conformal Q={bundle.conformal_q.get(h, 0):.4f})")


@app.command("train-forecast")
def train_forecast(
    config: str = "configs/default.yaml",
    horizons: str = typer.Option("21,63,126,252", help="comma-sep trading-day horizons"),
    n_splits: int = typer.Option(5, help="purged walk-forward folds"),
    groups: str = typer.Option("", help="feature-reserve groups (comma-sep); empty=all"),
    models: str = typer.Option(
        "", help="families: subset of lgbm,xgb,hist_gbm,ridge,lstm,gru,rnn "
                 "(empty = tabular default; this REPLACES the default, not adds)"),
    all_models: bool = typer.Option(
        False, "--all", help="train EVERY family incl. deep sequence models (needs torch/.[deep])"),
    lookback: int = typer.Option(64, help="lookback window for sequence models"),
    epochs: int = typer.Option(40, help="max epochs for sequence models"),
    neutralize: bool = typer.Option(
        False, "--neutralize", help="market-neutral target: learn pure stock-selection (demean per date)"),
    universe_weight: float = typer.Option(
        0.5, help="model-selection blend: 0=general perf only, 1=your-universe only"),
    priority_universe: str = typer.Option(
        "core", help="universe whose ICIR is weighted in selection (alias or path)"),
    cv: str = typer.Option(
        "walkforward", help="cross-validation: walkforward | cpcv (combinatorial purged)"),
    no_screen: bool = typer.Option(
        False, "--no-screen",
        help="disable futility pruning (by default, families whose running mean IC "
             "is ≤0 or <35% of the leader's after 2 folds skip their remaining folds)"),
):
    """Train + rigorously evaluate long-horizon forecasters; save best to models_store/.

    Purged+embargoed walk-forward CV, ranked by ICIR, gated by a label-shuffle
    leakage test. Also (re)trains the conformal interval bundle on the reserve.

    By default trains the 4 tabular families (lgbm, xgb, hist_gbm, ridge).
    Sequence models (lstm/gru/rnn) compete head-to-head under the same CV — add
    them with ``--all`` (every family) or an explicit ``--models`` list (which
    REPLACES the default). Deep models need ``pip install -e '.[deep]'`` and use
    CUDA/MPS automatically.
    """
    from rich.table import Table
    from rich.console import Console
    from trading_system.utils import get_compute_profile
    from trading_system.features.reserve import resolve_reserve
    from trading_system.models.forecast_train import train_all_horizons
    from trading_system.models.intervals import train_interval_models
    from trading_system.models.store import default_store, save_forecast_results, copy_interval_bundle

    cfg = get_config(config)
    prof = get_compute_profile()
    rprint(f"[cyan]compute:[/cyan] {prof.summary()}")

    feat = pl.read_parquet(cfg.path("data_gold") / "features.parquet")
    grp = [g.strip() for g in groups.split(",") if g.strip()] or None
    feat_cols = resolve_reserve(feat, groups=grp)
    rprint(f"[cyan]feature reserve:[/cyan] {len(feat_cols)} features"
           + (f" (groups: {grp})" if grp else " (all groups)"))
    if len(feat_cols) < 5:
        rprint("[red]Too few features resolved — run `ts features` first.[/red]")
        raise typer.Exit(1)

    hz = tuple(int(h) for h in horizons.split(",") if h.strip())
    if all_models:
        from trading_system.models.forecast_train import TABULAR_MODELS
        from trading_system.models.sequence import SEQUENCE_MODELS, torch_available
        mdl = list(TABULAR_MODELS) + list(SEQUENCE_MODELS)
        if not torch_available():
            rprint("[yellow]--all: torch not installed — sequence models will be skipped "
                   "(pip install -e '.[deep]'). Training tabular families only.[/yellow]")
    else:
        mdl = [m.strip() for m in models.split(",") if m.strip()] or None
    if mdl:
        rprint(f"[cyan]model families:[/cyan] {mdl}")

    # Priority universe for universe-weighted selection (the names you actually trade)
    priority: set[str] = set()
    if universe_weight > 0:
        try:
            pcfg = get_config(config).use_universe(priority_universe)
            priority = {t.upper() for t in pcfg["universe"]["tickers"]}
            rprint(f"[cyan]selection blend:[/cyan] {1-universe_weight:.0%} general + "
                   f"{universe_weight:.0%} your universe ('{priority_universe}', {len(priority)} names)")
        except Exception as e:
            rprint(f"[yellow]priority universe '{priority_universe}' unavailable ({e}); "
                   f"selecting on general performance.[/yellow]")
    if neutralize:
        rprint("[cyan]target:[/cyan] market-neutral (per-date demeaned) — pure cross-sectional selection")

    if cv == "cpcv":
        rprint("[cyan]CV:[/cyan] combinatorial purged (many paths → robust ICIR distribution)")
    results = train_all_horizons(
        feat, feat_cols, horizons=hz, n_splits=n_splits,
        models=mdl, lookback=lookback, seq_epochs=epochs,
        neutralize=neutralize, priority_tickers=(priority or None),
        universe_weight=universe_weight, cv_mode=cv, screen=not no_screen,
    )
    if not results:
        rprint("[red]No horizons trained.[/red]")
        raise typer.Exit(1)

    # ── Summary table ────────────────────────────────────────────────────────
    console = Console()
    t = Table(title="Forecast models — purged walk-forward (blended ICIR selection)", show_lines=True)
    for c in ["Horizon", "Best", "ICIR", "univ", "Deflated", "IC", "Hit", "Leak", "Deflate"]:
        t.add_column(c, justify="right")
    for h, res in results.items():
        b = res.per_model.get(res.best_model_name, {})
        lk = res.leakage_gate.get("pass")
        lk_s = "[green]PASS[/green]" if lk else ("[red]FAIL[/red]" if lk is False else "—")
        df = res.deflation
        df_s = "[green]PASS[/green]" if df.get("pass") else ("[red]FAIL[/red]" if df.get("pass") is False else "—")
        icir = b.get("icir", 0)
        t.add_row(
            f"{h}d", res.best_model_name,
            f"[{'green' if icir>0.3 else 'yellow' if icir>0 else 'red'}]{icir:.2f}[/]",
            f"{b.get('univ_icir',0):.2f}", f"{df.get('deflated_icir',0):+.2f}",
            f"{b.get('ic_mean',0):+.3f}", f"{b.get('hit_rate',0):.1%}", lk_s, df_s,
        )
    console.print(t)

    store = default_store(cfg.project_root)
    save_forecast_results(results, store, compute_summary=prof.summary(), train_config={
        "neutralize": neutralize,
        "universe_weight": universe_weight,
        "priority_universe": priority_universe if priority else None,
        "n_features": len(feat_cols),
    })
    rprint(f"[green]Best models saved → {store}/forecast/[/green]")

    # ── Conformal interval bundle on the same reserve ────────────────────────
    try:
        bcfg = cfg.get("bounds", {}) or {}
        bundle = train_interval_models(
            feat, feat_cols,
            horizons=tuple(bcfg.get("horizons_days", (5, 21, 63, 126, 252))),
            quantiles=tuple(bcfg.get("quantiles", (0.05, 0.25, 0.5, 0.75, 0.95))),
            alpha=float(bcfg.get("conformal_alpha", 0.10)),
        )
        bundle.save(cfg.path("reports") / "models" / "intervals")
        copy_interval_bundle(cfg.path("reports") / "models", store)
        rprint(f"[green]Interval bundle trained + copied to store "
               f"(coverage { {h: round(c,2) for h,c in bundle.coverage.items()} }).[/green]")
    except Exception as e:
        rprint(f"[yellow]Interval bundle step skipped: {e}[/yellow]")


@app.command()
def bounds(
    ticker: str,
    config: str = "configs/default.yaml",
):
    """Show lower/median/upper price bounds for a ticker across horizons."""
    from rich.table import Table
    from rich.console import Console
    from trading_system.decision.analyze import _load_or_build_features
    from trading_system.decision.bounds import compute_bounds

    cfg = get_config(config)
    ticker = ticker.upper()
    ohlcv, features = _load_or_build_features(cfg)
    last_date = features["date"].max()
    row = features.filter((pl.col("ticker") == ticker) & (pl.col("date") == last_date))
    if row.is_empty():
        rprint(f"[red]No feature row for {ticker}.[/red]")
        raise typer.Exit(1)
    last_price = float(row["adj_close"][0]) if "adj_close" in row.columns else 0.0
    score = 0.0
    b = compute_bounds(cfg, ticker, features, ohlcv, last_price, score)
    if not b:
        rprint(f"[red]Could not compute bounds for {ticker}.[/red]")
        raise typer.Exit(1)

    console = Console()
    t = Table(title=f"{ticker} price bounds — {b.get('method')} (last ${last_price:.2f})")
    for col in ["Horizon", "Low", "Median", "High", "Low %", "Med %", "High %"]:
        t.add_column(col, justify="right")
    for label, h in b["horizons"].items():
        p, r = h["price"], h["return"]
        t.add_row(
            label, f"${p['lo']:.2f}", f"${p['median']:.2f}", f"${p['hi']:.2f}",
            f"{r['lo']*100:+.1f}%", f"{r['median']*100:+.1f}%", f"{r['hi']*100:+.1f}%",
        )
    console.print(t)


@app.command()
def picks(
    config: str = "configs/default.yaml",
    horizon: int = typer.Option(252, help="forecast horizon in trading days (5/21/63/126/252)"),
    top: int = typer.Option(20, help="how many top-ranked names to plan"),
    min_score: float = typer.Option(0.0, help="minimum forecast score to include"),
    write: bool = typer.Option(False, "--write", help="also write reports/picks/*.md + .json"),
    universe: str = UNIVERSE_OPT,
):
    """Long-term buy plan: what to buy, at what entry / target / stop, ranked.

    Ranks the universe by the committed models_store/ forecaster at ``horizon``
    and attaches each name's calibrated price band (entry, add-on-dip, median &
    stretch targets, conformal stop, reward/risk, timing).
    """
    from rich.table import Table
    from rich.console import Console
    from trading_system.decision.longterm import build_longterm_picks, write_picks

    cfg = get_config(config).use_universe(universe)
    try:
        plan = build_longterm_picks(cfg, horizon=horizon, top_n=top, min_score=min_score)
    except FileNotFoundError as e:
        rprint(f"[red]{e}[/red]")
        raise typer.Exit(1)

    lk = plan["model_leak_pass"]
    lk_s = "[green]leak-gate PASS[/green]" if lk else ("[red]leak-gate FAIL — treat as low-confidence[/red]" if lk is False else "leak-gate —")
    rprint(f"[bold]Long-term picks · {plan['horizon_label']} · model={plan['model']}[/bold] "
           f"· as of {plan['as_of']} · {lk_s}")
    if not plan["picks"]:
        rprint("[yellow]No names cleared the score threshold.[/yellow]")
        raise typer.Exit()

    console = Console()
    t = Table(show_lines=False)
    for c in ["#", "Ticker", "Score", "Entry", "Add≤", "Median", "Stretch", "Stop", "Up%", "Dn%", "R/R", "Timing"]:
        t.add_column(c, justify="right")
    for i, p in enumerate(plan["picks"], 1):
        rr = p["reward_risk"]
        rr_c = "green" if (rr and rr >= 2) else ("yellow" if rr and rr >= 1 else "red")
        t.add_row(
            str(i), f"[bold]{p['ticker']}[/bold]", f"{p['score']:+.4f}",
            f"${p['entry']:.2f}", f"${p['add_on_dip_below']:.2f}", f"${p['median_target']:.2f}",
            f"${p['stretch_target']:.2f}", f"${p['invalidation_stop']:.2f}",
            f"[green]{p['upside_pct']*100:+.0f}%[/green]", f"[red]{p['downside_pct']*100:+.0f}%[/red]",
            f"[{rr_c}]{rr if rr is not None else '—'}[/{rr_c}]", p["timing"],
        )
    console.print(t)
    rprint("[dim]⚠ Universe is today's constituents — survivorship-biased. Forecast is "
           "model-implied; size to the stop, not the target.[/dim]")
    if write:
        md = write_picks(cfg, plan)
        rprint(f"[green]Wrote {md}[/green]")


@app.command("train-meta")
def train_meta(
    config: str = "configs/default.yaml",
    horizons: str = typer.Option("", help="comma-sep horizons (empty = every horizon with an OOS pseudo-ledger)"),
    n_splits: int = typer.Option(5, help="purged walk-forward folds for the meta CV"),
):
    """Meta-labeling: train P(forecast is right | market state) per horizon.

    Uses the pseudo-ledger written by `ts train-forecast` (the winning
    family's out-of-sample predictions across all CV folds) to train a
    second-stage classifier on the nonlinear/state fingerprint. `ts invest`
    then sizes positions by weight × P(right). Probabilities are isotonic-
    calibrated on purged OOS folds — they mean what they say.
    """
    from rich.table import Table
    from rich.console import Console
    from trading_system.models.meta import train_meta_for_horizon, save_meta

    cfg = get_config(config)
    store = cfg.project_root / "models_store"
    gold = cfg.path("data_gold") / "features.parquet"
    if not gold.exists():
        rprint("[red]No gold features — run `ts features` first.[/red]")
        raise typer.Exit(1)
    feat = pl.read_parquet(gold)

    if horizons.strip():
        hz = [int(h) for h in horizons.split(",") if h.strip()]
    else:
        hz = sorted(
            int(p.parent.name[:-1])
            for p in (store / "forecast").glob("*d/oos_predictions.parquet")
        )
    if not hz:
        rprint("[red]No OOS pseudo-ledger found — retrain first: "
               "`ts train-forecast` now writes forecast/<h>d/oos_predictions.parquet.[/red]")
        raise typer.Exit(1)

    console = Console()
    t = Table(title="Meta-labeling — P(forecast right | state), purged OOS")
    for c in ["Horizon", "Rows", "AUC", "Base hit", "Brier skill",
              "Top−bottom decile", "Verdict"]:
        t.add_column(c, justify="right")
    trained = 0
    for h in hz:
        oos_path = store / "forecast" / f"{h}d" / "oos_predictions.parquet"
        if not oos_path.exists():
            rprint(f"[yellow]{h}d: no oos_predictions.parquet — skipping "
                   "(retrain this horizon first).[/yellow]")
            continue
        try:
            bundle = train_meta_for_horizon(
                pl.read_parquet(oos_path), feat, h, n_splits=n_splits)
        except ValueError as e:
            rprint(f"[yellow]{h}d: {e}[/yellow]")
            continue
        save_meta(bundle, h, store)
        m = bundle["metrics"]
        auc = m["auc_mean"] or 0.0
        lift = m["top_minus_bottom_decile"]
        useful = auc >= 0.53 and (lift or 0) > 0.02
        t.add_row(
            f"{h}d", str(m["n_rows"]),
            f"{auc:.3f}", f"{m['base_hit_rate']:.1%}",
            f"{m['brier_skill']:+.3f}" if m["brier_skill"] is not None else "—",
            f"{lift:+.1%}",
            "[green]USEFUL[/green]" if useful else "[yellow]WEAK — sizing impact will be mild[/yellow]",
        )
        trained += 1
    console.print(t)
    if trained:
        rprint(f"[green]Saved {trained} meta model(s) → models_store/meta/ — "
               "`ts invest` now sizes by weight × P(right).[/green]")


@app.command()
def invest(
    budget: float = typer.Argument(..., help="dollar budget to deploy right now"),
    config: str = "configs/default.yaml",
    top: int = typer.Option(8, help="max number of names in the tranche"),
    max_weight: float = typer.Option(0.25, help="per-name cap as a fraction of the tranche"),
    min_position: float = typer.Option(50.0, help="drop allocations smaller than this ($)"),
    no_flags: bool = typer.Option(False, "--no-flags", help="skip the live flag board (no composite gating)"),
    no_record: bool = typer.Option(False, "--no-record", help="don't log the plan to the decision ledger"),
    write: bool = typer.Option(False, "--write", help="also write reports/invest/*.md + .json"),
    portfolio: str = typer.Option("", "--portfolio", "-p", help="book this plan's fills into a named virtual portfolio (see 'ts tab')"),
    moonshot: float = typer.Option(0.0, "--moonshot", help="fraction of the tranche (0-0.3) for the speculative discovery sleeve"),
    universe: str = UNIVERSE_OPT,
):
    """Budget → buy plan: what to buy, how many shares, and how long to hold.

    Blends every committed forecaster horizon into one conviction (weighted by
    honest ICIR), picks each name's hold horizon from its calibrated band,
    gates through playbook compliance + the composite flag board, sizes with
    RMT-cleaned HRP × Kelly, and logs each position to the decision ledger.
    `--moonshot` carves out a capped speculative sleeve from `ts discover`;
    `--portfolio` books the fills into a named tab so `ts tab` can answer
    whether the plans actually make money vs just buying SPY.
    """
    from rich.table import Table
    from rich.console import Console
    from trading_system.decision.invest import build_invest_plan, write_invest_plan

    cfg = get_config(config).use_universe(universe)
    try:
        plan = build_invest_plan(
            cfg, budget=budget, top_n=top, max_weight=max_weight,
            min_position=min_position, use_flags=not no_flags,
            record=not no_record, moonshot_frac=moonshot,
        )
    except (FileNotFoundError, RuntimeError) as e:
        rprint(f"[red]{e}[/red]")
        raise typer.Exit(1)

    comp = plan.get("composite") or {}
    comp_s = f"{comp.get('color', 'n/a')} → deploy {plan['deployment_fraction']:.0%}"
    rprint(f"[bold]Invest plan · ${plan['budget']:,.0f}[/bold] · as of {plan['as_of']} "
           f"· composite {comp_s}")
    rprint(f"Invested [green]${plan['invested']:,.2f}[/green] · "
           f"cash reserve [yellow]${plan['cash_reserve']:,.2f}[/yellow]"
           + (f" · ledger +{plan['ledger_recorded']}" if plan.get("ledger_recorded") else ""))
    if not plan["positions"]:
        rprint("[yellow]Nothing clears the gates today — hold cash.[/yellow]")
    else:
        console = Console()
        t = Table(show_lines=False)
        for c in ["#", "Ticker", "$", "Shares", "Wt", "Entry", "Median", "Stretch",
                  "Stop", "Hold", "Ann.Edge", "P✓", "Timing"]:
            t.add_column(c, justify="right")
        for i, s in enumerate(plan["positions"], 1):
            mp = s.get("meta_p")
            mp_c = "green" if (mp or 0) >= 0.55 else ("yellow" if (mp or 0) >= 0.45 else "red")
            t.add_row(
                str(i), f"[bold]{s['ticker']}[/bold]", f"${s['dollars']:,.0f}",
                f"{s['shares']:.3f}", f"{s['weight']*100:.1f}%", f"${s['entry']:.2f}",
                f"${s['median_target']:.2f}", f"${s['stretch_target']:.2f}",
                f"[red]${s['stop']:.2f}[/red]", s["hold"],
                f"[green]{s['annualized_edge']*100:+.0f}%[/green]",
                f"[{mp_c}]{mp:.0%}[/{mp_c}]" if mp is not None else "—",
                s["timing"],
            )
        if plan.get("meta_applied"):
            rprint("[dim]P✓ = calibrated P(the call is right | market state) — "
                   "meta-labeling; sizes are scaled by it.[/dim]")
        console.print(t)
        for s in plan["positions"]:
            for w in s.get("warnings", []):
                rprint(f"[yellow]⚠ {s['ticker']}: {w}[/yellow]")
    sleeve = plan.get("moonshot") or []
    if sleeve:
        t = Table(title="Moonshot sleeve (speculative)", show_lines=False)
        for c in ["#", "Ticker", "Cat", "$", "Shares", "Entry", "Median",
                  "Stretch", "Stop", "Score"]:
            t.add_column(c, justify="right")
        for i, s in enumerate(sleeve, 1):
            t.add_row(
                str(i), f"[bold]{s['ticker']}[/bold]", s["category"],
                f"${s['dollars']:,.0f}", f"{s['shares']:.3f}", f"${s['entry']:.2f}",
                f"${s['median_target']:.2f}", f"${s['stretch_target']:.2f}",
                f"[red]${s['stop']:.2f}[/red]", f"{s['conviction']:.2f}",
            )
        Console().print(t)
        for s in sleeve:
            for w in s.get("warnings", []):
                rprint(f"[yellow]⚠ {s['ticker']}: {w}[/yellow]")
    if plan.get("skipped"):
        rprint("[dim]Not bought: " + " · ".join(
            f"{s['ticker']} ({s['reason']})" for s in plan["skipped"][:8]) + "[/dim]")
    rprint("[dim]⚠ Survivorship-biased universe; review at stop/target; not financial advice.[/dim]")
    if write:
        md = write_invest_plan(cfg, plan)
        rprint(f"[green]Wrote {md}[/green]")
    if portfolio:
        # money-level accountability: book the fills so `ts tab` can score them
        from trading_system.execution.tranches import book_fills

        from trading_system.execution.tranches import load_book
        try:
            n_before = len(load_book(cfg, portfolio).get("fills", []))
            if plan["positions"]:
                book_fills(cfg, portfolio, plan["positions"], as_of=plan["as_of"],
                           spy_close=plan["benchmark_close"], source="invest",
                           cash_reserve=plan["cash_reserve"],
                           plan_id=plan["generated_at"])
            if sleeve:
                book_fills(cfg, portfolio, sleeve, as_of=plan["as_of"],
                           spy_close=plan["benchmark_close"], source="moonshot",
                           cash_reserve=0.0, plan_id=plan["generated_at"])
            booked = len(load_book(cfg, portfolio).get("fills", [])) - n_before
        except ValueError as e:
            rprint(f"[red]{e}[/red]")
            raise typer.Exit(1)
        if booked:
            rprint(f"[green]Booked {booked} fills into portfolio {portfolio} — "
                   f"track with ts tab {portfolio}[/green]")
        else:
            rprint("[yellow]Nothing to book — the plan has no positions.[/yellow]")


@app.command()
def discover(
    config: str = "configs/default.yaml",
    top: int = typer.Option(12, help="max number of ranked moonshot picks"),
    lookback: int = typer.Option(120, help="EDGAR lookback days"),
    write: bool = typer.Option(False, "--write", help="also write reports/discover/*.md + .json"),
    no_record: bool = typer.Option(False, "--no-record", help="don't log picks to the decision ledger"),
):
    """Moonshot discovery: spinoffs, new listings and igniting sleepers.

    Pools EDGAR structural freshness (spinoffs / new listings / IPOs the
    market hasn't finished pricing) with under-covered in-universe sleepers
    whose attention is igniting, then ranks by the lopsidedness of each
    name's bootstrap 12m band. Candidates feed `ts invest --moonshot` and
    are ledgered under source='moonshot' so the sleeve is judged by its own
    calibration, not by stories.
    """
    from rich.table import Table
    from rich.console import Console
    from trading_system.decision.discover import build_discovery, write_discovery

    cfg = get_config(config)
    try:
        plan = build_discovery(cfg, top_n=top, lookback_days=lookback,
                               record=not no_record)
    except (FileNotFoundError, RuntimeError) as e:
        rprint(f"[red]{e}[/red]")
        raise typer.Exit(1)

    rprint(f"[bold]Moonshot discovery[/bold] · as of {plan['as_of']} · "
           f"EDGAR fresh {plan['n_fresh']} · sleepers screened {plan['n_sleepers']}"
           + (f" · ledger +{plan['ledger_recorded']}" if plan.get("ledger_recorded") else ""))
    if not plan["picks"]:
        rprint("[yellow]No band-able moonshot candidates today — see the watchlist below.[/yellow]")
    else:
        t = Table(show_lines=False)
        for c in ["#", "Ticker", "Cat", "Score", "Price", "12m Lo/Med/Hi", "Asym", "Signal"]:
            t.add_column(c, justify="right")
        for i, p in enumerate(plan["picks"], 1):
            a = p["asym"]
            sig = p.get("filed") or (
                f"ignition z={p['ignition_z']:+.2f}"
                if p.get("ignition_z") is not None else "—")
            t.add_row(
                str(i), f"[bold]{p['ticker']}[/bold]", p["category"],
                f"{p['moonshot_score']:.2f}", f"${p['last_price']:.2f}",
                f"[red]{a['lo']:+.0%}[/red] / {a['median']:+.0%} / [green]{a['hi']:+.0%}[/green]",
                f"{a['asym']:.1f}", str(sig),
            )
        Console().print(t)
    for w in plan.get("watchlist", []):
        rprint(f"[dim]watch: {w['ticker']} ({w['category']}) — {w['status']}[/dim]")
    rprint(f"[dim]{plan['note']}[/dim]")
    if write:
        md = write_discovery(cfg, plan)
        rprint(f"[green]Wrote {md}[/green]")


@app.command()
def ledger(
    config: str = "configs/default.yaml",
    resolve: bool = typer.Option(False, "--resolve", help="score matured predictions against realised prices first"),
    recent: int = typer.Option(10, help="how many recent predictions to list"),
):
    """The system's scored track record: hit rate, band coverage, conviction IC.

    Every `ts invest` position is a falsifiable prediction; once its hold
    horizon elapses, `--resolve` scores it. This is how the system learns
    whether its own advice works — and how much to trust each horizon.
    """
    from rich.table import Table
    from rich.console import Console
    from trading_system.monitoring.ledger import (
        resolve_ledger, calibration_report, load_ledger,
    )

    cfg = get_config(config)
    if resolve:
        counts = resolve_ledger(cfg)
        rprint(f"[green]Resolved {counts['resolved']}[/green] · "
               f"pending {counts['pending']} · total {counts['total']}")
    rep = calibration_report(cfg)
    if rep["n_predictions"] == 0:
        rprint("[yellow]Ledger is empty — run `ts invest <budget>` to start the track record.[/yellow]")
        raise typer.Exit()
    rprint(f"[bold]Decision ledger[/bold] · {rep['n_predictions']} predictions · "
           f"{rep['n_resolved']} resolved · {rep['n_pending']} pending")
    if rep["groups"]:
        console = Console()
        t = Table(title="Calibration by horizon (resolved only)")
        for c in ["Source", "Horizon", "N", "Hit rate", "Band coverage (target ~90%)",
                  "Avg forecast", "Avg realized", "Conviction IC"]:
            t.add_column(c, justify="right")
        for g in rep["groups"]:
            hit = g["hit_rate"]
            hit_c = "green" if hit >= 0.55 else ("yellow" if hit >= 0.45 else "red")
            cov = g["band_coverage"]
            t.add_row(
                g["source"], f"{g['horizon_days']}d", str(g["n"]),
                f"[{hit_c}]{hit:.0%}[/{hit_c}]",
                f"{cov:.0%}" if cov is not None else "—",
                f"{g['avg_forecast']*100:+.1f}%" if g["avg_forecast"] is not None else "—",
                f"{g['avg_realized']*100:+.1f}%",
                f"{g['conviction_ic']:+.2f}" if g["conviction_ic"] is not None else "—",
            )
        console.print(t)
    df = load_ledger(cfg)
    if not df.is_empty() and recent > 0:
        rows = df.sort("created_at", descending=True).head(recent).to_dicts()
        rprint("[bold]Recent predictions[/bold]")
        for r in rows:
            status = ("[green]HIT[/green]" if r.get("hit") else "[red]MISS[/red]") \
                if r.get("realized_return") is not None else "[dim]open[/dim]"
            rr = r.get("realized_return")
            rprint(f"  {str(r.get('as_of'))[:10]} {r['ticker']:<6} {r['horizon_days']:>4}d "
                   f"entry ${r.get('entry_price', 0):.2f} → "
                   + (f"{rr*100:+.1f}% {status}" if rr is not None else f"{status}"))


@app.command()
def tab(
    name: str = typer.Argument("", help="portfolio name; empty = summary of all"),
    config: str = "configs/default.yaml",
):
    """Running P&L tab of the named virtual portfolios vs a SPY counterfactual.

    `ts invest <budget> --portfolio <name>` books each plan's fills into a
    named paper book; this marks every book to the latest local close and
    shows the question the prediction ledger can't answer: did the decisions
    actually make money — and did they beat just buying SPY with the same
    dollars on the same day?
    """
    from rich.table import Table
    from rich.console import Console
    from trading_system.execution.tranches import mark_all, mark_to_market

    cfg = get_config(config)
    console = Console()

    if not name:
        books = mark_all(cfg, fetch_missing=True)
        if not books:
            rprint("[yellow]No portfolios yet — book one with "
                   "`ts invest <budget> --portfolio <name>`.[/yellow]")
            raise typer.Exit()
        t = Table(show_lines=False)
        for c in ["Portfolio", "Fills", "Since", "Cost", "Value", "P&L $",
                  "P&L %", "SPY %", "Alpha $", "As of"]:
            t.add_column(c, justify="right")
        for b in books:
            if b.get("error"):
                t.add_row(f"[bold]{b['name']}[/bold]", str(b.get("n_fills", 0)),
                          *["—"] * 7, f"[yellow]{b['error']}[/yellow]")
                continue
            if not b.get("n_fills"):
                t.add_row(f"[bold]{b['name']}[/bold]", "0",
                          *["—"] * 7, "[dim]empty[/dim]")
                continue
            pc = "green" if b["pnl"] >= 0 else "red"
            spy = b.get("spy_pnl_pct")
            alpha = b.get("alpha_vs_spy")
            ac = "green" if (alpha or 0) > 0 else "red"
            t.add_row(
                f"[bold]{b['name']}[/bold]", str(b["n_fills"]),
                str(b["first_fill"])[:10],
                f"${b['cost']:,.2f}", f"${b['value']:,.2f}",
                f"[{pc}]{b['pnl']:+,.2f}[/{pc}]",
                f"[{pc}]{(b['pnl_pct'] or 0) * 100:+.2f}%[/{pc}]",
                f"{spy * 100:+.2f}%" if spy is not None else "—",
                f"[{ac}]{alpha:+,.2f}[/{ac}]" if alpha is not None else "—",
                str(b["as_of"]),
            )
        console.print(t)
        raise typer.Exit()

    try:
        s = mark_to_market(cfg, name, fetch_missing=True)
    except ValueError as e:
        rprint(f"[red]{e}[/red]")
        raise typer.Exit(1)
    except FileNotFoundError:
        rprint("[red]No OHLCV — run `ts ingest` first.[/red]")
        raise typer.Exit(1)
    if not s.get("n_fills"):
        rprint(f"[yellow]Portfolio '{name}' has no fills — book one with "
               f"`ts invest <budget> --portfolio {name}`.[/yellow]")
        raise typer.Exit()
    if s.get("error"):
        rprint(f"[yellow]{s['name']}: {s['error']}[/yellow]")
        raise typer.Exit(1)

    pc = "green" if s["pnl"] >= 0 else "red"
    spy = s.get("spy_pnl_pct")
    alpha = s.get("alpha_vs_spy")
    ac = "green" if (alpha or 0) > 0 else "red"
    rprint(f"[bold]{s['name']}[/bold] · {s['n_fills']} fills since "
           f"{str(s['first_fill'])[:10]} · as of {s['as_of']}")
    rprint(f"cost ${s['cost']:,.2f} → value ${s['value']:,.2f} · "
           f"P&L [{pc}]${s['pnl']:+,.2f} ({(s['pnl_pct'] or 0) * 100:+.2f}%)[/{pc}]"
           + (f" · SPY {spy * 100:+.2f}%" if spy is not None else "")
           + (f" · alpha [{ac}]${alpha:+,.2f}[/{ac}]" if alpha is not None else ""))
    t = Table(show_lines=False)
    for c in ["Ticker", "Shares", "Avg cost", "Last", "Cost", "Value",
              "P&L $", "P&L %", "Hold", "Flags"]:
        t.add_column(c, justify="right")
    for p in s["positions"]:
        ppc = "green" if (p["pnl"] or 0) >= 0 else "red"
        flags = []
        if p.get("hit_stop"):
            flags.append("[red]STOP[/red]")
        if p.get("hit_target"):
            flags.append("[green]TGT[/green]")
        t.add_row(
            f"[bold]{p['ticker']}[/bold]", f"{p['shares']:.3f}",
            f"${p['avg_cost']:.2f}",
            f"${p['last_price']:.2f}" if p["last_price"] is not None else "—",
            f"${p['cost']:,.2f}",
            f"${p['value']:,.2f}" if p["value"] is not None else "—",
            f"[{ppc}]{p['pnl']:+,.2f}[/{ppc}]" if p["pnl"] is not None else "—",
            f"[{ppc}]{p['pnl_pct'] * 100:+.2f}%[/{ppc}]" if p["pnl_pct"] is not None else "—",
            f"{p['hold_days']}d" if p.get("hold_days") else "—",
            " ".join(flags),
        )
    console.print(t)
    if s.get("unpriced"):
        rprint("[yellow]⚠ No local price history for: " + ", ".join(s["unpriced"])
               + f" (${s.get('unpriced_cost', 0):,.2f} cost held OUT of P&L) — "
               "run `ts ingest`, or wait for the ledger's ad-hoc pricing.[/yellow]")


@app.command()
def complexity(
    ticker: str,
    config: str = "configs/default.yaml",
    universe: str = UNIVERSE_OPT,
):
    """Nonlinear-dynamics fingerprint of a ticker — chaos, fractal, entropy, bubbles.

    Computes every estimator in the nonlinear library on the latest trailing
    windows and prints an interpreted, domain-grouped read of the price's
    mathematical character (long memory, complexity, chaoticity, tail risk,
    early-warning / bubble signatures).
    """
    from rich.table import Table
    from rich.console import Console
    from trading_system.features.nonlinear_report import fingerprint, synthesis

    cfg = get_config(config).use_universe(universe)
    ticker = ticker.upper()
    bronze = cfg.path("data_bronze") / "ohlcv_daily.parquet"
    if not bronze.exists():
        rprint("[red]No OHLCV — run `ts ingest` first.[/red]")
        raise typer.Exit(1)
    df = pl.read_parquet(bronze).filter(pl.col("ticker") == ticker).sort("date")
    if df.height < 120:
        rprint(f"[red]Need ≥120 days of history for {ticker} (have {df.height}).[/red]")
        raise typer.Exit(1)
    close = df["adj_close"].to_numpy()
    rows = fingerprint(close)

    console = Console()
    last_d = df["date"].max()
    t = Table(title=f"{ticker} · nonlinear fingerprint (through {last_d}, {df.height}d history)",
              show_lines=False)
    for c, j in [("Metric", "left"), ("Borrowed from", "left"), ("Value", "right"), ("Reading", "left")]:
        t.add_column(c, justify=j)
    cur = None
    for r in rows:
        if r["domain"] != cur:
            cur = r["domain"]
            t.add_row(f"[bold cyan]{cur}[/bold cyan]", "", "", "")
        v = r["value"]
        vs = f"{v:+.3f}" if isinstance(v, float) and v == v else "n/a"
        reading = r["reading"]
        style = "red" if r["flag"] else ""
        t.add_row(f"  {r['metric']}", f"[dim]{r['source']}[/dim]", vs,
                  f"[{style}]{reading}[/{style}]" if style else reading)
    console.print(t)
    rprint(f"\n[bold]Synthesis:[/bold] {synthesis(rows)}")


@app.command()
def daily(config: str = "configs/default.yaml", universe: str = UNIVERSE_OPT):
    """Run the full daily pipeline."""
    cfg = get_config(config).use_universe(universe)
    path = run_daily_pipeline(cfg)
    rprint(f"[green]Daily report: {path}[/green]")


@app.command("paper-trade")
def paper_trade(
    config: str = "configs/default.yaml",
    backfill: bool = typer.Option(False, "--backfill", help="Replay all history from OOS predictions"),
    start_date: str = typer.Option("2015-01-01", "--start-date", help="Backfill start date (YYYY-MM-DD)"),
):
    """Execute daily paper trades based on current model decisions.

    Use --backfill to replay the full history from OOS predictions
    (use after ts train to build a historical track record).
    """
    from datetime import date as _date
    from .execution.paper_portfolio import PaperPortfolio

    cfg = get_config(config)
    gold = cfg.path("data_gold")
    journal = gold / "paper_portfolio_journal.json"
    equity_log = gold / "paper_equity_log.parquet"

    portfolio = PaperPortfolio(
        journal_path=journal,
        equity_log_path=equity_log,
        initial_cash=cfg["backtest"].get("initial_cash", 100_000.0),
    )

    if backfill:
        preds_path = gold / "predictions.parquet"
        features_path = gold / "features.parquet"
        if not preds_path.exists():
            rprint("[red]No predictions found — run `ts train` first.[/red]")
            raise typer.Exit(1)
        rprint(f"[bold]Backfilling paper portfolio from {start_date}…[/bold]")
        days = portfolio.backfill_from_predictions(
            features_path=features_path,
            predictions_path=preds_path,
            start_date=start_date,
        )
        rprint(f"[green]Backfill complete: {days} trading days replayed.[/green]")
    else:
        # Live: run analyze_all, then process decisions
        rprint("[bold]Running analyze_all for today's decisions…[/bold]")
        results = analyze_all(cfg)
        # Build price map from latest features
        feat_path = gold / "features.parquet"
        if feat_path.exists():
            feat = pl.read_parquet(feat_path)
            last_date = feat["date"].max()
            prices = {
                r["ticker"]: float(r["adj_close"])
                for r in feat.filter(pl.col("date") == last_date).to_dicts()
                if r.get("adj_close")
            }
        else:
            prices = {}
        orders = portfolio.process_decisions(results, prices)
        snap = portfolio.snapshot(_date.today(), prices)
        rprint(f"[green]Paper trade complete: {len(orders)} orders, equity={snap['equity']:,.0f}[/green]")

    # Always print status summary
    _print_paper_status(portfolio)


@app.command("paper-status")
def paper_status(config: str = "configs/default.yaml"):
    """Show paper portfolio status: equity, holdings, and horizon PnL."""
    from .execution.paper_portfolio import PaperPortfolio

    cfg = get_config(config)
    gold = cfg.path("data_gold")
    portfolio = PaperPortfolio(
        journal_path=gold / "paper_portfolio_journal.json",
        equity_log_path=gold / "paper_equity_log.parquet",
    )
    _print_paper_status(portfolio)


def _print_paper_status(portfolio) -> None:
    """Print a Rich table summary of the paper portfolio."""
    from rich.table import Table
    from rich.console import Console

    # Load latest prices for MTM
    feat_path = Path("data/gold/features.parquet")
    prices: dict[str, float] = {}
    if feat_path.exists():
        feat = pl.read_parquet(feat_path)
        last_date = feat["date"].max()
        prices = {
            r["ticker"]: float(r["adj_close"])
            for r in feat.filter(pl.col("date") == last_date).to_dicts()
            if r.get("adj_close")
        }

    summary = portfolio.summary(prices)
    console = Console()

    # Main stats
    equity = summary["equity"]
    pnl_total = summary.get("pnl_total", 0.0) or 0.0
    color = "green" if pnl_total >= 0 else "red"
    console.print(f"\n[bold]Paper Portfolio Status[/bold]")
    console.print(f"  Equity:      [bold]{equity:>12,.2f}[/bold]")
    console.print(f"  Total PnL:   [{color}]{pnl_total * 100:>+.2f}%[/{color}]")
    console.print(f"  Cash:        {summary['cash']:>12,.2f}")
    console.print(f"  Positions:   {summary['n_positions']}")
    console.print(f"  Trades:      {summary['n_trades']}")
    if summary.get("win_rate") is not None:
        console.print(f"  Win Rate:    {summary['win_rate'] * 100:.1f}%")

    # Horizon PnL
    horizons = Table(title="Horizon PnL", show_lines=False)
    horizons.add_column("Horizon")
    horizons.add_column("Return", justify="right")
    for label in ["pnl_1m", "pnl_3m", "pnl_6m", "pnl_1y"]:
        v = summary.get(label)
        h_label = label.replace("pnl_", "")
        if v is None:
            horizons.add_row(h_label, "—")
        else:
            c = "green" if v >= 0 else "red"
            horizons.add_row(h_label, f"[{c}]{v * 100:+.2f}%[/{c}]")
    console.print(horizons)

    # Holdings table
    holdings = summary.get("holdings", {})
    active = {t: q for t, q in holdings.items() if q > 0.001}
    if active:
        htable = Table(title="Current Holdings", show_lines=False)
        htable.add_column("Ticker")
        htable.add_column("Qty", justify="right")
        htable.add_column("Price", justify="right")
        htable.add_column("Value", justify="right")
        for ticker, qty in sorted(active.items()):
            px = prices.get(ticker, 0.0)
            value = qty * px
            htable.add_row(ticker, f"{qty:.2f}", f"{px:.2f}", f"{value:,.0f}")
        console.print(htable)


@app.command()
def dashboard(config: str = "configs/default.yaml"):
    """Launch the Streamlit dashboard."""
    import subprocess, sys
    proj = get_config(config).project_root
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(proj / "scripts" / "dashboard.py")])


@app.command()
def universe(config: str = "configs/default.yaml", universe: str = UNIVERSE_OPT):
    """Print the configured universe."""
    cfg = get_config(config).use_universe(universe)
    u = cfg["universe"]
    rprint(f"[bold]Universe:[/bold] {u.get('name')} (benchmark={u.get('benchmark')})")
    rprint(f"[bold]Required ({len(u.get('required', []))}):[/bold] {', '.join(u.get('required', []))}")
    rprint(f"[bold]Additions ({len(u.get('additions', []))}):[/bold] {', '.join(u.get('additions', []))}")
    rprint(f"[bold]Total tradeable:[/bold] {len(u['tickers'])}")


@app.command()
def analyze(
    ticker: str = typer.Argument(..., help="Symbol to analyze (e.g. GOOGL)"),
    config: str = "configs/default.yaml",
    no_report: bool = typer.Option(False, "--no-report", help="Skip writing markdown/JSON"),
    universe: str = UNIVERSE_OPT,
):
    """Run the full decision pipeline on a single symbol and write a report."""
    cfg = get_config(config).use_universe(universe)
    res = analyze_symbol(ticker.upper(), cfg=cfg, write_report=not no_report)
    color = {"BUY": "green", "SELL": "red", "HOLD": "yellow"}.get(res.stance, "white")
    rprint(
        f"[{color}][bold]{res.ticker}[/bold] -> {res.stance}[/{color}] "
        f"(conf {res.confidence:.2f}, score_src={res.score_source})"
    )
    rprint(f"  5d forecast:  {res.forecast_5d * 100:+.2f}%")
    rprint(f"  20d forecast: {res.forecast_20d * 100:+.2f}%")
    rprint("  rationale:")
    for r in res.rationale:
        rprint(f"   - {r}")
    if res.report_path:
        rprint(f"  report: {res.report_path}")
        rprint(f"  json:   {res.json_path}")


@app.command("analyze-all")
def analyze_all_cmd(
    config: str = "configs/default.yaml",
    universe: str = UNIVERSE_OPT,
    workers: int = typer.Option(6, help="concurrent workers (1 = serial); IV+LLM bound"),
):
    """Run the decision pipeline across the entire configured universe (threaded)."""
    cfg = get_config(config).use_universe(universe)
    results = analyze_all(cfg, workers=workers)
    counts = {"BUY": 0, "HOLD": 0, "SELL": 0}
    for r in results:
        counts[r.stance] = counts.get(r.stance, 0) + 1
    rprint(f"[bold]Analyzed {len(results)} symbols.[/bold] {counts}")
    # Show top BUY signals by confidence
    buys = sorted(
        [r for r in results if r.stance == "BUY"],
        key=lambda r: r.confidence,
        reverse=True,
    )
    if buys:
        rprint("[green]Top BUY signals (by confidence):[/green]")
        for r in buys[:15]:
            rprint(f"  {r.ticker}  conf={r.confidence:.2f}  5d={r.forecast_5d * 100:+.2f}%")


@app.command()
def explain(
    report: str = typer.Argument(..., help="Path to a reports/decisions/<TICKER>_<stamp>.md file"),
    model: str | None = typer.Option(None, "--model", help="LLM model name (default: LLM_MODEL from .env; provider set by LLM_BASE_URL)"),
):
    """Explain a decision report in plain English using DeepSeek V4."""
    from pathlib import Path
    import os

    # Resolve relative paths from project root
    cfg = get_config()
    p = Path(report)
    if not p.is_absolute():
        p = cfg.project_root / p
    if not p.exists():
        # Last-ditch: glob for the latest report for a ticker name
        candidates = sorted((cfg.project_root / "reports" / "decisions").glob(f"{report}*.md"))
        if candidates:
            p = candidates[-1]
            rprint(f"[dim]Resolved to: {p}[/dim]")
        else:
            rprint(f"[red]Report not found: {report}[/red]")
            raise typer.Exit(1)

    rprint(f"[bold]Explaining:[/bold] {p.name}  [dim](model={model})[/dim]\n")
    text = explain_report(p, api_key=llm_api_key(), model=model)
    rprint(text)


# ── Future prediction commands ────────────────────────────────────────────────

@app.command("future-predict")
def future_predict(
    config: str = "configs/default.yaml",
    budget: float = typer.Option(10_000.0, "--budget", help="Starting budget in USD"),
    date_override: str = typer.Option("", "--date", help="Override prediction date (YYYY-MM-DD)"),
):
    """Create a new forward-looking forecast session with a $10k portfolio.

    Scores all universe tickers, allocates up to 60% of budget into top BUY
    signals (≤10% each), and saves the session to future_predict/YYYY-MM-DD/.
    Run `ts future-status` any time to see how the predictions are tracking.
    """
    from datetime import date as _dt
    from rich.table import Table
    from rich.console import Console
    from .future_predict.forecast import run_forecast, list_sessions
    from .models.model_registry import load_model, best_ensemble_artifact, list_models

    cfg = get_config(config)
    console = Console()

    pred_date = _dt.fromisoformat(date_override) if date_override else _dt.today()

    base_dir = cfg.project_root / "future_predict"
    session_dir = base_dir / pred_date.isoformat()

    if session_dir.exists() and (session_dir / "forecast.json").exists():
        rprint(f"[yellow]Session for {pred_date} already exists at {session_dir}.[/yellow]")
        rprint("[dim]Use `ts future-status` to view it, or pick a different --date.[/dim]")
        raise typer.Exit(0)

    # Load ensemble model
    reg_path = cfg.path("reports") / "models"
    models = list_models(reg_path)
    if not models:
        rprint("[red]No trained model found — run `ts train` first.[/red]")
        raise typer.Exit(1)

    art_name = best_ensemble_artifact(reg_path)
    model, art = load_model(art_name, registry=reg_path)
    feature_columns = art.feature_columns
    best_variant = art.metadata.get("best_variant", "ensemble_blend")

    rprint(f"[bold]Running future forecast[/bold] for [cyan]{pred_date}[/cyan] "
           f"using [cyan]{art_name}[/cyan] (variant={best_variant})")
    rprint(f"Budget: [green]${budget:,.0f}[/green] — max deploy 60%, max 10% per position")

    features_path = cfg.path("data_gold") / "features.parquet"
    ohlcv_path    = cfg.path("data_bronze") / "ohlcv_daily.parquet"

    forecast = run_forecast(
        session_dir=session_dir,
        features_path=features_path,
        ohlcv_path=ohlcv_path,
        model=model,
        feature_columns=feature_columns,
        best_variant=best_variant,
        model_name=art_name,
        budget=budget,
        prediction_date=pred_date,
    )

    # Print summary
    port = forecast["portfolio"]
    positions = port["positions"]
    n_pos = len(positions)

    console.print(f"\n[bold green]Forecast session created:[/bold green] {session_dir}")
    console.print(f"  Tickers scored:  {len(forecast['all_predictions'])}")
    console.print(f"  Positions taken: {n_pos}")
    console.print(f"  Deployed:        ${port['deployed']:,.2f}  "
                  f"({port['deployed'] / budget * 100:.0f}% of budget)")
    console.print(f"  Cash reserved:   ${port['cash_reserved']:,.2f}  "
                  f"({port['cash_reserved'] / budget * 100:.0f}% liquid)")

    # Horizon target dates
    htable = Table(title="Horizon Target Dates", show_lines=False)
    htable.add_column("Horizon")
    htable.add_column("Target Date")
    for label, tdate in forecast["horizons"].items():
        htable.add_row(label, tdate)
    console.print(htable)

    # Positions table
    if positions:
        ptable = Table(title="Allocated Positions", show_lines=False)
        ptable.add_column("Ticker")
        ptable.add_column("Score", justify="right")
        ptable.add_column("Entry $", justify="right")
        ptable.add_column("Shares", justify="right")
        ptable.add_column("Allocated $", justify="right")
        for p in positions:
            ptable.add_row(
                p["ticker"],
                f"{p['score']:+.4f}",
                f"{p['entry_price']:.2f}",
                f"{p['shares']:.3f}",
                f"${p['allocated']:,.0f}",
            )
        console.print(ptable)

    rprint(f"\n[dim]Run [bold]ts future-update[/bold] daily (or via ts daily) to track MTM equity.[/dim]")
    rprint(f"[dim]Run [bold]ts future-status[/bold] any time to see P&L and prediction accuracy.[/dim]")


@app.command("future-status")
def future_status(
    config: str = "configs/default.yaml",
    session_date: str = typer.Option("", "--date", help="Session date YYYY-MM-DD (default: latest)"),
    all_sessions: bool = typer.Option(False, "--all", help="Show all sessions"),
):
    """Show status and prediction accuracy of a future forecast session."""
    from rich.table import Table
    from rich.console import Console
    from .future_predict.forecast import (
        list_sessions, update_session_equity, evaluate_predictions,
    )
    import json as _json

    cfg = get_config(config)
    console = Console()
    base_dir = cfg.project_root / "future_predict"
    ohlcv_path = cfg.path("data_bronze") / "ohlcv_daily.parquet"

    sessions = list_sessions(base_dir)
    if not sessions:
        rprint("[yellow]No future-predict sessions found. Run `ts future-predict` first.[/yellow]")
        raise typer.Exit(0)

    if all_sessions:
        # Summary table of all sessions
        stable = Table(title="All Future-Predict Sessions", show_lines=True)
        stable.add_column("Date")
        stable.add_column("Model")
        stable.add_column("Positions", justify="right")
        stable.add_column("Deployed $", justify="right")
        stable.add_column("Current Equity", justify="right")
        stable.add_column("Return", justify="right")
        for s in sessions:
            fc = _json.loads((s / "forecast.json").read_text())
            try:
                snap = update_session_equity(s, ohlcv_path)
                eq = snap["equity"]
                ret = snap["return_pct"]
                color = "green" if ret >= 0 else "red"
                eq_str  = f"${eq:,.0f}"
                ret_str = f"[{color}]{ret * 100:+.2f}%[/{color}]"
            except Exception:
                eq_str = ret_str = "—"
            stable.add_row(
                s.name,
                fc.get("model", "?")[:30],
                str(len(fc["portfolio"]["positions"])),
                f"${fc['portfolio']['deployed']:,.0f}",
                eq_str, ret_str,
            )
        console.print(stable)
        return

    # Single session
    if session_date:
        session_dir = base_dir / session_date
        if not session_dir.exists():
            rprint(f"[red]Session {session_date} not found.[/red]")
            raise typer.Exit(1)
    else:
        session_dir = sessions[0]

    fc = _json.loads((session_dir / "forecast.json").read_text())
    rprint(f"\n[bold]Future-Predict Session:[/bold] [cyan]{session_dir.name}[/cyan]")
    rprint(f"  Model: {fc['model']} | Variant: {fc['best_variant']}")
    rprint(f"  Prices as-of: {fc['prices_as_of']}")

    # Current equity MTM
    try:
        snap = update_session_equity(session_dir, ohlcv_path)
        initial = fc["budget"]
        eq  = snap["equity"]
        ret = snap["return_pct"]
        color = "green" if ret >= 0 else "red"
        console.print(f"\n[bold]Portfolio (${initial:,.0f} budget)[/bold]")
        console.print(f"  Current Equity:  [bold]${eq:,.2f}[/bold]  "
                      f"([{color}]{ret * 100:+.2f}%[/{color}])")
        console.print(f"  Deployed MTM:    ${snap['deployed_mtm']:,.2f}")
        console.print(f"  Cash Reserved:   ${snap['cash']:,.2f}")
        console.print(f"  Prices as-of:    {snap['prices_as_of']}")
    except Exception as exc:
        rprint(f"[yellow]Could not refresh equity: {exc}[/yellow]")

    # Horizon target dates
    htable = Table(title="Forecast Horizons", show_lines=False)
    htable.add_column("Horizon")
    htable.add_column("Target Date")
    htable.add_column("Days to Go", justify="right")
    from datetime import date as _dt
    today = _dt.today()
    for label, tdate in fc["horizons"].items():
        td = _dt.fromisoformat(tdate)
        days_left = (td - today).days
        status = f"{days_left}d" if days_left > 0 else f"[green]{abs(days_left)}d ago[/green]"
        htable.add_row(label, tdate, status)
    console.print(htable)

    # Positions table with live P&L
    positions = fc["portfolio"]["positions"]
    if positions:
        try:
            ohlcv = pl.read_parquet(ohlcv_path)
            latest_px = ohlcv["date"].max()
            live_prices = {
                r["ticker"]: float(r["adj_close"])
                for r in ohlcv.filter(pl.col("date") == latest_px)
                               .select(["ticker", "adj_close"]).to_dicts()
            }
        except Exception:
            live_prices = {}

        pos_table = Table(title="Positions (live MTM)", show_lines=False)
        pos_table.add_column("Ticker")
        pos_table.add_column("Score", justify="right")
        pos_table.add_column("Entry $", justify="right")
        pos_table.add_column("Now $", justify="right")
        pos_table.add_column("Return", justify="right")
        pos_table.add_column("Value $", justify="right")
        for p in positions:
            entry = p["entry_price"]
            now   = live_prices.get(p["ticker"], entry)
            ret   = (now - entry) / entry if entry else 0.0
            val   = p["shares"] * now
            c     = "green" if ret >= 0 else "red"
            pos_table.add_row(
                p["ticker"],
                f"{p['score']:+.4f}",
                f"{entry:.2f}",
                f"{now:.2f}",
                f"[{c}]{ret * 100:+.2f}%[/{c}]",
                f"${val:,.0f}",
            )
        console.print(pos_table)

    # Prediction accuracy for elapsed horizons
    eval_results = evaluate_predictions(session_dir, ohlcv_path)
    elapsed = {k: v for k, v in eval_results.items() if v.get("status") == "available"}
    if elapsed:
        etable = Table(title="Prediction Accuracy (elapsed horizons)", show_lines=True)
        etable.add_column("Horizon")
        etable.add_column("Actual Date")
        etable.add_column("Hit Rate", justify="right")
        etable.add_column("Mean Return", justify="right")
        etable.add_column("Tickers", justify="right")
        for label, res in elapsed.items():
            hr  = res["hit_rate"]
            mr  = res["mean_return"]
            hrc = "green" if (hr or 0) >= 0.5 else "red"
            mrc = "green" if (mr or 0) >= 0 else "red"
            etable.add_row(
                label,
                res["actual_date"],
                f"[{hrc}]{hr * 100:.1f}%[/{hrc}]" if hr is not None else "—",
                f"[{mrc}]{mr * 100:+.2f}%[/{mrc}]" if mr is not None else "—",
                str(res["total_tickers"]),
            )
        console.print(etable)
    else:
        rprint("[dim]No horizons have elapsed yet — check back later.[/dim]")


@app.command("future-update")
def future_update(config: str = "configs/default.yaml"):
    """Update equity snapshots for all active future-predict sessions.

    Also attempts to redeploy dry-powder cash when new high-quality signals appear.
    Automatically called by `ts daily`. Safe to run at any time.
    """
    from .future_predict.forecast import (
        list_sessions, update_session_equity, redeploy_cash,
    )
    from .models.model_registry import load_model, best_ensemble_artifact, list_models

    cfg = get_config(config)
    base_dir   = cfg.project_root / "future_predict"
    ohlcv_path = cfg.path("data_bronze") / "ohlcv_daily.parquet"
    feat_path  = cfg.path("data_gold") / "features.parquet"
    sessions   = list_sessions(base_dir)

    if not sessions:
        rprint("[dim]No future-predict sessions to update.[/dim]")
        return

    # Load model once for redeployment (optional — gracefully skip if unavailable)
    _model = _feat_cols = _variant = None
    try:
        reg_path = cfg.path("reports") / "models"
        if list_models(reg_path) and feat_path.exists():
            art_name = best_ensemble_artifact(reg_path)
            _model, art = load_model(art_name, registry=reg_path)
            _feat_cols = art.feature_columns
            _variant   = art.metadata.get("best_variant", "ensemble_blend")
    except Exception:
        pass

    updated = 0
    for s in sessions:
        try:
            snap = update_session_equity(s, ohlcv_path)
            ret   = snap["return_pct"]
            color = "green" if ret >= 0 else "red"
            rprint(f"  [{color}]{s.name}[/{color}]  equity=${snap['equity']:,.0f}  "
                   f"return=[{color}]{ret * 100:+.2f}%[/{color}]")

            # Redeploy dry-powder cash when possible
            if _model is not None:
                result = redeploy_cash(
                    session_dir=s,
                    features_path=feat_path,
                    ohlcv_path=ohlcv_path,
                    model=_model,
                    feature_columns=_feat_cols,
                    best_variant=_variant,
                )
                if result["redeployed"] > 0:
                    new_tickers = [p["ticker"] for p in result["new_positions"]]
                    rprint(
                        f"    [cyan]Redeployed ${result['redeployed']:,.0f} → "
                        f"{new_tickers}  (cash left=${result['cash_remaining']:,.0f})[/cyan]"
                    )
            updated += 1
        except Exception as exc:
            rprint(f"  [yellow]{s.name}: skipped ({exc})[/yellow]")

    rprint(f"[green]Updated {updated} future-predict session(s).[/green]")


# ── V2: Agent commands ────────────────────────────────────────────────────────

@app.command("agent-analyze")
def agent_analyze(
    ticker: str = typer.Argument(..., help="Symbol to analyze (e.g. AAPL)"),
    config: str = "configs/default.yaml",
    save: bool = typer.Option(True, "--save/--no-save", help="Save result JSON to reports/agent/"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show full thought/action chain"),
):
    """Run the ReAct LLM agent for deep analysis of a single ticker.

    The agent autonomously fetches news, gets the ML model score, computes
    SHAP attribution, checks apprehension, live price, and economic calendar
    before synthesizing a BUY/HOLD/SELL recommendation.

    Uses DeepSeek cloud API with Ollama local fallback.
    """
    from rich.panel import Panel
    from rich.console import Console
    from .agent import TradingAgentOrchestrator

    cfg = get_config(config)
    console = Console()

    rprint(f"[bold]Running agent analysis for [cyan]{ticker.upper()}[/cyan]…[/bold]")
    orchestrator = TradingAgentOrchestrator(cfg)
    result = orchestrator.run_ticker_analysis(ticker)

    if verbose and result.steps:
        for i, step in enumerate(result.steps, 1):
            console.print(Panel(
                f"[dim]{step.thought}[/dim]",
                title=f"Step {i} — Thought",
                border_style="dim",
            ))
            if step.action and step.action != "FINISH":
                console.print(f"  [cyan]Action:[/cyan] {step.action}({step.action_input[:80]})")
                console.print(f"  [yellow]Observation:[/yellow] {step.observation[:300]}")
        rprint()

    color = "green" if result.success else "yellow"
    rprint(Panel(
        result.final_answer or "No answer generated.",
        title=f"[{color}]Agent Analysis: {ticker.upper()} (backend={result.backend_used})[/{color}]",
        border_style=color,
    ))

    if save and result.success:
        path = orchestrator.save_result(result)
        rprint(f"[dim]Saved → {path}[/dim]")


@app.command("agent-portfolio")
def agent_portfolio(
    config: str = "configs/default.yaml",
    save: bool = typer.Option(True, "--save/--no-save", help="Save result JSON"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
):
    """Run the ReAct agent to review the current paper portfolio.

    The agent evaluates each held position using model scores, news sentiment,
    and apprehension to recommend HOLD / ADD / EXIT actions.
    """
    from rich.panel import Panel
    from rich.console import Console
    from .agent import TradingAgentOrchestrator

    cfg = get_config(config)
    console = Console()

    rprint("[bold]Running agent portfolio review…[/bold]")
    orchestrator = TradingAgentOrchestrator(cfg)
    results = orchestrator.run_portfolio_review()

    if not results:
        rprint("[yellow]Portfolio is empty or no broker state found.[/yellow]")
        return

    for result in results:
        color = "green" if result.success else "yellow"
        if verbose and result.steps:
            for i, step in enumerate(result.steps, 1):
                console.print(f"[dim]Step {i}[/dim] {step.action}: {step.observation[:200]}")

        rprint(Panel(
            result.final_answer or "No answer generated.",
            title=f"[{color}]Portfolio Review (backend={result.backend_used})[/{color}]",
            border_style=color,
        ))

        if save and result.success:
            path = orchestrator.save_result(result)
            rprint(f"[dim]Saved → {path}[/dim]")


@app.command("agent-briefing")
def agent_briefing(
    config: str = "configs/default.yaml",
    save: bool = typer.Option(True, "--save/--no-save", help="Save result JSON"),
):
    """Generate a daily market briefing via the ReAct agent.

    The agent checks the economic calendar, reviews top model scores,
    and synthesizes a morning market narrative with top picks and risks.
    """
    from rich.panel import Panel
    from .agent import TradingAgentOrchestrator

    cfg = get_config(config)
    rprint("[bold]Generating daily market briefing…[/bold]")

    orchestrator = TradingAgentOrchestrator(cfg)
    result = orchestrator.run_daily_briefing()

    color = "green" if result.success else "yellow"
    rprint(Panel(
        result.final_answer or "No briefing generated.",
        title=f"[{color}]Daily Briefing (backend={result.backend_used})[/{color}]",
        border_style=color,
    ))

    if save and result.success:
        path = orchestrator.save_result(result)
        rprint(f"[dim]Saved → {path}[/dim]")


@app.command("signals")
def signals_cmd(
    config: str = "configs/default.yaml",
    stance: str = typer.Option("ALL", "--stance", "-s", help="ALL | BUY | SELL | HOLD"),
    min_conf: float = typer.Option(0.0, "--min-conf", help="Minimum confidence (0-1)"),
    top: int = typer.Option(0, "--top", "-n", help="Show only top N rows (0 = all)"),
):
    """Print the latest BUY/SELL/HOLD signal table for the whole universe.

    Reads the most recent decision JSON for each ticker from reports/decisions/
    and displays a colour-coded terminal table.
    """
    import json
    from pathlib import Path
    from rich.table import Table
    from rich.console import Console

    cfg = get_config(config)
    decisions_dir = cfg.path("reports") / "decisions"
    if not decisions_dir.exists():
        rprint("[yellow]No decision reports found. Run `ts analyze TICKER` first.[/yellow]")
        return

    json_files = sorted(decisions_dir.glob("*.json"), reverse=True)
    latest: dict[str, dict] = {}
    for jf in json_files:
        t = jf.name.split("_")[0]
        if t not in latest:
            try:
                latest[t] = json.loads(jf.read_text())
            except Exception:
                pass

    rows = sorted(latest.values(), key=lambda d: d.get("confidence", 0), reverse=True)

    # Apply filters
    if stance.upper() != "ALL":
        rows = [r for r in rows if r.get("stance", "") == stance.upper()]
    if min_conf > 0:
        rows = [r for r in rows if r.get("confidence", 0) >= min_conf]
    if top > 0:
        rows = rows[:top]

    table = Table(title="Trade Signals", show_header=True, header_style="bold cyan")
    table.add_column("Ticker", style="bold white", width=8)
    table.add_column("Signal", width=7)
    table.add_column("Confidence", justify="right", width=12)
    table.add_column("5d Fcst", justify="right", width=9)
    table.add_column("20d Fcst", justify="right", width=9)
    table.add_column("As Of", width=12)

    for d in rows:
        s = d.get("stance", "HOLD")
        color = {"BUY": "green", "SELL": "red", "HOLD": "yellow"}.get(s, "white")
        conf = d.get("confidence", 0)
        f5 = d.get("forecast_5d") or 0
        f20 = d.get("forecast_20d") or 0
        table.add_row(
            d.get("ticker", ""),
            f"[{color}]{s}[/{color}]",
            f"{conf:.0%}",
            f"{f5*100:+.2f}%",
            f"{f20*100:+.2f}%",
            d.get("as_of", ""),
        )

    buy_n = sum(1 for d in latest.values() if d.get("stance") == "BUY")
    hold_n = sum(1 for d in latest.values() if d.get("stance") == "HOLD")
    sell_n = sum(1 for d in latest.values() if d.get("stance") == "SELL")

    Console().print(table)
    rprint(
        f"\n[green]BUY: {buy_n}[/green]  [yellow]HOLD: {hold_n}[/yellow]  "
        f"[red]SELL: {sell_n}[/red]  (total {len(latest)} tickers)"
    )


# ── V3: Decision-tree playbook commands (flags / brief / playbook / check) ───

def _flag_color_style(color: str) -> str:
    return {"GREEN": "green", "YELLOW": "yellow", "RED": "red"}.get(color, "magenta")


@app.command("flags")
def flags_cmd(
    config: str = "configs/default.yaml",
    refresh: bool = typer.Option(False, "--refresh", "-r", help="Force live lookups (ignore cache)"),
    as_json: bool = typer.Option(False, "--json", help="Print raw snapshot JSON"),
):
    """Live lookup of the five flags (O/F/I/S/C) + composite deployment rule.

    O Brent · F Fed · I core CPI m/m · S NDX level · C AI capex.
    Quantitative flags are fetched live (yfinance + FRED, keyless); qualitative
    ones (F tone, C) come from configs/flag_overrides.yaml.
    """
    import json as _json
    from rich.table import Table
    from rich.console import Console
    from .flags import get_flag_snapshot, FLAG_ORDER

    cfg = get_config(config)
    snap = get_flag_snapshot(
        cfg, refresh=refresh,
        max_age_minutes=float(cfg.get("playbook", {}).get("flag_cache_minutes", 60)),
    )
    if as_json:
        rprint(_json.dumps(snap.to_dict(), indent=2, default=str))
        return

    table = Table(title=f"Flag Board — {snap.as_of}", show_lines=True)
    table.add_column("Flag", style="bold")
    table.add_column("Color")
    table.add_column("Value", justify="right")
    table.add_column("Reading")
    table.add_column("Source", style="dim")
    for f in FLAG_ORDER:
        r = snap.readings[f]
        c = _flag_color_style(r.color.value)
        stale = " ⚠stale" if r.stale else ""
        table.add_row(
            f"{f} · {r.name}",
            f"[{c}]{r.color.value}[/{c}]{stale}",
            str(r.value) if r.value is not None else "—",
            r.detail,
            r.source,
        )
    Console().print(table)

    comp = snap.composite
    cc = _flag_color_style(comp.color.value)
    rprint(f"\n[bold]COMPOSITE: [{cc}]{comp.color.value}[/{cc}][/bold] — {comp.rationale}")
    if comp.semi_freeze:
        rprint("[red bold]SEMI FREEZE — no semi/semicap buys, period.[/red bold]")
    for w in comp.data_warnings:
        rprint(f"[yellow]⚠ {w}[/yellow]")


@app.command("brief")
def brief_cmd(
    config: str = "configs/default.yaml",
    refresh: bool = typer.Option(False, "--refresh", "-r", help="Force fresh flag lookups"),
    no_write: bool = typer.Option(False, "--no-write", help="Print only, skip writing files"),
):
    """Morning briefing: flags, catalysts, standing rules, cycle rules, caps."""
    from rich.markdown import Markdown
    from rich.console import Console
    from .flags import get_flag_snapshot
    from .playbook import build_briefing, render_markdown, write_briefing

    cfg = get_config(config)
    snap = get_flag_snapshot(
        cfg, refresh=refresh,
        max_age_minutes=float(cfg.get("playbook", {}).get("flag_cache_minutes", 60)),
    )
    brief = build_briefing(cfg, snap)
    md = render_markdown(brief)
    Console().print(Markdown(md))
    if not no_write:
        md_path, json_path = write_briefing(cfg, brief)
        rprint(f"\n[dim]written: {md_path}\n         {json_path}[/dim]")


@app.command("playbook")
def playbook_cmd(
    config: str = "configs/default.yaml",
    cycle: int = typer.Option(-1, "--cycle", help="Show only this cycle (0–3)"),
    all_rules: bool = typer.Option(False, "--all", help="Include INACTIVE rules"),
):
    """Evaluate the §4 cycle rules against live flags, prices, and events."""
    from rich.console import Console
    from rich.table import Table
    from .flags import get_flag_snapshot
    from .playbook import evaluate_cycles, load_playbook, load_portfolio
    from .playbook.briefing import _live_prices

    cfg = get_config(config)
    pb = load_playbook(cfg)
    pf = load_portfolio(cfg)
    snap = get_flag_snapshot(
        cfg, max_age_minutes=float(cfg.get("playbook", {}).get("flag_cache_minutes", 60))
    )
    prices = _live_prices(pb, pf)
    evals = evaluate_cycles(pb, pf, snap, prices, include_inactive=all_rules)
    if cycle >= 0:
        evals = [e for e in evals if e.cycle == cycle]

    rprint(f"[bold]{snap.summary_line()}[/bold]\n")
    table = Table(title="Cycle Rules", show_lines=True)
    table.add_column("Rule", style="bold", width=6)
    table.add_column("Status", width=14)
    table.add_column("Label")
    table.add_column("Why / Orders")
    style = {
        "FIRES": "green", "PRICE_GUARD": "yellow",
        "AWAITING_EVENT": "cyan", "BLOCKED_FLAGS": "red", "INACTIVE": "dim",
    }
    for e in evals:
        s = style.get(e.status, "white")
        bits = list(e.reasons)
        for o in e.orders:
            px = f"{o.price:.2f}" if o.price else "?"
            mark = "✓" if o.price_ok else "✗"
            comp = (o.compliance or {}).get("verdict", "")
            bits.append(f"{mark} {o.ticker} ${o.dollars:,.0f} (guard {o.guard}, last {px}) {comp}")
        table.add_row(e.rule_id, f"[{s}]{e.status}[/{s}]", e.label, "\n".join(bits) or "—")
    Console().print(table)


@app.command("check")
def check_cmd(
    ticker: str = typer.Argument(..., help="Symbol to screen"),
    side: str = typer.Argument("BUY", help="BUY or SELL"),
    dollars: float = typer.Argument(0.0, help="Order size in USD (SELL: 0 = full position)"),
    config: str = "configs/default.yaml",
):
    """Pre-trade compliance check: never-buy, lockouts, caps, semi freeze."""
    from .flags import get_flag_snapshot
    from .playbook import check_trade, load_playbook, load_portfolio
    from .playbook.briefing import _live_prices

    cfg = get_config(config)
    pb = load_playbook(cfg)
    pf = load_portfolio(cfg)
    snap = get_flag_snapshot(
        cfg, max_age_minutes=float(cfg.get("playbook", {}).get("flag_cache_minutes", 60))
    )
    prices = _live_prices(pb, pf)

    # 50d MA for lockout names (needed for the re-entry condition)
    sma50: dict[str, float] = {}
    if ticker.upper() in pb.lockout_tickers:
        try:
            from .flags.lookups import _yf_history
            px = _yf_history(ticker.upper(), period="6mo").sort("date")
            sma50[ticker.upper()] = float(px["close"].tail(50).mean())
        except Exception:
            pass

    res = check_trade(
        ticker, side, dollars, pb, pf,
        snapshot=snap, prices=prices, sma50=sma50,
    )
    color = "green" if res.allowed else "red"
    rprint(f"[bold {color}]{res.verdict}[/bold {color}] — {res.side} {res.ticker} "
           + (f"${dollars:,.0f}" if dollars else "(full position)" if res.side == 'SELL' else ""))
    for v in res.violations:
        rprint(f"  [red]✗ {v}[/red]")
    for w in res.warnings:
        rprint(f"  [yellow]⚠ {w}[/yellow]")
    rprint(f"\n[dim]{snap.summary_line()}[/dim]")


@app.command("log-trade")
def log_trade_cmd(
    ticker: str = typer.Argument(...),
    side: str = typer.Argument(..., help="BUY or SELL"),
    qty: float = typer.Argument(...),
    price: float = typer.Argument(...),
    account: str = typer.Option("Z32148892", "--account"),
    basis: float = typer.Option(-1.0, "--basis", help="Average cost basis (SELL: enables realized P&L)"),
    date_str: str = typer.Option("", "--date", help="Trade date YYYY-MM-DD (default today)"),
    note: str = typer.Option("", "--note"),
    config: str = "configs/default.yaml",
):
    """Log an executed fill to the blotter (reports/blotter.csv).

    Runs the compliance check first and stores its verdict alongside the fill;
    SELLs with a known basis record realized P&L.
    """
    from .flags import get_flag_snapshot
    from .playbook import check_trade, load_playbook, load_portfolio, log_trade

    cfg = get_config(config)
    verdict = ""
    try:
        pb = load_playbook(cfg)
        pf = load_portfolio(cfg)
        snap = get_flag_snapshot(
            cfg, max_age_minutes=float(cfg.get("playbook", {}).get("flag_cache_minutes", 60))
        )
        res = check_trade(ticker, side, qty * price, pb, pf, snapshot=snap,
                          prices={ticker.upper(): price})
        verdict = res.verdict
        if not res.allowed:
            rprint(f"[red bold]NOTE: this fill violates the playbook:[/red bold]")
            for v in res.violations:
                rprint(f"  [red]✗ {v}[/red]")
        # auto-fill basis from the portfolio snapshot if not provided
        if basis < 0 and side.upper() == "SELL":
            pos = pf.position(ticker)
            if pos:
                basis = pos.average_cost
                rprint(f"[dim]basis from portfolio snapshot: {basis:.2f}[/dim]")
    except Exception as e:
        rprint(f"[yellow]compliance check skipped: {e}[/yellow]")

    row = log_trade(
        cfg.path("reports"), ticker, side, qty, price,
        trade_date=date_str or None, account=account,
        avg_cost_basis=basis if basis >= 0 else None,
        compliance_verdict=verdict, note=note,
    )
    rprint(f"[green]logged:[/green] {row['trade_date']} {row['side']} {row['qty']} "
           f"{row['ticker']} @ {row['price']} (${row['dollars']:,.2f})"
           + (f"  realized P&L: {row['realized_pnl']}" if row['realized_pnl'] != "" else ""))


# ─────────────────────────────────────────────────────────────────────────────
# Command directory — single source of truth for grouping + docs
# ─────────────────────────────────────────────────────────────────────────────
COMMAND_GROUPS: dict[str, list[tuple[str, str]]] = {
    "Data & features": [
        ("ingest", "Pull daily OHLCV for the universe (yfinance)"),
        ("backfill-history", "★ Backfill ALL deep-history signals (GDELT + SEC + Wikipedia)"),
        ("backfill-news", "GDELT daily news tone+volume history → trained feature"),
        ("quality", "OHLCV data-quality checks"),
        ("features", "Build the gold feature matrix (technical+macro+news+nonlinear; --deep/--text)"),
        ("universe", "Show the active universe"),
    ],
    "Forecasting & models": [
        ("train", "Walk-forward 14-model ensemble (5d target)"),
        ("train-forecast", "★ Long-horizon best models (trees+RNN/LSTM/GRU) via purged CV"),
        ("train-meta", "Meta-labeling: P(forecast right | state) → sizing multiplier"),
        ("train-intervals", "Conformalized quantile price-bound models (90% coverage)"),
        ("bounds", "Show lower/median/upper price bounds for a ticker"),
        ("backtest", "Vectorized backtest of a strategy with metrics"),
    ],
    "Decisions": [
        ("invest", "★ Budget → buy plan: what, how many shares, how long to hold"),
        ("discover", "★ Moonshot discovery: spinoffs/new listings/sleepers with asymmetric upside"),
        ("ledger", "Scored track record: hit rate, band coverage, conviction IC"),
        ("picks", "★ Long-term buy plan: what/when/entry/target/stop, ranked"),
        ("analyze", "Single-symbol decision + report (bounds, SHAP, narration)"),
        ("analyze-all", "Run analyze across the whole universe"),
        ("signals", "Cross-sectional signal table"),
        ("complexity", "Nonlinear fingerprint: chaos/fractal/entropy/bubble signatures"),
        ("explain", "DeepSeek plain-English narration of a report"),
    ],
    "Future-predict sessions": [
        ("future-predict", "Open a dated forecast session with allocation"),
        ("future-status", "Show a session's equity + hit-rate"),
        ("future-update", "MTM + redeploy dry powder for live sessions"),
    ],
    "Playbook": [
        ("flags", "Live O/F/I/S/C flag board + composite"),
        ("brief", "One-page morning briefing"),
        ("playbook", "Which §4 cycle rules fire today"),
        ("check", "Pre-trade compliance (never-buy, caps, freeze)"),
        ("log-trade", "Record a fill in the blotter"),
    ],
    "Paper trading": [
        ("paper-trade", "Run the ML/ensemble paper portfolio"),
        ("paper-status", "Show paper-portfolio holdings + equity"),
        ("tab", "Running P&L tab of named invest portfolios vs SPY"),
        ("daily", "Full daily pipeline (ingest→features→signals→rebalance)"),
    ],
    "Agent (LLM)": [
        ("agent-analyze", "Multi-step ReAct analysis of a ticker"),
        ("agent-portfolio", "Agent review of the whole portfolio"),
        ("agent-briefing", "Agent-written morning brief"),
    ],
    "App": [
        ("dashboard", "Launch the Streamlit desk"),
        ("commands", "This command directory"),
    ],
}


def _render_command_directory() -> str:
    """Markdown for docs/COMMANDS.md (also used by `ts commands --md`)."""
    lines = ["# Command directory", "", "All commands are invoked as `ts <command>`. "
             "Run `ts <command> --help` for options.", ""]
    for group, cmds in COMMAND_GROUPS.items():
        lines.append(f"## {group}")
        lines.append("")
        lines.append("| Command | What it does |")
        lines.append("| --- | --- |")
        for name, desc in cmds:
            lines.append(f"| `ts {name}` | {desc} |")
        lines.append("")
    return "\n".join(lines)


@app.command("wf-backtest")
def wf_backtest(
    config: str = "configs/default.yaml",
    alphas: str = typer.Option("momentum,xgb63", help="comma-separated alpha names"),
    exec_alpha: str = typer.Option("xgb63", "--exec-alpha",
                                   help="which alpha the execution variants use"),
    oos_start: str = typer.Option("2005-01-01", help="first evaluated date"),
    stage: str = typer.Option("all", help="scores | backtest | rl | report | all"),
    updates: int = typer.Option(120, help="PPO updates for the rl stage"),
):
    """Strictly-causal walk-forward research: scores -> backtest -> RL -> report.

    Unlike ``ts backtest``, nothing here is scored by a model that saw the
    future: at every rebalance the alpha is refit only on data whose labels had
    already completed, and the book pays per-name spread and square-root impact
    with a participation cap. See ``src/trading_system/research/``.
    """
    import subprocess
    import sys as _sys

    root = get_config(config).project_root
    script = root / "scripts" / "wf_research.py"
    stages = (["scores", "backtest", "rl", "report"] if stage == "all" else [stage])
    for st in stages:
        cmd = [_sys.executable, str(script), st]
        if st == "scores":
            cmd += ["--alphas", alphas]
        elif st == "backtest":
            cmd += ["--alphas", alphas, "--exec-alpha", exec_alpha]
        elif st == "rl":
            cmd += ["--alpha", exec_alpha, "--updates", str(updates)]
        rprint(f"[cyan]{' '.join(cmd)}[/cyan]")
        rc = subprocess.call(cmd, cwd=str(root))
        if rc != 0:
            raise typer.Exit(rc)


@app.command("bias-check")
def bias_check(config: str = "configs/default.yaml", universe: str = UNIVERSE_OPT):
    """Measure this universe's survivorship bias against a real index product.

    Compares an equal weight of today's universe to the equal-weight S&P 500
    ETF (RSP), which held whatever was in the index at the time — including the
    names that later failed. The gap is return the backtests get for free.
    """
    from trading_system.research.bias import estimate_survivorship_bias
    from trading_system.research.runner import passive_benchmarks
    from trading_system.research.wfbacktest import build_panel

    cfg = get_config(config).use_universe(universe)
    panel = build_panel(pl.read_parquet(cfg.path("data_bronze") / "ohlcv_daily.parquet"))
    pb = passive_benchmarks(panel, list(panel.dates))
    est = estimate_survivorship_bias(pb["universe_ew"], list(panel.dates))
    if est is None:
        rprint("[yellow]could not fetch the reference index — check the network[/yellow]")
        raise typer.Exit(1)
    rprint(est.render())


@app.command()
def commands(
    md: bool = typer.Option(False, "--md", help="print raw markdown instead of a table"),
    write: bool = typer.Option(False, "--write", help="(re)write docs/COMMANDS.md"),
):
    """Show the grouped command directory (and optionally regenerate the docs)."""
    if write:
        out = get_config().project_root / "docs" / "COMMANDS.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(_render_command_directory())
        rprint(f"[green]Wrote {out}[/green]")
        return
    if md:
        print(_render_command_directory())
        return
    from rich.table import Table
    from rich.console import Console
    console = Console()
    for group, cmds in COMMAND_GROUPS.items():
        t = Table(title=group, show_header=True, title_justify="left", expand=True)
        t.add_column("Command", style="cyan", no_wrap=True)
        t.add_column("What it does")
        for name, desc in cmds:
            t.add_row(f"ts {name}", desc)
        console.print(t)


if __name__ == "__main__":
    app()
