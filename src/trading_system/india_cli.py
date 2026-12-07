"""``ts india …`` (NSE data, India engine) and ``ts api …`` (the remote research API)."""
from __future__ import annotations

import json
import os
import secrets
import subprocess
from datetime import date
from pathlib import Path

import polars as pl
import typer
from rich import print as rprint

india_app = typer.Typer(add_completion=False, help="India (NSE): point-in-time data from the exchange archive, model, honest test, picks.")
api_app = typer.Typer(add_completion=False, help="Remote research API (forecasts, reasoned picks, simulations) for other devices.")
CONFIG_OPT = typer.Option("configs/default.yaml", help="config file")


def _cfg(config: str):
    from .config import get_config
    return get_config(config)


@india_app.command("fetch")
def india_fetch(config: str = CONFIG_OPT, start: str = typer.Option("2008-01-01"), workers: int = typer.Option(3)):
    """Download NSE daily files (bhavcopy + delivery) from ``start`` to today; already cached days are skipped."""
    from .ingestion.nse import NSEStore
    st = NSEStore(_cfg(config), workers=workers)
    rprint(st.fetch(date.fromisoformat(start), progress=lambda m: rprint(f"[dim]{m}[/dim]")))
    rprint(st.status())


@india_app.command("build")
def india_build(config: str = CONFIG_OPT, actions: bool = typer.Option(False, help="refresh Yahoo split/bonus records (weekly)")):
    """Index lists → bhav table → (Yahoo corporate actions) → split-adjusted prices."""
    from .ingestion.nse import NSEStore
    st = NSEStore(_cfg(config))
    u = st.fetch_lists()
    bh = st.build_bhav()
    if actions or not st.actions_path.exists():
        top = (bh.sort(["symbol", "date"]).with_columns(m=pl.col("turnover").rolling_median(63, min_samples=40).over("symbol"))
                 .with_columns(r=pl.col("m").rank(descending=True).over("date")).filter(pl.col("r") <= 1000)["symbol"].unique().to_list())
        syms = sorted(set(st.listed_symbols()) | set(top) | set(u["symbol"].to_list()))
        a = st.fetch_actions(syms)
        rprint(f"Yahoo split/bonus records: {a.height:,} for {a['ticker'].n_unique():,} names (asked {len(syms):,})")
    st.build_prices()
    rprint(st.status())


@india_app.command("panel")
def india_panel(config: str = CONFIG_OPT):
    from .alpha import india as I
    pw = I.build_panel(_cfg(config))
    rprint(f"panel {pw.height:,} rows · {pw['ticker'].n_unique():,} names · {pw['date'].min()} → {pw['date'].max()}")


@india_app.command("honest")
def india_honest(config: str = CONFIG_OPT, fresh: bool = typer.Option(False, help="recompute the walk-forward scores")):
    """The pre-registered honest test (docs/RESEARCH_INDIA.md): walk-forward models, books, benchmarks."""
    from .alpha import india as I
    cfg = _cfg(config)
    if fresh:
        for n in ("base", "fn"):
            (I.root(cfg) / f"wf_{n}.parquet").unlink(missing_ok=True)
    r = I.honest(cfg, progress=lambda m: rprint(f"[dim]{m}[/dim]"))
    _print_honest(r)


def _print_honest(r: dict) -> None:
    rprint(f"India honest test {r['window'][0]} → {r['window'][1]} ({r['minutes']} min) · live model: {r['live_model']}")
    ex = r.get("excess_vs_nifty500", {})
    for k, v in sorted(r["books"].items(), key=lambda kv: -kv[1].get("cagr", -9)):
        e = ex.get(k)
        rprint(f"  {k:<42} CAGR {v.get('cagr', 0):+6.1%}  Sharpe {v.get('sharpe', 0):5.2f}  maxDD {v.get('maxdd', 0):+6.1%}"
               + (f"  vs Nifty 500 {e['excess']:+5.1%} [{e['lo']:+.1%}, {e['hi']:+.1%}]" if e else ""))
    for k, v in r["ic"].items():
        rprint(f"  IC {k:<22} 21d {v['ic21']:+.3f} (t {v['t21'] if v['t21'] is None else round(v['t21'], 1)}) · 63d {v['ic63'] if v['ic63'] is None else round(v['ic63'], 3)} · top decile {v['top_decile_21d'] or 0:+.2%}/21d")


@india_app.command("train")
def india_train(config: str = CONFIG_OPT):
    from .alpha import india as I
    cfg = _cfg(config)
    rprint(I.train(cfg))
    for n in ("base", "fn"):
        c = I.calibrate(cfg, n)
        rprint(f"calibration {n}: " + " · ".join(f"{h}d IC {c.horizons[h].ic:+.3f}" for h in sorted(c.horizons)))


@india_app.command("daily")
def india_daily(config: str = CONFIG_OPT, retrain: bool = typer.Option(False)):
    """New sessions → prices → panel → score → book → paper books. Prints the picks with short reasons."""
    import logging
    from .alpha import india as I
    logging.getLogger().setLevel(logging.WARNING)
    cfg = _cfg(config)
    r = I.daily(cfg, retrain=retrain, progress=lambda m: None)
    rprint(f"India (NSE) · data through {r['as_of']} · {r['names']} names scored · {r['fetched']} new session(s) · model {r['meta']['live_model']} · "
           + ("risk-on" if r["meta"]["regime_on"] else "risk-OFF (market below its 200-day trend → half gross)"))
    india_picks(config, top=20, universe="large+mid", k=2)
    rprint("Paper books (₹, NSE sessions):")
    for line in r["books"]:
        rprint("  " + line)


@india_app.command("picks")
def india_picks(config: str = CONFIG_OPT, top: int = typer.Option(20), universe: str = typer.Option("large+mid", help="large | large+mid | all"),
                k: int = typer.Option(3, help="reasons per pick"),
                track: str = typer.Option(None, help="long | short | mixed | all: a §7 track's book instead of the model book")):
    """Today's India book with the main reasons for each name (from the API's reasoning layer)."""
    from .api.markets import Registry
    v = Registry(config).get("in")
    if track:
        trs = v.tracks()
        for tr in (("long", "short", "mixed") if track == "all" else (track,)):
            d = trs[tr]
            rprint(f"\n🇮🇳 *{tr.upper()} track* · {d['code']} {d['strategy']} · holding {d['holding_period']} · {v.as_of}")
            rprint(f"  rule: {d['rule']}")
            if d.get("evidence"):
                rprint(f"  _{d['evidence']['text']}_")
            for r in v.picks(top, k, tr):
                f = r["forecast"]
                hz = {"short": "5", "long": "63", "mixed": "21"}[tr]
                e = f["horizons"].get(hz, {})
                er = f" · {hz}-day expected {e['exp_ret']:+.1%}" if e.get("exp_ret") is not None else ""
                up = "; ".join(f"{d2['label'].split(' (')[0]} {d2['value_text']}" for d2 in r["drivers"]["pushing_up"][:k])
                rprint(f"  {r['track']['rank_in_track']:>2}. *{r['ticker'].removesuffix('.NS')}* ₹{r['price']:,.0f} · {r['track']['weight']:.1%}"
                       f" · {r.get('segment') or ''}{er} — {up}")
        cb = next(iter(trs.values())).get("combined")
        if cb:
            rprint(f"\nCombined (equal thirds of {', '.join(cb['sleeves'])}, reset monthly): {cb['cagr']:+.1%}/yr, Sharpe {cb['sharpe']:.2f}, "
                   f"worst drawdown {cb['maxdd']:.0%}; sleeve correlations {', '.join(f'{a} {c:.2f}' for a, c in cb['correlation'].items())}")
        return
    rprint(f"🇮🇳 India picks · {v.as_of} · {v.model_name} · {'risk-on' if v.meta.get('regime_on', True) else 'risk-OFF: half gross'}")
    for i, r in enumerate(v.picks(top, k), 1):
        f = r["forecast"]
        e = f["horizons"].get("21", {})
        er = f" · 21d {e['exp_ret']:+.1%}" if e.get("exp_ret") is not None else ""
        up = "; ".join(f"{d['label'].split(' (')[0]} {d['value_text']}" for d in r["drivers"]["pushing_up"][:k])
        rprint(f"{i:>2}. *{r['ticker'].removesuffix('.NS')}* ₹{r['price']:,.0f} · {r['book']['weight']:.1%} · {r.get('segment') or ''}{er} — {up}")
    if v.evidence.get("text"):
        rprint(f"_{v.evidence['text']}_")
    from .alpha import india as I
    pw = I.load_panel(_cfg(config))
    mo = I.mom30(pw.filter(pl.col("date") == pw["date"].max())).sort("score", descending=True).head(30)
    rprint("📈 Momentum-30 list (the best-tested India strategy: 30 names, equal weight, refreshed every 126 sessions; "
           "next trade per the in_mom30 paper book): " + ", ".join(t.removesuffix(".NS") for t in mo["ticker"].to_list()))


@india_app.command("status")
def india_status(config: str = CONFIG_OPT):
    from .alpha import india as I
    from .ingestion.nse import NSEStore
    cfg = _cfg(config)
    rprint(NSEStore(cfg).status())
    p = I.honest_path(cfg)
    if p.exists():
        _print_honest(json.loads(p.read_text()))


# ── API ──
def _private() -> Path:
    d = Path(os.environ.get("TS_OPS", str(Path.home() / "trade-ops"))) / "private"
    d.mkdir(parents=True, exist_ok=True)
    return d


@api_app.command("init")
def api_init(rotate: bool = typer.Option(False, help="replace the token (old clients stop working)"),
             host_ip: str = typer.Option("", help="IP to put in the certificate (default: this machine's first address)")):
    """Create the access token and a self-signed TLS certificate (both chmod 600, never printed)."""
    d = _private()
    tok = d / "api_token"
    if rotate or not tok.exists():
        tok.write_text(secrets.token_urlsafe(32) + "\n")
        os.chmod(tok, 0o600)
        rprint(f"token written to {tok} (read it there; it is not shown)")
    key, crt = d / "api_key.pem", d / "api_cert.pem"
    if rotate or not crt.exists():
        ip = host_ip or subprocess.run(["hostname", "-I"], capture_output=True, text=True).stdout.split()[0]
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(key), "-out", str(crt), "-days", "825",
                        "-subj", "/CN=trade-system-api", "-addext", f"subjectAltName=IP:{ip},IP:127.0.0.1,DNS:localhost"],
                       check=True, capture_output=True)
        os.chmod(key, 0o600)
        rprint(f"certificate for {ip} → {crt} (copy this file to client devices to verify the server)")


@api_app.command("serve")
def api_serve(host: str = typer.Option("0.0.0.0"), port: int = typer.Option(8765), tls: bool = typer.Option(True)):
    """Serve the API (HTTPS by default)."""
    import uvicorn
    d = _private()
    kw = {"ssl_keyfile": str(d / "api_key.pem"), "ssl_certfile": str(d / "api_cert.pem")} if tls else {}
    uvicorn.run("trading_system.api.server:app", host=host, port=port, workers=1, log_level="info", access_log=True, **kw)


@api_app.command("publish")
def api_publish(push: bool = typer.Option(True, help="force-push the site to the gh-pages branch"),
                dest: str = typer.Option("", help="build directory (default ~/trade-ops/site)")):
    """Build the web app + encrypted snapshot and publish it to GitHub Pages (trade.duttaarka.com)."""
    import logging
    from .api import publish as PB
    logging.getLogger().setLevel(logging.WARNING)
    d = Path(dest) if dest else Path(os.environ.get("TS_OPS", str(Path.home() / "trade-ops"))) / "site"
    info = PB.build_site(d)
    rprint(f"site built in {d}: snapshot {info['bytes_plain'] / 1e6:.1f} MB before compression · " + " · ".join(f"{m} {a} ({n} names)" for m, (a, n) in info["markets"].items()))
    if push:
        rprint(f"pushed gh-pages {PB.push(d)} → https://{PB.DOMAIN}")



# ── multi-horizon forecaster (docs/RESEARCH_FORECAST.md) ─────────────────────
forecast_app = typer.Typer(add_completion=False, help="Term structure of forecasts, 1 session → 2 years, with calibrated ranges.")


@forecast_app.command("term")
def forecast_term(market: list[str] = typer.Option(["us", "in"], help="us and/or in"),
                  cache: bool = typer.Option(False, help="reuse the cached forecast panel instead of rebuilding it")):
    """Rebuild data/gold/forecast/term_{market}.parquet (+ .json) for the latest session (the API serves it)."""
    from .forecast import live as FL
    for m in market:
        p = FL.write(m, cache=cache, log=lambda s: None)
        df, meta = FL.load(m)
        typer.echo(f"{m}: {df['ticker'].n_unique()} names × {df['h'].n_unique()} windows as of {meta['as_of']} → {p}")


technical_app = typer.Typer(add_completion=False, help="Chart patterns, support/resistance, trigger simulations, buy/sell weighting.")
us_tracks_app = typer.Typer(add_completion=False, help="US large/mid-cap research tracks (RESEARCH_US_ENGINE §9): today's holdings.")


@us_tracks_app.command("build")
def us_tracks_build():
    """Rebuild data/gold/us_tracks/latest.json: established large and mid caps × short/mid/long/mixed tracks."""
    from .alpha import us_tracks as UT
    UT.build(log=typer.echo)



@technical_app.command("build")
def technical_build(market: list[str] = typer.Option(["us", "in"], help="us and/or in"),
                    llm: int = typer.Option(30, help="model-written reasons for this many top buys (+ a third as many top sells); 0 = none")):
    """Rebuild data/gold/technical/view_{market}.json (charts, patterns, simulations, buy/sell, reasons) for the site/API."""
    from .config import _load_dotenv, find_project_root
    from .technical import view as TV
    _load_dotenv(find_project_root())   # LLM_* settings for the model-written reasons
    for m in market:
        p = TV.build(m, llm_top=llm, log=typer.echo)
        typer.echo(f"{m}: → {p}")


@forecast_app.command("show")
def forecast_show(ticker: str, market: str = typer.Option("us")):
    """One name's forecast by window (total return incl. risk-free; 50/80/90% ranges)."""
    from .forecast import live as FL
    got = FL.load(market)
    if got is None:
        raise typer.Exit("no term structure built yet: run `ts forecast term`")
    df, meta = got
    t = ticker.upper() + (".NS" if market == "in" and not ticker.upper().endswith(".NS") else "")
    r = df.filter(df["ticker"] == t).sort("h")
    if r.height == 0:
        raise typer.Exit(f"{t} not in the {market} forecast universe")
    pc = lambda x: f"{x:+.1%}"
    typer.echo(f"{t} · as of {meta['as_of']}")
    for x in r.iter_rows(named=True):
        ev = meta["horizons"].get(str(x["h"]), {})
        view = f"rank {x['ir_rank']} · {pc(x['alpha'])} vs market" if ev.get("stock_specific_view") else "market drift (no stock-specific view)"
        typer.echo(f"  {x['label']:>3}: expected {pc(x['exp_simple'])} · median {pc(x['q50_simple'])} · 80% {pc(x['q10_simple'])} … {pc(x['q90_simple'])}"
                   f" · 90% {pc(x['q05_simple'])} … {pc(x['q95_simple'])} · {view}")
