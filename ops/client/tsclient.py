#!/usr/bin/env python3
"""Call the trade-system research API from any device (Python 3.8+, standard library only).

Set once (or pass --url/--token/--cert):
  export TS_API_URL=https://10.163.3.22:8765        # the RIT machine (campus network or RIT VPN)
  export TS_API_TOKEN=...                           # contents of ~/trade-ops/private/api_token on the server
  export TS_API_CERT=~/api_cert.pem                 # copy of ~/trade-ops/private/api_cert.pem (verifies the server)

Examples:
  tsclient.py picks in --top 10            today's India book, with reasons
  tsclient.py forecast us NVDA --narrative per-ticker forecast + a written explanation
  tsclient.py forecast in RELIANCE --live  + delayed live quote
  tsclient.py search in "tata"
  tsclient.py simulate in --horizon 63     Monte Carlo of today's India picks over 63 sessions
  tsclient.py simulate us --holdings AAPL=0.5,MSFT=0.5 --drift historical
  tsclient.py backtest in --model base --universe large+mid --top-k 20 --start 2018-01-01
  tsclient.py backtest us --model challenger --universe top300 --top-k 30 --cost-bps 10
  add --json to any command for the raw response
"""
import argparse
import json
import os
import ssl
import sys
import urllib.error
import urllib.request


def call(args, method, path, body=None):
    url = args.url.rstrip("/") + path
    ctx = ssl.create_default_context(cafile=os.path.expanduser(args.cert)) if args.cert else ssl.create_default_context()
    if args.cert:
        ctx.check_hostname = False            # the certificate names the server's IP; verification is by the pinned file
    req = urllib.request.Request(url, method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {args.token}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, context=ctx, timeout=600) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        sys.exit(f"HTTP {e.code}: {e.read().decode()[:400]}")


def show_pick(p, i=None):
    f, b = p["forecast"], p["book"]
    head = f"{'' if i is None else f'{i:>2}. '}{p['ticker']}  {p.get('name') or ''}"
    print(head)
    print("    " + p["summary"])
    up = p["drivers"]["pushing_up"][:4]
    dn = p["drivers"]["pushing_down"][:3]
    for d in up:
        print(f"      + {d['label']}: {d['value_text']} ({d['percentile']}th pct) → {d['effect']:+.2f}σ")
    for d in dn:
        print(f"      − {d['label']}: {d['value_text']} ({d['percentile']}th pct) → {d['effect']:+.2f}σ")
    so = p.get("second_opinions") or {}
    if so:
        print("      second opinions: " + json.dumps(so, default=str)[:300])
    if p.get("narrative", {}).get("text"):
        print("\n" + p["narrative"]["text"] + "\n")
    if p.get("live"):
        print("      live: " + json.dumps(p["live"])[:200])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=os.environ.get("TS_API_URL", "https://127.0.0.1:8765"))
    ap.add_argument("--token", default=os.environ.get("TS_API_TOKEN", ""))
    ap.add_argument("--cert", default=os.environ.get("TS_API_CERT", ""))
    ap.add_argument("--json", action="store_true")
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("picks"); a.add_argument("market", choices=["us", "in"]); a.add_argument("--top", type=int, default=20)
    a.add_argument("--track", choices=["long", "short", "mixed"], help="India: one of the three parallel strategies")
    a = sp.add_parser("forecast"); a.add_argument("market", choices=["us", "in"]); a.add_argument("ticker")
    a.add_argument("--narrative", action="store_true"); a.add_argument("--live", action="store_true")
    a = sp.add_parser("search"); a.add_argument("market", choices=["us", "in"]); a.add_argument("q")
    a = sp.add_parser("status"); a.add_argument("market", choices=["us", "in"])
    a = sp.add_parser("simulate"); a.add_argument("market", choices=["us", "in"]); a.add_argument("--holdings", default="picks")
    a.add_argument("--horizon", type=int, default=21); a.add_argument("--paths", type=int, default=5000)
    a.add_argument("--drift", choices=["model", "historical", "zero"], default="model")
    a = sp.add_parser("backtest"); a.add_argument("market", choices=["us", "in"]); a.add_argument("--model", default=None)
    a.add_argument("--universe", default=None); a.add_argument("--top-k", type=int, default=20); a.add_argument("--rebalance", type=int, default=21)
    a.add_argument("--cost-bps", type=float, default=None); a.add_argument("--start"); a.add_argument("--end")
    args = ap.parse_args()
    if not args.token:
        sys.exit("set TS_API_TOKEN (or --token)")
    if args.cmd == "picks":
        r = call(args, "GET", f"/v1/picks/{args.market}?top={args.top}" + (f"&track={args.track}" if args.track else ""))
        if args.json:
            return print(json.dumps(r, indent=1))
        print(f"{args.market.upper()} picks · {r['as_of']} · {r['model']}\n")
        if r.get("track"):
            print(f"Rule: {r['track']['rule']}.\nHolding: {r['track']['holding_period']} · {r['track']['chosen_by']}\n")
        for i, p in enumerate(r["picks"], 1):
            show_pick(p, i)
        if r["evidence"].get("text"):
            print("\n" + r["evidence"]["text"])
    elif args.cmd == "forecast":
        q = "&".join(x for x in ("narrative=true" if args.narrative else "", "live=true" if args.live else "") if x)
        r = call(args, "GET", f"/v1/forecast/{args.market}/{args.ticker}" + (f"?{q}" if q else ""))
        print(json.dumps(r, indent=1)) if args.json else show_pick(r)
    elif args.cmd == "search":
        print(json.dumps(call(args, "GET", f"/v1/search/{args.market}?q={urllib.request.quote(args.q)}"), indent=1))
    elif args.cmd == "status":
        print(json.dumps(call(args, "GET", f"/v1/status/{args.market}"), indent=1))
    elif args.cmd == "simulate":
        hold = "picks" if args.holdings == "picks" else {k: float(v) for k, v in (x.split("=") for x in args.holdings.split(","))}
        r = call(args, "POST", "/v1/simulate/portfolio", {"market": args.market, "holdings": hold, "horizon_days": args.horizon,
                                                         "paths": args.paths, "drift": args.drift})
        if args.json:
            return print(json.dumps(r, indent=1))
        q = r["quantiles"]
        print(f"{args.horizon}-session outlook ({r['drift']} drift, {r['paths']} paths, {r['history_days_used']} days of history):")
        print(f"  mean {r['mean']:+.1%} · median {q['p50']:+.1%} · 90% range {q['p05']:+.1%} … {q['p95']:+.1%} · P(loss) {r['p_loss']:.0%}")
        print(f"  95% VaR {r['var95']:.1%} · CVaR {r['cvar95']:.1%} · median worst drawdown {r['max_drawdown_median']:.1%}")
    elif args.cmd == "backtest":
        body = {"market": args.market, "top_k": args.top_k, "rebalance_days": args.rebalance}
        for k, v in (("model", args.model), ("universe", args.universe), ("cost_bps", args.cost_bps), ("start", args.start), ("end", args.end)):
            if v is not None:
                body[k] = v
        r = call(args, "POST", "/v1/simulate/backtest", body)
        if args.json:
            return print(json.dumps(r, indent=1))
        s, b = r["stats"], r.get("benchmark", {})
        print(f"{r['window'][0]} → {r['window'][1]}: {s['cagr']:+.1%}/yr · Sharpe {s['sharpe']:.2f} · max drawdown {s['maxdd']:+.1%} · turnover {r['turnover_per_year']:.1f}×/yr")
        if b:
            e = r["excess_vs_benchmark"]
            print(f"  {b['name']}: {b['cagr']:+.1%}/yr · Sharpe {b['sharpe']:.2f} → excess {e['excess']:+.1%}/yr (95% CI {e['lo']:+.1%} … {e['hi']:+.1%})")
        print("  by start day: " + " ".join(f"{x:+.1%}" for x in r["by_start_day_cagr"]))
        print("  by year: " + " ".join(f"{y} {v:+.0%}" for y, v in s.get("by_year", {}).items()))


if __name__ == "__main__":
    main()
