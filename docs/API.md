# Research API — forecasts, reasoned picks and simulations from any device

A read-only HTTPS service on the RIT machine. It serves the US and India models' forecasts with the reasoning
behind each one, today's picks, Monte Carlo simulations of any portfolio, and replays of the book rules on the
honest walk-forward scores. It never places or changes a trade.

## Connect

| what | where |
|---|---|
| Address | `https://10.163.3.22:8765`: the RIT campus network, or off campus through the RIT VPN |
| Token | `~/trade-ops/private/api_token` on the server. Send it as `Authorization: Bearer <token>`. `ts api init --rotate` replaces it |
| Certificate | `~/trade-ops/private/api_cert.pem`, self-signed. Copy it to each device so clients can verify the server |
| Interactive docs | `https://10.163.3.22:8765/docs`: every route, with a "try it" button |
| Service | `systemctl --user status trade-api`. Logs in `~/trade-ops/logs/trade-api.log` |

The server is not reachable from the open internet. If you want that, the safe options are a Tailscale node or a
Cloudflare tunnel in front of it; both need your account, so they are not set up.

## Python client (any device, standard library only)

Copy `ops/client/tsclient.py` and the certificate to the device, then:

```bash
export TS_API_URL=https://10.163.3.22:8765 TS_API_TOKEN=<token> TS_API_CERT=~/api_cert.pem
python3 tsclient.py picks in --top 10                 # India book with reasons for each pick
python3 tsclient.py picks in --track short            # the short-term track's book (also: long, mixed)
python3 tsclient.py forecast us NVDA --narrative      # one ticker, plus a written explanation
python3 tsclient.py forecast in RELIANCE --live       # plus a delayed live quote
python3 tsclient.py simulate in --horizon 63          # Monte Carlo of today's India picks
python3 tsclient.py simulate us --holdings AAPL=0.5,MSFT=0.5 --drift historical
python3 tsclient.py backtest in --model base --universe large+mid --start 2018-01-01
python3 tsclient.py backtest us --model challenger --universe top300 --top-k 30
```

## Routes

| route | returns |
|---|---|
| `GET /v1/health` | liveness, no token needed |
| `GET /v1/markets` | each market's data date, model and universe size |
| `GET /v1/status/{us\|in}` | horizon weights, market regime, honest-test evidence |
| `GET /v1/picks/{market}?top=20&k=5` | today's book: a full forecast record (below) for each pick |
| `GET /v1/picks/in?track=long\|short\|mixed` | one of the three parallel India strategies (RESEARCH_INDIA §7). Each record gains a `track` block: the rule, the name's weight and rank in that track, and the holding period |
| `GET /v1/tracks/{market}` | the parallel strategies: each one's rule, today's holdings, why it was chosen, its honest results and the combined book |
| `GET /v1/forecast/{market}/{ticker}` | the forecast record for any name in the model's universe. Add `?narrative=true` for a written explanation and `?live=true` for a delayed quote |
| `GET /v1/search/{market}?q=` | tickers and company names matching `q` |
| `POST /v1/simulate/portfolio` | Monte Carlo: `{"market", "holdings": {ticker: weight} or "picks", "horizon_days", "paths", "drift": "model"\|"historical"\|"zero"}` |
| `GET /v1/strategies/{market}` | strategies the backtest can replay, each with its honest results, sub-periods, forward Monte Carlo, survivorship bias, capacity and overfitting checks |
| `POST /v1/simulate/backtest` | book replay: `{"market", "model", "universe", "top_k", "rebalance_days", "cost_bps", "start", "end", "tranches", "regime_overlay", "cash_interest"}`. Fields you leave out take the strategy's own defaults |

Indian tickers can be given with or without `.NS`.

### The forecast record: the reasoning for one stock

- **`forecast`**
  - Rank and percentile in today's universe.
  - Per horizon (5, 21 and 63 sessions): the calibrated expected return, an 80% band, the score percentile, and the horizon's weight in the composite.
- **`drivers`**: the inputs that pushed the score up and down. Each has its value, its percentile today and its effect in standard deviations of the score.
  - Effects are exact TreeSHAP attributions from the XGBoost models, combined the same way the composite combines horizons, so they add up to the score.
  - `by_theme` totals the effects by theme: trend and momentum, risk, short-term price action, liquidity, fundamentals, news.
- **`risk`**: volatility, beta, distance from the 52-week high, worst day of the last month, liquidity.
- **`book`**: whether the name is held and at what weight, its rank once the score is divided by volatility (which is how the book chooses), and why it is not held if it isn't.
- **`second_opinions`**
  - US: the point-in-time challenger and the factor-neutral model, the local language model's screen, and the last earnings release as read by Qwen with the company name hidden.
  - India: the other India model.
- **`context`**
  - US: headlines from the last 7 days.
  - India: liquidity segment, Nifty index membership, industry, delivery share, price-band locks.
- **`tracks_holding`** (India): which of the long, short and mixed books hold the name today, and at what weight.
- **`evidence`**: what the honest test (failed stocks included) says about this model, quoted on every record.
- **`summary`**: the record in one paragraph.
- **`narrative`** (optional): 150–220 words by qwen3.7-flash, written only from the record. It costs about $0.0003 and is cached per ticker per day.

### Simulations

- **Portfolio.** A stationary block bootstrap of the holdings' joint daily returns, 10-day blocks by default. It keeps their correlation and fat tails.
  - `drift: model` replaces each holding's mean with its calibrated expected return. These are optimistic: see the evidence.
  - It returns the mean, quantiles, probability of loss, 95% VaR and CVaR, and the drawdown distribution.
- **Backtest.** Replays the production book rules on scores where each date was scored by a model trained only on earlier data. Universes are point in time, failed stocks included.
  - US models: `production`, `challenger`, `factor_neutral`. Universes `top300` or `all`. Scores from Nov 2024 on.
  - India strategies: `momentum30`, `model`, `blend`, `momentum12_1`, `model_fn`, `low_volatility`, `equal_weight`. Universes `large`, `large+mid`, `top200` or `all`. Scores from 2011 on.
  - `cash_interest: true` (India) credits idle cash with the 3-month rate.
  - Reported: tranches averaged over several start days, the spread across start days, calendar years, and the excess over SPY or the Nifty 500 with a bootstrap interval.
