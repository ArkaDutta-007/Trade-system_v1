#!/usr/bin/env python3
"""Indian factor premiums over three decades, survivorship-adjusted (IIM Ahmedabad data library, release 2025-12).

Agarwalla, Jacob & Varma (2013), "Four factor model in Indian equities market", IIMA W.P. 2013-09-05; data built
from CMIE Prowess with dead firms included. Monthly returns in percent. Reported: annualised mean, Sharpe and
t-statistic of each factor by era, and the long-only legs of size × momentum (big winners, big losers, …) against
the market, because a long-only investor can only buy one side.
Results → reports/alpha/india_factors.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
D = REPO / "data" / "external" / "iima"


def load(name):
    df = pd.read_csv(D / f"{name}.csv", na_values=["NA"])
    df.index = pd.PeriodIndex(df.pop("Date"), freq="M")
    return df / 100


def stats(x):
    x = x.dropna()
    if len(x) < 24:
        return None
    m, s = x.mean() * 12, x.std() * np.sqrt(12)
    return {"ann_mean": round(float(m), 4), "sharpe": round(float(m / s), 2), "t": round(float(x.mean() / x.std() * np.sqrt(len(x))), 1), "months": int(len(x))}


def main():
    f = load("FourFactors_and_Market_Returns_Monthly")
    sm = load("Size_Momentum_Portfolio_Returns_Monthly")
    sm.columns = [c.split()[1] for c in sm.columns]                  # WB WS LB LS
    mkt = f["MF"] + f["RF"]
    eras = {"1994-2007": ("1994-01", "2007-12"), "2008-2015": ("2008-01", "2015-12"), "2016-2025": ("2016-01", "2025-12"), "2021-2025": ("2021-01", "2025-12"), "all": ("1994-01", "2025-12")}
    res = {"factors": {}, "long_only_vs_market": {}}
    for k, (a, b) in eras.items():
        res["factors"][k] = {c: stats(f[c].loc[a:b]) for c in ("MF", "SMB", "HML", "WML")}
        res["long_only_vs_market"][k] = {c: stats((sm[c] - mkt).loc[a:b]) for c in sm.columns}
        res["long_only_vs_market"][k]["market_total"] = stats(mkt.loc[a:b])
    (REPO / "reports" / "alpha").mkdir(parents=True, exist_ok=True)
    (REPO / "reports" / "alpha" / "india_factors.json").write_text(json.dumps(res, indent=1))
    for k in eras:
        fa = res["factors"][k]
        print(f"{k:<10} " + " · ".join(f"{c} {v['ann_mean']:+.1%} (Sh {v['sharpe']:.2f}, t {v['t']:+.1f})" for c, v in fa.items() if v))
        lo = res["long_only_vs_market"][k]
        print(f"{'':<10} long-only vs market: " + " · ".join(f"{c} {v['ann_mean']:+.1%} (t {v['t']:+.1f})" for c, v in lo.items() if v and c != "market_total")
              + f" · market {lo['market_total']['ann_mean']:+.1%}/yr")


if __name__ == "__main__":
    main()
