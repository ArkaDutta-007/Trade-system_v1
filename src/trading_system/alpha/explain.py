"""Why the model ranks a stock where it does: exact per-feature attributions, turned into plain language.

For a tree model the prediction is a sum of per-feature contributions (TreeSHAP; XGBoost computes them exactly with
``pred_contribs``). The forecast shown to the user is a composite of the per-horizon scores, each standardised
across that day's universe and weighted by the horizon's realised skill, so a feature's effect on the composite is

    effect_f = Σ_h  w_h · contribution_{h,f} / sd_h            (in standard deviations of the composite)

and the effects plus the base value add up to the stock's composite. The text says which way each input pushed
and by how much, next to the input's actual value and where that value sits in today's universe. It never claims
an input is "good" or "bad" in general: the same input can push different stocks in different directions.
"""
from __future__ import annotations

import numpy as np

# feature → (label, kind). kind decides how the raw value is printed.
FEATURE_INFO = {
    "ret_1": ("Yesterday's return", "ret"), "ret_5": ("Last week's return", "ret"), "ret_21": ("Last month's return", "ret"),
    "ret_63": ("3-month return", "ret"), "ret_126": ("6-month return", "ret"), "ret_252": ("12-month return", "ret"),
    "mom_12_1": ("12-month momentum, skipping the last month", "ret"), "vol_21": ("1-month volatility (annualised)", "pct"),
    "vol_63": ("3-month volatility (annualised)", "pct"), "vol_252": ("1-year volatility (annualised)", "pct"),
    "dvol_63": ("3-month downside volatility", "pct"), "skew_63": ("3-month return skew", "num"), "kurt_63": ("3-month return kurtosis (tail-heaviness)", "num"),
    "max_ret_21": ("Biggest daily gain in the last month (lottery-ness)", "ret"), "min_ret_21": ("Biggest daily loss in the last month", "ret"),
    "log_dv_21": ("Trading value per day (liquidity)", "money"), "amihud_21": ("Price impact per traded unit (illiquidity)", "num"),
    "vol_ratio_5_63": ("Volume this week vs its 3-month norm", "x"), "dist_52w_high": ("Distance from the 52-week high", "ret"),
    "dist_52w_low": ("Distance above the 52-week low", "ret"), "sma_gap_50": ("Price vs its 50-day average", "ret"),
    "sma_gap_200": ("Price vs its 200-day average", "ret"), "up_frac_63": ("Share of up days in 3 months", "share"),
    "overnight_21": ("Overnight (close-to-open) return, last month", "ret"), "intraday_21": ("Intraday (open-to-close) return, last month", "ret"),
    "parkinson_21": ("Intraday range volatility, last month", "pct"), "range_pos_21": ("Where the price sits in its 1-month range", "share"),
    "beta_63": ("Market beta (3 months)", "num"), "idio_vol_63": ("Stock-specific volatility (3 months)", "pct"),
    "log_price": ("Share price level", "price"), "spread_ar_21": ("Estimated bid-ask spread", "pct"),
    "ep_ttm": ("Earnings yield (trailing 12 months)", "pct"), "bm": ("Book-to-market", "num"), "sp_ttm": ("Sales-to-price", "num"),
    "cfp_ttm": ("Cash-flow yield", "pct"), "gp_assets": ("Gross profit / assets (quality)", "pct"), "roe_ttm": ("Return on equity", "pct"),
    "roa_ttm": ("Return on assets", "pct"), "asset_growth": ("Asset growth (1 year)", "ret"), "rev_growth": ("Revenue growth (1 year)", "ret"),
    "accruals": ("Accruals (earnings not backed by cash)", "pct"), "leverage": ("Liabilities / assets", "share"),
    "log_mcap": ("Company size (market value)", "money"), "fund_age_days": ("Days since the last financial report", "days"),
    "sue": ("Earnings surprise (last report)", "num"), "rev_sue": ("Revenue surprise (last report)", "num"), "sue_chg": ("Change in earnings surprise", "num"),
    "ear_3d": ("Price reaction to the last earnings report", "ret"), "news_n_5": ("News articles, last week", "count"),
    "news_n_21": ("News articles, last month", "count"), "news_sent_5": ("News sentiment, last week", "num"), "news_sent_21": ("News sentiment, last month", "num"),
    "news_n_z": ("News volume vs its norm", "num"), "si_days_to_cover": ("Short interest, days to cover", "num"), "si_ratio": ("Short interest relative to volume", "num"),
    "si_chg": ("Change in short interest", "ret"), "sv_ratio_5": ("Short-sale share of volume, last week", "pctval"),
    "sector_rel_63": ("3-month return vs its sector", "ret"), "res_mom_12_1": ("Momentum net of the market (risk-scaled)", "num"),
    "seas_21_1_5": ("Same-month return in past years (seasonality)", "ret"), "ind_mom_126": ("Industry 6-month momentum", "ret"),
    "deliv_5": ("Delivery share of volume, last week (India)", "pctpt"), "deliv_chg": ("Delivery share vs its 3-month norm (India)", "pctpt"),
    "lock_up_21": ("Days locked at the upper price band, last month (India)", "count"),
    "lock_dn_21": ("Days locked at the lower price band, last month (India)", "count"),
}


def label(f: str) -> str:
    return FEATURE_INFO.get(f, (f.replace("_", " "), "num"))[0]


def fmt(f: str, v: float | None, currency: str = "$") -> str:
    if v is None or not np.isfinite(v):
        return "n/a"
    kind = FEATURE_INFO.get(f, ("", "num"))[1]
    if kind in ("ret", "pct"):
        return f"{v:+.1%}" if kind == "ret" else f"{v:.1%}"
    if kind == "share":
        return f"{v:.0%}"
    if kind == "pctval":
        return f"{v:.0f}%"
    if kind == "pctpt":
        return f"{v:+.1f} pts" if f.endswith("chg") else f"{v:.1f}%"
    if kind == "money":
        x = float(np.expm1(v))
        unit = [(1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")] if currency == "$" else [(1e7, " Cr"), (1e5, " L")]
        for s, u in unit:
            if x >= s:
                return f"{currency}{x / s:,.1f}{u}"
        return f"{currency}{x:,.0f}"
    if kind == "price":
        return f"{currency}{float(np.exp(v)):,.2f}"
    if kind == "x":
        return f"{v:.2f}×"
    if kind in ("count", "days"):
        return f"{v:.0f}"
    return f"{v:+.2f}"


def composite_effects(models: dict, X: np.ndarray, weights: dict[int, float], sd: dict[int, float]) -> tuple[np.ndarray, float]:
    """(n, F) effects on the composite (in composite standard deviations) and the summed bias term."""
    eff, bias = None, 0.0
    tot = sum(weights.values()) or 1.0
    for h, m in models.items():
        w = weights.get(int(h), 0.0) / tot
        if w == 0:
            continue
        c = m.contributions(X)                                  # (n, F + 1): last column = bias
        part = w * c[:, :-1] / max(sd.get(int(h), 1.0), 1e-9)
        eff = part if eff is None else eff + part
        bias += float(w * c[0, -1] / max(sd.get(int(h), 1.0), 1e-9))
    return eff, bias


def drivers(eff_row: np.ndarray, feats: list[str], raw: dict, pct: dict, k: int = 5, currency: str = "$") -> dict:
    """Top ``k`` inputs pushing the composite up and down, with their values and percentiles."""
    order = np.argsort(eff_row)
    item = lambda i: {"feature": feats[i], "label": label(feats[i]), "value": None if raw.get(feats[i]) is None else float(raw[feats[i]]),
                      "value_text": fmt(feats[i], raw.get(feats[i]), currency),
                      "percentile": None if pct.get(feats[i]) is None else round(100 * float(pct[feats[i]])),
                      "effect": round(float(eff_row[i]), 4)}
    up = [item(i) for i in order[::-1][:k] if eff_row[i] > 0]
    dn = [item(i) for i in order[:k] if eff_row[i] < 0]
    total = float(np.abs(eff_row).sum()) or 1.0
    groups = {}
    for i, f in enumerate(feats):
        g = group_of(f)
        groups[g] = groups.get(g, 0.0) + float(eff_row[i])
    return {"pushing_up": up, "pushing_down": dn, "by_theme": {g: round(v, 3) for g, v in sorted(groups.items(), key=lambda kv: -abs(kv[1]))},
            "share_explained_by_top": round(float(sum(abs(x["effect"]) for x in up + dn)) / total, 2)}


def group_of(f: str) -> str:
    if f in ("ret_1", "ret_5", "ret_21", "max_ret_21", "min_ret_21", "overnight_21", "intraday_21", "range_pos_21", "lock_up_21", "lock_dn_21"):
        return "short-term price action"
    if f in ("ret_63", "ret_126", "ret_252", "mom_12_1", "res_mom_12_1", "dist_52w_high", "dist_52w_low", "sma_gap_50", "sma_gap_200",
             "up_frac_63", "sector_rel_63", "ind_mom_126", "seas_21_1_5"):
        return "trend and momentum"
    if f in ("vol_21", "vol_63", "vol_252", "dvol_63", "skew_63", "kurt_63", "parkinson_21", "beta_63", "idio_vol_63"):
        return "risk"
    if f in ("log_dv_21", "amihud_21", "vol_ratio_5_63", "spread_ar_21", "log_price", "log_mcap", "deliv_5", "deliv_chg"):
        return "size, liquidity and trading"
    if f.startswith(("news", "si_", "sv_")):
        return "news and short selling"
    return "fundamentals and earnings"


def ordinal(n: float) -> str:
    n = int(round(n))
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def sentence(d: dict) -> str:
    v = f"{d['value_text']}" + (f", {ordinal(d['percentile'])} percentile today" if d.get("percentile") is not None else "")
    return f"{d['label']} ({v}) {'raised' if d['effect'] > 0 else 'lowered'} the score by {abs(d['effect']):.2f} σ"


def summary(r: dict, currency: str = "$") -> str:
    """A short plain-language paragraph from a forecast record (see api.markets.View.forecast)."""
    f = r["forecast"]
    hz = f.get("horizons", {})
    parts = [f"{r['ticker']} ranks {f['rank']} of {f['universe_size']} ({ordinal(f['percentile'])} percentile) on the {r['model']}."]
    e = hz.get("21") or hz.get(21)
    if e and e.get("exp_ret") is not None:
        band = f" (80% band {e['q10']:+.1%} to {e['q90']:+.1%})" if e.get("q10") is not None else ""
        parts.append(f"Calibrated expectation over 21 sessions: {e['exp_ret']:+.1%}{band}.")
    up, dn = r["drivers"]["pushing_up"][:3], r["drivers"]["pushing_down"][:2]
    if up:
        parts.append("Main reasons: " + "; ".join(sentence(x) for x in up) + ".")
    if dn:
        parts.append("Holding it back: " + "; ".join(sentence(x) for x in dn) + ".")
    rk = r.get("risk", {})
    if rk:
        parts.append(f"Risk: {rk.get('vol_annual', 0):.0%} annual volatility" + (f", beta {rk['beta']:.2f}" if rk.get("beta") is not None else "")
                     + (f", {rk['from_52w_high']:+.0%} from its 52-week high" if rk.get("from_52w_high") is not None else "") + ".")
    b = r.get("book", {})
    if b.get("in_book"):
        rr = f" (rank {b['risk_adjusted_rank']} once the score is divided by volatility, which is how the book chooses)" if b.get("risk_adjusted_rank") else ""
        parts.append(f"In today's model book at {b['weight']:.1%} of capital{rr}.")
    elif b.get("why_not"):
        parts.append(f"Not in today's book: {b['why_not']}.")
    ev = r.get("evidence", {})
    if ev.get("text"):
        parts.append(ev["text"])
    return " ".join(parts)
