"""RESEARCH_FORECAST §7: does centring the residual shape (removing its mean) keep India's accuracy, and what does it
do to the US? Development window 2014-01 → 2024-12, fully elapsed windows only, location = drift + drag.

    python ops/research/forecast_shape_2026_12.py run      → reports/alpha/forecast_shape.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from trading_system.forecast import evaluate as E  # noqa: E402
from trading_system.forecast import model as M  # noqa: E402
from trading_system.forecast import pipeline as PL  # noqa: E402

OUT = REPO / "reports/alpha/forecast_shape.json"
HS = (21, 63, 126, 252, 504)
ZC = [f"{int(t * 100):02d}" for t in M.TAUS]


def score(d: pl.DataFrame, zq: pl.DataFrame, dates: list, h: int) -> dict:
    last_ok = dates[len(dates) - 1 - h]
    x = (d.join(zq, on=["date", "ticker"], how="inner")
         .filter((pl.col("date") >= E.DEV_START) & (pl.col("date") < E.HOLDOUT) & (pl.col("date") <= last_ok))
         .drop_nulls("r").filter(pl.col("r").is_finite() & pl.col("sig").is_finite()))
    r, m, s = x["r"].to_numpy(), x["base"].to_numpy(), x["sig"].to_numpy()
    Q = {t: m + s * x[f"z_{c}"].to_numpy() for t, c in zip(M.TAUS, ZC)}
    pin = float(np.mean([E.pinball(r, Q[t], t).mean() for t in M.TAUS]))
    return {"rows": int(len(r)), "dates": int(x["date"].n_unique()), "pinball": pin,
            "median_hit": float(np.mean(r < Q[0.5])),
            "cover80": float(np.mean((r >= Q[0.1]) & (r <= Q[0.9]))), "cover90": float(np.mean((r >= Q[0.05]) & (r <= Q[0.95]))),
            # the live 'expected' is exp(m + ½σ²) − 1; is the median above it?
            "median_above_mean": float(np.mean(s * x["z_50"].to_numpy() > 0.5 * s * s)),
            "mean_z_outcomes": float(np.mean(((r - m) / s)[np.isfinite((r - m) / s)]))}


def run() -> None:
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    for mk in ("in", "us"):
        t0 = time.time()
        dates, _, u = PL.market_frame(mk)
        for h in HS:
            if str(h) in out.get(mk, {}):
                continue
            d = PL.base_frame(u, h).with_columns(z=(pl.col("r") - pl.col("base")) / pl.col("sig"))
            res = {}
            for name, centre in (("current", False), ("centred", True)):
                zq = M.shape_walkforward(d, h, refit=63, group="vol_dec", window=None if h >= 126 else 756, centre=centre)
                res[name] = score(d, zq, dates, h)
            res["pinball_change"] = res["centred"]["pinball"] / res["current"]["pinball"] - 1
            out.setdefault(mk, {})[str(h)] = res
            OUT.write_text(json.dumps(out, indent=1))
            c, n = res["current"], res["centred"]
            print(f"{mk} h={h:3d} rows {c['rows']:8d} | mean z {c['mean_z_outcomes']:+.3f} | pinball {c['pinball']:.5f} → {n['pinball']:.5f} "
                  f"({res['pinball_change']:+.2%}) | median hit {c['median_hit']:.3f} → {n['median_hit']:.3f} | cover80 "
                  f"{c['cover80']:.3f} → {n['cover80']:.3f} | median>mean {c['median_above_mean']:.0%} → {n['median_above_mean']:.0%} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    ind = out.get("in", {})
    ok = all(ind[str(h)]["pinball_change"] <= 0.005 and
             (abs(ind[str(h)]["centred"]["median_hit"] - 0.5) <= 0.02 or
              abs(ind[str(h)]["centred"]["median_hit"] - 0.5) <= abs(ind[str(h)]["current"]["median_hit"] - 0.5)) for h in HS if str(h) in ind)
    out["verdict"] = {"adopt": bool(ok and len(ind) == len(HS)), "rule": "RESEARCH_FORECAST §7"}
    OUT.write_text(json.dumps(out, indent=1))
    print("verdict:", out["verdict"])


if __name__ == "__main__":
    {"run": run}[sys.argv[1]]()
