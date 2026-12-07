"""The site's chart code (web/chart.js) run under node: its in-browser trigger simulator must agree with
technical/sim.py (same bootstrap, same exit rules; different random streams, so agreement is statistical), and the
chart must render without NaN/undefined coordinates for the names in the built technical view."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from trading_system.technical import sim as SM

REPO = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")

HARNESS = r"""
const fs = require("fs"), vm = require("vm");
const app = fs.readFileSync(process.argv[2] + "/web/app.js", "utf8");
const helpers = app.slice(app.indexOf("const $ ="), app.indexOf("const store"));
const chart = fs.readFileSync(process.argv[2] + "/web/chart.js", "utf8").replace('"use strict";', "");
const ctx = { console, document: { querySelector: () => null, querySelectorAll: () => [] } };
vm.createContext(ctx);
vm.runInContext((helpers + "\n" + chart).replace(/^const /gm, "var ").replace(/^function /gm, "var _f; function "), ctx);
const job = JSON.parse(fs.readFileSync(0, "utf8"));
const out = {};
if (job.drift) out.drift = ctx.driftOf(job.x, "model");
if (job.sims) out.sims = job.sims.map((o) => { const s = ctx.simTrigger(job.x, o); delete s.rets; return s; });
if (job.view) {
  const d = JSON.parse(fs.readFileSync(job.view, "utf8")); const bad = []; let n = 0;
  for (const [t, x0] of Object.entries(d.names).slice(0, job.limit)) {
    const x = { ...x0, cal: d.cal }; n++;
    for (const tf of [21, 63, 126, 252, 504]) {
      ctx.C.tf = tf;
      try { const h = ctx.drawChart(x); if (/NaN|undefined|Infinity/.test(h)) bad.push(`${t} ${tf}: ${(h.match(/.{40}(NaN|undefined|Infinity)/) || [""])[0]}`); }
      catch (e) { bad.push(`${t} ${tf} threw ${e.message}`); }
    }
    // code-made values only: written reasons may legitimately contain the words
    try { const m = ctx.chartCard(x).match(/(NaN|undefined)(%|<|"| ·)|[=>:]\s?(NaN|undefined)/); if (m) bad.push(`${t} card: ${m[0]}`); }
    catch (e) { bad.push(`${t} card threw ${e.message}`); }
  }
  out.render = { n, bad };
}
process.stdout.write(JSON.stringify(out));
"""


def _node(tmp_path: Path, job: dict) -> dict:
    h = tmp_path / "harness.js"
    h.write_text(HARNESS)
    p = subprocess.run(["node", str(h), str(REPO)], input=json.dumps(job), capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(p.stdout)


def test_browser_simulator_agrees_with_the_python_one(tmp_path):
    rng = np.random.default_rng(11)
    r = rng.standard_t(4, 503) * 0.012 + 0.0004                          # fat-tailed daily returns, ~2 years
    c = 100 * np.exp(np.r_[0, np.cumsum(r)])
    x = {"c": c.tolist(), "t": [f"2024-{1 + i // 28 % 12:02d}-{1 + i % 28:02d}" for i in range(len(c))], "fc": []}
    p = float(c[-1])
    setups = [   # (dir, trigger, stop, target, wait, hold, drift)
        (1, (p * 1.03, 0.0), p * 0.97, p * 1.12, 20, 42, 0.0),          # breakout above a flat line
        (-1, (p * 0.98, -0.0005 * p), p * 1.02, p * 0.90, 15, 63, 0.0003),   # breakdown through a falling line, drift up
        (1, None, p * 0.93, p * 1.10, 0, 63, 0.0),                       # already in: buy now
    ]
    n = 40_000
    js = _node(tmp_path, {"x": x, "sims": [{"dir": d, "trig": list(tr) if tr else None, "stop": s, "target": t, "wait": w, "hold": h,
                                            "drift": dr, "n": n, "seed": 5} for d, tr, s, t, w, h, dr in setups]})["sims"]
    x["fc"] = [[21, 0.012] + [None] * 9]
    assert abs(_node(tmp_path, {"x": x, "drift": True})["drift"] - SM.log_drift(0.012, 21, r)) < 1e-12
    for (d, tr, s, t, w, h, dr), j in zip(setups, js):
        py = SM.trigger_sim(r, p, d, tr, s, t, wait=w, hold=h, drift=dr, n=n, seed=5)
        for k in ("p_trigger", "p_target", "p_stop", "p_time", "p_profit"):
            assert abs(j[k] - py[k]) < 0.015, (d, k, j[k], py[k])
        assert abs(j["mean_ret"] - py["mean_ret"]) < 0.004, (d, j["mean_ret"], py["mean_ret"])
        assert abs(j["median_days"] - py["median_days"]) <= 2


def test_every_built_chart_renders_without_bad_coordinates(tmp_path):
    views = [v for v in (REPO / "data/gold/technical/view_us.json", REPO / "data/gold/technical/view_in.json") if v.exists()]
    if not views:
        pytest.skip("no built technical view on this machine")
    for v in views:
        res = _node(tmp_path, {"view": str(v), "limit": 400})["render"]
        assert res["n"] > 0 and not res["bad"], (v.name, res["bad"][:5])
        assert not re.search(r"NaN", json.dumps(res))
