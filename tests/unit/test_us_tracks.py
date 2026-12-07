"""US large/mid-cap tracks (RESEARCH_US_ENGINE §9/§10): the config codes, the volatility estimate, the overlay rule,
and the evidence text that says whether the stock-level list is a faithful proxy of the tested portfolio."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from trading_system.alpha import us_tracks as UT

SIG = {"below": False, "bear": False, "hivol": False, "spy_vs_sma200": 0.05}


def test_every_fallback_code_parses():
    for tr, code in UT.FALLBACK.items():
        c = UT._parse(code)
        assert c["sleeve"] in {"strev", "mom", "cons", "qual", *UT.BLENDS}, tr
        assert c["target"] == pytest.approx(0.18) and c["est"] == "ewma21" and c["reb"] == 5
    assert UT._parse("qcm/bear24v/static/L1.5/sma200h/r21") == {
        "sleeve": "qcm", "crash": "bear24v", "target": None, "est": None, "L": 1.5, "trend": "sma200h", "reb": 21}


def test_ewma_vol_annualises_and_weights_recent_days_more():
    assert UT._ewm_vol(np.full(300, 0.01)) == pytest.approx(0.01 * math.sqrt(252))
    calm_then_wild = np.r_[np.full(200, 0.002), np.full(20, 0.03)]
    wild_then_calm = calm_then_wild[::-1]
    assert UT._ewm_vol(calm_then_wild) > 2 * UT._ewm_vol(wild_then_calm)
    assert UT._ewm_vol(np.r_[np.nan, np.full(50, 0.01)]) == pytest.approx(0.01 * math.sqrt(252))   # gaps ignored


def test_exposure_is_target_over_vol_capped_then_halved_below_trend():
    c = UT._parse("mom/bear24v/vt18-ewma21/L1.25/sma200h/r5")
    assert UT._exposure(c, 0.36, SIG)[0] == pytest.approx(0.5)
    assert UT._exposure(c, 0.09, SIG)[0] == pytest.approx(1.25)                          # capped at L
    assert UT._exposure(c, 0.36, SIG | {"below": True})[0] == pytest.approx(0.25)        # halved
    assert UT._exposure(c, float("nan"), SIG)[0] == pytest.approx(1.0)                   # no history: plain 100%
    assert UT._exposure(UT._parse("cons/none/static/L1/none/r5"), 0.5, SIG | {"below": True})[0] == 1.0


def test_crash_switch_needs_both_a_bear_market_and_high_volatility():
    c = UT._parse(UT.FALLBACK["mixed"])
    assert not UT._exposure(c, 0.2, SIG | {"bear": True})[1]
    assert not UT._exposure(c, 0.2, SIG | {"hivol": True})[1]
    e, crash, notes = UT._exposure(c, 0.2, SIG | {"bear": True, "hivol": True})
    assert crash and "ACTIVE now" in notes[-1]
    assert not UT._exposure(UT._parse(UT.FALLBACK["long"]), 0.2, SIG | {"bear": True, "hivol": True})[1]   # no bear24v


def test_evidence_says_when_the_list_is_a_loose_proxy(tmp_path, monkeypatch):
    rep = {"walkforward": {"spans": {"oos": {"short": {"cagr": .1, "sharpe": .6, "maxdd": -.4},
                                             "mixed": {"cagr": .14, "sharpe": .9, "maxdd": -.2},
                                             "mkt": {"cagr": .11, "sharpe": .5, "maxdd": -.5}}},
                           "tracks": {"short": {"excess_oos": -.01, "t_annual": -.3}, "mixed": {"excess_oos": .03, "t_annual": 1.5}}}}
    f = tmp_path / "fid.json"
    f.write_text(json.dumps({"sleeves": {"strev": {"corr_monthly_active": .37}, "qual": {"corr_monthly_active": .79},
                                         "cons": {"corr_monthly_active": .74}, "mom": {"corr_monthly_active": .70}}}))
    monkeypatch.setattr(UT, "FIDELITY", f)
    short, mixed = UT._record(rep, "short"), UT._record(rep, "mixed")
    assert "LOOSE proxy (strev 0.37 < 0.6)" in short["text"] and short["fidelity_active_corr"] == {"strev": .37}
    assert "a faithful proxy." in mixed["text"] and set(mixed["fidelity_active_corr"]) == {"qual", "cons", "mom"}
    monkeypatch.setattr(UT, "FIDELITY", tmp_path / "missing.json")
    assert "proxy" not in UT._record(rep, "short")["text"]
    assert "missing" in UT._record({}, "short")["text"]


def test_built_tracks_are_well_formed():
    d = UT.load()
    if not d:
        pytest.skip("no data/gold/us_tracks/latest.json on this machine")
    assert set(d["tracks"]) == {f"{s}-{t}" for s in UT.SEGMENTS for t in UT.TRACKS}
    for k, t in d["tracks"].items():
        w = np.array(list(t["weights"].values()))
        assert t["n_names"] == len(w) and (len(w) == 0 or abs(w.sum() - 1) < 1e-4), k
        assert 0 < t["exposure"] <= UT._parse(t["code"])["L"] + 1e-9, k
        assert t["evidence"]["text"], k
