"""India data + engine pieces, the shared simulator, the reasoning layer and API authentication."""
import io
import zipfile
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from trading_system.alpha import explain as X
from trading_system.alpha import india as I
from trading_system.alpha import sim
from trading_system.ingestion.nse import NSEStore


def _zip(name: str, text: str) -> bytes:
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr(name, text)
    return b.getvalue()


def test_parse_old_and_udiff_bhavcopy():
    old = ("SYMBOL,SERIES,OPEN,HIGH,LOW,CLOSE,LAST,PREVCLOSE,TOTTRDQTY,TOTTRDVAL,TIMESTAMP,TOTALTRADES,ISIN,\n"
           "HDFCBANK,EQ,1099.9,1107.05,1084,1101.05,1100.05,2187.75,5311655,5809819672.1,19-SEP-2019,172428,INE040A01026,\n"
           "XYZ,N1,1,1,1,1,1,1,1,1,19-SEP-2019,1,INE000,\n")
    d = NSEStore.parse_bhav(date(2019, 9, 19), _zip("cm19SEP2019bhav.csv", old))
    assert d["symbol"].to_list() == ["HDFCBANK"]                                   # bond series dropped
    assert d["close"][0] == pytest.approx(1101.05) and d["prev_close"][0] == pytest.approx(2187.75)
    new = ("TradDt,BizDt,Sgmt,Src,FinInstrmTp,FinInstrmId,ISIN,TckrSymb,SctySrs,XpryDt,FininstrmActlXpryDt,StrkPric,OptnTp,FinInstrmNm,"
           "OpnPric,HghPric,LwPric,ClsPric,LastPric,PrvsClsgPric,UndrlygPric,SttlmPric,OpnIntrst,ChngInOpnIntrst,TtlTradgVol,TtlTrfVal,"
           "TtlNbOfTxsExctd,SsnId,NewBrdLotQty,Rmks,Rsvd1,Rsvd2,Rsvd3,Rsvd4\n"
           "2024-10-28,2024-10-28,CM,NSE,STK,2885,INE002A01018,RELIANCE,EQ,,,,,RELIANCE INDUSTRIES LTD,1337.00,1353.00,1322.10,1334.35,"
           "1335.00,2655.70,,1334.35,,,10824350,14479733719.25,368817,F1,1,,,,,\n")
    u = NSEStore.parse_bhav(date(2024, 10, 28), _zip("x.csv", new))
    assert u.select("symbol", "series", "close", "volume").row(0) == ("RELIANCE", "EQ", 1334.35, 10824350.0)


def test_parse_delivery_both_formats():
    full = "SYMBOL, SERIES, DATE1, DELIV_QTY, DELIV_PER\nRELIANCE, EQ, 02-Dec-2026, 100, 54.43\n"
    assert NSEStore.parse_delivery(date(2026, 12, 2), full.encode()).row(0) == ("RELIANCE", "EQ", 54.43)
    mto = "Security Wise Delivery Position\n10,MTO,02012015,1,1\n20,1,20MICRONS,EQ,76443,50983,66.69\n"
    assert NSEStore.parse_delivery(date(2015, 1, 2), mto.encode()).row(0) == ("20MICRONS", "EQ", 66.69)


def test_split_factors_from_yahoo_and_from_the_price_pattern():
    d0 = date(2024, 10, 21)
    days = [d0 + timedelta(days=i) for i in range(8)]
    q = pl.DataFrame({"ticker": ["RELIANCE.NS"] * 8 + ["DEAD.NS"] * 8,
                      "date": days * 2,
                      "q": [1.0, 1.01, 0.99, 1.0, 0.5025, 1.0, 1.0, 1.0] + [1.0, 1.0, 0.334, 1.0, 1.0, 0.80, 1.0, 1.0],
                      "g": [1.0, 1.0, 1.0, 1.0, 0.503, 1.0, 1.0, 1.0] + [1.0, 1.0, 0.335, 1.0, 1.0, 0.95, 1.0, 1.0]})
    act = pl.DataFrame({"ticker": ["RELIANCE.NS"], "date": [days[5]], "ratio": [2.0]})        # Yahoo's date one day late
    f = NSEStore._split_factors(q, act).sort(["ticker", "date"])
    rows = {(t, d): (x, s) for t, d, x, s in f.iter_rows()}
    assert rows[("RELIANCE.NS", days[4])] == (2.0, "yahoo")                     # moved to the day the price halved
    assert rows[("DEAD.NS", days[2])][1] == "pattern" and rows[("DEAD.NS", days[2])][0] == pytest.approx(3.0)
    assert ("DEAD.NS", days[5]) not in rows                                      # a −20% day is a real move, not a split
    up = pl.DataFrame({"ticker": ["JUMP.NS"] * 3, "date": days[:3], "q": [1.0, 2.0, 1.0], "g": [1.0, 2.0, 1.0]})
    assert NSEStore._split_factors(up, act.clear()).height == 0                  # a doubling is never read as a reverse split


def test_forward_returns_keep_failed_names_at_their_last_price():
    d = [date(2020, 1, 1) + timedelta(days=i) for i in range(100)]
    px = pl.DataFrame({"date": d[:30] + d, "ticker": ["DEAD.NS"] * 30 + ["LIVE.NS"] * 100,
                       "adj_close": [100.0] * 25 + [50.0] * 5 + [100.0] * 100})
    f = I.forward_returns(px, horizons=(21,)).sort(["ticker", "date"])
    dead = f.filter(pl.col("ticker") == "DEAD.NS")
    assert dead["fwd_21"][0] == pytest.approx(0.0)                               # 21 sessions later it still traded at 100
    assert dead["fwd_21"][20] == pytest.approx(-0.5)                             # it stopped at 50: scored there, not dropped
    live = f.filter(pl.col("ticker") == "LIVE.NS")
    assert live["fwd_21"][-1] is None                                            # the data simply ends: unknown, not filled


def test_backtest_charges_costs_and_rewards_good_scores():
    rng = np.random.default_rng(3)
    days = [date(2021, 1, 1) + timedelta(days=i) for i in range(300)]
    names = [f"S{i}" for i in range(40)]
    mu = np.linspace(-0.0008, 0.0008, 40)
    px, rows = np.full(40, 50.0), []
    for d in days:
        px = px * (1 + mu + rng.normal(0, 0.008, 40))
        rows += [(d, n, float(p)) for n, p in zip(names, px)]
    prices = pl.DataFrame(rows, schema=["date", "ticker", "adj_close"], orient="row")
    mk = sim.Market(prices)
    good = pl.DataFrame([(d, n, float(m)) for d in days for n, m in zip(names, mu)], schema=["date", "ticker", "score"], orient="row")
    a = sim.backtest(mk, good, cfg=sim.SimConfig(top_k=8, cost_bps=0, regime_overlay=False))
    b = sim.backtest(mk, good, cfg=sim.SimConfig(top_k=8, cost_bps=200, regime_overlay=False))
    c = sim.backtest(mk, good.with_columns(score=-pl.col("score")), cfg=sim.SimConfig(top_k=8, cost_bps=0, regime_overlay=False))
    assert a["stats"]["cagr"] > 0.05 > c["stats"]["cagr"]
    assert b["stats"]["cagr"] < a["stats"]["cagr"]                               # costs bite
    assert len(a["by_start_day"]) == 4


def test_monte_carlo_bounds():
    rng = np.random.default_rng(0)
    R = rng.normal(0.0005, 0.01, (500, 3))
    r = sim.monte_carlo(R, np.array([0.3, 0.3, 0.3]), 21, n_paths=1000)
    q = r["quantiles"]
    assert q["p05"] < q["p50"] < q["p95"] and 0 < r["p_loss"] < 1 and r["cvar95"] >= r["var95"]
    flat = sim.monte_carlo(R, np.array([0.3, 0.3, 0.3]), 21, n_paths=500, drift=np.zeros(3))
    assert abs(flat["mean"]) < abs(r["mean"]) + 0.01


def test_explain_formats_and_drivers():
    assert X.fmt("ret_21", -0.123) == "-12.3%" and X.fmt("sv_ratio_5", 39.04) == "39%" and X.fmt("deliv_chg", 4.2) == "+4.2 pts"
    assert X.fmt("log_dv_21", np.log1p(5.78e10)) == "$57.8B" and X.fmt("log_dv_21", np.log1p(2.5e9), "₹") == "₹250.0 Cr"
    assert X.ordinal(82) == "82nd" and X.ordinal(11) == "11th" and X.ordinal(3) == "3rd"
    d = X.drivers(np.array([0.3, -0.2, 0.05]), ["mom_12_1", "vol_63", "ret_21"], {"mom_12_1": 0.4, "vol_63": 0.5, "ret_21": -0.1},
                  {"mom_12_1": 0.9, "vol_63": 0.8, "ret_21": 0.2}, k=2)
    assert [x["feature"] for x in d["pushing_up"]] == ["mom_12_1", "ret_21"] and d["pushing_down"][0]["feature"] == "vol_63"
    assert "raised the score by 0.30 σ" in X.sentence(d["pushing_up"][0])


def test_api_requires_the_token(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from trading_system.api import server
    tok = tmp_path / "tok"
    tok.write_text("s3cret\n")
    monkeypatch.setattr(server, "TOKEN_PATH", tok)
    c = TestClient(server.app)
    assert c.get("/v1/health").status_code == 200
    assert c.get("/v1/markets").status_code == 401
    assert c.get("/v1/markets", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert c.get("/v1/status/xx", headers={"Authorization": "Bearer s3cret"}).status_code == 404
    tok.write_text("")
    assert c.get("/v1/markets", headers={"Authorization": "Bearer "}).status_code == 401   # no token configured: nobody gets in


def test_every_track_candidate_has_a_rule_and_a_holding_period():
    assert set(I.TRACK_RULE) == set(I.CANDIDATES)
    assert I.track_hold("S2").startswith("about a week") and "63" in I.track_hold("L5") and "126" in I.track_hold("L1")
    assert I.track_hold(None) == "none (cash)"


def test_short_track_score_is_the_mean_of_standardised_5_and_21_day_forecasts(monkeypatch):
    monkeypatch.setattr(I, "live_model", lambda cfg: "base")
    d = date(2024, 1, 2)
    pw = pl.DataFrame({"date": [d] * 4, "ticker": list("ABCD"), "liq_rank": [1, 2, 3, 4]})
    wf = pl.DataFrame({"date": [d] * 8, "ticker": list("ABCD") * 2, "horizon": [5] * 4 + [21] * 4,
                       "score": [1.0, 2.0, 3.0, 4.0, 40.0, 30.0, 20.0, 10.0]})
    sc, scfg, uni = I.candidate(None, "S2", pw, wf)
    assert uni == "large+mid" and scfg.rebalance == 5 and scfg.top_k == 20
    assert np.allclose(sc.sort("ticker")["score"].to_numpy(), 0.0, atol=1e-6)      # opposite rankings cancel


def test_combined_book_resets_to_thirds_each_month():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("tracks", Path(__file__).parents[2] / "ops/research/india_tracks_2026_12.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    dates = [date(2024, 1, 30), date(2024, 1, 31), date(2024, 2, 1)]
    a, b, c = np.array([0.10, 0.0, 0.03]), np.zeros(3), np.zeros(3)
    out = m.combo([a, b, c], dates)
    assert np.isclose(out[0], 0.10 / 3)
    assert np.isclose(out[2], 0.01)                                                   # back to a third on Feb 1
