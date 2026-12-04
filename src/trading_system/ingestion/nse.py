"""NSE India: the whole market's daily bars from the exchange's public archive, point in time.

Why the archive and not a price API: NSE publishes one "bhavcopy" file per session with every listed security,
including companies that later failed or were delisted. Rebuilding history from those files gives a universe
without survivorship bias — the same honest footing as the US point-in-time panel (docs/RESEARCH_2026-11.md).

Sources (public files on nsearchives.nseindia.com; plain downloads, ~3 requests a second at most):
  bhavcopy      ≤ 2024-07-05  content/historical/EQUITIES/{YYYY}/{MON}/cm{DD}{MON}{YYYY}bhav.csv.zip
                ≥ 2024-07-08  content/cm/BhavCopy_NSE_CM_0_0_0_{YYYYMMDD}_F_0000.csv.zip   (UDiFF format)
  delivery      ≥ 2020        products/content/sec_bhavdata_full_{DDMMYYYY}.csv   (DELIV_PER)
                < 2020        archives/equities/mto/MTO_{DDMMYYYY}.DAT
  index lists   content/indices/ind_nifty{500,100,midcap150,smallcap250}list.csv  (current members, industry)

Corporate actions. The archive's previous-close column is NOT adjusted for splits or bonuses (Reliance's 1:1
bonus on 2024-10-28 shows as −50%). Adjustment factors come from Yahoo's split records (Yahoo books Indian bonus
issues as splits) for every name it still lists; for names it does not know (mostly delisted), a day is treated
as a split only when the move matches a standard ratio to within 4% *and* the open gapped by the same ratio —
NSE's daily price bands (≤ 20% for most stocks) make such days almost never genuine. Dividends are not added:
returns are price returns, and the benchmark (Nifty 500 price index) is too.

Layout: data/raw/nse/day/{YYYY}/{date}.parquet (one normalised file per session), data/raw/nse/lists/,
data/bronze/nse/{bhav,actions,prices,universe}.parquet. Tickers carry Yahoo's ".NS" suffix (RELIANCE.NS) so
they can never collide with US symbols.
"""
from __future__ import annotations

import io
import json
import math
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import requests

from ..utils import get_logger

logger = get_logger(__name__)

ARCHIVE = "https://nsearchives.nseindia.com"
HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
           "Accept": "*/*", "Referer": "https://www.nseindia.com/"}
UDIFF_FROM = date(2024, 7, 8)
FULL_FROM = date(2020, 1, 1)
SERIES = ("EQ", "BE", "BZ")           # normal, trade-for-trade (surveillance) and non-compliant: failing names move here
LISTS = {"nifty500": "ind_nifty500list.csv", "nifty100": "ind_nifty100list.csv",
         "midcap150": "ind_niftymidcap150list.csv", "smallcap250": "ind_niftysmallcap250list.csv"}
DAY_SCHEMA = {"date": pl.Date, "symbol": pl.Utf8, "series": pl.Utf8, "isin": pl.Utf8, "open": pl.Float64, "high": pl.Float64,
              "low": pl.Float64, "close": pl.Float64, "prev_close": pl.Float64, "volume": pl.Float64, "turnover": pl.Float64,
              "trades": pl.Float64, "deliv_pct": pl.Float64}
STD_RATIOS = (2, 3, 4, 5, 10, 1.5, 2.5, 4 / 3, 5 / 4, 6, 8, 20, 25, 50, 100)
_MON = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


def suffix(symbol: str) -> str:
    return f"{symbol}.NS"


class NSEStore:
    def __init__(self, cfg, workers: int = 3, pause: float = 0.35):
        self.cfg = cfg
        self.raw = cfg.path("data_raw") / "nse"
        self.bronze = cfg.path("data_bronze") / "nse"
        for d in (self.raw / "day", self.raw / "lists", self.bronze):
            d.mkdir(parents=True, exist_ok=True)
        self.workers, self.pause = workers, pause
        self.nosession_path = self.raw / "nosession.json"
        self.nosession = set(json.loads(self.nosession_path.read_text())) if self.nosession_path.exists() else set()

    # ── paths ──
    def day_path(self, d: date) -> Path:
        return self.raw / "day" / str(d.year) / f"{d.isoformat()}.parquet"

    @property
    def bhav_path(self) -> Path:
        return self.bronze / "bhav.parquet"

    @property
    def actions_path(self) -> Path:
        return self.bronze / "actions.parquet"

    @property
    def prices_path(self) -> Path:
        return self.bronze / "prices.parquet"

    @property
    def universe_path(self) -> Path:
        return self.bronze / "universe.parquet"

    # ── download ──
    def _get(self, session: requests.Session, url: str) -> bytes | None:
        """Body, or None on 404 (no file: holiday or not published yet). Retries other failures."""
        for attempt in range(5):
            time.sleep(self.pause)
            try:
                r = session.get(url, headers=HEADERS, timeout=40)
            except requests.RequestException:
                time.sleep(2 ** attempt)
                continue
            if r.status_code == 404:
                return None
            if r.status_code in (403, 429, 500, 502, 503):
                time.sleep(5 * (attempt + 1))
                continue
            if r.status_code == 200 and r.content and not r.content.lstrip().startswith(b"<"):
                return r.content
            time.sleep(2 ** attempt)
        raise RuntimeError(f"NSE archive kept failing: {url}")

    @staticmethod
    def bhav_url(d: date) -> str:
        if d >= UDIFF_FROM:
            return f"{ARCHIVE}/content/cm/BhavCopy_NSE_CM_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"
        return f"{ARCHIVE}/content/historical/EQUITIES/{d.year}/{_MON[d.month - 1]}/cm{d:%d}{_MON[d.month - 1]}{d.year}bhav.csv.zip"

    @staticmethod
    def delivery_url(d: date) -> str:
        if d >= FULL_FROM:
            return f"{ARCHIVE}/products/content/sec_bhavdata_full_{d:%d%m%Y}.csv"
        return f"{ARCHIVE}/archives/equities/mto/MTO_{d:%d%m%Y}.DAT"

    @staticmethod
    def parse_bhav(d: date, blob: bytes) -> pl.DataFrame:
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            raw = z.read(z.namelist()[0])
        df = pl.read_csv(io.BytesIO(raw), infer_schema_length=0, truncate_ragged_lines=True)
        df = df.rename({c: c.strip() for c in df.columns})
        f = lambda c: pl.col(c).str.strip_chars().cast(pl.Float64, strict=False)
        if "TckrSymb" in df.columns:                              # UDiFF
            df = df.filter(pl.col("FinInstrmTp").str.strip_chars() == "STK")
            out = df.select(symbol=pl.col("TckrSymb").str.strip_chars(), series=pl.col("SctySrs").str.strip_chars(),
                            isin=pl.col("ISIN").str.strip_chars(), open=f("OpnPric"), high=f("HghPric"), low=f("LwPric"),
                            close=f("ClsPric"), prev_close=f("PrvsClsgPric"), volume=f("TtlTradgVol"), turnover=f("TtlTrfVal"),
                            trades=f("TtlNbOfTxsExctd"))
        else:
            out = df.select(symbol=pl.col("SYMBOL").str.strip_chars(), series=pl.col("SERIES").str.strip_chars(),
                            isin=pl.col("ISIN").str.strip_chars() if "ISIN" in df.columns else pl.lit(None, pl.Utf8),
                            open=f("OPEN"), high=f("HIGH"), low=f("LOW"), close=f("CLOSE"), prev_close=f("PREVCLOSE"),
                            volume=f("TOTTRDQTY"), turnover=f("TOTTRDVAL"),
                            trades=f("TOTALTRADES") if "TOTALTRADES" in df.columns else pl.lit(None, pl.Float64))
        return out.filter(pl.col("series").is_in(SERIES), pl.col("close") > 0).with_columns(date=pl.lit(d))

    @staticmethod
    def parse_delivery(d: date, blob: bytes) -> pl.DataFrame:
        text = blob.decode("utf-8", "replace")
        if d >= FULL_FROM:
            df = pl.read_csv(io.StringIO(text), infer_schema_length=0, truncate_ragged_lines=True)
            df = df.rename({c: c.strip() for c in df.columns})
            return df.select(symbol=pl.col("SYMBOL").str.strip_chars(), series=pl.col("SERIES").str.strip_chars(),
                             deliv_pct=pl.col("DELIV_PER").str.strip_chars().cast(pl.Float64, strict=False))
        rows = []
        for line in text.splitlines():
            p = [x.strip() for x in line.split(",")]
            if len(p) >= 7 and p[0] == "20":
                try:
                    rows.append((p[2], p[3], float(p[6])))
                except ValueError:
                    continue
        return pl.DataFrame(rows, schema={"symbol": pl.Utf8, "series": pl.Utf8, "deliv_pct": pl.Float64}, orient="row")

    def fetch_day(self, session: requests.Session, d: date) -> str:
        p = self.day_path(d)
        if p.exists():
            return "cached"
        if d.isoformat() in self.nosession:
            return "nosession"
        blob = self._get(session, self.bhav_url(d))
        if blob is None:
            return "missing"
        bh = self.parse_bhav(d, blob)
        dv = self._get(session, self.delivery_url(d))
        if dv is not None:
            de = self.parse_delivery(d, dv).unique(subset=["symbol", "series"])
            bh = bh.join(de, on=["symbol", "series"], how="left")
        else:
            bh = bh.with_columns(deliv_pct=pl.lit(None, pl.Float64))
        p.parent.mkdir(parents=True, exist_ok=True)
        bh.select(list(DAY_SCHEMA)).cast(DAY_SCHEMA).write_parquet(p)
        return "fetched"

    def fetch(self, start: date, end: date | None = None, progress=None) -> dict:
        """Download every weekday in [start, end]. A 404 more than 4 days old is recorded as 'no session'."""
        end = end or date.today()
        days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
        days = [d for d in days if d.weekday() < 5 and not self.day_path(d).exists() and d.isoformat() not in self.nosession]
        stats = {"fetched": 0, "missing": 0, "failed": 0, "todo": len(days)}
        sessions = [requests.Session() for _ in range(self.workers)]
        t0 = time.time()
        with ThreadPoolExecutor(self.workers) as ex:
            futs = {ex.submit(self.fetch_day, sessions[i % self.workers], d): d for i, d in enumerate(days)}
            for i, fu in enumerate(as_completed(futs), 1):
                d = futs[fu]
                try:
                    r = fu.result()
                except Exception as e:  # noqa: BLE001 — one bad day must not stop the backfill
                    stats["failed"] += 1
                    logger.warning(f"nse {d}: {str(e)[:120]}")
                    continue
                if r == "missing":
                    stats["missing"] += 1
                    if (date.today() - d).days > 4:
                        self.nosession.add(d.isoformat())
                elif r == "fetched":
                    stats["fetched"] += 1
                if progress and i % 100 == 0:
                    progress(f"nse: {i}/{len(days)} days · {stats['fetched']} fetched · {(time.time() - t0) / 60:.1f} min")
        self.nosession_path.write_text(json.dumps(sorted(self.nosession)))
        return stats

    def fetch_lists(self) -> pl.DataFrame:
        """Current Nifty index members → ``ticker, symbol, name, industry, isin, segment, in_nifty500``."""
        s = requests.Session()
        frames = {}
        for key, fn in LISTS.items():
            blob = self._get(s, f"{ARCHIVE}/content/indices/{fn}")
            if blob is None:
                continue
            (self.raw / "lists" / fn).write_bytes(blob)
            frames[key] = pl.read_csv(io.BytesIO(blob), infer_schema_length=0).rename(lambda c: c.strip())
        eq = self._get(s, f"{ARCHIVE}/content/equities/EQUITY_L.csv")
        if eq is not None:
            (self.raw / "lists" / "EQUITY_L.csv").write_bytes(eq)
        n5 = frames["nifty500"].select(symbol=pl.col("Symbol").str.strip_chars(), name=pl.col("Company Name"),
                                      industry=pl.col("Industry"), isin=pl.col("ISIN Code"))
        seg = {}
        for key, label in (("smallcap250", "small"), ("midcap150", "mid"), ("nifty100", "large")):
            if key in frames:
                seg.update({x.strip(): label for x in frames[key]["Symbol"].to_list()})
        out = n5.with_columns(ticker=pl.col("symbol") + ".NS", segment=pl.col("symbol").replace_strict(seg, default="other"),
                              in_nifty500=pl.lit(True))
        out.write_parquet(self.universe_path)
        return out

    def listed_symbols(self) -> list[str]:
        p = self.raw / "lists" / "EQUITY_L.csv"
        if not p.exists():
            return []
        df = pl.read_csv(p, infer_schema_length=0).rename(lambda c: c.strip())
        return sorted(df.filter(pl.col("SERIES").str.strip_chars().is_in(list(SERIES)))["SYMBOL"].str.strip_chars().to_list())

    # ── bronze ──
    def build_bhav(self) -> pl.DataFrame:
        files = sorted((self.raw / "day").rglob("*.parquet"))
        df = pl.concat([pl.read_parquet(f) for f in files], how="vertical_relaxed") if files else pl.DataFrame(schema=DAY_SCHEMA)
        # one row per symbol and day: EQ preferred over BE over BZ (a name moving to surveillance keeps its history)
        rank = pl.col("series").replace_strict({"EQ": 0, "BE": 1, "BZ": 2}, default=3)
        df = df.with_columns(_r=rank).sort(["date", "symbol", "_r"]).unique(subset=["date", "symbol"], keep="first").drop("_r")
        # files before ~2011 carry no ISIN: take the symbol's nearest known one (needed to tell company shares, INE…,
        # from ETFs and fund units, INF…)
        df = df.sort(["symbol", "date"]).with_columns(isin=pl.col("isin").backward_fill().over("symbol").forward_fill().over("symbol"))
        df.sort(["symbol", "date"]).write_parquet(self.bhav_path, compression="zstd")
        return df

    def fetch_actions(self, symbols: list[str], start: str = "2008-01-01", batch: int = 80) -> pl.DataFrame:
        """Yahoo split/bonus records (ratio as Yahoo gives it: 2.0 = 2-for-1) for the given NSE symbols."""
        import warnings

        import yfinance as yf
        warnings.filterwarnings("ignore")
        rows = []
        for i in range(0, len(symbols), batch):
            tks = [suffix(s) for s in symbols[i:i + batch]]
            try:
                x = yf.download(tks, start=start, actions=True, auto_adjust=False, progress=False, threads=True, group_by="column")
            except Exception as e:  # noqa: BLE001
                logger.warning(f"yahoo actions batch {i}: {str(e)[:100]}")
                continue
            if x is None or x.empty or "Stock Splits" not in x.columns.get_level_values(0):
                continue
            sp = x["Stock Splits"]
            for t in sp.columns:
                s = sp[t].dropna()
                for d, v in s[s > 0].items():
                    rows.append((t, d.date(), float(v)))
            time.sleep(1.0)
        out = pl.DataFrame(rows, schema={"ticker": pl.Utf8, "date": pl.Date, "ratio": pl.Float64}, orient="row").unique()
        out.write_parquet(self.actions_path)
        return out

    def build_prices(self) -> pl.DataFrame:
        """Adjusted daily bars: ``date, ticker, open, high, low, close, adj_close, volume, turnover, deliv_pct, series``.

        ``close``/``open``/``high``/``low``/``volume`` stay as traded (price level and turnover features need them);
        ``adj_close`` and ``open_a/high_a/low_a`` carry the split/bonus adjustment."""
        bh = pl.read_parquet(self.bhav_path).sort(["symbol", "date"])
        act = pl.read_parquet(self.actions_path) if self.actions_path.exists() else pl.DataFrame(schema={"ticker": pl.Utf8, "date": pl.Date, "ratio": pl.Float64})
        bh = bh.with_columns(ticker=pl.col("symbol") + ".NS",
                             q=pl.col("close") / pl.col("close").shift(1).over("symbol"),
                             g=pl.col("open") / pl.col("close").shift(1).over("symbol"),
                             gap=(pl.col("date") - pl.col("date").shift(1).over("symbol")).dt.total_days())
        factor = self._split_factors(bh.select("ticker", "date", "q", "g", "gap"), act)
        bh = bh.join(factor, on=["ticker", "date"], how="left").with_columns(pl.col("f").fill_null(1.0))
        # r_t = q_t × f_t − 1 ; adj_close anchored so that the latest adj_close equals the latest close
        bh = bh.with_columns(lr=(pl.col("q") * pl.col("f")).log().fill_null(0.0))
        bh = bh.with_columns(cum=pl.col("lr").cum_sum().over("ticker"))
        bh = bh.with_columns(adj_close=pl.col("close").last().over("ticker") * (pl.col("cum") - pl.col("cum").last().over("ticker")).exp())
        k = pl.col("adj_close") / pl.col("close")
        out = bh.select("date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "turnover", "deliv_pct", "series", "isin",
                        open_a=pl.col("open") * k, high_a=pl.col("high") * k, low_a=pl.col("low") * k)
        out.write_parquet(self.prices_path, compression="zstd")
        n_y = factor.filter(pl.col("src") == "yahoo").height
        n_h = factor.filter(pl.col("src") == "pattern").height
        logger.info(f"nse prices: {out.height:,} rows · {out['ticker'].n_unique():,} tickers · {out['date'].min()} → {out['date'].max()} · "
                    f"splits applied: {n_y} from Yahoo, {n_h} from the price pattern")
        return out

    @staticmethod
    def _split_factors(q: pl.DataFrame, act: pl.DataFrame) -> pl.DataFrame:
        """``ticker, date, f, src``: the multiplier on that day's raw price ratio (f = Yahoo ratio R on the ex-day)."""
        q = q.drop_nulls("q").filter(pl.col("q") > 0)
        if "gap" not in q.columns:
            q = q.with_columns(gap=pl.lit(1, dtype=pl.Int64))
        out = []
        used = set()
        # Yahoo: put the factor on the session within ±3 days whose move is closest to 1/R
        by = {t: g for (t,), g in q.group_by(["ticker"])}
        for t, d0, ratio in act.iter_rows():
            g = by.get(t)
            if g is None or ratio <= 0:
                continue
            w = g.filter((pl.col("date") >= d0 - timedelta(days=5)) & (pl.col("date") <= d0 + timedelta(days=5)))
            if w.height == 0:
                continue
            err = (w["q"].log() + math.log(ratio)).abs().to_numpy()
            i = int(np.argmin(err))
            if err[i] < 0.15:
                d = w["date"][i]
                out.append((t, d, float(ratio), "yahoo"))
                used.add((t, d))
        # pattern: a move beyond the price bands that matches a standard ratio, with the open gapping the same way,
        # between two sessions at most 10 calendar days apart (after a long suspension a big move can be real)
        cand = q.filter((pl.col("q") < 0.77) | (pl.col("q") > 1.30))
        if "gap" in cand.columns:
            cand = cand.filter(pl.col("gap").is_null() | (pl.col("gap") <= 10)).drop("gap")
        for t, d, qq, gg in cand.select("ticker", "date", "q", "g").iter_rows():
            if (t, d) in used or gg is None or not (gg > 0):
                continue
            for r in STD_RATIOS:
                # splits and bonuses only (the price falls by 1/R). A one-day RISE of +33/50/100% is far more often a real
                # move on a day without a price band than a reverse split, which is rare in India; those stay unadjusted.
                for R in (r,):
                    if qq < 1 and abs(math.log(qq) + math.log(R)) < 0.04 and abs(math.log(gg) + math.log(R)) < 0.08:
                        out.append((t, d, float(R), "pattern"))
                        used.add((t, d))
                        break
                if (t, d) in used:
                    break
        return pl.DataFrame(out, schema={"ticker": pl.Utf8, "date": pl.Date, "f": pl.Float64, "src": pl.Utf8}, orient="row").unique(subset=["ticker", "date"])

    def status(self) -> dict:
        files = sorted((self.raw / "day").rglob("*.parquet"))
        return {"days": len(files), "first": files[0].stem if files else None, "last": files[-1].stem if files else None,
                "nosession": len(self.nosession), "prices": self.prices_path.exists(), "actions": self.actions_path.exists()}


def session_days(store: NSEStore) -> list[date]:
    return sorted(date.fromisoformat(p.stem) for p in (store.raw / "day").rglob("*.parquet"))


def now_ist() -> datetime:
    return datetime.utcnow() + timedelta(hours=5, minutes=30)
