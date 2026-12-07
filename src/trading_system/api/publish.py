"""Publish the web app (trade.duttaarka.com, GitHub Pages) with an encrypted snapshot of today's views.

The site itself is static: it calls the live API (api.duttaarka.com → Cloudflare tunnel → this machine) with the
token the user enters. When the backend is unreachable it falls back to ``data/snapshot.json.enc`` — today's
picks with full reasoning and a compact forecast for every name, for both markets — encrypted so that only a
holder of the same token can read it (gzip → AES-256-GCM, key = PBKDF2-HMAC-SHA256(token, salt, 250 000)). The
browser decrypts it with WebCrypto; nothing readable is ever pushed to the public repository.

Pushed as a single orphan commit to the ``gh-pages`` branch of the repository (force-push: no history of
snapshots accumulates). Run by the daily jobs after the US and India runs (``ts api publish``).
"""
from __future__ import annotations

import base64
import gzip
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

from .markets import MARKETS, Registry
from .server import TOKEN_PATH

ITER = 250_000
REPO = Path(__file__).resolve().parents[3]
DOMAIN = "trade.duttaarka.com"


def encrypt(data: bytes, secret: str) -> dict:
    salt, iv = os.urandom(16), os.urandom(12)
    key = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt, iterations=ITER).derive(secret.encode())
    ct = AESGCM(key).encrypt(iv, gzip.compress(data, 9), None)
    b = lambda x: base64.b64encode(x).decode()
    return {"v": 1, "kdf": "PBKDF2-SHA256", "iter": ITER, "alg": "AES-256-GCM", "zip": "gzip", "salt": b(salt), "iv": b(iv), "ct": b(ct)}


def decrypt(blob: dict, secret: str) -> bytes:
    d = lambda x: base64.b64decode(x)
    key = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=d(blob["salt"]), iterations=blob["iter"]).derive(secret.encode())
    return gzip.decompress(AESGCM(key).decrypt(d(blob["iv"]), d(blob["ct"]), None))


CHART_SHARD = 25


def chart_shards(dest: Path, token: str, snap: dict) -> dict:
    """Per-stock chart payloads (technical/view.py) as encrypted shards of ``CHART_SHARD`` names, loaded by the
    browser only when a name is opened. One salt, so the browser derives the key once; a fresh IV per shard."""
    salt = os.urandom(16)
    key = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt, iterations=ITER).derive(token.encode())
    b = lambda x: base64.b64encode(x).decode()  # noqa: E731
    out = {}
    (dest / "data" / "charts").mkdir(parents=True, exist_ok=True)
    for m in MARKETS:
        f = REPO / "data/gold/technical" / f"view_{m}.json"
        if not f.exists() or m not in snap["markets"]:
            continue
        v = json.loads(f.read_text())
        tks = sorted(v["names"])
        idx = {}
        for k in range(0, len(tks), CHART_SHARD):
            name = f"{m}_{k // CHART_SHARD:03d}"
            part = json.dumps({t: v["names"][t] for t in tks[k:k + CHART_SHARD]}, separators=(",", ":"), default=str).encode()
            iv = os.urandom(12)
            ct = AESGCM(key).encrypt(iv, gzip.compress(part, 9), None)
            (dest / "data" / "charts" / f"{name}.enc").write_text(json.dumps({"iv": b(iv), "ct": b(ct)}))
            idx.update({t: name for t in tks[k:k + CHART_SHARD]})
        snap["markets"][m]["chart"] = {"as_of": v["as_of"], "cal": v["cal"], "shards": idx, "salt": b(salt), "iter": ITER,
                                       "evidence": v["evidence"],
                                       "buy": {t: [x["sc"]["buy"], x["sc"]["label"]] for t, x in v["names"].items() if x.get("sc")}}
        out[m] = len(idx)
    return out


def compact(r: dict) -> dict:
    """A short forecast record for the snapshot's per-name search."""
    f = r["forecast"]
    pick = lambda d: [d["label"], d["value_text"], d["percentile"], d["effect"]]
    return {"t": r["ticker"], "n": r.get("name"), "s": r.get("sector"), "g": r.get("segment"), "p": r.get("price"),
            "rank": f["rank"], "pct": round(f["percentile"], 1),
            "er": {h: [v["exp_ret"], v["q10"], v["q90"]] for h, v in f["horizons"].items()},
            "up": [pick(d) for d in r["drivers"]["pushing_up"][:4]], "dn": [pick(d) for d in r["drivers"]["pushing_down"][:3]],
            "w": r["book"]["weight"], "risk": {k: r["risk"].get(k) for k in ("vol_annual", "beta", "from_52w_high")},
            "sum": r["summary"],
            **({"ts": [[x["horizon"], x["expected"], x["median"], *x["range50"], *x["range80"], *x["range90"], x["stock_specific_view"],
                        x["rank"], x["of"], x["relative_to_market"]] for x in r["term_structure"]["horizons"]]}
               if r.get("term_structure") else {})}


def horizons(v) -> dict:
    """Per forecast window: whether it carries a stock-specific view, its evidence, and the top 20 names."""
    out = {}
    for h in (1, 5, 21, 63, 126, 252, 504):
        try:
            z = v.horizon_picks(h, 20, 3)
        except LookupError:
            return {}
        out[str(h)] = {"view": z["stock_specific_view"], "evidence": z["evidence"], "note": z.get("note"),
                       "picks": [{"t": q["ticker"], "n": q.get("name"), "rank": q["horizon_pick"]["rank"],
                                  "rel": q["horizon_pick"]["relative_to_market"], "exp": q["horizon_pick"]["expected"],
                                  "q10": q["horizon_pick"]["range80"][0], "q90": q["horizon_pick"]["range80"][1]} for q in z["picks"]]}
    return out


def snapshot(reg: Registry) -> dict:
    out = {"created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "markets": {}}
    for m, name in MARKETS.items():
        try:
            v = reg.get(m)
        except Exception as e:  # noqa: BLE001 — publish what exists
            out["markets"][m] = {"name": name, "error": str(e)[:200]}
            continue
        picks = v.picks(20, 6)
        names = []
        for t in v.xs["ticker"].to_list():
            try:
                names.append(compact(v.forecast(t, 4)))
            except Exception:  # noqa: BLE001
                continue
        out["markets"][m] = {"name": name, "as_of": str(v.as_of), "model": v.model_name, "regime": v.meta,
                             "weights": v.weights, "evidence": v.evidence, "picks": picks, "universe": names}
        if v.term is not None:
            out["markets"][m] |= {"horizons": horizons(v), "term_as_of": v.term_meta.get("as_of"),
                                  "term_note": "ranges calibrated on 2014–2024; a window without a stock-specific view forecasts the market drift for every name"}
        trs = v.tracks()
        if trs:
            out["markets"][m]["tracks"] = {tr: {"track": {k: d[k] for k in d if k != "holdings"}, "picks": v.picks(30, 6, tr)} for tr, d in trs.items()}
    return out


def build_site(dest: Path, reg: Registry | None = None) -> dict:
    """Copy the static app into ``dest`` and write the encrypted snapshot next to it."""
    token = TOKEN_PATH.read_text().strip() if TOKEN_PATH.exists() else ""
    if not token:
        raise SystemExit("no API token — run `ts api init` first")
    if dest.exists():
        for p in dest.iterdir():
            if p.name != ".git":
                shutil.rmtree(p) if p.is_dir() else p.unlink()
    dest.mkdir(parents=True, exist_ok=True)
    for p in (REPO / "web").iterdir():
        if p.is_file():
            shutil.copy2(p, dest / p.name)
    (dest / "data").mkdir(exist_ok=True)
    snap = snapshot(reg or Registry())
    charts = chart_shards(dest, token, snap)
    raw = json.dumps(snap, default=str, separators=(",", ":")).encode()
    (dest / "data" / "snapshot.json.enc").write_text(json.dumps(encrypt(raw, token)))
    (dest / "data" / "meta.json").write_text(json.dumps({"created": snap["created"],
                                                         "markets": {m: v.get("as_of") for m, v in snap["markets"].items()}}))
    return {"bytes_plain": len(raw), "charts": charts,
            "markets": {m: (v.get("as_of"), len(v.get("universe", []))) for m, v in snap["markets"].items()}}


def push(dest: Path, branch: str = "gh-pages") -> str:
    """Force-push ``dest`` as a single orphan commit to ``branch`` of the repository's origin."""
    remote = subprocess.run(["git", "-C", str(REPO), "remote", "get-url", "origin"], capture_output=True, text=True, check=True).stdout.strip()
    run = lambda *a: subprocess.run(["git", "-C", str(dest), *a], capture_output=True, text=True, check=True)
    if not (dest / ".git").exists():
        run("init", "-q", "-b", branch)
    run("remote", "remove", "origin") if "origin" in run("remote").stdout.split() else None
    run("remote", "add", "origin", remote)
    run("checkout", "-q", "--orphan", "tmp-publish")
    run("add", "-A")
    run("-c", "user.name=Arka Dutta", "-c", "user.email=arkadutta.cg@gmail.com", "commit", "-q", "-m", f"Publish {time.strftime('%Y-%m-%d %H:%M')}")
    subprocess.run(["git", "-C", str(dest), "branch", "-D", branch], capture_output=True)
    run("branch", "-m", branch)
    run("push", "-q", "--force", "origin", f"{branch}:{branch}")
    return run("rev-parse", "--short", "HEAD").stdout.strip()
