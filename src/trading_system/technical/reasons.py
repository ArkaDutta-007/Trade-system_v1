"""Written reasons for one stock: deterministic bullets from the computed facts, and — for a daily-capped set of
names, or on request in live mode — detailed bullets written by a language model (qwen3.7-flash) from those same
facts only. Cached per market, ticker and data date."""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
CACHE = REPO / "data/gold/api_cache/tech_reasons"

SYSTEM = (
    "You write the reasoning panel of a stock research dashboard. Use ONLY the JSON facts given: no news, no outside "
    "knowledge, no price targets beyond the ones in the facts, no advice to buy or sell. Write 8-12 bullets in three "
    "groups with these exact headings on their own lines: 'Why it could go up', 'Why it could go down', 'What to watch'. "
    "Each bullet is one or two sentences with the specific numbers (levels, percentages, probabilities, dates). For every "
    "chart pattern, say what its historical record in this market was (the 'history' facts: verdict, average excess "
    "return, target-hit rate) — if the verdict is 'no edge', say plainly that the pattern has not paid off historically. "
    "Mention the simulation's trigger, target and stop probabilities. End 'What to watch' with the exact trigger and stop "
    "levels. When a support or resistance fact says there is no level, say so in those words (for example 'no "
    "resistance level overhead; the nearest swing high is ...'); never write 'undefined', 'null' or 'None'. "
    "Plain English, no hype.")


def llm_bullets(market: str, ticker: str, as_of: str, facts: dict, timeout: int = 60) -> dict | None:
    f = CACHE / f"{market}_{ticker}_{as_of}.json"
    if f.exists():
        return json.loads(f.read_text())
    import requests

    from ..ingestion.llm_config import llm_api_key, llm_base_url, llm_extra_params, llm_provider
    key, url = llm_api_key(), llm_base_url()
    if not key or llm_provider() != "qwen":   # Qwen is the only paid model this project may call
        return None
    if not url.rstrip("/").endswith("chat/completions"):
        url = url.rstrip("/") + "/chat/completions"
    payload = {"model": "qwen3.7-flash", "temperature": 0.2, "max_tokens": 900,
               "messages": [{"role": "system", "content": SYSTEM},
                            {"role": "user", "content": json.dumps(facts, default=str)[:12000]}], **llm_extra_params()}
    try:
        r = requests.post(url, headers={"Authorization": f"Bearer {key}"}, json=payload, timeout=timeout)
        r.raise_for_status()
        text = r.json()["choices"][0]["message"]["content"].strip()
    except Exception:  # noqa: BLE001 — the template bullets stand in
        return None
    groups, cur = {}, None
    for line in text.splitlines():
        s = line.strip().strip("*#").strip()
        if not s:
            continue
        low = s.lower().rstrip(":")
        if low in ("why it could go up", "why it could go down", "what to watch"):
            cur = low
            groups[cur] = []
        elif cur:
            groups[cur].append(s.lstrip("-•* ").strip())
    if not groups:
        return None
    out = {"by": "qwen3.7-flash", "groups": groups}
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out))
    return out
