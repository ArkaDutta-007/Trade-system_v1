#!/usr/bin/env bash
# India (NSE) daily job — 10:00 ET Mon-Fri (20:30 IST, after NSE publishes the day's bhavcopy and delivery files).
# New sessions → split-adjusted prices → point-in-time panel → score (both models) → book → paper books (₹).
# Output: ~/trade-ops/briefs/india-YYYY-MM-DD.md (the 05:15 US digest quotes the latest one) and the API's India view.
set -uo pipefail
REPO="${TS_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
OPS="${TS_OPS:-$HOME/trade-ops}"
cd "$REPO" || exit 1
source venv/bin/activate
export COLUMNS=200
TODAY=$(date +%F)
LOG="$OPS/logs/india-$TODAY.log"
OUT="$OPS/briefs/india-$TODAY.md"
echo "=== india_daily start $(date -Is) ===" >> "$LOG"
if timeout 3600 ts india daily > "$OUT.tmp" 2>> "$LOG"; then
  mv "$OUT.tmp" "$OUT"; RC=0
  # the three parallel tracks (RESEARCH_INDIA §7): long-term, short-term, mixed — top 10 each with reasons
  timeout 900 ts india picks --track all --top 10 --k 2 >> "$OUT" 2>> "$LOG" || echo "track picks FAILED" >> "$LOG"
  cp -f "$OUT" "$OPS/briefs/india-latest.md"
else
  RC=$?; echo "india daily FAILED rc=$RC" >> "$LOG"; cat "$OUT.tmp" >> "$LOG" 2>/dev/null; rm -f "$OUT.tmp"
fi
# India 1D–2Y forecast term structure (docs/RESEARCH_FORECAST.md §6.1), before the snapshot below picks it up. ~1-2 min.
timeout 900 ts forecast term --market in >> "$LOG" 2>&1 || echo "forecast term FAILED" >> "$LOG"
# Chart data (patterns, levels, simulations, buy/sell weighting, reasons; docs/RESEARCH_TECHNICAL.md §2). ~1 min.
timeout 900 ts technical build --market in --llm 30 >> "$LOG" 2>&1 || echo "technical build FAILED" >> "$LOG"
# refresh trade.duttaarka.com: the web app + an encrypted snapshot of both markets (GitHub Pages, gh-pages branch)
timeout 900 ts api publish >> "$LOG" 2>&1 || echo "site publish FAILED" >> "$LOG"
echo "=== india_daily done rc=$RC $(date -Is) ===" >> "$LOG"
find "$OPS/logs" -name 'india-*.log' -mtime +60 -delete 2>/dev/null
exit $RC
