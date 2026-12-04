#!/usr/bin/env bash
# One-time tunnel setup, run AFTER `~/bin/cloudflared tunnel login` has authorised the duttaarka.com zone
# (that writes ~/.cloudflared/cert.pem). Creates the tunnel, points api.duttaarka.com at it, and starts it
# as a user service. Re-running is safe.
set -euo pipefail
CF="$HOME/bin/cloudflared"
NAME="rit-trade-api"
HOST="api.duttaarka.com"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
[[ -f "$HOME/.cloudflared/cert.pem" ]] || { echo "run: $CF tunnel login   (and authorise duttaarka.com) first"; exit 1; }
"$CF" tunnel list -o json | python3 -c "import json,sys; sys.exit(0 if any(t['name']=='$NAME' for t in json.load(sys.stdin)) else 1)" \
  || "$CF" tunnel create "$NAME"
ID=$("$CF" tunnel list -o json | python3 -c "import json,sys; print([t['id'] for t in json.load(sys.stdin) if t['name']=='$NAME'][0])")
cat > "$HOME/.cloudflared/config.yml" <<CFG
tunnel: $ID
credentials-file: $HOME/.cloudflared/$ID.json
ingress:
  - hostname: $HOST
    service: https://localhost:8765
    originRequest:
      noTLSVerify: true          # the origin's certificate is self-signed; the hop is localhost only
  - service: http_status:404
CFG
chmod 600 "$HOME/.cloudflared/"*.json "$HOME/.cloudflared/cert.pem" 2>/dev/null || true
"$CF" tunnel route dns --overwrite-dns "$NAME" "$HOST"
cp "$REPO/ops/systemd/trade-tunnel.service" "$HOME/.config/systemd/user/trade-tunnel.service"
systemctl --user daemon-reload
systemctl --user enable --now trade-tunnel.service
sleep 8
systemctl --user is-active trade-tunnel.service
curl -s -m 20 "https://$HOST/v1/health" && echo " ← $HOST is live"
