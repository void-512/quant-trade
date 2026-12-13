#!/bin/sh
set -eu

python -m uvicorn app.main:app --host "${HOST:-0.0.0.0}" --port "${PORT:-8000}" --proxy-headers --forwarded-allow-ips='*' &
APP_PID=$!

CF_PID=""
if [ -n "${CF_TUNNEL_TOKEN:-}" ]; then
  TUNNEL_TOKEN="$CF_TUNNEL_TOKEN" cloudflared tunnel --no-autoupdate --edge-ip-version 4 run &
  CF_PID=$!
fi

trap 'kill -TERM "$APP_PID" ${CF_PID:+"$CF_PID"} 2>/dev/null || true' INT TERM

wait "$APP_PID"
STATUS=$?
[ -n "$CF_PID" ] && kill -TERM "$CF_PID" 2>/dev/null || true
wait || true
exit "$STATUS"
