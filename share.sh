#!/usr/bin/env bash
# Show the viewer to other computers: the server stays on this one and a Cloudflare quick tunnel
# gives it a public https address, behind a password. Needs stream_viewer/ and cloudflared.
# Usage: bash share.sh    (Ctrl+C stops sharing; VIEWER_PASSWORD and PORT may be set)
set -euo pipefail
cd "$(dirname "$0")"
export VIEWER_PASSWORD="${VIEWER_PASSWORD:-$(python3 -c 'import secrets; print(secrets.token_urlsafe(9))')}"
PORT="${PORT:-8021}"
command -v cloudflared >/dev/null || { echo "cloudflared not found" >&2; exit 1; }
python3 stream_viewer.py --port "$PORT" --no-browser &
trap 'kill $! 2>/dev/null || true' EXIT
sleep 1
kill -0 $!  # the server did not start (port in use, or stream_viewer/ missing)
echo "password: $VIEWER_PASSWORD"
cloudflared tunnel --no-autoupdate --url "http://127.0.0.1:$PORT"
