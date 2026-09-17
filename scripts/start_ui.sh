#!/usr/bin/env bash
# UI bitta portda HTTPS (mikrofon + oddiy ish birga).
# DOC_PLATFORM_PORT (default 8080). DOC_PLATFORM_SSL=0 bo‘lsa faqat HTTP.
set -euo pipefail
cd "$(dirname "$0")/.."

# Tarmoq profillari (local IP sertifikatga qo‘shiladi)
if [ -f data/network/profiles.env ]; then
  set -a
  # shellcheck disable=SC1091
  source data/network/profiles.env
  set +a
fi

PY="${PWD}/.venv/bin/python"
HOST="${DOC_PLATFORM_HOST:-0.0.0.0}"
PORT="${DOC_PLATFORM_PORT:-8080}"
mkdir -p data

stop_pid() {
  local f="$1"
  if [ -f "$f" ] && kill -0 "$(cat "$f")" 2>/dev/null; then
    kill "$(cat "$f")" 2>/dev/null || true
  fi
  rm -f "$f"
}

stop_pid data/ui_server.pid
stop_pid data/ui_server_ssl.pid
fuser -k "${PORT}/tcp" 2>/dev/null || true
fuser -k 8443/tcp 2>/dev/null || true
sleep 1

SSL_ARGS=()
SCHEME="http"
if [ "${DOC_PLATFORM_SSL:-1}" != "0" ]; then
  "$PY" scripts/ensure_ui_certs.py --force >/dev/null
  SSL_ARGS=(--ssl-certfile data/certs/cert.pem --ssl-keyfile data/certs/key.pem)
  SCHEME="https"
fi

nohup "$PY" -m uvicorn backend.main:app --host "$HOST" --port "$PORT" "${SSL_ARGS[@]}" \
  >> data/ui_server.log 2>&1 &
echo $! > data/ui_server.pid
sleep 2

detect_lan_ip() {
  if ip -4 addr show 2>/dev/null | grep -q "inet ${DOC_NET_LOCAL_IP:-10.0.60.10}/"; then
    echo "${DOC_NET_LOCAL_IP:-10.0.60.10}"
    return
  fi
  hostname -I 2>/dev/null | awk '{print $1}'
}

LAN_IP="$(detect_lan_ip)"
echo "UI: ${SCHEME}://127.0.0.1:${PORT}"
if [ -n "${LAN_IP:-}" ] && [ "$LAN_IP" != "127.0.0.1" ]; then
  echo "LAN: ${SCHEME}://${LAN_IP}:${PORT}"
fi
if [ "$SCHEME" = "https" ]; then
  echo "URL lar (sertifikatda ikkala IP):"
  echo "  https://127.0.0.1:${PORT}"
  echo "  https://192.168.1.73:${PORT}   # home"
  echo "  https://${DOC_NET_LOCAL_IP:-10.0.60.10}:${PORT}  # local"
  if [ -n "${LAN_IP:-}" ] && [ "$LAN_IP" != "127.0.0.1" ]; then
    echo "  joriy: ${SCHEME}://${LAN_IP}:${PORT}"
  fi
  echo "(birinchi marta sertifikatni qabul qiling)"
fi
echo "Tarmoq avto: sudo ./scripts/install_net_auto.sh"
echo "             sudo ./scripts/net_profile.sh apply-auto | status"