#!/usr/bin/env bash
# Loyiha wrapper — haqiqiy dual-IP boshqaruv: /usr/local/sbin/auto-net-profile.sh
# home=192.168.1.73  local=10.0.0.42 (gw 10.0.0.200)
set -euo pipefail
cd "$(dirname "$0")/.."

PROFILES="data/network/profiles.env"
STATE="data/network/active_profile"
LOG="data/network/auto.log"
AUTO="/usr/local/sbin/auto-net-profile.sh"

if [ -f "$PROFILES" ]; then
  # shellcheck disable=SC1090
  set -a && source "$PROFILES" && set +a
fi

IFACE="${DOC_NET_IFACE:-enp6s0}"
LOCAL_IP="${DOC_NET_LOCAL_IP:-10.0.0.42}"
LOCAL_GW="${DOC_NET_LOCAL_GATEWAY:-10.0.0.200}"
HOME_GW="${DOC_NET_HOME_GATEWAY:-192.168.1.5}"

log() {
  mkdir -p data/network
  echo "$(date '+%F %T') $*" | tee -a "$LOG" >/dev/null
  echo "$*"
}

need_root() {
  if [ "$(id -u)" -ne 0 ]; then
    echo "Root kerak: sudo $0 $*"
    exit 1
  fi
}

cmd_status() {
  echo "Boshqaruvchi: $AUTO"
  echo "Interfeys: ${IFACE}"
  ip -br addr show "$IFACE" 2>/dev/null || true
  echo "IPv4: $(ip -4 -o addr show dev "$IFACE" 2>/dev/null | awk '{print $4}' | cut -d/ -f1 | tr '\n' ' ')"
  echo "Marshrut:"
  ip route | head -8
  if [ -f "$STATE" ]; then
    echo "Oxirgi: $(cat "$STATE")"
  fi
  echo "Local shlyuz: ${LOCAL_GW}  |  Home shlyuz: ${HOME_GW}"
  echo "Loyiha URL:"
  echo "  home : https://192.168.1.73:8080"
  echo "  local: https://${LOCAL_IP}:8080"
  echo "  loop : https://127.0.0.1:8080"
  ping -c 1 -W 1 "${LOCAL_IP}" >/dev/null 2>&1 && echo "self ${LOCAL_IP}: OK" || echo "self ${LOCAL_IP}: FAIL"
  ping -c 1 -W 1 192.168.1.73 >/dev/null 2>&1 && echo "self 192.168.1.73: OK" || echo "self 192.168.1.73: FAIL"
}

run_auto() {
  need_root "$@"
  if [ ! -x "$AUTO" ]; then
    echo "Topilmadi: $AUTO"
    exit 1
  fi
  mkdir -p data/network
  log "auto-net-profile: $*"
  "$AUTO" "$@"
  case "${1:-auto}" in
    1|home) echo home >"$STATE" ;;
    2|local) echo local >"$STATE" ;;
    *) echo auto >"$STATE" ;;
  esac
  cmd_status
}

usage() {
  cat <<EOF
Foydalanish:
  sudo $0 apply-auto | auto   # shlyuzga qarab home/local
  sudo $0 home                # asosiy marshrut — uy (192.168.1.5)
  sudo $0 local               # asosiy marshrut — local (10.0.0.200)
  $0 status                   # holat

Ikkala IP doim: 192.168.1.73 va ${LOCAL_IP}
Qisqa buyruqlar: sudo net1 | sudo net2 | sudo netauto
EOF
}

case "${1:-status}" in
  home|1|net1) run_auto home ;;
  local|office|lan|2|net2) run_auto local ;;
  apply-auto|auto) run_auto auto ;;
  detect|status) cmd_status ;;
  *) usage; exit 1 ;;
esac
