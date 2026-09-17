#!/usr/bin/env bash
# Tarmoq profili: home (DHCP) | local (10.0.60.10) | apply-auto | status
# apply-auto — qaysi tarmoqqa ulanganini aniqlab, o‘sha profilni qo‘llaydi.
# SSH uzilishi mumkin — localga o‘tganda yangi IP orqali qayta ulaning.
set -euo pipefail
cd "$(dirname "$0")/.."

PROFILES="data/network/profiles.env"
STATE="data/network/active_profile"
NETPLAN_FILE="/etc/netplan/99-doc-profile.yaml"
NETPLAN_BACKUP="data/network/50-cloud-init.yaml.bak"
LOG="data/network/auto.log"

if [ -f "$PROFILES" ]; then
  # shellcheck disable=SC1090
  set -a && source "$PROFILES" && set +a
fi

IFACE="${DOC_NET_IFACE:-enp6s0}"
LOCAL_IP="${DOC_NET_LOCAL_IP:-10.0.60.10}"
LOCAL_PREFIX="${DOC_NET_LOCAL_PREFIX:-16}"
LOCAL_GW="${DOC_NET_LOCAL_GATEWAY:-10.0.0.199}"
LOCAL_DNS="${DOC_NET_LOCAL_DNS:-10.0.0.199}"
HOME_PREFIX_HINT="${DOC_NET_HOME_PREFIX:-192.168.}"

need_root() {
  if [ "$(id -u)" -ne 0 ]; then
    echo "Root kerak: sudo $0 $*"
    exit 1
  fi
}

log() {
  mkdir -p data/network
  echo "$(date '+%F %T') $*" | tee -a "$LOG" >/dev/null
  echo "$*"
}

ensure_netplan_owned() {
  # cloud-init DHCP bilan to‘qnashmasin — birinchi marta zaxira + o‘chirish
  if [ -f /etc/netplan/50-cloud-init.yaml ] && [ ! -f "$NETPLAN_BACKUP" ]; then
    cp -a /etc/netplan/50-cloud-init.yaml "$NETPLAN_BACKUP"
  fi
  if [ -f /etc/netplan/50-cloud-init.yaml ]; then
    cat >/etc/netplan/50-cloud-init.yaml <<EOF
# Doc platform boshqaradi: ${NETPLAN_FILE}
network:
  version: 2
EOF
  fi
}

write_home() {
  ensure_netplan_owned
  cat >"$NETPLAN_FILE" <<EOF
# home — DHCP (avto yoki qo‘lda)
network:
  version: 2
  ethernets:
    ${IFACE}:
      dhcp4: true
EOF
}

write_local() {
  ensure_netplan_owned
  cat >"$NETPLAN_FILE" <<EOF
# local — statik ${LOCAL_IP}
network:
  version: 2
  ethernets:
    ${IFACE}:
      dhcp4: false
      addresses:
        - ${LOCAL_IP}/${LOCAL_PREFIX}
      routes:
        - to: default
          via: ${LOCAL_GW}
      nameservers:
        addresses:
          - ${LOCAL_DNS}
EOF
}

apply_net() {
  ip addr flush dev "$IFACE" 2>/dev/null || true
  netplan apply
  sleep 3
}

carrier_up() {
  local c
  c="$(cat "/sys/class/net/${IFACE}/carrier" 2>/dev/null || echo 0)"
  [ "$c" = "1" ]
}

iface_ipv4() {
  ip -4 -o addr show dev "$IFACE" 2>/dev/null \
    | awk '{print $4}' | cut -d/ -f1 | head -1
}

wait_ipv4() {
  local sec="${1:-12}"
  local i
  for i in $(seq 1 "$sec"); do
    if [ -n "$(iface_ipv4)" ]; then
      return 0
    fi
    sleep 1
  done
  return 1
}

ping_host() {
  local host="$1"
  ping -c 1 -W 1 "$host" >/dev/null 2>&1
}

detect_profile() {
  local addr
  addr="$(iface_ipv4)"
  if [ -n "$addr" ] && [ "$addr" = "$LOCAL_IP" ]; then
    echo local
    return
  fi
  if [ -n "$addr" ] && [[ "$addr" == ${HOME_PREFIX_HINT}* ]]; then
    echo home
    return
  fi
  if [ -n "$addr" ] && [[ "$addr" == 10.* ]]; then
    echo local
    return
  fi
  echo unknown
}

# Joriy sozlamani buzmasdan: allaqachon to‘g‘ri tarmoqdamizmi?
already_ok() {
  local addr
  addr="$(iface_ipv4)"
  [ -n "$addr" ] || return 1
  if [ "$addr" = "$LOCAL_IP" ] && ping_host "$LOCAL_GW"; then
    return 0
  fi
  if [[ "$addr" == ${HOME_PREFIX_HINT}* ]]; then
    # uy: default gateway yoki 8.8.8.8 emas — oddiy: IP bor + carrier
    return 0
  fi
  return 1
}

cmd_status() {
  local active
  active="$(detect_profile)"
  echo "Profil: ${active}"
  echo "Interfeys: ${IFACE}"
  ip -br addr show "$IFACE" 2>/dev/null || true
  echo "Marshrut:"
  ip route | head -5
  if [ -f "$STATE" ]; then
    echo "Oxirgi qo‘lda/auto: $(cat "$STATE")"
  fi
  echo "Loyiha URL (HTTPS, ikkala tarmoq sertifikatda):"
  echo "  home : https://192.168.1.73:8080   (yoki joriy DHCP IP)"
  echo "  local: https://${LOCAL_IP}:8080"
  echo "  loop : https://127.0.0.1:8080"
  hostname -I 2>/dev/null | tr ' ' '\n' | while read -r ip; do
    [ -n "$ip" ] || continue
    echo "  joriy: https://${ip}:8080"
  done
}

cmd_home() {
  need_root "$@"
  mkdir -p data/network
  write_home
  echo home >"$STATE"
  log "home (DHCP) qo‘llanmoqda…"
  apply_net
  wait_ipv4 15 || true
  cmd_status
  echo "UI: https://127.0.0.1:8080  yoki https://$(hostname -I | awk '{print $1}'):8080"
}

cmd_local() {
  need_root "$@"
  mkdir -p data/network
  write_local
  echo local >"$STATE"
  log "local (${LOCAL_IP}/${LOCAL_PREFIX}) qo‘llanmoqda…"
  echo "Diqqat: SSH uzilishi mumkin — keyin ${LOCAL_IP} orqali ulang."
  apply_net
  wait_ipv4 8 || true
  cmd_status
  echo "UI: https://${LOCAL_IP}:8080"
}

# Avto: DHCP sinab ko‘radi → 192.168.* bo‘lsa home; aks holda local static.
cmd_apply_auto() {
  need_root "$@"
  mkdir -p data/network

  if ! carrier_up; then
    log "apply-auto: ${IFACE} carrier yo‘q — o‘tkazib yuborildi"
    echo unknown >"$STATE"
    exit 0
  fi

  if already_ok; then
    local cur
    cur="$(detect_profile)"
    echo "$cur" >"$STATE"
    log "apply-auto: allaqachon OK (${cur}, $(iface_ipv4)) — o‘zgartirilmadi"
    cmd_status
    exit 0
  fi

  log "apply-auto: DHCP (home) sinovi…"
  write_home
  apply_net
  if wait_ipv4 14; then
    local addr
    addr="$(iface_ipv4)"
    if [[ "$addr" == ${HOME_PREFIX_HINT}* ]]; then
      echo home >"$STATE"
      log "apply-auto: home tanlandi (${addr})"
      cmd_status
      exit 0
    fi
    if [ "$addr" = "$LOCAL_IP" ] || [[ "$addr" == 10.* ]]; then
      echo local >"$STATE"
      log "apply-auto: local (DHCP orqali ${addr})"
      cmd_status
      exit 0
    fi
    log "apply-auto: kutilmagan DHCP IP ${addr} — local sinovi"
  else
    log "apply-auto: DHCP javob bermadi — local static"
  fi

  write_local
  apply_net
  wait_ipv4 8 || true
  if ping_host "$LOCAL_GW" || [ "$(iface_ipv4)" = "$LOCAL_IP" ]; then
    echo local >"$STATE"
    log "apply-auto: local tanlandi ($(iface_ipv4))"
    cmd_status
    exit 0
  fi

  log "apply-auto: local gateway javob bermadi — DHCP ga qaytish"
  write_home
  apply_net
  wait_ipv4 12 || true
  echo home >"$STATE"
  cmd_status
}

cmd_auto_detect_only() {
  local p
  p="$(detect_profile)"
  mkdir -p data/network
  echo "$p" >"$STATE"
  echo "Aniqlangan (OS o‘zgarmadi): $p"
  cmd_status
}

usage() {
  cat <<EOF
Foydalanish:
  sudo $0 apply-auto   # qaysi tarmoq — o‘sha profil (tavsiya)
  sudo $0 home         # majburan DHCP
  sudo $0 local        # majburan ${LOCAL_IP}
  $0 status            # holat
  $0 detect            # faqat aniqlash (OS ni o‘zgartirmaydi)

Parametrlar: data/network/profiles.env
Systemd: sudo scripts/install_net_auto.sh
EOF
}

case "${1:-status}" in
  home) cmd_home ;;
  local|office|lan) cmd_local ;;
  apply-auto|auto) cmd_apply_auto ;;
  detect) cmd_auto_detect_only ;;
  status) cmd_status ;;
  *) usage; exit 1 ;;
esac
