#!/usr/bin/env bash
# doc-net-auto: boot + kabel ulanganda tarmoq profilini avtomatik tanlash.
# Root kerak. Hozirgi tarmoqni majburan localga o‘tkazmaydi — faqat xizmatni o‘rnatadi.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SCRIPT="${ROOT}/scripts/net_profile.sh"
UNIT_DIR="/etc/systemd/system"

if [ "$(id -u)" -ne 0 ]; then
  echo "Root kerak: sudo $0"
  exit 1
fi

chmod +x "$SCRIPT"

cat >"${UNIT_DIR}/doc-net-auto.service" <<EOF
[Unit]
Description=Summarizatsiya dual-network auto profile (home/local)
After=network-pre.target systemd-udevd.service
Wants=network-pre.target
Before=network-online.target

[Service]
Type=oneshot
ExecStart=${SCRIPT} apply-auto
RemainAfterExit=yes
TimeoutStartSec=90

[Install]
WantedBy=multi-user.target
EOF

# Kabel qayta ulanganda (carrier up) qayta ishga tushadi
cat >"${UNIT_DIR}/doc-net-auto.path" <<EOF
[Unit]
Description=Watch ${DOC_NET_IFACE:-enp6s0} carrier for network auto profile

[Path]
PathChanged=/sys/class/net/${DOC_NET_IFACE:-enp6s0}/carrier
Unit=doc-net-auto.service

[Install]
WantedBy=multi-user.target
EOF

# profiles.env dagi interfeys nomini path ga yozish
IFACE="enp6s0"
if [ -f "${ROOT}/data/network/profiles.env" ]; then
  # shellcheck disable=SC1091
  set -a && source "${ROOT}/data/network/profiles.env" && set +a
  IFACE="${DOC_NET_IFACE:-enp6s0}"
fi
sed -i "s|/sys/class/net/enp6s0/carrier|/sys/class/net/${IFACE}/carrier|" \
  "${UNIT_DIR}/doc-net-auto.path"

systemctl daemon-reload
systemctl enable doc-net-auto.service doc-net-auto.path
systemctl start doc-net-auto.path

echo "O‘rnatildi:"
echo "  systemctl status doc-net-auto.service"
echo "  systemctl status doc-net-auto.path"
echo "Boot va kabel ulanganda: ${SCRIPT} apply-auto"
echo "Hozir majburan ishga tushirish (ixtiyoriy): sudo ${SCRIPT} apply-auto"
