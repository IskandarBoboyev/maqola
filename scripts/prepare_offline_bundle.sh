#!/usr/bin/env bash
# Internetsiz server uchun to'liq paket: modellar + Docker image.
#
# Internetli mashinada:
#   bash scripts/prepare_offline_bundle.sh
#
# Chiqish:
#   offline_bundle/
#     summarizatsiya-image.tar.gz
#     MANIFEST.txt
#     README-KOCHIRISH.txt
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
OUT="$ROOT/offline_bundle"
PY="${ROOT}/.venv/bin/python"
[ -x "$PY" ] || PY="${PYTHON:-python3}"

mkdir -p "$OUT" data models

echo "==> 1/4 Modellarni tekshirish / yuklash (internet kerak)"
export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 HF_HUB_DISABLE_XET=1
"$PY" -u scripts/download_models.py || true
"$PY" -u scripts/check_offline_ready.py || {
  echo "Modellar hali to'liq emas — yuklashni davom ettiring, keyin qayta ishga tushiring."
  exit 1
}

echo "==> 2/4 Docker image yig'ish"
if ! command -v docker >/dev/null 2>&1; then
  echo "Docker topilmadi. O'rnating, keyin qayta ishga tushiring."
  echo "  Ubuntu: sudo apt install -y docker.io docker-compose-v2"
  exit 2
fi
docker compose -f docker-compose.offline.yml build

echo "==> 3/4 Image ni saqlash"
docker save summarizatsiya:latest | gzip -1 > "$OUT/summarizatsiya-image.tar.gz"

echo "==> 4/4 Manifest"
{
  echo "summarizatsiya offline bundle"
  echo "sana: $(date -Iseconds)"
  echo "image: summarizatsiya:latest"
  echo "image_archive: summarizatsiya-image.tar.gz ($(du -h "$OUT/summarizatsiya-image.tar.gz" | awk '{print $1}'))"
  echo
  echo "models/"
  du -sh models/* 2>/dev/null || true
  echo
  "$PY" -u scripts/check_offline_ready.py || true
} | tee "$OUT/MANIFEST.txt"

cat > "$OUT/README-KOCHIRISH.txt" <<'EOF'
OFFLINE SERVERGA KO'CHIRISH
===========================

1) Shu papkani (loyiha ildizi) USB/diskka nusxalang:
   - butun loyiha (kod)
   - models/  (barcha og'irliklar)
   - offline_bundle/summarizatsiya-image.tar.gz
   - data/ ni bo'sh qoldirish mumkin (yangi DB)

2) Serverda Docker o'rnating (bir marta, internetli muhitda yoki offline deb paketdan).

3) Image ni yuklang:
   docker load < offline_bundle/summarizatsiya-image.tar.gz

4) Ishga tushiring:
   docker compose -f docker-compose.offline.yml up -d

5) Brauzer: http://SERVER_IP:8000

Batafsil: docs/OFFLINE-SERVER.md
EOF

echo
echo "Tayyor: $OUT"
echo "Serverga ko'chiring: loyiha papkasi + models/ + offline_bundle/"
echo "Yo'riqnoma: docs/OFFLINE-SERVER.md"
