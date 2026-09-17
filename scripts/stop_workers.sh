#!/usr/bin/env bash
# Barcha loyiha workerlarini to'xtatadi (eski nusxalar ham).
set -euo pipefail
cd "$(dirname "$0")/.."

stop_pidfile() {
  local f="$1"
  if [ -f "$f" ]; then
    kill "$(cat "$f")" 2>/dev/null || true
    rm -f "$f"
  fi
}

for f in data/gemma_worker.pid data/gigaam_worker.pid data/nllb_worker.pid \
         data/surya_worker.pid data/translategemma_worker.pid \
         data/seamless_worker.pid data/tts_worker.pid data/embed_worker.pid \
         data/ui_server.pid data/ui.pid; do
  stop_pidfile "$f"
done

# Port band bo'lsa — qolgan uvicorn larni yopish
if command -v lsof >/dev/null 2>&1; then
  for port in 8000 8001 8002 8003 8004 8005 8006 8007 8008 8080 8443; do
    pids=$(lsof -nP -iTCP:"$port" -sTCP:LISTEN -t 2>/dev/null || true)
    if [ -n "${pids:-}" ]; then
      echo "$pids" | xargs -r kill 2>/dev/null || true
    fi
  done
fi

pkill -f "uvicorn backend.workers." 2>/dev/null || true
pkill -f "uvicorn backend.main:app" 2>/dev/null || true
# fuser zaxira (lsof yo‘q muhit)
for port in 8001 8003 8004 8006 8007 8008 8080; do
  fuser -k "${port}/tcp" 2>/dev/null || true
done
echo "Workerlar to'xtatildi"
