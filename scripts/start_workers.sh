#!/usr/bin/env bash
# Standart: Surya OCR (8004) va UI (8000).
#
# Transkripsiya modelini (SeamlessM4T 8006) fayl kelganda quvurning o'zi
# ko'taradi va ishdan keyin bo'shatadi — 8 GB videokarta uni OCR bilan birga
# ko'tarmaydi. Xulosa va tarjima tashqi API orqali ishlaydi, shuning uchun
# Gemma (8001), NLLB (8003) va TranslateGemma (8005) kerak emas.
#
# Ovoz workeri (8007) ham birinchi "Tinglash" bosilganda o'zi ko'tariladi.
# Qidiruv embeddingi (8008) faqat CPU da ishlaydi va RAG ishlatilganda ko'tariladi.
#
# GigaAM (8002) loyihadan chiqarilgan — u faqat tashqi API orqali ishlatiladi.
#
# Hammasini ko'tarish (masalan butunlay offlayn ishlash uchun):
#     ./scripts/start_workers.sh --all
#     DOC_START_ALL_WORKERS=1 ./scripts/start_workers.sh
#
# Multi-GPU: DOC_GPU_GEMMA / DOC_GPU_NLLB / … yoki avto-taqsim (3 karta).
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export DOC_USE_MODEL_SERVERS="${DOC_USE_MODEL_SERVERS:-1}"
export MODEL_CACHE_DIR="${MODEL_CACHE_DIR:-$PWD/models/OCR}"
export TESSDATA_PREFIX="${TESSDATA_PREFIX:-$PWD/models/tessdata}"
# Modellar navbatlashib yuklanadi — xotira parchalanishini kamaytiradi
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
START_ALL="${DOC_START_ALL_WORKERS:-0}"
[ "${1:-}" = "--all" ] && START_ALL=1
mkdir -p data models/OCR
BIND="${DOC_BIND_HOST:-127.0.0.1}"
UI_HOST="${DOC_PLATFORM_HOST:-$BIND}"
if [ -x "${PWD}/.venv/bin/python" ]; then
  PY="${PWD}/.venv/bin/python"
else
  PY="${PYTHON:-python3}"
fi

port_free() {
  if command -v lsof >/dev/null 2>&1; then
    ! lsof -nP -iTCP:"$1" -sTCP:LISTEN >/dev/null 2>&1
    return
  fi
  ! "$PY" -c "import socket; s=socket.socket(); s.settimeout(0.2)
import sys
ok=s.connect_ex(('127.0.0.1', int(sys.argv[1])))!=0
s.close(); sys.exit(0 if ok else 1)" "$1"
}

# Cursor shell tugaganda ham o'lmasin — yangi session (macOS da setsid yo'q).
# Ixtiyoriy 3-arg: CUDA_VISIBLE_DEVICES (bo'sh = olib tashlash / CPU).
start_detached() {
  local logfile="$1" pidfile="$2" cuda_dev="${3-}"
  shift 3
  CUDA_VISIBLE_DEVICES="$cuda_dev" "$PY" -c "
import os, subprocess, sys
log = open(sys.argv[1], 'ab')
env = os.environ.copy()
cuda = sys.argv[3]
if cuda == '':
    env.pop('CUDA_VISIBLE_DEVICES', None)
else:
    env['CUDA_VISIBLE_DEVICES'] = cuda
p = subprocess.Popen(
    sys.argv[5:] if sys.argv[4] == '--' else sys.argv[4:],
    stdout=log,
    stderr=subprocess.STDOUT,
    stdin=subprocess.DEVNULL,
    start_new_session=True,
    env=env,
)
open(sys.argv[2], 'w').write(str(p.pid))
print(p.pid)
" "$logfile" "$pidfile" "$cuda_dev" -- "$@"
}

worker_gpu() {
  # worker_id → CUDA_VISIBLE_DEVICES (bo'sh = CPU / pin yo'q)
  "$PY" -c "
from backend.config import worker_cuda_visible_devices
v = worker_cuda_visible_devices('$1')
print('' if v is None else v)
"
}

# Torch pip wheel cuDNN (.venv) — host/.local eski lib OCR/ASR ni buzadi
export_nvidia_libs() {
  local libs
  libs=$("$PY" -c "
from pathlib import Path
import os
root = Path('.').resolve() / '.venv' / 'lib'
dirs = []
if root.is_dir():
    for p in sorted(root.glob('python*/site-packages/nvidia/*/lib')):
        if p.is_dir():
            dirs.append(str(p))
old = os.environ.get('LD_LIBRARY_PATH', '')
# .local nvidia yo'llarini olib tashlash — CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED
parts = [d for d in old.split(':') if d and '.local/lib' not in d]
print(':'.join(dirs + parts))
" 2>/dev/null || true)
  if [ -n "${libs:-}" ]; then
    export LD_LIBRARY_PATH="$libs"
  fi
}

start_worker() {
  local port="$1" name="$2" module="$3" logfile="$4" pidfile="$5" worker_id="${6:-}" host="${7:-$BIND}"
  local gpu=""
  if [ -n "$worker_id" ]; then
    gpu=$(worker_gpu "$worker_id")
  fi
  if port_free "$port"; then
    pid=$(start_detached "$logfile" "$pidfile" "$gpu" \
      "$PY" -m uvicorn "$module" --host "$host" --port "$port")
    if [ -n "$gpu" ]; then
      echo "$name worker: http://$host:$port  (pid $pid, GPU $gpu)"
    else
      echo "$name worker: http://$host:$port  (pid $pid)"
    fi
  else
    echo "$name worker allaqachon $port da"
  fi
}

if ! "$PY" -c "import uvicorn" >/dev/null 2>&1; then
  echo "Python/uvicorn topilmadi: $PY"
  exit 1
fi

export_nvidia_libs

if [ "$START_ALL" = "1" ]; then
  start_worker 8001 "Gemma" backend.workers.gemma_app:app data/gemma_worker.log data/gemma_worker.pid gemma
  start_worker 8003 "NLLB" backend.workers.nllb_app:app data/nllb_worker.log data/nllb_worker.pid nllb
  # TranslateGemma NLLB bilan bir GPU da OOM — faqat aniq so'ralsa
  if [ "${DOC_START_TRANSLATEGEMMA:-0}" = "1" ]; then
    start_worker 8005 "TranslateGemma" backend.workers.translategemma_app:app data/translategemma_worker.log data/translategemma_worker.pid translategemma
  fi
  start_worker 8006 "SeamlessM4T" backend.workers.seamless_app:app data/seamless_worker.log data/seamless_worker.pid seamless
  start_worker 8007 "Seamless TTS" backend.workers.tts_app:app data/tts_worker.log data/tts_worker.pid tts
  start_worker 8008 "E5 embedding" backend.workers.embed_app:app data/embed_worker.log data/embed_worker.pid embed
else
  echo "Transkripsiya, ovoz va qidiruv modellari kerak bo'lganda ko'tariladi (hammasi uchun: --all)"
fi
start_worker 8004 "Surya" backend.workers.surya_app:app data/surya_worker.log data/surya_worker.pid surya
# UI doim start_ui.sh orqali (HTTPS default) — HTTP chalkashligini oldini oladi
bash "$PWD/scripts/start_ui.sh"
