#!/usr/bin/env bash
# Bitta konteyner: workerlar + UI. Modellar /app/models dan o'qiladi.
# DOC_OFFLINE_LOCAL=1 — tashqi LAN/API shart emas.
# Multi-GPU: DOC_GPU_* / avto-taqsim (Gemma=0, NLLB/TTS=1, Surya/Seamless=2).
set -euo pipefail
cd /app

export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export DOC_USE_MODEL_SERVERS="${DOC_USE_MODEL_SERVERS:-1}"
export DOC_BIND_HOST="${DOC_BIND_HOST:-127.0.0.1}"
export DOC_PLATFORM_HOST="${DOC_PLATFORM_HOST:-0.0.0.0}"
export DOC_OFFLINE_LOCAL="${DOC_OFFLINE_LOCAL:-0}"
export MODEL_CACHE_DIR="${MODEL_CACHE_DIR:-/app/models/OCR}"
export TESSDATA_PREFIX="${TESSDATA_PREFIX:-/app/models/tessdata}"
export HF_HOME="${HF_HOME:-/app/models/hf_cache}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

mkdir -p /app/data /app/data/uploads /app/watched_folders \
  "/app/models/LLM modellar/Gemma 4e" "/app/models/LLM modellar/Gemma 26" \
  "/app/models/ASR modellar/SeamlessM4T-v2" /app/models/tarjima_model \
  /app/models/OCR /app/models/tessdata /app/models/embedding /app/models/hf_cache

if [ "${1:-}" = "download" ]; then
  shift
  export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 HF_HUB_DISABLE_XET=1
  exec python -u scripts/download_models.py "$@"
fi

if [ "${1:-}" = "check" ]; then
  exec python -u scripts/check_offline_ready.py
fi

if [ "${DOC_DOWNLOAD_MODELS:-0}" = "1" ]; then
  echo "Modellarni tekshirish / yetishmayotganini yuklash..."
  HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 HF_HUB_DISABLE_XET=1 \
    python -u scripts/download_models.py || true
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
fi

# Offline rejim: AI sozlamalarini lokal workerlarga bog'lash
if [ "${DOC_OFFLINE_LOCAL}" = "1" ] || [ "${DOC_FORCE_LOCAL_AI:-0}" = "1" ]; then
  export DOC_OFFLINE_LOCAL=1
  echo "AI sozlamalari → lokal workerlar"
  if [ "${DOC_FORCE_LOCAL_AI:-0}" = "1" ]; then
    python -u scripts/seed_offline_ai_settings.py --force || true
  else
    python -u scripts/seed_offline_ai_settings.py || true
  fi
fi

# API rejimi: og'ir lokal LLM/ASR/NLLB workerlarni ko'tarmaymiz (tashqi API ishlatiladi)
API_MODE=0
if [ "${DOC_API_MODE:-0}" = "1" ] || [ "${DOC_OFFLINE_LOCAL:-0}" = "0" ] && [ "${DOC_FORCE_LOCAL_AI:-0}" = "0" ] && [ "${DOC_API_MODE:-}" = "1" ]; then
  API_MODE=1
fi
if [ "${DOC_API_MODE:-0}" = "1" ]; then
  API_MODE=1
fi

echo "Modellar holati:"
python -u scripts/check_offline_ready.py || echo "OGOHLANTIRISH: ba'zi lokal modellar yo'q (API rejimida normal)"

worker_gpu() {
  python -c "
from backend.config import worker_cuda_visible_devices
v = worker_cuda_visible_devices('$1')
print('' if v is None else v)
"
}

start_bg() {
  local name="$1" module="$2" port="$3" log="$4" worker_id="${5:-}"
  local gpu=""
  if [ -n "$worker_id" ]; then
    gpu=$(worker_gpu "$worker_id")
  fi
  if [ -n "$gpu" ]; then
    echo "$name :$port (GPU $gpu)"
    CUDA_VISIBLE_DEVICES="$gpu" python -m uvicorn "$module" --host 127.0.0.1 --port "$port" --no-access-log \
      >>"$log" 2>&1 &
  else
    echo "$name :$port"
    env -u CUDA_VISIBLE_DEVICES python -m uvicorn "$module" --host 127.0.0.1 --port "$port" --no-access-log \
      >>"$log" 2>&1 &
  fi
  echo $! >"${log%.log}.pid"
}

if [ "$API_MODE" = "1" ]; then
  echo "API rejimi: faqat OCR / TTS / Embed workerlar"
  start_bg Surya backend.workers.surya_app:app 8004 /app/data/surya_worker.log surya
  start_bg TTS backend.workers.tts_app:app 8007 /app/data/tts_worker.log tts
  start_bg Embed backend.workers.embed_app:app 8008 /app/data/embed_worker.log embed
else
  echo "Lokal multi-GPU workerlar"
  start_bg Gemma backend.workers.gemma_app:app 8001 /app/data/gemma_worker.log gemma
  start_bg NLLB backend.workers.nllb_app:app 8003 /app/data/nllb_worker.log nllb
  start_bg Surya backend.workers.surya_app:app 8004 /app/data/surya_worker.log surya
  # TranslateGemma NLLB bilan bir GPU da OOM — faqat DOC_START_TRANSLATEGEMMA=1
  if [ "${DOC_START_TRANSLATEGEMMA:-0}" = "1" ]; then
    start_bg TranslateGemma backend.workers.translategemma_app:app 8005 /app/data/translategemma_worker.log translategemma
  fi
  start_bg SeamlessM4T backend.workers.seamless_app:app 8006 /app/data/seamless_worker.log seamless
  if [ -z "${DOC_TTS_URL:-}" ] || [[ "${DOC_TTS_URL}" == *"127.0.0.1"* ]] || [[ "${DOC_TTS_URL}" == *"localhost"* ]]; then
    start_bg TTS backend.workers.tts_app:app 8007 /app/data/tts_worker.log tts
  fi
  if [ -z "${DOC_EMBED_URL:-}" ] || [[ "${DOC_EMBED_URL}" == *"127.0.0.1"* ]] || [[ "${DOC_EMBED_URL}" == *"localhost"* ]]; then
    start_bg Embed backend.workers.embed_app:app 8008 /app/data/embed_worker.log embed
  fi
fi

echo "UI: http://0.0.0.0:${DOC_PLATFORM_PORT:-8000}"
exec python -m uvicorn backend.main:app \
  --host "${DOC_PLATFORM_HOST}" \
  --port "${DOC_PLATFORM_PORT:-8000}"
