#!/usr/bin/env bash
# Lokal workerlar: DOC_START_WORKERS=1 (yoki .env). Multi-GPU pin avtomatik.
set -euo pipefail
cd "$(dirname "$0")"

# .env ni shell ga yuklash (python-dotenv ishlatilmasa ham)
if [ -f .env ]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export DOC_USE_MODEL_SERVERS="${DOC_USE_MODEL_SERVERS:-1}"
export DOC_PLATFORM_HOST="${DOC_PLATFORM_HOST:-127.0.0.1}"
export DOC_PLATFORM_PORT="${DOC_PLATFORM_PORT:-8000}"
export DOC_BIND_HOST="${DOC_BIND_HOST:-127.0.0.1}"

if [ -x ".venv/bin/python" ] && .venv/bin/python -c "import uvicorn" 2>/dev/null; then
  if [ "${DOC_START_WORKERS:-0}" = "1" ]; then
    if [ "${DOC_START_ALL_WORKERS:-0}" = "1" ] || [ "${DOC_OFFLINE_LOCAL:-0}" = "1" ] || [ "${DOC_FORCE_LOCAL_AI:-0}" = "1" ]; then
      bash scripts/start_workers.sh --all
    else
      bash scripts/start_workers.sh
    fi
  else
    mkdir -p data
    PY="${PWD}/.venv/bin/python"
    PORT="${DOC_PLATFORM_PORT}"
    if ! lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
      SSL_ARGS=()
      SCHEME="http"
      # Default HTTPS — mikrofon va UI bitta portda
      if [ "${DOC_PLATFORM_SSL:-1}" != "0" ]; then
        "$PY" scripts/ensure_ui_certs.py >/dev/null 2>&1 || true
        if [ -f data/certs/cert.pem ] && [ -f data/certs/key.pem ]; then
          SSL_ARGS=(--ssl-certfile data/certs/cert.pem --ssl-keyfile data/certs/key.pem)
          SCHEME="https"
        fi
      fi
      "$PY" -c "
import subprocess, sys
log = open(sys.argv[1], 'ab')
p = subprocess.Popen(sys.argv[3:], stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
open(sys.argv[2], 'w').write(str(p.pid))
print(p.pid)
" data/ui_server.log data/ui_server.pid \
        "$PY" -m uvicorn backend.main:app --host "${DOC_PLATFORM_HOST}" --port "$PORT" "${SSL_ARGS[@]}"
    fi
    if [ "${SCHEME:-http}" = "https" ]; then
      echo "UI: https://${DOC_PLATFORM_HOST}:${PORT}  (mikrofon shu portda; sertifikatni bir marta qabul qiling)"
    else
      echo "UI: http://${DOC_PLATFORM_HOST}:${PORT}"
    fi
    echo "Modellar Sozlamada LAN havola bilan ulanadi (masalan http://192.168.1.88:11434/api/tags)."
    echo "Lokal workerlar: DOC_START_WORKERS=1 ./start.sh"
  fi
  exit 0
fi

if command -v uv >/dev/null 2>&1; then
  [ -x ".venv/bin/python" ] || uv venv --python 3.12
  uv pip install -q fastapi "uvicorn[standard]" jinja2 python-multipart pydantic
  exec uv run uvicorn backend.main:app --host 127.0.0.1 --port "${DOC_PLATFORM_PORT:-8000}"
fi

echo "Python venv tayyor emas — Ruby UI: http://127.0.0.1:8000"
exec /usr/bin/ruby serve.rb
