# Lokal hujjat platformasi — Linux/Windows/macOS Docker Desktop da ishlaydi.
# Modellar image ichiga kiritilmaydi (60GB+): ./models volume orqali ulanadi.
FROM python:3.11-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    DOC_USE_MODEL_SERVERS=1 \
    DOC_PLATFORM_HOST=0.0.0.0 \
    DOC_BIND_HOST=127.0.0.1 \
    DOC_PLATFORM_PORT=8000 \
    TESSDATA_PREFIX=/app/models/tessdata \
    MODEL_CACHE_DIR=/app/models/OCR

RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr \
        tesseract-ocr-uzb \
        tesseract-ocr-rus \
        tesseract-ocr-eng \
        ffmpeg \
        libsndfile1 \
        libgomp1 \
        libgl1 \
        libglib2.0-0 \
        curl \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt requirements-docker.txt ./
# CUDA torch (NVIDIA Container Toolkit + host driver). CPU-only muhitda
# --index-url ni cpu ga almashtiring.
RUN pip install --no-cache-dir -U pip wheel \
    && pip install --no-cache-dir torch==2.6.0 torchaudio==2.6.0 \
        --index-url https://download.pytorch.org/whl/cu124 \
    && pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir -r requirements-docker.txt

COPY backend ./backend
COPY frontend ./frontend
COPY scripts ./scripts
COPY docker ./docker
COPY start.sh serve.rb README.md DOCKER.md ./
COPY docker-compose.offline.yml docker-compose.transfer.yml .env.docker .env.transfer ./
RUN mkdir -p data watched_folders models offline_bundle \
    && chmod +x docker/entrypoint.sh scripts/*.sh start.sh || true

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=5 \
    CMD curl -fsS http://127.0.0.1:8000/api/models/health >/dev/null || exit 1

ENTRYPOINT ["/app/docker/entrypoint.sh"]
