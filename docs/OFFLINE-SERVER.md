# Internetsiz (air-gapped) serverda Docker orqali ishlatish

Bu qo‘llanma: loyihani **internet yo‘q** serverga ko‘chirish va Docker da ishga tushirish.

---

## Nima ko‘chiriladi?

| Komponent | Qayerdan | Nima uchun |
|---|---|---|
| Kod + Docker fayllar | loyiha ildizi | ilova |
| `models/` | ~40–70 GB | Gemma, Seamless, NLLB, Surya, tessdata, embedding |
| `offline_bundle/summarizatsiya-image.tar.gz` | Docker image | Python + tizim paketlar (internet siz `pip` kerak emas) |
| `Obyekt/` (ixtiyoriy) | davlat papkalari | kuzatuv |
| `data/` | bo‘sh yoki eski DB | sozlamalar / tarix |

**Muhim:** `models/` siz image ishlamaydi. Image ichida modellar yo‘q.

---

## A) Internetli mashinada tayyorlash

### 1. Talablar

- Docker Desktop / Docker Engine
- ~80 GB bo‘sh disk
- Internet (faqat shu bosqichda)

### 2. Modellarni yuklash

```bash
cd /path/to/summarizatsiya-v2
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -U pip wheel
pip install -r requirements.txt huggingface_hub

.venv/bin/python -u scripts/download_models.py
.venv/bin/python -u scripts/check_offline_ready.py
```

Barcha qatorlar `[OK]` bo‘lishi kerak (TranslateGemma ixtiyoriy).

### 3. Offline paket yig‘ish

```bash
bash scripts/prepare_offline_bundle.sh
```

Natija:

```text
offline_bundle/summarizatsiya-image.tar.gz
offline_bundle/MANIFEST.txt
offline_bundle/README-KOCHIRISH.txt
```

### 4. USB / diskka nusxa

Butun papkani ko‘chiring:

```text
summarizatsiya-v2/
  ├── backend/
  ├── frontend/
  ├── docker/
  ├── scripts/
  ├── models/                  ← majburiy
  ├── offline_bundle/          ← majburiy (image)
  ├── docker-compose.offline.yml
  ├── .env.docker
  ├── Dockerfile
  └── docs/OFFLINE-SERVER.md
```

---

## B) Internetsiz serverda ishga tushirish

### 1. Docker o‘rnatish

Agar serverda Docker yo‘q bo‘lsa — **oldindan** (internetli muhitda) Docker deb paketlarini o‘rnating yoki offline Docker paketini olib keling.

Tekshiruv:

```bash
docker --version
docker compose version
```

### 2. Image ni yuklash

```bash
cd /path/to/summarizatsiya-v2
docker load < offline_bundle/summarizatsiya-image.tar.gz
docker images | grep summarizatsiya
```

### 3. Ishga tushirish

```bash
docker compose -f docker-compose.offline.yml up -d
```

Log:

```bash
docker compose -f docker-compose.offline.yml logs -f
```

Brauzer: `http://SERVER_IP:8000`

### 4. To‘xtatish / qayta ishga tushirish

```bash
docker compose -f docker-compose.offline.yml down
docker compose -f docker-compose.offline.yml up -d
```

---

## C) Sozlamalar (avtomatik)

`DOC_OFFLINE_LOCAL=1` va `DOC_FORCE_LOCAL_AI=1` yoqilgan.

Har bir davlat uchun:

| Xizmat | Endpoint (konteyner ichida) |
|---|---|
| Xulosa | `http://127.0.0.1:8001` (Gemma) |
| Transkripsiya | `http://127.0.0.1:8006` (SeamlessM4T — **tojik `tgk` bor**) |
| Tarjima | `http://127.0.0.1:8003` (NLLB; Tojik: `tgk_Cyrl`→`uzn_Latn`) |
| OCR | `http://127.0.0.1:8004` (Surya) |

Tashqi `192.168.x.x` / Ollama / NeMo **kerak emas**.

Qo‘lda qayta yozish:

```bash
docker compose -f docker-compose.offline.yml exec app \
  python -u scripts/seed_offline_ai_settings.py --force
```

---

## D) GPU (ixtiyoriy)

NVIDIA driver + NVIDIA Container Toolkit bo‘lsa, `docker-compose.offline.yml` ga qo‘shing:

```yaml
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
```

va `.env.docker` da:

```env
DOC_TTS_DEVICE=cuda
```

CPU da ham ishlaydi (sekinroq).

---

## E) Tekshiruv

```bash
# Modellar
docker compose -f docker-compose.offline.yml exec app python -u scripts/check_offline_ready.py

# API
curl -s http://127.0.0.1:8000/api/models/health | head
```

UI da yuqori o‘ngdagi Gemma / Seamless / NLLB / OCR holatini ko‘ring.

---

## F) Muammolar

| Belgi | Sabab | Yechim |
|---|---|---|
| Seamless topilmadi | `models/ASR…/SeamlessM4T-v2` to‘liq emas | Internetli mashinada `download_models.py seamless` |
| Gemma sariq | GGUF yo‘q / kichik | `models/LLM modellar/Gemma 4e/*.gguf` ≥ ~4.7 GB |
| OCR ishlamaydi | Surya og‘irligi yo‘q | `download_models.py surya` |
| Port 8000 band | boshqa dastur | `ports: "8080:8000"` qiling |
| Image load xato | fayl uzilgan | `prepare_offline_bundle.sh` ni qayta ishga tushiring |
| Sozlamada 192.168… | eski DB | `seed_offline_ai_settings.py --force` |

---

## G) Minimal resurslar

| | Tavsiya |
|---|---|
| RAM | 16 GB+ (32 GB yaxshi) |
| Disk | models + image uchun 80 GB+ |
| CPU | 8+ yadro |
| GPU | ixtiyoriy (RTX 8 GB+) |

---

## Tezkor buyruqlar

```bash
# Internetli mashina
bash scripts/prepare_offline_bundle.sh

# Server
docker load < offline_bundle/summarizatsiya-image.tar.gz
docker compose -f docker-compose.offline.yml up -d
```
