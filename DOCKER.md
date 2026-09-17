# Docker — boshqa kompyuterda ishlatish

Loyiha **Linux, Windows va macOS** da Docker orqali bir xil ishlaydi.
Modellar image ichida emas (60 GB+): `models/` papkasi volume sifatida ulanadi.

> **Internetsiz server:** to‘liq yo‘riqnoma — [docs/OFFLINE-SERVER.md](docs/OFFLINE-SERVER.md)  
> Offline compose: `docker compose -f docker-compose.offline.yml up -d`

## Talablar

- [Docker Desktop](https://www.docker.com/products/docker-desktop/) (Windows / macOS) yoki Docker Engine (Linux)
- Kamida **16 GB RAM** (Gemma 4e + NLLB). Gemma 26 uchun 32 GB+
- Disk: modellari bilan ~70 GB

## 1. Shu kompyuterda (modellarni yuklash)

```bash
# Python venv bo'lsa:
.venv/bin/python -u scripts/download_models.py

# yoki Docker orqali (internet kerak):
docker compose run --rm app download
```

Kerakli og‘irliklar `models/` ichida bo‘lishi shart, asosiysi:

| Model | Papka / fayl |
|---|---|
| Gemma 4e | `models/LLM modellar/Gemma 4e/gemma-4-E4B-it-Q4_K_M.gguf` |
| NLLB | `models/tarjima_model/pytorch_model.bin` |
| Surya | `models/OCR/` |
| TranslateGemma | `models/tarjima_model/TranslateGemma/*.gguf` |
| SeamlessM4T | `models/ASR modellar/SeamlessM4T-v2/` |
| Tessdata | `models/tessdata/*.traineddata` |

## 2. Ishga tushirish

```bash
docker compose up --build
```

Brauzer: [http://localhost:8000](http://localhost:8000)

To‘xtatish: `Ctrl+C` yoki `docker compose down`.

## 3. Boshqa kompyuterga ko‘chirish

Internet **bo‘lmasa** ham ishlashi uchun **butun loyiha papkasini** (shu jumladan `models/`) USB / diskka nusxalang.

Keyin yangi kompyuterda:

1. Docker Desktop / Engine o‘rnating
2. Papkani oching
3. `docker compose up --build`

Image birinchi marta yig‘iladi (internet: Python paketlar). Modellarni qayta yuklash shart emas.

Agar yangi kompyuterda ham internet bo‘lmasa — **to‘liq yo‘riqnoma:**
[docs/OFFLINE-SERVER.md](docs/OFFLINE-SERVER.md)

Qisqa:

```bash
# Internetli mashinada:
bash scripts/prepare_offline_bundle.sh

# Serverda:
docker load < offline_bundle/summarizatsiya-image.tar.gz
docker compose -f docker-compose.offline.yml up -d
```

Eski usul (image qo‘lda):

```bash
# Eski kompyuterda:
docker compose build
docker save summarizatsiya:latest | gzip > summarizatsiya-image.tar.gz

# Yangi kompyuterda (loyiha + models/ allaqachon nusxalangan):
docker load < summarizatsiya-image.tar.gz
docker compose up
```

## 4. NVIDIA GPU (ixtiyoriy)

CPU da ham ishlaydi. GPU uchun hostda NVIDIA driver + [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) bo‘lsin, `docker-compose.yml` ga qo‘shing:

```yaml
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
```

## Muammolar

| Holat | Yechim |
|---|---|
| Gemma sariq / o‘chiq | `models/LLM modellar/Gemma 4e/*.gguf` hajmi ≥ 4.7 GB ekanini tekshiring |
| Port 8000 band | `docker compose down` yoki boshqa dasturni yoping |
| Windows da sekin | Docker Desktop → Settings → Resources: RAM 16 GB+ |
| Apple Silicon | Docker Desktop + `docker compose up` (linux/amd64 emulyatsiya yoki native) |
