# Lokal hujjatlar platformasi

100% **offline** (internetsiz) ishlaydigan, modulli hujjat qayta ishlash tizimi.

- Papkalarni kuzatish → yangi fayl avtomatik navbatga tushadi
- PDF / DOCX / rasm → matn ajratish (OCR)
- Gemma 4 / Gemma 26 → qisqacha xulosa
- **NLLB-200 1.3B** → o‘zbekcha (lotin) tarjima
- Audio / video → **SeamlessM4T v2** transkripsiya (yoki tashqi Transkripsiya API)
- Qurilma avtomatik: **CUDA → MPS → CPU**
- Xotira: matn/audio **bo‘laklab** ishlanadi, CUDA da **4-bit / 8-bit** kvantizatsiya

Tashqi API (OpenAI va h.k.) **yo‘q**. Hugging Face ham faqat lokal papka / keshdan o‘qiydi (`HF_HUB_OFFLINE=1`).

Yopiq GitHub: `git@github.com:IskandarBoboyev/summarizatsiya.git`. Model og‘irliklari, `.venv`, `data/*.db` va loglar gitga kirmaydi — har bir dasturchi `scripts/download_models.py` bilan modellarni o‘z mashinasiga yuklaydi.

**Boshqa kompyuter / Windows / macOS / Linux:** modellarni `models/` ga yuklang va `docker compose up --build` — qo‘llanma: [DOCKER.md](DOCKER.md).

---

## Apparat mosligi

| Muhit | Tavsiya | Kvantizatsiya |
|---|---|---|
| **Apple Silicon Mac**, 48 GB Unified Memory (MPS) | Gemma 4 — fp16; Gemma 26 — GGUF Q4/Q5 | `bitsandbytes` ishlamaydi, GGUF afzal |
| **NVIDIA RTX 3070 8 GB** (CUDA) | Gemma 4 — 8-bit yoki GGUF Q4; Gemma 26 — **faqat GGUF Q4** | Avtomatik `4bit` / `8bit` |
| CPU (zaxira) | Faqat kichik GGUF | Sekin |

---

## Papka tuzilmasi

```
local_doc_platform/
├── backend/
│   ├── main.py                 # FastAPI
│   ├── config.py               # qurilma, yo'llar, kvantizatsiya
│   ├── database.py             # SQLite tarix
│   ├── pipeline.py             # navbat + OCR/ASR/LLM orkestratsiya
│   └── services/
│       ├── watcher_service.py
│       ├── ocr_parser.py
│       ├── llm_service.py
│       └── seamless_service.py
├── frontend/                   # SPA, CDN yo'q
├── docs/MODELLAR.md            # modellarni ishga tushirish
├── models/                     # barcha offline og'irliklar
├── watched_folders/            # birlamchi monitoring
├── data/                       # documents.db
├── requirements.txt
└── README.md
```

---

## 1. Tizim dasturlari

### macOS (Apple Silicon)

```bash
brew install tesseract tesseract-lang ffmpeg
```

`tesseract-lang` ichida `uzb`, `rus`, `eng` bo‘lishi kerak. Qo‘lda qo‘yish:

```bash
# traineddata fayllarni shu yerga nusxalang:
# local_doc_platform/models/tessdata/uzb.traineddata
# local_doc_platform/models/tessdata/rus.traineddata
# local_doc_platform/models/tessdata/eng.traineddata
```

### Ubuntu / Debian (Linux + NVIDIA)

```bash
sudo apt update
sudo apt install -y tesseract-ocr tesseract-ocr-uzb tesseract-ocr-rus tesseract-ocr-eng ffmpeg
```

NVIDIA driver + CUDA toolkit o‘rnatilgan bo‘lishi shart (`nvidia-smi` ishlasin).

### Windows

1. [Tesseract](https://github.com/UB-Mannheim/tesseract/wiki) — o‘rnatib, `tesseract.exe` PATH da bo‘lsin.
2. [ffmpeg](https://www.gyan.dev/ffmpeg/builds/) — PATH ga qo‘shing.
3. NVIDIA: Game Ready / Studio driver.

> Tessdata ni internetsiz ishlatish: `*.traineddata` ni `models/tessdata/` ga ko‘chiring.

---

## 2. Python muhiti

Python **3.10 – 3.12** (3.13 da ba’zi paketlar hali noqulay).

```bash
cd local_doc_platform
python3 -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows
.venv\Scripts\activate

pip install -U pip wheel
pip install -r requirements.txt
```

### 2.1. LLM Mac da — MLX (torch shart emas)

Apple Silicon da Gemma 4e **mlx-lm** bilan ishlaydi. `pip install mlx mlx-lm` yetarli.

PyTorch faqat **Seamless audio transkripsiya** yoki Linux/CUDA Transformers uchun kerak.

**Ixtiyoriy (ASR / CUDA):**

```bash
pip install torch torchaudio
```

Mac tekshiruv:

```bash
python -c "import torch; print(torch.backends.mps.is_available())"
```

**Linux / Windows + CUDA 12.x (RTX 3070):**

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

Tekshiruv:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

4/8-bit kvantizatsiya (faqat CUDA):

```bash
pip install bitsandbytes
```

**CPU-only** (sekin):

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

### 2.2. llama-cpp-python (GGUF, tavsiya)

RTX 3070 8 GB da Gemma 26 ni ishlatishning amalda yagona yo‘li — GGUF.

Python **3.10–3.12** va **Xcode Command Line Tools** kerak (manbadan yig‘ish).
Python 3.14 da tayyor g‘ildirak yo‘q — `pip` Xcode siz yiqiladi.

**Mac (Metal / MPS), Python 3.10–3.12 + Xcode:**

```bash
CMAKE_ARGS="-DGGML_METAL=on" pip install llama-cpp-python --force-reinstall --no-cache-dir
```

**Mac, Xcode yo‘q yoki Python 3.14** — `llama-cli` binary (pip shart emas):

1. [llama.cpp Releases](https://github.com/ggml-org/llama.cpp/releases) dan `llama-b*-bin-macos-arm64.tar.gz` ni yuklang.
2. Ichidagi `llama-cli` ni shu yerga qo‘ying: `models/llama.cpp/llama-cli`
3. Serverni qayta ishga tushiring. GGUF to‘liq (~4.8 GB) bo‘lgach, **Qayta** bosing.

**Linux + CUDA:**

```bash
CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python --force-reinstall --no-cache-dir
```

**Windows + CUDA:** Visual Studio Build Tools kerak, yoki oldindan yig‘ilgan g‘ildirak.

**CPU:**

```bash
pip install llama-cpp-python
```

---

## 3. Modellarni offline joylashtirish

Modellarni **interneti bor** kompyuterda yuklab oling, keyin USB / lokal tarmoq orqali `models/` ga ko‘chiring. Ishchi mashina tarmoqsiz qolishi mumkin.

### 3.1. Gemma 4 va Gemma 26

UI dagi nomlar:

| UI | Disk papkasi / fayl | Haqiqiy og‘irlik (tavsiya) |
|---|---|---|
| Gemma 4 | `models/gemma-4/` yoki `*gemma*4*.gguf` | Gemma 3 4B Instruct |
| Gemma 26 | `models/gemma-26/` yoki `*gemma*26*.gguf` / `*gemma*27*.gguf` | Gemma 3 27B Instruct |

**GGUF (Mac 48 GB yoki RTX 3070 uchun eng qulay):**

Internetli mashinada (misol, `huggingface-cli`):

```bash
# Misol nomlar — o'zingizdagi GGUF fayl nomiga qarab o'zgartiring
huggingface-cli download <repo> <file>.gguf --local-dir ./gemma-gguf
```

Keyin nusxa:

```text
local_doc_platform/models/gemma-4-Q4_K_M.gguf
local_doc_platform/models/gemma-26-Q4_K_M.gguf
```

RTX 3070: **Q4_K_M** yoki **Q3_K_M**.  
Mac 48 GB: Gemma 4 uchun Q5/Q6 yoki Transformers fp16; Gemma 26 uchun Q4/Q5.

**Transformers (safetensors) papkasi:**

```text
models/gemma-4/config.json
models/gemma-4/tokenizer.json
models/gemma-4/*.safetensors

models/gemma-26/config.json
...
```

Gemma og‘irliklari Google litsenziyasiga bo‘ysunadi — Hugging Face da qabul qiling, keyin **offline** ishlating.

### 3.2. SeamlessM4T v2 (ASR)

Manba: `facebook/seamless-m4t-v2-large`

```text
models/ASR modellar/SeamlessM4T-v2/config.json
models/ASR modellar/SeamlessM4T-v2/  + processor / og'irlik fayllari
```

Transkripsiya ikki yo‘ldan biri bilan ketadi (Sozlamalar → Transkripsiya):

- **Shu kompyuter:** manzil `http://127.0.0.1:8006` — Seamless workeri fayl kelganda
  ko‘tariladi, ishdan keyin videokartani bo‘shatadi.
- **Tashqi API:** manzil sifatida API URL ini yozing. API bo‘sh yoki yaroqsiz matn
  qaytarsa, quvur avtomatik lokal Seamless ga o‘tadi.

GigaAM loyihadan chiqarilgan — u faqat tashqi Transkripsiya API orqali ishlatiladi
(`backend/workers/gigaam_app.py` qo‘lda sinov uchun qoldirilgan, avtomatik ko‘tarilmaydi).

### 3.3. NLLB-200 (tarjima)

Manba: `facebook/nllb-200-distilled-1.3B`

```text
models/tarjima_model/config.json
models/tarjima_model/  + tokenizer / og'irlik fayllari
```

Yuklash (interneti bor mashinada):

```bash
.venv/bin/python -u scripts/download_models.py nllb
```

Tarjima doim **NLLB mikroserveri** (port 8003) orqali o‘zbek lotiniga (`uzn_Latn`) ketadi. Gemma faqat xulosa va chat uchun.

### 3.4. EasyOCR (rasm, Tesseract bo‘lmasa)

EasyOCR birinchi marta internetdan model oladi. Buni **oldindan** qiling, keyin papkani ko‘chiring:

```text
models/easyocr/
```

Kodda `download_enabled=False` — ish vaqtida tarmoqqa chiqilmaydi.

---

## 4. Ishga tushirish

Modelllar **alohida mikroserverda** doimiy ishlaydi (qayta yuklanmaydi):

| Servis | Port | Vazifa |
|---|---|---|
| UI + pipeline | 8000 | OCR, navbat, RAG, chat |
| Gemma | 8001 | xulosa, RAG javob |
| NLLB | 8003 | o‘zbekcha tarjima |
| Surya | 8004 | rasm / PDF OCR |
| Seamless | 8006 | audio transkripsiya |
| Ovoz (TTS) | 8007 | xulosani ovozli o‘qish |
| Qidiruv (embedding) | 8008 | RAG semantik qidiruvi (faqat CPU) |

```bash
./start.sh
# yoki:
./scripts/start_workers.sh
.venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Brauzer: [http://127.0.0.1:8000](http://127.0.0.1:8000)

Yuqori panelda **Gemma / Seamless / NLLB** nuqtalari jonli holatni ko‘rsatadi (yashil = ishlayapti). Batafsil: [docs/MODELLAR.md](docs/MODELLAR.md)

```bash
./scripts/check_models.sh
curl -sS http://127.0.0.1:8000/api/models/health
```

Workerlarsiz (hammasi bitta jarayonda): `DOC_USE_MODEL_SERVERS=0`

Tarmoqdan (faqat lokal LAN, tashqi API emas):

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

`config.py` importida `HF_HUB_OFFLINE` allaqachon o‘rnatiladi. Qo‘lda export qilish — qo‘shimcha kafolat.

---

## 5. Foydalanish

1. Yuqori paneldan **Gemma 4** yoki **Gemma 26** ni tanlang (diskda bo‘lgani yashil/oddiy, yo‘qligi `(diskda yo‘q)`).
2. Audio uchun **ASR tili**ni tanlang (o‘zbek, rus, ingliz, avtomatik…).
3. **Papkalar** → to‘liq yo‘lni yozing (`/Users/…/Docs` yoki `D:\Hujjatlar`) → **Qo‘shish**.
4. Fayl tushishi bilan karta pastda paydo bo‘ladi:
   - **Chap:** fayl nomi, format, ajratilgan asl matn
   - **O‘ng:** xulosa, o‘zbekcha tarjima, (audio bo‘lsa) transkripsiya
5. Ro‘yxat pastga qarab o‘sadi; pastga scroll — keyingi sahifa (infinite scroll).
6. **Skanerlash** — mavjud fayllarni qayta aylanadi.
7. **Qayta** — bitta kartani qayta navbatga qo‘yadi.

Birlamchi papka: `watched_folders/`.

### Xulosani tinglash (TTS)

Xulosa buklamasining sarlavhasida **Tinglash** tugmasi bor. Bosilganda matn
`8007` portidagi ovoz workeriga boradi, WAV qaytadi va karta ichida pleyer ochiladi.

- Model — o‘sha `SeamlessM4T v2` checkpointi, faqat `t2u + vocoder` qismi
  (`SeamlessM4Tv2ForTextToSpeech`, 1.67B). Transkripsiya workeri (8006) bilan
  bir xil og‘irliklarni o‘qiydi, alohida yuklab olish shart emas.
- Ovoz doim **o‘zbekcha** (`uzn`), chunki quvur xulosani har doim o‘zbek lotiniga
  o‘giradi. Vocoder 36 tilni biladi, lekin ular orasida **tojik, qozoq va qirg‘iz yo‘q**.
- Raqamlar sintezdan oldin so‘zga aylantiriladi (`2026-yil` → «ikki ming yigirma olti yil»),
  markdown belgilari olib tashlanadi.
- Tayyor WAV `data/tts/` da keshlanadi — o‘sha xulosani qayta tinglash bir zumda.
- Worker birinchi so‘rovda o‘zi ko‘tariladi; qo‘lda: `./scripts/start_workers.sh --all`.

Ovozni **boshqa kompyuterda** yoki alohida konteynerda ishlatish:

```bash
# Ovoz mashinasida
DOC_TTS_DEVICE=cuda .venv/bin/python -m uvicorn backend.workers.tts_app:app \
  --host 0.0.0.0 --port 8007

# Asosiy mashinada
export DOC_TTS_URL=http://192.168.1.50:8007
```

`DOC_TTS_URL` berilgan bo‘lsa, Docker entrypoint mahalliy ovoz workerini ko‘tarmaydi.
Umumiy fayl tizimi kerak emas: worker javob sifatida WAV baytlarini qaytaradi.

8 GB videokartada Seamless STT allaqachon ~3 GB egallagan bo‘ladi, ovoz uchun yana
~3.3 GB kerak. Sig‘masa `DOC_TTS_DEVICE=cpu` qo‘ying — CPU da ham real vaqtdan tez ishlaydi.

### RAG qidiruvi: kalit so‘z + ma’no (gibrid)

Chat savoli ikki yo‘l bilan qidiriladi va natijalar **RRF** (Reciprocal Rank
Fusion) bilan birlashtiriladi:

1. **SQLite FTS5 / bm25** — aniq nom, sana, raqam va atamalarda kuchli.
2. **Embedding (`multilingual-e5-base`)** — so‘z shakli o‘zgarganda
   (`mablag‘lar` ↔ `mablag‘`), sinonimda va savol boshqa tilda berilganda topadi.

Vektorlar SQLite ichidagi `rag_vectors` jadvalida `float32` BLOB sifatida
saqlanadi (768 o‘lcham = 3072 bayt) va yozishdan oldin normallashtiriladi,
shuning uchun o‘xshashlik oddiy skalyar ko‘paytmaga aylanadi. Qidiruv numpy
bilan to‘g‘ridan-to‘g‘ri hisoblanadi — `sqlite-vec` kabi kengaytma **kerak
emas**: 100 ming bo‘lakda ham bitta matritsa ko‘paytmasi ~50 ms oladi.

- Model **ataylab faqat CPU** da (`DOC_EMBED_DEVICE=cpu`): 8 GB kartada
  Gemma/Seamless/Surya joy talashadi, embedding esa qisqa va kechikishga
  chidamli yuk. Worker ~1.4 GB RAM oladi, model 3–4 soniyada yuklanadi.
- Vektorlar **«Bazaga yozish»** bosilganda hosil bo‘ladi. Ilgari yozilgan
  hujjatlar uchun: `curl -X POST http://127.0.0.1:8000/api/rag/embed`
  (bir chaqiruvda 256 tagacha bo‘lak, `done: true` chiqquncha takrorlang).
- Worker o‘chiq yoki model yuklanmagan bo‘lsa qidiruv **eski FTS5 yo‘lida
  davom etadi** — chat to‘xtamaydi. Muvaffaqiyatsiz urinishdan keyin worker
  orqa fonda ko‘tariladi va 45 soniyadan so‘ng semantik qidiruv qaytadi.

Qidiruvni boshqa kompyuterga chiqarish (TTS bilan bir xil):

```bash
# Qidiruv mashinasida
.venv/bin/python -m uvicorn backend.workers.embed_app:app --host 0.0.0.0 --port 8008
# Asosiy mashinada
export DOC_EMBED_URL=http://192.168.1.50:8008
```

---

## 6. Xotira va OOM

- Matn **~5000 belgi**lik bo‘laklarda xulosalanadi / tarjima qilinadi.
- Audio **25 soniya**lik bo‘laklarda yoziladi.
- Bir vaqtda **bitta fayl** ishlanadi.
- Audio tugagach ASR xotiradan tushiriladi, keyin LLM yuklanadi (8 GB VRAM uchun muhim).
- Model almashtirilsa, avvalgisi `unload` qilinadi.
- CUDA VRAM ≤ 10 GB: katta model uchun avtomatik **4-bit**.

Agar baribir OOM bo‘lsa:

1. UI da Gemma 4 ni tanlang.
2. GGUF Q3/Q4 ishlating (Transformers emas).
3. Boshqa brauzer tablaridagi GPU ishini yoping.
4. `data/documents.db` ni o‘chirmang — faqat jarayonni qayta ishga tushiring.

---

## 7. Qo‘llab-quvvatlanadigan fayllar

| Tur | Kengaytma |
|---|---|
| Hujjat | `.pdf` `.docx` `.txt` `.md` `.rtf` |
| Rasm | `.png` `.jpg` `.jpeg` `.webp` `.tif` `.bmp` |
| Audio | `.wav` `.mp3` `.ogg` `.flac` `.m4a` `.aac` |
| Video | `.mp4` `.mkv` `.mov` `.webm` (ffmpeg kerak) |

Skaner-PDF: sahifa rasmi + Tesseract / EasyOCR.

---

## 8. API (lokal)

| Usul | Yo‘l | Vazifa |
|---|---|---|
| GET | `/` | SPA |
| GET | `/api/status` | qurilma, navbat, modellar |
| GET | `/api/models/health` | Gemma / Seamless / NLLB jonli holat |
| GET/PUT | `/api/settings` | `llm_model`, `asr_language`, `quantization` |
| GET/POST | `/api/folders` | papkalar |
| DELETE | `/api/folders/{id}` | papkani kuzatuvdan olish |
| POST | `/api/scan` | qayta skaner |
| GET | `/api/documents?offset=&limit=` | sahifa |
| POST | `/api/documents/{id}/reprocess` | qayta ishlash |
| GET | `/api/documents/{id}/speak` | xulosa ovozi (WAV, keshlanadi) |
| WS | `/ws` | real-time kartalar |

`quantization` qiymatlari: `auto` | `none` | `8bit` | `4bit`.

---

## 9. Muammolarni bartaraf etish

**UI ochiladi, lekin kartada “modeli topilmadi”**  
`models/` ichida GGUF yoki `config.json` yo‘q. Nomlar `config.py` dagi glob lar bilan mos kelishini tekshiring.

**MPS ishlamayapti**  
`torch.backends.mps.is_available()` → `False`. Rasmiy macOS torch o‘rnating, Rosetta terminalidan qoching (arm64).

**CUDA ko‘rinmayapti**  
Noto‘g‘ri torch (CPU wheel) o‘rnatilgan. `pip show torch` → `cu124` bo‘lishi kerak. `nvidia-smi` ishlasin.

**Tesseract xatosi**  
`tesseract --list-langs`. `uzb` yo‘q bo‘lsa, `eng` bilan uriniladi. `TESSDATA_PREFIX` ni `models/tessdata` ga qo‘ying.

**EasyOCR “download” xatosi**  
Offline rejimda model yo‘q. `models/easyocr/` ni internetli mashinadan to‘ldiring.

**ffmpeg yo‘q**  
`.mp3` / video o‘qilmaydi. WAV bering yoki ffmpeg o‘rnating.

**Port band**  
`--port 8001`.

---

## 10. Xavfsizlik

Ilova lokal tarmoqda ishlaydi, autentifikatsiya yo‘q. `--host 0.0.0.0` ni faqat ishonchli LAN da ishlating. Hech qanday kalit yoki cloud token talab qilinmaydi.
