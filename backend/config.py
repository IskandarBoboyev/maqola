"""
Loyiha konfiguratsiyasi.

Vazifalar:
    - Ishga tushishda tashqi tarmoqni o'chirish (Hugging Face offline).
    - Qurilmani avtomatik aniqlash: CUDA -> MPS -> CPU.
    - Model, kesh va kuzatiladigan papkalar yo'llarini belgilash.
    - Xotira yetishmovchiligini oldini olish uchun kvantizatsiya va chunk o'lchamlarini tanlash.
"""

from __future__ import annotations

import os
import platform
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

# ---------------------------------------------------------------------------
# 100% OFFLINE: har qanday HF / tashqi so'rovni bloklash
# Bu o'zgaruvchilar boshqa kutubxonalar import qilinishidan OLDIN o'rnatiladi.
# ---------------------------------------------------------------------------
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_EXPERIMENTAL_WARNING", "1")
# Bitsandbytes va boshqa paketlar internetga chiqmasin
os.environ.setdefault("BITSANDBYTES_NOWELCOME", "1")

# Loyiha ildiz papkasi: local_doc_platform/
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path) -> None:
    """Oddiy .env o‘qish (python-dotenv shart emas). Mavjud env ustunlik qiladi."""
    try:
        if not path.is_file():
            return
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key = key.strip()
            if not key or key in os.environ:
                continue
            val = val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
                val = val[1:-1]
            os.environ[key] = val
    except OSError:
        pass


_load_dotenv(PROJECT_ROOT / ".env")

BACKEND_DIR: Path = PROJECT_ROOT / "backend"
FRONTEND_DIR: Path = PROJECT_ROOT / "frontend"
MODELS_DIR: Path = PROJECT_ROOT / "models"
LLM_MODELS_DIR: Path = MODELS_DIR / "LLM modellar"
ASR_MODELS_DIR: Path = MODELS_DIR / "ASR modellar"
TRANSLATION_MODELS_DIR: Path = MODELS_DIR / "tarjima_model"
WATCHED_DIR: Path = PROJECT_ROOT / "watched_folders"
DATA_DIR: Path = PROJECT_ROOT / "data"


def store_watch_path(path: str | Path) -> str:
    """Kuzatuv yo'lini saqlash: loyiha ichida bo'lsa nisbiy (boshqa serverga ko'chirish uchun)."""
    target = Path(path).expanduser()
    try:
        target = target.resolve()
    except OSError:
        target = target.absolute()
    try:
        return str(target.relative_to(PROJECT_ROOT.resolve()))
    except ValueError:
        return str(target)


def resolve_watch_path(raw: str | Path) -> Path:
    """Bazadagi yo'lni joriy mashinadagi haqiqiy Path ga aylantiradi.

    Loyiha boshqa papka/serverga ko'chirilganda eski absolyut yo'llarni
    PROJECT_ROOT ostidan qayta topishga urinadi.
    """
    text = str(raw or "").strip()
    if not text:
        raise ValueError("Bo'sh yo'l")
    path = Path(text).expanduser()
    if not path.is_absolute():
        return (PROJECT_ROOT / path).resolve()
    try:
        if path.exists():
            return path.resolve()
    except OSError:
        pass
    parts = path.parts
    start = 1 if path.is_absolute() else 0
    for index in range(start, len(parts)):
        candidate = PROJECT_ROOT.joinpath(*parts[index:])
        try:
            if candidate.exists():
                return candidate.resolve()
        except OSError:
            continue
    try:
        return path.resolve()
    except OSError:
        return path

# Hugging Face mahalliy keshi — faqat diskdan o'qiladi
HF_CACHE_DIR: Path = MODELS_DIR / "hf_cache"
os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
os.environ.setdefault("TRANSFORMERS_CACHE", str(HF_CACHE_DIR / "transformers"))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(HF_CACHE_DIR / "hub"))

# SQLite bazasi
DATABASE_PATH: Path = DATA_DIR / "documents.db"

# Tesseract til paketlari (offline)
TESSDATA_DIR: Path = MODELS_DIR / "tessdata"
if TESSDATA_DIR.exists():
    os.environ.setdefault("TESSDATA_PREFIX", str(TESSDATA_DIR))

# EasyOCR modellari (offline, download o'chiq)
EASYOCR_DIR: Path = MODELS_DIR / "easyocr"
# Surya OCR og'irliklari
OCR_DIR: Path = MODELS_DIR / "OCR"
os.environ.setdefault("MODEL_CACHE_DIR", str(OCR_DIR))

DeviceType = Literal["cuda", "mps", "cpu"]
QuantType = Literal["none", "8bit", "4bit"]


def _try_import_torch():
    """Torch mavjud bo'lsa import qiladi, aks holda None qaytaradi."""
    try:
        import torch  # noqa: WPS433

        return torch
    except Exception:
        return None


def detect_device() -> DeviceType:
    """
    Mavjud tezlatgichni avtomatik aniqlaydi.

    Tartib (ustuvorlik):
        1. NVIDIA CUDA (Linux / Windows, masalan RTX 3070)
        2. Apple Silicon MPS (M1/M2/M3/M4, Unified Memory)
        3. CPU (zaxira variant)

    Returns:
        "cuda" | "mps" | "cpu"
    """
    torch = _try_import_torch()
    if torch is None:
        return "cpu"

    if torch.cuda.is_available():
        try:
            # Drayver buzilgan yoki Error 304 bo'lsa is_available True qaytarishi mumkin.
            torch.zeros(1, device="cuda")
            return "cuda"
        except Exception:
            pass

    # Apple Silicon: MPS backend
    mps_ok = getattr(torch.backends, "mps", None)
    if mps_ok is not None and torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return "mps"

    return "cpu"


def detect_memory_bytes() -> int:
    """
    Qurilma uchun taxminiy mavjud xotira (baytlarda).

    - CUDA: GPU VRAM
    - MPS: tizim Unified Memory (psutil orqali)
    - CPU: tizim RAM
    """
    torch = _try_import_torch()
    device = detect_device()

    if device == "cuda" and torch is not None:
        try:
            props = torch.cuda.get_device_properties(0)
            return int(props.total_memory)
        except Exception:
            return 8 * 1024**3  # RTX 3070 ga yaqin default

    try:
        import psutil  # noqa: WPS433

        return int(psutil.virtual_memory().total)
    except Exception:
        # Apple Silicon 48GB yoki oddiy PC uchun xavfsiz default
        if platform.system() == "Darwin":
            return 48 * 1024**3
        return 16 * 1024**3


def recommend_quantization(device: DeviceType | None = None, model_key: str = "gemma-4") -> QuantType:
    """
    Qurilma va model o'lchamiga qarab kvantizatsiya darajasini tavsiya qiladi.

    Qoidalar:
        - CUDA + VRAM <= 10GB (RTX 3070 8GB): katta model uchun 4-bit, kichik uchun 8-bit.
        - CUDA + VRAM ko'proq: 8-bit yoki kvantizatsiyasiz.
        - MPS: bitsandbytes ishlamaydi — fp16 (none). Katta model GGUF orqali yuklanadi.
        - CPU: 8-bit yoki GGUF (servis qatlamida hal qilinadi).

    Args:
        device: Qo'lda berilgan qurilma. None bo'lsa avtomatik aniqlanadi.
        model_key: "gemma-4".

    Returns:
        "none" | "8bit" | "4bit"
    """
    device = device or detect_device()
    mem = detect_memory_bytes()
    is_large = False

    if device == "cuda":
        vram_gb = mem / (1024**3)
        if vram_gb <= 10:
            return "4bit" if is_large else "8bit"
        if vram_gb <= 20 and is_large:
            return "8bit"
        return "none"

    if device == "mps":
        # MPS da bitsandbytes yo'q. Katta modelni GGUF bilan ishlatish tavsiya etiladi.
        return "none"

    # CPU
    return "8bit" if is_large else "none"


def empty_accelerator_cache() -> None:
    """
    GPU / MPS keshini tozalaydi. OOM xavfini kamaytirish uchun
    modelni almashtirish yoki katta fayldan keyin chaqiriladi.
    """
    torch = _try_import_torch()
    if torch is None:
        return

    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass

    try:
        if hasattr(torch, "mps") and detect_device() == "mps":
            torch.mps.empty_cache()
    except Exception:
        pass


@dataclass
class ModelSpec:
    """Bitta LLM modelining lokal joylashuvi va ko'rinadigan nomi."""

    key: str
    label: str
    transformers_dir: Path
    gguf_globs: list[str] = field(default_factory=list)


# Gemma 4e — models/LLM modellar/
LLM_MODELS: dict[str, ModelSpec] = {
    "gemma-4": ModelSpec(
        key="gemma-4",
        label="Gemma 4e",
        transformers_dir=LLM_MODELS_DIR / "Gemma 4e",
        gguf_globs=[
            "gemma-4-E4B*.gguf",
            "*gemma*E4B*.gguf",
            "gemma-4e*.gguf",
            "gemma4/*.gguf",
            "gemma-4/*.gguf",
        ],
    ),
}

# ASR: ai-sage/GigaAM-Multilingual — models/ASR modellar/
GIGAAM_DIR: Path = ASR_MODELS_DIR / "GigaAM-Multilingual"
SEAMLESS_DIR: Path = ASR_MODELS_DIR / "SeamlessM4T-v2"
# Audio shovqin tozalash (ASR oldidan) — DeepFilterNet3 (eski / zaxira)
DEEPFILTERNET_DIR: Path = Path(
    os.environ.get("DOC_DEEPFILTERNET_DIR") or (ASR_MODELS_DIR / "DeepFilterNet3")
)
# Generativ nutq tiklash — Resemble-Enhance (DeepFilterNet o‘rniga)
# Air-gapped Ubuntu: /mnt/models/resemble_enhance (DOC_RESEMBLE_ENHANCE_DIR)
RESEMBLE_ENHANCE_DIR: Path = Path(
    os.environ.get("DOC_RESEMBLE_ENHANCE_DIR")
    or (
        Path("/mnt/models/resemble_enhance")
        if Path("/mnt/models/resemble_enhance").is_dir()
        else (ASR_MODELS_DIR / "resemble_enhance")
    )
)
# Silero VAD (offline) — sukut/dropout kesish
SILERO_VAD_DIR: Path = Path(
    os.environ.get("DOC_SILERO_VAD_DIR")
    or (
        Path("/mnt/models/silero_vad")
        if Path("/mnt/models/silero_vad").is_dir()
        else (ASR_MODELS_DIR / "silero_vad")
    )
)
# Faster-Whisper — prefer large-v3 / Tajik CT2 over medium
_WHISPER_ENV = (os.environ.get("DOC_WHISPER_MODEL_DIR") or "").strip()
WHISPER_TAJIK_MODEL_DIR: Path = Path(
    os.environ.get("DOC_WHISPER_TAJIK_MODEL_DIR")
    or (
        Path("/mnt/models/whisper-tg-ct2")
        if Path("/mnt/models/whisper-tg-ct2").is_dir()
        else (ASR_MODELS_DIR / "whisper-tg-ct2")
    )
)
WHISPER_LARGE_V3_DIR: Path = Path(
    os.environ.get("DOC_WHISPER_LARGE_V3_DIR")
    or (
        Path("/mnt/models/faster-whisper-large-v3")
        if Path("/mnt/models/faster-whisper-large-v3").is_dir()
        else (ASR_MODELS_DIR / "faster-whisper-large-v3")
    )
)
_WHISPER_FALLBACK = (
    Path("/mnt/models/faster-whisper")
    if Path("/mnt/models/faster-whisper").is_dir()
    else (ASR_MODELS_DIR / "faster-whisper")
)
WHISPER_MODEL_DIR: Path = Path(_WHISPER_ENV) if _WHISPER_ENV else _WHISPER_FALLBACK

# MMS-1b-all (CTC, non-hallucinating) + optional fine-tuned Tajik Wav2Vec2
MMS_1B_ALL_DIR: Path = Path(
    os.environ.get("DOC_MMS_1B_ALL_DIR")
    or (
        Path("/mnt/models/mms-1b-all")
        if Path("/mnt/models/mms-1b-all").is_dir()
        else (ASR_MODELS_DIR / "mms-1b-all")
    )
)
ASR_TG_DIR: Path = Path(
    os.environ.get("DOC_ASR_TG_DIR")
    or (
        Path("/mnt/models/asr-tg")
        if Path("/mnt/models/asr-tg").is_dir()
        else (ASR_MODELS_DIR / "asr-tg")
    )
)
# Dual-GPU pin (RTX A5000 ×2): enhance=cuda:0, whisper=cuda:1
RESEMBLE_DEVICE: str = os.environ.get("DOC_RESEMBLE_DEVICE", "cuda:0").strip() or "cuda:0"
WHISPER_DEVICE: str = os.environ.get("DOC_WHISPER_DEVICE", "cuda:1").strip() or "cuda:1"
WHISPER_COMPUTE_TYPE: str = os.environ.get("DOC_WHISPER_COMPUTE_TYPE", "float16").strip() or "float16"
# Studio STT ensemble: CTC fallback + Gemma phonetic auditor (tg radio)
_STUDIO_CTC = (os.environ.get("DOC_STUDIO_CTC_FALLBACK") or "1").strip().lower()
STUDIO_CTC_FALLBACK: bool = _STUDIO_CTC in {"1", "true", "yes", "on"}
_STUDIO_GEMMA = (os.environ.get("DOC_STUDIO_GEMMA_AUDITOR") or "1").strip().lower()
STUDIO_GEMMA_AUDITOR: bool = _STUDIO_GEMMA in {"1", "true", "yes", "on"}
# SSB bandwidth extension — FAQAT playback uchun; ASR inputga default OFF
# (3.4–7.6 kHz sun'iy harmonic Whisper da soxta sibilant yaratadi)
_SSB_EXT = (os.environ.get("DOC_SSB_BANDWIDTH_EXTEND") or "0").strip().lower()
SSB_BANDWIDTH_EXTEND: bool = _SSB_EXT in {"1", "true", "yes", "on"}
# Resemble rejimi (tojik HF radio — fonetikani saqlash):
#   denoise — sof denoise() (default; generative hallucinatsiya yo‘q)
#   light   — ixtiyoriy yengil enhance() (faqat USE_LIGHT_ENHANCER=1)
#   enhance — og‘ir generative (tavsiya etilMAYDI — ingliz fonemalari)
RESEMBLE_MODE: str = (os.environ.get("DOC_RESEMBLE_MODE") or "denoise").strip().lower() or "denoise"
# Og‘ir enhance() o‘rniga sof denoise; True bo‘lsa lambd=0.15 / tau=0.5 / nfe=32
_RESEMBLE_LIGHT_RAW = (os.environ.get("DOC_RESEMBLE_USE_LIGHT_ENHANCER") or "0").strip().lower()
RESEMBLE_USE_LIGHT_ENHANCER: bool = _RESEMBLE_LIGHT_RAW in {"1", "true", "yes", "on"}
try:
    RESEMBLE_NFE: int = int(os.environ.get("DOC_RESEMBLE_NFE", "32") or "32")
except ValueError:
    RESEMBLE_NFE = 32
RESEMBLE_SOLVER: str = (os.environ.get("DOC_RESEMBLE_SOLVER") or "rk4").strip() or "rk4"
try:
    # Light enhancer uchun past lambd — formantlar ~85% saqlanadi
    RESEMBLE_LAMBD: float = float(os.environ.get("DOC_RESEMBLE_LAMBD", "0.15") or "0.15")
except ValueError:
    RESEMBLE_LAMBD = 0.15
try:
    RESEMBLE_TAU: float = float(os.environ.get("DOC_RESEMBLE_TAU", "0.5") or "0.5")
except ValueError:
    RESEMBLE_TAU = 0.5
try:
    RESEMBLE_WET: float = float(os.environ.get("DOC_RESEMBLE_WET", "0.15") or "0.15")
except ValueError:
    RESEMBLE_WET = 0.15
# VAD: shu qiymatdan uzun sukutlar kesiladi (ms)
VAD_MIN_SILENCE_MS: int = int(os.environ.get("DOC_VAD_MIN_SILENCE_MS", "300") or "300")
# Segment atrofidagi pad (ms) — undoshlar kesilmasin
VAD_SPEECH_PAD_MS: int = int(os.environ.get("DOC_VAD_SPEECH_PAD_MS", "100") or "100")
# Har bo‘lakka fade-in/out (ms) — click/pop yo‘q
VAD_FADE_MS: int = int(os.environ.get("DOC_VAD_FADE_MS", "20") or "20")
# Bo‘laklar orasiga sof sukut (ms) — Whisper so‘z birlashmasin
VAD_GAP_MS: int = int(os.environ.get("DOC_VAD_GAP_MS", "200") or "200")
# HF radio bandpass (Hz) — tojik frikativlar ("sh","ch","s","z") + fundamental
RADIO_BANDPASS_LOW_HZ: float = float(os.environ.get("DOC_RADIO_BANDPASS_LOW_HZ", "120") or "120")
RADIO_BANDPASS_HIGH_HZ: float = float(os.environ.get("DOC_RADIO_BANDPASS_HIGH_HZ", "3800") or "3800")
RADIO_BANDPASS_ORDER: int = int(os.environ.get("DOC_RADIO_BANDPASS_ORDER", "2") or "2")
# Yakuniy normalizatsiya (02_denoised + 03_vad / Whisper oldidan)
TARGET_LUFS: float = float(os.environ.get("DOC_TARGET_LUFS", "-16.0") or "-16.0")
TARGET_PEAK_DBFS: float = float(os.environ.get("DOC_TARGET_PEAK_DBFS", "-1.0") or "-1.0")
# TTS ham shu checkpointdan foydalanadi (t2u + vocoder qismlari).
# Alohida mashinada boshqa papkaga qo'yilsa — DOC_TTS_MODEL_DIR.
TTS_DIR: Path = Path(os.environ.get("DOC_TTS_MODEL_DIR") or SEAMLESS_DIR)
NLLB_DIR: Path = TRANSLATION_MODELS_DIR
TRANSLATEGEMMA_DIR: Path = TRANSLATION_MODELS_DIR / "TranslateGemma"


@dataclass
class AsrSpec:
    """Bitta ASR modelining lokal joylashuvi va ko'rinadigan nomi."""

    key: str
    label: str
    search_dirs: list[Path] = field(default_factory=list)
    hub_glob: str = ""
    backend: str = "ctc"
    min_weight: int = 0


# Lokal ASR: Seamless (default) yoki Faster-Whisper + VAD/Resemble pipeline.
ASR_MODELS: dict[str, AsrSpec] = {
    "seamless-m4t-v2": AsrSpec(
        key="seamless-m4t-v2",
        label="SeamlessM4T v2",
        search_dirs=[SEAMLESS_DIR],
        hub_glob="models--facebook--seamless-m4t-v2-large/snapshots/*/config.json",
        backend="seq2seq",
        min_weight=4_000_000_000,
    ),
    "faster-whisper": AsrSpec(
        key="faster-whisper",
        label="Faster-Whisper large-v3 / Tajik CT2",
        search_dirs=[WHISPER_TAJIK_MODEL_DIR, WHISPER_LARGE_V3_DIR, WHISPER_MODEL_DIR],
        hub_glob="",
        backend="whisper",
        min_weight=50_000_000,
    ),
    "mms-1b-all": AsrSpec(
        key="mms-1b-all",
        label="MMS-1B-all CTC (tgk)",
        search_dirs=[MMS_1B_ALL_DIR, ASR_TG_DIR],
        hub_glob="",
        backend="ctc",
        min_weight=50_000_000,
    ),
}


# Surya 0.16 S3 checkpointlari (models.datalab.to)
SURYA_DET_CHECKPOINT: str = "text_detection/2025_05_07"
SURYA_REC_CHECKPOINT: str = "text_recognition/2025_08_29"

OCR_MODELS: dict[str, dict[str, str]] = {
    "surya": {"key": "surya", "label": "Surya OCR"},
    "gemma": {"key": "gemma", "label": "Gemma"},
}


@dataclass
class TranslationSpec:
    """Bitta tarjima modelining lokal joylashuvi."""

    key: str
    label: str
    backend: str = "nllb"
    min_weight: int = 1_000_000_000
    search_dirs: list[Path] = field(default_factory=list)


TRANSLATION_MODELS: dict[str, TranslationSpec] = {
    "nllb-200": TranslationSpec(
        key="nllb-200",
        label="NLLB-200 1.3B",
        backend="nllb",
        search_dirs=[NLLB_DIR],
    ),
    "translategemma": TranslationSpec(
        key="translategemma",
        label="TranslateGemma 4B",
        backend="gguf",
        min_weight=400_000_000,
        search_dirs=[TRANSLATEGEMMA_DIR],
    ),
}

TRANSLATEGEMMA_GGUF_GLOBS: list[str] = [
    "translategemma*.gguf",
    "*translategemma*.gguf",
    "TranslateGemma/*.gguf",
]

COUNTRIES: list[dict[str, str]] = [
    {"key": "kz", "label": "Qozogʻiston"},
    {"key": "uz", "label": "Oʻzbekiston"},
    {"key": "tj", "label": "Tojikiston"},
    {"key": "kg", "label": "Qirgʻiziston"},
    {"key": "af", "label": "Afgʻoniston"},
    {"key": "tm", "label": "Turkmaniston"},
]
COUNTRY_KEYS: set[str] = {c["key"] for c in COUNTRIES}

# Studio / Faster-Whisper tillari (ISO 639-1). Auto → ALLOWED_LANGS ichida detect.
ASR_LANGUAGES: dict[str, str] = {
    "auto": "Avto (Auto-detect)",
    "tg": "Tojik tili",
    "kk": "Qozoq tili",
    "ky": "Qirg'iz tili",
    "tk": "Turkman tili",
    "uz": "O'zbek tili",
    "ru": "Rus tili",
    "en": "Ingliz tili",
}

# SeamlessM4T tgt_lang (ISO 639-3). auto + davlat: mintaqaviy til.
SEAMLESS_LANG: dict[str, str] = {
    "uz": "uzn",
    "ru": "rus",
    "en": "eng",
    "kk": "kaz",
    "ky": "kir",
    "tg": "tgk",
    "tk": "tur",  # Seamless turkman bilmaydi — tur yaqin proxy
    "tr": "tur",
    "ar": "arb",
    "zh": "cmn",
    "de": "deu",
    "fr": "fra",
    "es": "spa",
}
SEAMLESS_COUNTRY_LANG: dict[str, str] = {
    "kz": "kaz",
    "uz": "uzn",
    "tj": "tgk",
    "kg": "kir",
    "af": "pes",
    # Seamless turkman tilini bilmaydi — eng yaqin qardosh til
    "tm": "tur",
}


def resolve_seamless_tgt_lang(language: str = "auto", country: str = "") -> str:
    """ASR tili yoki davlatdan Seamless tgt_lang.

    Explicit `tg` → `tgk` (tojik kirill). Auto default: country yoki tgk
    (uzn emas — radio tojikni o‘zbek deb yozmaslik).
    """
    lang = (language or "auto").strip().lower()
    if lang and lang not in {"auto", ""}:
        if lang in SEAMLESS_LANG:
            return SEAMLESS_LANG[lang]
        # ISO-639-3 already (tgk/uzn/…)
        if len(lang) == 3:
            return lang
        # Common aliases
        if lang in {"tj", "tajik", "tojik"}:
            return "tgk"
    ctry = (country or "").strip().lower()
    if ctry in SEAMLESS_COUNTRY_LANG:
        return SEAMLESS_COUNTRY_LANG[ctry]
    return "tgk"


# Seamless vocoderi gapira oladigan 36 til. Matn tillari ro'yxati kengroq
# (98 ta), shuning uchun tgk/kaz/kir kabi tillarni o'qib bera olmaydi.
TTS_LANGS: frozenset[str] = frozenset(
    {
        "arb", "ben", "cat", "ces", "cmn", "cym", "dan", "deu", "eng", "est",
        "fin", "fra", "hin", "ind", "ita", "jpn", "kor", "mlt", "nld", "pes",
        "pol", "por", "ron", "rus", "slk", "spa", "swe", "swh", "tel", "tgl",
        "tha", "tur", "ukr", "urd", "uzn", "vie",
    }
)
# Xulosa quvurda doim o'zbek lotiniga o'giriladi (_finalize_summary).
DEFAULT_TTS_LANG: str = "uzn"


def resolve_tts_lang(language: str = "") -> str:
    """Ovoz uchun til kodi. Bo'sh yoki noma'lum bo'lsa — o'zbekcha."""
    lang = (language or "").strip().lower()
    if not lang:
        return DEFAULT_TTS_LANG
    lang = SEAMLESS_LANG.get(lang, lang)
    return lang if lang in TTS_LANGS else DEFAULT_TTS_LANG

# Qo'llab-quvvatlanadigan kengaytmalar
DOCUMENT_EXTENSIONS: set[str] = {".pdf", ".docx", ".txt", ".md", ".rtf"}
IMAGE_EXTENSIONS: set[str] = {
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".tif",
    ".tiff",
    ".bmp",
    ".gif",
    ".heic",
    ".heif",
}
AUDIO_EXTENSIONS: set[str] = {
    ".wav",
    ".mp3",
    ".ogg",
    ".oga",
    ".opus",
    ".flac",
    ".m4a",
    ".aac",
    ".wma",
    ".aiff",
    ".aif",
    ".amr",
    ".caf",
    ".weba",
}
VIDEO_EXTENSIONS: set[str] = {
    ".mp4",
    ".mkv",
    ".mov",
    ".webm",
    ".avi",
    ".m4v",
    ".3gp",
    ".mpeg",
    ".mpg",
}
SUPPORTED_EXTENSIONS: set[str] = (
    DOCUMENT_EXTENSIONS | IMAGE_EXTENSIONS | AUDIO_EXTENSIONS | VIDEO_EXTENSIONS
)

# LAN/watcher: ASR oraliq segmentlari (audio_segment_00012.wav va h.k.)
_JUNK_ENQUEUE_NAME_RE = re.compile(
    r"^(audio_segment_\d+|segment_\d+|chunk_\d+|part_\d+)(\.|$)",
    re.IGNORECASE,
)


def is_junk_enqueue_name(name: str) -> bool:
    """Navbatga olinmasligi kerak bo'lgan oraliq/chiqindi fayl nomi."""
    return bool(name) and bool(_JUNK_ENQUEUE_NAME_RE.match(Path(name).name))


# Skaner hech qachon shu papkalarga kirmasligi kerak
SKIP_SCAN_DIR_NAMES: set[str] = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".cursor",
    "site-packages",
    ".mypy_cache",
}


# Loyiha ichidagi kod/asset papkalari — hujjat sifatida olinmasin
_APP_INTERNAL_TOP: frozenset[str] = frozenset(
    {
        "backend",
        "frontend",
        "models",
        "scripts",
        "docker",
        "data",
        "docs",
        ".venv",
        "venv",
        ".git",
        ".cursor",
        "__pycache__",
        "node_modules",
        "site-packages",
    }
)


def is_app_internal_path(raw: str | Path) -> bool:
    """Loyiha kodi / venv / modellarni hujjat sifatida olmaslik.

    `Obyekt/`, `watched_folders/` va `data/uploads/` — foydalanuvchi fayllari.
    """
    try:
        target = Path(raw).expanduser().resolve()
        rel = target.relative_to(PROJECT_ROOT.resolve())
    except (OSError, ValueError):
        return False
    parts = rel.parts
    if not parts:
        return True
    if parts[0] == "watched_folders":
        return False
    if parts[0] == "Obyekt":
        return False
    if len(parts) >= 2 and parts[0] == "data" and parts[1] == "uploads":
        return False
    return parts[0] in _APP_INTERNAL_TOP
# Xotira tejash: matn va audio bo'laklari
TEXT_CHUNK_CHARS: int = 5_000          # ~1.2–1.5k token
TEXT_CHUNK_OVERLAP: int = 250          # bo'laklar orasida qoplama
MAX_CHUNKS_PER_FILE: int = 24          # juda katta fayllarni cheklash
AUDIO_CHUNK_SECONDS: float = float(os.environ.get("DOC_AUDIO_CHUNK_SECONDS", "30"))
AUDIO_CHUNK_OVERLAP_SECONDS: float = float(os.environ.get("DOC_AUDIO_CHUNK_OVERLAP", "1.5"))
AUDIO_SAMPLE_RATE: int = 16_000
# Seamless bitta bo'lak uchun (qisqa gaplar to'liq chiqsin)
SEAMLESS_MAX_NEW_TOKENS: int = int(os.environ.get("DOC_SEAMLESS_MAX_NEW_TOKENS", "512"))
# Tashqi STT API lari uzun audioni yarim yo'lda uzib qo'yadi — shu
# uzunlikdan oshsa, fayl mahalliy bo'laklanib ketma-ket yuboriladi.
REMOTE_STT_CHUNK_SECONDS: float = float(os.environ.get("DOC_STT_CHUNK_SECONDS", "90"))
REMOTE_STT_MAX_SECONDS: float = float(os.environ.get("DOC_STT_MAX_SECONDS", "150"))
# Mahalliy Seamless: 0 = uzunlik limiti yo‘q (bo‘laklab to‘liq ishlanadi).
# Ixtiyoriy: DOC_ASR_MAX_SECONDS>0 faqat juda ekstremal fayllarni cheklash uchun.
ASR_MAX_SECONDS: float = float(os.environ.get("DOC_ASR_MAX_SECONDS", "0"))
# Bitta ASR so‘rovi (uzun audio) uchun RPC timeout — default 12 soat.
ASR_RPC_TIMEOUT: float = float(os.environ.get("DOC_ASR_RPC_TIMEOUT", str(12 * 3600)))

# LLM generatsiya parametrlari (xotira va tezlik muvozanati)
LLM_MAX_NEW_TOKENS_SUMMARY: int = 384
LLM_MAX_NEW_TOKENS_TRANSLATE: int = 1024
TRANSLATE_CHUNK_CHARS: int = 600
TRANSLATE_MAX_CHUNKS: int = 10_000
LLM_MAX_NEW_TOKENS_CHAT: int = 1024
LLM_CONTEXT_SIZE: int = 4096
RAG_CHUNK_CHARS: int = 900
RAG_TOP_K: int = 8
# Gibrid qidiruv: FTS5 (kalit so'z) va vektor ro'yxatlari RRF bilan qo'shiladi.
# Har bir manbadan shuncha nomzod olinadi, so'ng birlashtirilib TOP_K ga qisqaradi.
RAG_CANDIDATES: int = 28
# RRF yumshatuvchisi — 60 amaliyotda standart qiymat (birinchi o'rinlarni haddan
# tashqari ustun qilib yubormaydi).
RAG_RRF_K: int = 60
# Semantik qidiruv minimal cosine (e5). Past bo'lsa — zaif parchalar LLM ni
# «to'ldirish»ga undaydi; yuqori bo'lsa — faqat aniq moslik o'tadi.
RAG_MIN_COSINE: float = float(os.environ.get("DOC_RAG_MIN_COSINE", "0.72"))
LLM_TEMPERATURE: float = 0.2
# RAG chat — past temperatura: ixtiro / «yumshoq» to'ldirish kamayadi
RAG_CHAT_TEMPERATURE: float = float(os.environ.get("DOC_RAG_CHAT_TEMPERATURE", "0.1"))
TRANSLATE_TEMPERATURE: float = 0.1
SUMMARY_TEMPERATURE: float = 0.1

# Navbat va UI
QUEUE_POLL_INTERVAL: float = 0.4
DOCUMENTS_PAGE_SIZE: int = 12
WATCHDOG_DEBOUNCE_SECONDS: float = 1.2
# inotify ishlamasa (NFS/Samba/Docker) ham yangi fayllar topilsin — default 3 s
WATCH_POLL_SECONDS: float = float(os.environ.get("DOC_WATCH_POLL_SECONDS", "3"))
# Fayl yozuvi tugagan deb hisoblash (mtime yoshi, soniya)
WATCH_STABLE_AGE_SECONDS: float = float(os.environ.get("DOC_WATCH_STABLE_AGE", "1.5"))
# processing holatida tiqilib qolgan hujjatni qayta navbatga olish
PROCESSING_STALE_SECONDS: float = float(os.environ.get("DOC_PROCESSING_STALE_SECONDS", "900"))

# Server
HOST: str = os.environ.get("DOC_PLATFORM_HOST", "127.0.0.1")
BIND_HOST: str = os.environ.get("DOC_BIND_HOST", "127.0.0.1")
PORT: int = int(os.environ.get("DOC_PLATFORM_PORT", "8000"))
# Gemma / Seamless / NLLB alohida doimiy mikroserverlar.
# 8002 — quvurdan chiqarilgan GigaAM porti; faqat qo'lda sinov uchun qoldirilgan.
LLM_SERVER_URL: str = os.environ.get("DOC_LLM_URL", "http://127.0.0.1:8001").rstrip("/")
ASR_SERVER_URL: str = os.environ.get("DOC_ASR_URL", "http://127.0.0.1:8002").rstrip("/")
TRANSLATION_SERVER_URL: str = os.environ.get("DOC_TRANSLATION_URL", "http://127.0.0.1:8003").rstrip("/")
OCR_SERVER_URL: str = os.environ.get("DOC_OCR_URL", "http://127.0.0.1:8004").rstrip("/")
TRANSLATEGEMMA_SERVER_URL: str = os.environ.get(
    "DOC_TRANSLATEGEMMA_URL", "http://127.0.0.1:8005"
).rstrip("/")
SEAMLESS_SERVER_URL: str = os.environ.get("DOC_SEAMLESS_URL", "http://127.0.0.1:8006").rstrip("/")
# TTS mustaqil worker — boshqa kompyuterga ko'chirilsa shu URL o'zgartiriladi.
TTS_SERVER_URL: str = os.environ.get("DOC_TTS_URL", "http://127.0.0.1:8007").rstrip("/")
EMBED_SERVER_URL: str = os.environ.get("DOC_EMBED_URL", "http://127.0.0.1:8008").rstrip("/")
USE_MODEL_SERVERS: bool = os.environ.get("DOC_USE_MODEL_SERVERS", "1") not in {"0", "false", "no"}
LLM_SERVER_PORT: int = int(os.environ.get("DOC_LLM_PORT", "8001"))
ASR_SERVER_PORT: int = int(os.environ.get("DOC_ASR_PORT", "8002"))
TRANSLATION_SERVER_PORT: int = int(os.environ.get("DOC_TRANSLATION_PORT", "8003"))
OCR_SERVER_PORT: int = int(os.environ.get("DOC_OCR_PORT", "8004"))
TRANSLATEGEMMA_SERVER_PORT: int = int(os.environ.get("DOC_TRANSLATEGEMMA_PORT", "8005"))
SEAMLESS_SERVER_PORT: int = int(os.environ.get("DOC_SEAMLESS_PORT", "8006"))
TTS_SERVER_PORT: int = int(os.environ.get("DOC_TTS_PORT", "8007"))

# --- LAN API (eng yaxshi default: Ollama + NeMo STT) ---
# UI sozlamalari shu manzillarga bog'lanadi; kerak bo'lsa .env orqali o'zgartiring.
OLLAMA_BASE_URL: str = os.environ.get("DOC_OLLAMA_URL", "http://192.168.1.88:11434").rstrip("/")
OLLAMA_CHAT_MODEL: str = os.environ.get("DOC_OLLAMA_MODEL", "gemma4:e4b").strip() or "gemma4:e4b"
LAN_STT_BASE_URL: str = os.environ.get("DOC_LAN_STT_URL", "http://192.168.1.88:8001").rstrip("/")
# 8 GB kartada Seamless STT allaqachon o'rnashgan bo'lishi mumkin —
# "auto" OOM da CPU ga tushadi, "cpu" esa kartaga umuman tegmaydi.
TTS_DEVICE: str = os.environ.get("DOC_TTS_DEVICE", "auto").strip().lower()
# Tayyor WAV lar shu yerda saqlanadi — bir xulosani qayta o'qitish arzon bo'lsin.
TTS_CACHE_DIR: Path = DATA_DIR / "tts"

# --- RAG embedding (multilingual-e5-base) ---
# Ataylab faqat CPU: 8 GB kartada Gemma/Seamless/Surya allaqachon tor joyda
# ishlaydi, embedding esa qisqa va kechikishga chidamli yuk. 278M parametr
# fp32 da ~1.1 GB RAM oladi, 24 yadroda indekslash sekinlik qilmaydi.
EMBED_DIR: Path = Path(
    os.environ.get("DOC_EMBED_MODEL_DIR") or (MODELS_DIR / "embedding" / "multilingual-e5-base")
)
EMBED_SERVER_PORT: int = int(os.environ.get("DOC_EMBED_PORT", "8008"))
EMBED_DEVICE: str = os.environ.get("DOC_EMBED_DEVICE", "cpu").strip().lower()
EMBED_MODEL_KEY: str = "multilingual-e5-base"
EMBED_DIM: int = 768
# E5 512 tokendan uzunini kesadi; RAG_CHUNK_CHARS=900 shunga bemalol sig'adi.
EMBED_MAX_TOKENS: int = 512
EMBED_BATCH: int = int(os.environ.get("DOC_EMBED_BATCH", "8"))
# E5 asimmetrik: savol "query: ", hujjat "passage: " prefiksi bilan kodlanadi.
EMBED_QUERY_PREFIX: str = "query: "
EMBED_PASSAGE_PREFIX: str = "passage: "

# --- Multi-GPU klaster (worker → CUDA_VISIBLE_DEVICES) ---
# 3× 8 GB: Gemma→0, NLLB/TTS→1, Surya/Seamless→2. Embed CPU.
# Qo'lda: DOC_GPU_GEMMA=0, DOC_GPU_NLLB=1, … yoki DOC_GPU_MAP={"gemma":0,"nllb":1}
_WORKER_GPU_ENV_KEYS: dict[str, str] = {
    "gemma": "DOC_GPU_GEMMA",
    "nllb": "DOC_GPU_NLLB",
    "surya": "DOC_GPU_SURYA",
    "translategemma": "DOC_GPU_TRANSLATEGEMMA",
    "seamless": "DOC_GPU_SEAMLESS",
    "tts": "DOC_GPU_TTS",
    "embed": "DOC_GPU_EMBED",
}


def cuda_device_count() -> int:
    """Ko‘rinadigan NVIDIA kartalar soni (0 = CUDA yo‘q)."""
    torch = _try_import_torch()
    if torch is not None:
        try:
            if torch.cuda.is_available():
                return int(torch.cuda.device_count())
        except Exception:
            pass
    # Torch CPU-only / o'rnatilmagan — nvidia-smi orqali pin xaritasi ishlasin
    try:
        import subprocess

        out = subprocess.check_output(
            ["nvidia-smi", "-L"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        return sum(1 for line in out.splitlines() if line.strip().startswith("GPU "))
    except Exception:
        return 0


def _default_worker_gpu_map(n_gpus: int) -> dict[str, str | None]:
    """Kartalar soniga qarab worker → physical GPU indeksi (None = CPU / pin yo‘q)."""
    if n_gpus <= 0:
        return {wid: None for wid in _WORKER_GPU_ENV_KEYS}
    if n_gpus == 1:
        return {
            "gemma": "0",
            "nllb": "0",
            "surya": "0",
            "translategemma": "0",
            "seamless": "0",
            "tts": "0",
            "embed": None,
        }
    if n_gpus == 2:
        return {
            "gemma": "0",
            "nllb": "1",
            "surya": "1",
            "translategemma": "1",
            "seamless": "0,1",
            "tts": "1",
            "embed": None,
        }
    # 3+: Seamless ikki kartani ko‘radi — bitta yetmasa ikkinchisiga o‘tadi
    return {
        "gemma": "0",
        "nllb": "1",
        "tts": "1",
        "translategemma": "1",
        "surya": "0",
        "seamless": "2,1",
        "embed": None,
    }


def _parse_gpu_map_env() -> dict[str, str]:
    raw = os.environ.get("DOC_GPU_MAP", "").strip()
    if not raw:
        return {}
    try:
        import json

        data = json.loads(raw)
    except Exception:
        return {}
    if not isinstance(data, dict):
        return {}
    out: dict[str, str] = {}
    for key, val in data.items():
        wid = str(key).strip().lower()
        if wid not in _WORKER_GPU_ENV_KEYS:
            continue
        if val is None or str(val).strip().lower() in {"", "none", "cpu", "-"}:
            continue
        out[wid] = str(val).strip()
    return out


def worker_cuda_visible_devices(worker_id: str) -> str | None:
    """
    Worker uchun CUDA_VISIBLE_DEVICES qiymati.

    None — pin qo‘yilmasin (CPU worker, masalan embed).
    """
    wid = (worker_id or "").strip().lower()
    if wid not in _WORKER_GPU_ENV_KEYS:
        return None

    env_key = _WORKER_GPU_ENV_KEYS[wid]
    if env_key in os.environ:
        raw = os.environ.get(env_key, "").strip()
        if raw.lower() in {"", "none", "cpu", "-"}:
            return None
        return raw

    mapped = _parse_gpu_map_env()
    if wid in mapped:
        return mapped[wid]

    return _default_worker_gpu_map(cuda_device_count()).get(wid)


def apply_worker_cuda_env(env: dict[str, str], worker_id: str) -> dict[str, str]:
    """env nusxasiga worker GPU pinini yozadi."""
    gpu = worker_cuda_visible_devices(worker_id)
    if gpu is None:
        # Embed va h.k. — hostdagi umumiy CUDA_VISIBLE_DEVICES ni olib tashlash
        env.pop("CUDA_VISIBLE_DEVICES", None)
    else:
        env["CUDA_VISIBLE_DEVICES"] = gpu
    # Torch pip wheel cuDNN — .venv ichidagi nvidia/* lib birinchi bo'lsin
    # (host/.local dagi eski/noto'liq cuDNN CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED beradi)
    nvidia_root = PROJECT_ROOT / ".venv" / "lib"
    lib_dirs: list[str] = []
    if nvidia_root.is_dir():
        for path in sorted(nvidia_root.glob("python*/site-packages/nvidia/*/lib")):
            if path.is_dir():
                lib_dirs.append(str(path))
    if lib_dirs:
        old = env.get("LD_LIBRARY_PATH", "")
        parts = [p for p in old.split(os.pathsep) if p and ".local/lib" not in p]
        merged = os.pathsep.join(lib_dirs + parts)
        env["LD_LIBRARY_PATH"] = merged
    env.setdefault("NVIDIA_TF32_OVERRIDE", "0")
    return env


def embed_model_ready() -> bool:
    """Embedding og'irliklari diskda to'liqmi."""
    if not (EMBED_DIR / "config.json").is_file():
        return False
    weights = [
        *EMBED_DIR.glob("*.safetensors"),
        *EMBED_DIR.glob("*.bin"),
    ]
    return any(w.stat().st_size > 100_000_000 for w in weights if w.is_file())


def deepfilternet_ready() -> bool:
    """DeepFilterNet3 og'irliklari diskda to'liqmi."""
    cfg = DEEPFILTERNET_DIR / "config.ini"
    if not cfg.is_file():
        return False
    ckpt = DEEPFILTERNET_DIR / "checkpoints"
    if not ckpt.is_dir():
        return False
    return any(p.is_file() and p.stat().st_size > 1_000_000 for p in ckpt.iterdir())


def resemble_enhance_ready() -> bool:
    """Resemble-Enhance lokal og'irliklari bor-yo'qligi."""
    root = RESEMBLE_ENHANCE_DIR
    if not root.is_dir():
        return False
    # Tipik joylashuv: run_dir/ds/G/default/mp_rank_00_model_states.pt
    candidates = [
        root / "ds" / "G" / "default" / "mp_rank_00_model_states.pt",
        root / "enhancer_stage2" / "ds" / "G" / "default" / "mp_rank_00_model_states.pt",
    ]
    if any(p.is_file() and p.stat().st_size > 1_000_000 for p in candidates):
        return True
    return any(
        p.is_file() and p.stat().st_size > 1_000_000
        for p in root.rglob("mp_rank_00_model_states.pt")
    )


def silero_vad_ready() -> bool:
    """Silero VAD JIT/ONNX yoki lokal hub papkasi."""
    root = SILERO_VAD_DIR
    if not root.is_dir():
        return False
    names = (
        "silero_vad.jit",
        "silero_vad.onnx",
        "snakers4_silero-vad",
        "hubconf.py",
    )
    if any((root / n).exists() for n in names):
        return True
    return any(root.rglob("silero_vad.jit")) or any(root.rglob("hubconf.py"))


def _ct2_whisper_ready(root: Path) -> bool:
    if not root.is_dir():
        return False
    return any(root.rglob("model.bin")) or any(root.glob("*.bin"))


def resolve_whisper_model_dir() -> Path:
    """
    Prefer fine-tuned Tajik CT2 → large-v3 → DOC_WHISPER_MODEL_DIR / medium.

    Explicit DOC_WHISPER_MODEL_DIR wins only when that tree has model.bin;
    otherwise fall through to large-v3 / tajik so medium is never sticky.
    """
    env = (os.environ.get("DOC_WHISPER_MODEL_DIR") or "").strip()
    if env:
        env_path = Path(env)
        if _ct2_whisper_ready(env_path):
            # Prefer large/tg if env still points at medium and better weights exist
            name = env_path.name.lower()
            if "medium" in name or name == "faster-whisper":
                for preferred in (WHISPER_TAJIK_MODEL_DIR, WHISPER_LARGE_V3_DIR):
                    if _ct2_whisper_ready(preferred):
                        return preferred
            return env_path
    for preferred in (WHISPER_TAJIK_MODEL_DIR, WHISPER_LARGE_V3_DIR, WHISPER_MODEL_DIR):
        if _ct2_whisper_ready(preferred):
            return preferred
    return WHISPER_MODEL_DIR


def whisper_model_ready() -> bool:
    """Faster-Whisper CTranslate2 og‘irliklari (large-v3 / tg / medium)."""
    return _ct2_whisper_ready(resolve_whisper_model_dir())


def mms_model_ready() -> bool:
    """MMS-1b-all yoki fine-tuned asr-tg (Wav2Vec2/CTC)."""
    for root in (ASR_TG_DIR, MMS_1B_ALL_DIR):
        if not root.is_dir():
            continue
        if (root / "config.json").is_file():
            return True
        if any(root.rglob("config.json")):
            return True
    return False


def resolve_whisper_compute_type(
    device: str,
    requested: str | None = None,
) -> str:
    """
    GPU/MPS da hech qachon sof int8 ishlatilmasin (SSB formantlar eziladi).
    cuda → float16; mps → float16; cpu → int8_float16 (large), int8 faqat majburiy.
    """
    req = (requested or WHISPER_COMPUTE_TYPE or "float16").strip().lower()
    dev = (device or "cpu").strip().lower()
    if dev.startswith("cuda") or dev == "mps":
        if req in {"int8", "int8_float16", "int8_bfloat16"}:
            return "float16"
        return req if req else "float16"
    # CPU: prefer mixed precision over pure int8 for large-v3 acoustics
    if req in {"float16", "float32", "bfloat16"}:
        return "int8_float16"
    if req == "int8":
        return "int8_float16"
    return req or "int8_float16"


MODEL_RPC_TIMEOUT: float = float(os.environ.get("DOC_MODEL_RPC_TIMEOUT", "900"))

# Standart sozlamalar
DEFAULT_LLM_MODEL: str = "gemma-4"
DEFAULT_ASR_MODEL: str = "seamless-m4t-v2"
DEFAULT_TRANSLATION_MODEL: str = "nllb-200"
DEFAULT_OCR_MODEL: str = "surya"
DEFAULT_ASR_LANGUAGE: str = "auto"
DEFAULT_QUANTIZATION: QuantType | None = None  # None = avtomatik


def ensure_runtime_dirs() -> None:
    """Ishga tushishda zarur papkalarni yaratadi (modellarsiz ham UI ishlaydi)."""
    for path in (
        MODELS_DIR,
        LLM_MODELS_DIR,
        ASR_MODELS_DIR,
        TRANSLATION_MODELS_DIR,
        LLM_MODELS_DIR / "Gemma 4e",
        GIGAAM_DIR,
        SEAMLESS_DIR,
        DEEPFILTERNET_DIR,
        RESEMBLE_ENHANCE_DIR,
        SILERO_VAD_DIR,
        WHISPER_MODEL_DIR,
        WHISPER_LARGE_V3_DIR,
        WHISPER_TAJIK_MODEL_DIR,
        MMS_1B_ALL_DIR,
        ASR_TG_DIR,
        NLLB_DIR,
        TRANSLATEGEMMA_DIR,
        WATCHED_DIR,
        WATCHED_DIR / "lan",
        DATA_DIR,
        DATA_DIR / "uploads",
        DATA_DIR / "studio_docs",
        DATA_DIR / "studio_docs" / "files",
        TTS_CACHE_DIR,
        EMBED_DIR.parent,
        HF_CACHE_DIR,
        EASYOCR_DIR,
        OCR_DIR,
        TESSDATA_DIR,
        MODELS_DIR / "bin",
        FRONTEND_DIR / "static" / "css",
        FRONTEND_DIR / "static" / "js",
        FRONTEND_DIR / "templates",
    ):
        path.mkdir(parents=True, exist_ok=True)
    ensure_ffmpeg_on_path()


def ensure_ffmpeg_on_path() -> str | None:
    """Lokal ffmpeg (models/bin) ni PATH ga qo‘yadi — GigaAM load_audio shu yerdan topadi."""
    bin_dir = MODELS_DIR / "bin"
    binary = bin_dir / "ffmpeg"
    if binary.is_file():
        prefix = str(bin_dir)
        current = os.environ.get("PATH", "")
        if prefix not in current.split(os.pathsep):
            os.environ["PATH"] = prefix + os.pathsep + current
        return str(binary)
    return shutil.which("ffmpeg")


# GGUF kv turlari (skip qilish uchun)
_GGUF_VAL_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
# ggml type_id -> (block_elems, bytes_per_block)
_GGML_BLOCK = {
    0: (1, 4),
    1: (1, 2),
    2: (32, 18),
    3: (32, 20),
    6: (32, 22),
    7: (32, 24),
    8: (32, 34),
    9: (32, 36),
    10: (256, 84),
    11: (256, 110),
    12: (256, 144),
    13: (256, 176),
    14: (256, 210),
    15: (256, 292),
    24: (1, 1),
    25: (1, 2),
    26: (1, 4),
    27: (1, 8),
    28: (1, 8),
    30: (1, 2),
}


def _gguf_tensors_fit(path: Path) -> bool:
    """
    GGUF headerdagi tensor offsetlari haqiqiy fayl ichida ekanini tekshiradi.

    llama-cli xatosi: "tensor data is not within the file bounds" —
    odatda fayl kesilgan (to'liq yuklanmagan).
    """
    import struct

    size = path.stat().st_size
    try:
        with path.open("rb") as fh:
            if fh.read(4) != b"GGUF":
                return False
            struct.unpack("<I", fh.read(4))  # version
            n_tensors, n_kv = struct.unpack("<QQ", fh.read(16))
            if n_tensors <= 0 or n_tensors > 100_000:
                return False

            def read_str() -> bytes:
                n = struct.unpack("<Q", fh.read(8))[0]
                return fh.read(n)

            def skip_val(typ: int) -> None:
                if typ == 8:
                    read_str()
                    return
                if typ == 9:
                    et = struct.unpack("<I", fh.read(4))[0]
                    n = struct.unpack("<Q", fh.read(8))[0]
                    for _ in range(n):
                        skip_val(et)
                    return
                n = _GGUF_VAL_SIZE.get(typ)
                if n is None:
                    raise ValueError(f"noma'lum GGUF turi: {typ}")
                fh.read(n)

            for _ in range(n_kv):
                read_str()
                typ = struct.unpack("<I", fh.read(4))[0]
                skip_val(typ)

            tensors: list[tuple[int, int]] = []
            for _ in range(n_tensors):
                read_str()
                n_dims = struct.unpack("<I", fh.read(4))[0]
                dims = [struct.unpack("<Q", fh.read(8))[0] for _ in range(n_dims)]
                ggml_t = struct.unpack("<I", fh.read(4))[0]
                offset = struct.unpack("<Q", fh.read(8))[0]
                ne = 1
                for d in dims:
                    ne *= d
                blk, bsz = _GGML_BLOCK.get(ggml_t, (1, 1))
                nbytes = (ne // blk) * bsz if blk else ne
                tensors.append((offset, nbytes))

            pos = fh.tell()
    except (OSError, struct.error, ValueError):
        return False

    alignment = 32
    data_start = (pos + alignment - 1) // alignment * alignment
    for offset, nbytes in tensors:
        end = data_start + offset + nbytes
        if end > size:
            return False
    return True


_GGUF_OK_CACHE: dict[str, tuple[int, float, bool]] = {}


def _gguf_complete(path: Path) -> bool:
    """Yarim yuklangan yoki buzilgan GGUF ni model deb qabul qilmaslik."""
    name = path.name.lower()
    if path.suffix.lower() != ".gguf" or not path.is_file():
        return False
    if name.endswith(".part") or name.endswith(".incomplete"):
        return False
    try:
        st = path.stat()
    except OSError:
        return False
    size = st.st_size
    # Gemma 4 E4B Q4_K_M (unsloth) ~4.98 GB. 4.2–4.5 GB — kesilgan fayl.
    if "e4b" in name and size < 4_700_000_000:
        return False
    if size < 1_000_000_000:
        return False
    key = str(path)
    cached = _GGUF_OK_CACHE.get(key)
    if cached and cached[0] == size and cached[1] == st.st_mtime:
        return cached[2]
    ok = _gguf_tensors_fit(path)
    _GGUF_OK_CACHE[key] = (size, st.st_mtime, ok)
    return ok


def gguf_file_usable(path: Path) -> bool:
    """Tashqi chaqiriqlar uchun: GGUF to'liq va o'qishga yaroqlimi."""
    return _gguf_complete(path)


def find_gguf_file(spec: ModelSpec) -> Path | None:
    """
    Berilgan model uchun birinchi to'liq GGUF faylini qaytaradi.

    Faqat model papkasida qidiradi — models/ ni rekursiv aylanmaydi
    (24 GB daraxt har status so'rovida UI ni sekinlatardi).
    """
    search_roots = [spec.transformers_dir]
    parent = spec.transformers_dir.parent
    if parent != MODELS_DIR and parent.is_dir():
        search_roots.append(parent)
    seen: set[Path] = set()
    for root in search_roots:
        if not root.exists():
            continue
        for pattern in spec.gguf_globs:
            for match in sorted(root.glob(pattern)):
                if match in seen or not match.is_file() or not _gguf_complete(match):
                    continue
                seen.add(match)
                return match
    return None


def find_llama_cli() -> Path | None:
    """
    Oldindan yig'ilgan llama.cpp binary (Xcode / pip shart emas).

    Qidiruv: models/llama.cpp/ ichida llama-cli.
    """
    candidates = [
        MODELS_DIR / "llama.cpp" / "llama-cli",
        MODELS_DIR / "llama.cpp" / "bin" / "llama-cli",
        MODELS_DIR / "llama.cpp" / "build" / "bin" / "llama-cli",
    ]
    if (MODELS_DIR / "llama.cpp").exists():
        candidates.extend(sorted((MODELS_DIR / "llama.cpp").rglob("llama-cli")))
    for path in candidates:
        if path.is_file() and os.access(path, os.X_OK):
            return path
    return None


def transformers_model_ready(spec: ModelSpec) -> bool:
    """config.json + barcha safetensors shardlari to'liq bo'lsa True."""
    return _safetensors_complete(spec.transformers_dir)


def is_mlx_quantized_dir(folder: Path) -> bool:
    """
    MLX-community affine 4-bit papkasimi (Linux Transformers/bitsandbytes bilan ochilmaydi).

    Belgi: config.json ichida quantization.mode == "affine" yoki bits+group_size
    bo'lib, Hugging Face quant_method yo'q.
    """
    import json

    cfg = folder / "config.json"
    if not cfg.is_file():
        return False
    try:
        data = json.loads(cfg.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    quant = data.get("quantization_config") or data.get("quantization") or {}
    if not isinstance(quant, dict) or not quant:
        return False
    if quant.get("quant_method"):
        return False
    mode = str(quant.get("mode") or "").lower()
    if mode == "affine":
        return True
    return "bits" in quant and "group_size" in quant


def _safetensors_complete(folder: Path) -> bool:
    """Yarim yuklangan modelni (bitta shard) tayyor deb hisoblamaydi."""
    import json
    import re

    if not (folder / "config.json").is_file():
        return False
    index = folder / "model.safetensors.index.json"
    if index.is_file():
        try:
            data = json.loads(index.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        names = set((data.get("weight_map") or {}).values())
        if not names:
            return False
        return all(
            (folder / name).is_file() and (folder / name).stat().st_size >= 1_000_000
            for name in names
        )
    single = folder / "model.safetensors"
    if single.is_file() and single.stat().st_size >= 1_000_000_000:
        return True
    shards = sorted(
        p for p in folder.glob("model-*-of-*.safetensors") if p.is_file()
    )
    if not shards:
        return False
    match = re.search(r"-of-(\d+)\.safetensors$", shards[0].name)
    if match and len(shards) < int(match.group(1)):
        return False
    return all(p.stat().st_size >= 1_000_000 for p in shards)


def list_available_llm_models() -> list[dict]:
    """
    Diskda haqiqatan mavjud LLM modellari ro'yxatini qaytaradi.

    Har bir yozuv: key, label, backend (gguf|transformers|missing), path.
    """
    result: list[dict] = []
    for key, spec in LLM_MODELS.items():
        gguf = find_gguf_file(spec)
        tf_ready = transformers_model_ready(spec)
        mlx_only = tf_ready and is_mlx_quantized_dir(spec.transformers_dir)
        # Linux/CUDA da GGUF ustun; MLX faqat Apple Silicon.
        if gguf is not None:
            backend = "gguf"
            path = str(gguf)
            ready = True
        elif tf_ready and not mlx_only:
            backend = "transformers"
            path = str(spec.transformers_dir)
            ready = True
        elif mlx_only and platform.system() == "Darwin" and platform.machine() == "arm64":
            backend = "mlx"
            path = str(spec.transformers_dir)
            ready = True
        elif mlx_only:
            backend = "mlx"
            path = str(spec.transformers_dir)
            ready = False
        else:
            backend = "missing"
            path = str(spec.transformers_dir)
            ready = False
        result.append(
            {
                "key": key,
                "label": spec.label,
                "backend": backend,
                "path": path,
                "ready": ready,
            }
        )
    return result


def _asr_folder_ready(folder: Path, min_weight: int) -> bool:
    if not (folder / "config.json").is_file():
        return False
    if min_weight <= 0:
        return True
    weights = [
        p for p in folder.iterdir() if p.is_file() and p.suffix in {".safetensors", ".bin"}
    ]
    return sum(p.stat().st_size for p in weights) >= min_weight


def find_asr_model_dir(spec: AsrSpec) -> Path | None:
    """ASR model papkasini diskda qidiradi (config.json + yetarli og'irlik)."""
    min_weight = int(getattr(spec, "min_weight", 0) or 0)
    for folder in spec.search_dirs:
        if _asr_folder_ready(folder, min_weight):
            return folder
    if spec.hub_glob:
        hub = HF_CACHE_DIR / "hub"
        if hub.is_dir():
            for snap in hub.glob(spec.hub_glob):
                if _asr_folder_ready(snap.parent, min_weight):
                    return snap.parent
    return None


def list_available_asr_models() -> list[dict]:
    """Tizimda topilgan ASR modellari ro'yxati."""
    result: list[dict] = []
    for key, spec in ASR_MODELS.items():
        found = find_asr_model_dir(spec)
        result.append(
            {
                "key": key,
                "label": spec.label,
                "backend": spec.backend,
                "path": str(found or spec.search_dirs[0]),
                "ready": found is not None,
            }
        )
    return result


def resolve_asr_model_key(key: str = "") -> str:
    """
    Lokal ASR model kaliti. Eski bazalarda 'gigaam-multilingual' saqlanib
    qolgan bo'lishi mumkin — u endi loyihada yo'q, Seamless ga o'tkazamiz.
    """
    candidate = (key or "").strip().lower()
    if candidate in ASR_MODELS:
        return candidate
    return DEFAULT_ASR_MODEL


def find_translation_model_dir(spec: TranslationSpec) -> Path | None:
    """Tarjima papkasida config.json + og'irlik borligini tekshiradi."""
    min_weight = int(getattr(spec, "min_weight", 1_000_000_000) or 1_000_000_000)
    for folder in spec.search_dirs:
        if not (folder / "config.json").is_file():
            continue
        weights = [
            p
            for p in folder.iterdir()
            if p.is_file() and p.suffix in {".safetensors", ".bin"}
        ]
        total = sum(p.stat().st_size for p in weights)
        if total >= min_weight:
            return folder
    return None


def surya_models_ready() -> bool:
    """Surya det + recognition og'irliklari models/OCR da bormi."""
    det = OCR_DIR / SURYA_DET_CHECKPOINT / "manifest.json"
    rec = OCR_DIR / SURYA_REC_CHECKPOINT / "manifest.json"
    return det.is_file() and rec.is_file()


def list_available_ocr_models() -> list[dict]:
    """OCR model tanlovi: Surya (mikroservis) va Gemma (lokal Vision)."""
    return [
        {
            "key": "surya",
            "label": "Surya OCR",
            "backend": "mikroservis",
            "path": str(OCR_DIR),
            "ready": surya_models_ready(),
        },
        {
            "key": "gemma",
            "label": "Gemma",
            "backend": "Vision",
            "path": "",
            "ready": True,
        },
    ]


def find_translategemma_gguf() -> Path | None:
    """TranslateGemma GGUF — Linux/Windows/Docker da MLX o‘rniga."""
    roots = [TRANSLATEGEMMA_DIR, TRANSLATION_MODELS_DIR, MODELS_DIR]
    seen: set[Path] = set()
    for root in roots:
        if not root.exists():
            continue
        for pattern in TRANSLATEGEMMA_GGUF_GLOBS:
            for match in sorted(root.glob(pattern)):
                if match in seen or not _gguf_complete(match):
                    continue
                seen.add(match)
                return match
    return None


def list_available_translation_models() -> list[dict]:
    """Tarjima modellari (NLLB, TranslateGemma) disk holati."""
    result: list[dict] = []
    apple_mlx = platform.system() == "Darwin" and platform.machine().lower() in {
        "arm64",
        "aarch64",
    }
    for key, spec in TRANSLATION_MODELS.items():
        found = find_translation_model_dir(spec)
        gguf = find_translategemma_gguf() if key == "translategemma" else None
        mlx_only = bool(found and is_mlx_quantized_dir(found))
        if gguf is not None:
            backend, path, ready = "gguf", str(gguf), True
        elif found and not mlx_only:
            backend, path, ready = spec.backend, str(found), True
        elif mlx_only and apple_mlx:
            backend, path, ready = "mlx", str(found), True
        elif mlx_only:
            backend, path, ready = "mlx", str(found), False
        else:
            backend, path, ready = spec.backend, str(found or spec.search_dirs[0]), False
        result.append(
            {
                "key": key,
                "label": spec.label,
                "backend": backend,
                "path": path,
                "ready": ready,
            }
        )
    return result


def device_info() -> dict:
    """UI va /api/status uchun qurilma haqida qisqa ma'lumot."""
    device = detect_device()
    mem = detect_memory_bytes()
    torch = _try_import_torch()
    name = "Noma'lum"
    gpus: list[dict] = []

    if device == "cuda" and torch is not None:
        try:
            n = int(torch.cuda.device_count())
            for i in range(n):
                try:
                    props = torch.cuda.get_device_properties(i)
                    gpus.append(
                        {
                            "index": i,
                            "name": props.name,
                            "memory_gb": round(props.total_memory / (1024**3), 1),
                        }
                    )
                except Exception:
                    gpus.append({"index": i, "name": torch.cuda.get_device_name(i), "memory_gb": None})
            name = gpus[0]["name"] if len(gpus) == 1 else f"{n}× {gpus[0]['name']}"
        except Exception:
            name = "NVIDIA CUDA"
    elif device == "mps":
        name = "Apple Silicon MPS"
    else:
        name = platform.processor() or "CPU"

    gpu_map = {
        wid: worker_cuda_visible_devices(wid) for wid in _WORKER_GPU_ENV_KEYS
    }

    return {
        "device": device,
        "name": name,
        "memory_gb": round(mem / (1024**3), 1),
        "cuda_device_count": len(gpus) if gpus else cuda_device_count(),
        "gpus": gpus,
        "gpu_map": gpu_map,
        "platform": platform.system(),
        "machine": platform.machine(),
        "recommended_quantization": recommend_quantization(device),
        "offline": True,
    }


# Obyekt/ ostidagi davlat papkalari (UI server-browse uchun)
COUNTRY_OBYEKT_DIRS: dict[str, str] = {
    "uz": "o'zbek",
    "kz": "qozoq",
    "tj": "Tojik",
    "kg": "qirg'iz",
    "af": "afgon",
    "tm": "turkman",
}
OBYEKT_DIR: Path = PROJECT_ROOT / "Obyekt"


def country_obyekt_path(country: str = "") -> Path | None:
    """Davlat uchun Obyekt/<nom> papkasini qaytaradi (mavjud bo'lsa)."""
    key = (country or "").strip().lower()
    name = COUNTRY_OBYEKT_DIRS.get(key)
    if not name:
        return None
    folder = OBYEKT_DIR / name
    try:
        if folder.is_dir():
            return folder.resolve()
    except OSError:
        return None
    return None


def browse_directory(
    raw_path: str | None = None,
    *,
    country: str = "",
    dirs_only: bool = False,
) -> dict:
    """
    Serverdagi papkalarni ochish (UI fayl-menejeri).

    Brauzer qaysi mashinada ochilganidan qat'i nazar — shu server diskini
    ko'rsatadi. LAN orqali ulangan mijozlar ham serverdagi Obyekt/… ni tanlaydi.
    """
    home = Path.home()
    obyekt_country = country_obyekt_path(country)

    if raw_path and raw_path.strip():
        target = Path(raw_path).expanduser()
    elif OBYEKT_DIR.is_dir():
        # Bo'sh davlat papkasidan emas — Obyekt ro'yxatidan tanlash osonroq
        target = OBYEKT_DIR
    elif obyekt_country is not None:
        target = obyekt_country
    else:
        target = home

    try:
        target = target.resolve()
    except OSError:
        target = (obyekt_country or OBYEKT_DIR if OBYEKT_DIR.is_dir() else home).resolve()

    if target.is_file():
        target = target.parent
    if not target.exists() or not target.is_dir():
        raise ValueError(f"Papka topilmadi: {target}")

    entries: list[dict] = []
    try:
        children = list(target.iterdir())
    except PermissionError as exc:
        raise ValueError(f"Papka ochilmadi (ruxsat yo'q): {target}") from exc

    def _sort_key(p: Path) -> tuple:
        try:
            is_dir = p.is_dir()
        except OSError:
            is_dir = False
        return (0 if is_dir else 1, p.name.lower())

    for child in sorted(children, key=_sort_key):
        if child.name.startswith("."):
            continue
        try:
            is_dir = child.is_dir()
        except OSError:
            continue
        if dirs_only and not is_dir:
            continue
        # Hujjat sifatida qo'llab-quvvatlanmaydigan fayllarni ham ko'rsatamiz —
        # foydalanuvchi papkani tanlaydi; lekin dirs_only=False da faqat
        # qo'llab-quvvatlanadiganlar + papkalar aniqroq.
        if not is_dir and child.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        entries.append(
            {
                "name": child.name,
                "path": str(child),
                "is_dir": is_dir,
            }
        )

    parent: str | None = None
    if target.parent != target:
        parent = str(target.parent)

    # Breadcrumb: ildizdan joriy papkagacha
    crumbs: list[dict] = []
    try:
        chain: list[Path] = []
        cur = target
        while True:
            chain.append(cur)
            if cur.parent == cur:
                break
            cur = cur.parent
        for node in reversed(chain):
            label = node.name or str(node)
            if str(node) in {"/", "\\"}:
                label = "/"
            crumbs.append({"name": label, "path": str(node)})
    except OSError:
        crumbs = [{"name": target.name or str(target), "path": str(target)}]

    shortcuts: list[dict] = []
    candidates: list[tuple[str, Path]] = [
        ("Obyekt", OBYEKT_DIR),
        ("Kuzatuv", WATCHED_DIR),
        ("Loyiha", PROJECT_ROOT),
    ]
    if obyekt_country is not None:
        label = next((c["label"] for c in COUNTRIES if c["key"] == (country or "").strip().lower()), "Davlat")
        candidates.insert(0, (label, obyekt_country))
    mnt = Path("/mnt")
    if mnt.is_dir():
        candidates.append(("mnt", mnt))
    candidates.extend(
        [
            ("Uy", home),
            ("Ish stoli", home / "Desktop"),
            ("Hujjatlar", home / "Documents"),
            ("Yuklamalar", home / "Downloads"),
        ]
    )
    if platform.system() != "Windows":
        candidates.append(("Disk ildizi", Path("/")))
    else:
        for letter in "CDEFGHIJ":
            drive = Path(f"{letter}:/")
            if drive.exists():
                candidates.append((f"{letter}:", drive))

    seen: set[str] = set()
    for label, pth in candidates:
        try:
            if pth.exists() and pth.is_dir():
                resolved = str(pth.resolve())
                if resolved not in seen:
                    seen.add(resolved)
                    shortcuts.append({"name": label, "path": resolved})
        except OSError:
            continue

    # Davlat papkasini ro'yxatda belgilash (UI highlight)
    preferred = str(obyekt_country) if obyekt_country is not None else ""
    for entry in entries:
        entry["suggested"] = bool(preferred and entry.get("path") == preferred)

    return {
        "path": str(target),
        "parent": parent,
        "entries": entries,
        "shortcuts": shortcuts,
        "breadcrumbs": crumbs,
        "dirs_only": dirs_only,
        "server": True,
        "country": (country or "").strip().lower(),
        "preferred_path": preferred,
        "hint": (
            "Kerakli papkani oching va Tanlash bosing. "
            "Tarmoq ulashuvi uchun yo‘lga //IP/Ulashuv yozing — tanlangan papka kuzatiladi."
        ),
    }
