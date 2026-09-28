"""
Yagona AI xizmat klienti.

Sozlamalardan endpoint / API key / model o'qiydi va to'g'ridan-to'g'ri
ko'rsatilgan manzilga so'rov yuboradi. Sozlanmagan bo'lsa — aniq xato.
"""

from __future__ import annotations

import base64
import json
import logging
import mimetypes
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from backend.config import (
    ASR_SERVER_URL,
    AUDIO_SAMPLE_RATE,
    LLM_MAX_NEW_TOKENS_CHAT,
    LLM_SERVER_URL,
    MODEL_RPC_TIMEOUT,
    OCR_SERVER_URL,
    REMOTE_STT_CHUNK_SECONDS,
    REMOTE_STT_MAX_SECONDS,
    SEAMLESS_SERVER_URL,
    TRANSLATEGEMMA_SERVER_URL,
    TRANSLATION_SERVER_URL,
)
from backend.services.ai_settings import (
    FOLDER_AI_USE_API,
    SERVICE_NOT_CONFIGURED,
    has_endpoint,
    parse_ai_services,
    resolve_service_config,
    rewrite_deepcore_stt_url,
)
from backend.services.transcription_text import (
    has_junk_repr,
    looks_like_broken_transcription,
    salvage_transcription,
    sanitize_transcription,
)

logger = logging.getLogger(__name__)

_LOCAL_BASES = tuple(
    u.rstrip("/")
    for u in (
        LLM_SERVER_URL,
        ASR_SERVER_URL,
        TRANSLATION_SERVER_URL,
        OCR_SERVER_URL,
        TRANSLATEGEMMA_SERVER_URL,
        SEAMLESS_SERVER_URL,
    )
    if u
)

_WORKER_PATHS = {
    "summarization": "/summarize",
    "transcription": "/transcribe",
    "translation": "/translate",
    "ocr": "/extract",
    "chat": "/chat",
}


class ServiceNotConfiguredError(RuntimeError):
    """AI xizmati Sozlamalarda kiritilmagan."""

    def __init__(self, message: str = SERVICE_NOT_CONFIGURED) -> None:
        super().__init__(message)


def _settings() -> dict[str, Any]:
    from backend.database import get_all_settings

    return get_all_settings()


def _pick_model(cfg: dict[str, str], override: str = "") -> str:
    chosen = (override or "").strip()
    if chosen in {"", FOLDER_AI_USE_API}:
        return (cfg.get("model") or "").strip()
    return chosen


def _require(cfg: dict[str, str]) -> dict[str, str]:
    if not has_endpoint(cfg) and not cfg.get("api_key"):
        raise ServiceNotConfiguredError(SERVICE_NOT_CONFIGURED)
    if not has_endpoint(cfg):
        raise ServiceNotConfiguredError(SERVICE_NOT_CONFIGURED)
    return cfg


def _looks_openai(url: str) -> bool:
    low = (url or "").lower()
    host = (urlparse(url).hostname or "").lower()
    return (
        "openai.com" in host
        or "openai.azure.com" in host
        or "/v1/chat/completions" in low
        or "/chat/completions" in low
        or host.endswith("openai.com")
        or "/v1/models" in low and "openai" in host
    )


_DEEPCORE_STT_PATHS = {
    "/v1/audio/transcriptions",
    "/v1/uz/audio/transcriptions",
    "/v1/en/audio/transcriptions",
    "/v1/ru/audio/transcriptions",
    "/transcribe",
    "/transcribe/en",
    "/transcribe/ru",
}


def normalize_endpoint(url: str) -> str:
    """Bo'sh joy, /docs, /api/tags, oxirgi / ni olib tashlaydi."""
    raw = (url or "").strip().strip("\"'")
    if not raw:
        return ""
    if "#" in raw:
        raw = raw.split("#", 1)[0]
    for suffix in ("/api/tags", "/docs"):
        if raw.endswith(suffix):
            raw = raw[: -len(suffix)]
    return raw.rstrip("/")


def _ollama_signals(url: str) -> bool:
    """Ollama: /api/tags, :11434, /api/chat — port boshqacha bo'lsa ham."""
    raw = (url or "").strip().lower()
    if not raw:
        return False
    parsed = urlparse(raw.split("#", 1)[0])
    host = parsed.hostname or ""
    path = (parsed.path or "").rstrip("/")
    return (
        parsed.port == 11434
        or "ollama" in host
        or "/api/tags" in raw
        or path in {"/api/chat", "/api/generate", "/api/tags"}
        or path.startswith("/api/chat")
        or path.startswith("/api/generate")
    )


def _looks_ollama(url: str, model: str = "") -> bool:
    if _ollama_signals(url) or _ollama_signals(normalize_endpoint(url)):
        return True
    # gemma4:e4b, llama3.1:8b — Ollama teg uslubi, yo'lsiz LAN manzil
    name = (model or "").strip()
    if ":" in name and not _looks_openai(url):
        parsed = urlparse(normalize_endpoint(url))
        path = (parsed.path or "").rstrip("/")
        if parsed.netloc and path in {"", "/"}:
            return True
    return False


def _looks_openai_compat(url: str) -> bool:
    """LAN OpenAI-mos (vLLM / LM Studio / llama.cpp): /v1 yoki /v1/chat/completions."""
    if _looks_openai(url):
        return True
    raw = normalize_endpoint(url).lower()
    path = (urlparse(raw).path or "").rstrip("/")
    return path == "/v1" or path.startswith("/v1/")


def _is_deepcore_stt(url: str) -> bool:
    parsed = urlparse(normalize_endpoint(url))
    host = (parsed.hostname or "").lower()
    path = (parsed.path or "").rstrip("/") or "/"
    return host.endswith("deepcore.uz") and (
        path in _DEEPCORE_STT_PATHS or "/audio/transcriptions" in path or path.startswith("/transcribe")
    )


def _is_deepcore_translate(url: str) -> bool:
    """translate.deepcore.uz — NLLB, FLORES-200 kodlari (uz emas, uzn_Latn)."""
    parsed = urlparse(normalize_endpoint(url))
    host = (parsed.hostname or "").lower()
    if not host.endswith("deepcore.uz") or _is_deepcore_stt(url):
        return False
    path = (parsed.path or "").rstrip("/").lower()
    return host.startswith("translate.") or path in {"", "/translate"} or path.endswith("/translate")


# Deepcore /languages da yo'q yoki 422 beradigan kodlar
_DEEPCORE_LANG_FALLBACK = {
    "uz": "uzn_Latn",
    "uzb": "uzn_Latn",
    "tg": "tgk_Cyrl",
    "tj": "tgk_Cyrl",
    "tgk": "tgk_Cyrl",
    "tojik": "tgk_Cyrl",
    "tajik": "tgk_Cyrl",
    "kk": "kaz_Cyrl",
    "ky": "kir_Cyrl",
    "tk": "tuk_Latn",
    "auto": "",
    "uzn_Cyrl": "rus_Cyrl",
    "kaz_Latn": "kaz_Cyrl",
}
_TAJIK_ALIASES = {"tg", "tj", "tgk", "tojik", "tajik", "тоҷик", "тоҷикӣ", "tgk_cyrl"}


def _deepcore_nllb_langs(
    text: str, src: str, tgt: str, country: str = ""
) -> tuple[str, str]:
    """ISO / auto → Deepcore NLLB FLORES-200. Tojik: tgk_Cyrl. O'zbek maqsad: uzn_Latn."""
    from backend.services.nllb_service import ISO_TO_NLLB, TGT_UZBEK_LATIN, resolve_src_lang

    raw_tgt = (tgt or "").strip()
    tgt_key = raw_tgt.lower().replace("ʻ", "'").replace("‘", "'")
    if tgt_key in _TAJIK_ALIASES:
        mapped_tgt = "tgk_Cyrl"
    elif not raw_tgt or tgt_key in {"uz", "uzb", "uzbek", "o'zbek", "ozbek"}:
        mapped_tgt = TGT_UZBEK_LATIN
    elif "_" in raw_tgt:
        mapped_tgt = raw_tgt
    else:
        mapped_tgt = ISO_TO_NLLB.get(tgt_key, raw_tgt)
    mapped_tgt = _DEEPCORE_LANG_FALLBACK.get(mapped_tgt, mapped_tgt) or TGT_UZBEK_LATIN

    raw_src = (src or "").strip()
    src_key = raw_src.lower()
    if src_key in _TAJIK_ALIASES or (country or "").strip().lower() == "tj":
        if src_key in {"" , "auto"} or src_key in _TAJIK_ALIASES:
            raw_src = "tgk_Cyrl"
    mapped_src = resolve_src_lang(text, raw_src or "auto", country)
    mapped_src = _DEEPCORE_LANG_FALLBACK.get(mapped_src, mapped_src) or resolve_src_lang(
        text, "auto", country
    )
    if mapped_src in {"auto", "uz", "tg", "tj"} or "_" not in mapped_src:
        if (country or "").strip().lower() == "tj":
            mapped_src = "tgk_Cyrl"
        else:
            mapped_src = resolve_src_lang(text, "auto", country)
    return mapped_src, mapped_tgt


def _is_http_stt_url(url: str) -> bool:
    """Tashqi STT (Deepcore / Whisper-style) — multipart file."""
    low = normalize_endpoint(url).lower()
    return _is_deepcore_stt(low) or (
        "/audio/transcriptions" in low
        or low.endswith("/transcribe")
        or "/transcribe/" in low
        or "speach.deepcore" in low
        or "speech.deepcore" in low
    )


def _is_local_worker(url: str) -> bool:
    raw = (url or "").rstrip("/")
    return any(base and (raw == base or raw.startswith(base + "/")) for base in _LOCAL_BASES)


def is_local_endpoint(url: str) -> bool:
    """Mahalliy mikroserver manzilimi (Deepcore kabi tashqi API emas)."""
    return _is_local_worker(normalize_endpoint(url))


def _origin(url: str) -> str:
    parsed = urlparse(url)
    if not parsed.scheme or not parsed.netloc:
        return url.rstrip("/")
    return f"{parsed.scheme}://{parsed.netloc}"


def _has_resource_path(url: str) -> bool:
    path = (urlparse(url).path or "").strip("/")
    return bool(path)


def _join(base: str, path: str) -> str:
    return f"{base.rstrip('/')}{path if path.startswith('/') else '/' + path}"


def _resolve_url(endpoint: str, service: str, model: str = "") -> str:
    """To'liq URL: foydalanuvchi yo'l bersa — o'sha; aks holda xizmat yo'li qo'shiladi."""
    url = normalize_endpoint(endpoint)
    if not url:
        raise ServiceNotConfiguredError(SERVICE_NOT_CONFIGURED)
    if _looks_ollama(endpoint, model) or _looks_ollama(url, model):
        if service in {"summarization", "translation", "ocr", "chat"}:
            return _join(_origin(url), "/api/chat")
        return _join(_origin(url), "/api/tags")
    if _looks_openai_compat(endpoint) or _looks_openai_compat(url):
        if service == "transcription":
            path = (urlparse(url).path or "").rstrip("/").lower()
            # NeMo LAN: /v1/uz|en|ru/... yoki /transcribe/ru — til yo'lini saqlash
            if (
                "/audio/transcriptions" in path
                or path.startswith("/transcribe")
                or path in _DEEPCORE_STT_PATHS
            ):
                return url.rstrip("/")
            return _join(_origin(url), "/v1/audio/transcriptions")
        if service in {"summarization", "translation", "ocr", "chat"}:
            base = url if url.rstrip("/").endswith("/v1") else _origin(url)
            if "/v1" not in urlparse(base).path:
                base = _join(_origin(url), "/v1")
            return _join(base.rstrip("/"), "/chat/completions") if not base.endswith("/chat/completions") else base
    if _has_resource_path(url):
        return url.rstrip("/")
    suffix = _WORKER_PATHS.get(service, "")
    return _join(url, suffix) if suffix else url.rstrip("/")


def _ollama_pick_model(origin: str, requested: str = "") -> str:
    """/api/tags dan model tanlaydi — Gemma afzal, internet shart emas."""
    names: list[str] = []
    try:
        data = _http_json(_join(origin, "/api/tags"), None, method="GET", timeout=8)
        for item in data.get("models") or []:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or item.get("model") or "").strip()
            if name:
                names.append(name)
    except Exception:
        names = []
    req = (requested or "").strip()
    if req and (not names or req in names or any(n.startswith(req) or req in n for n in names)):
        return req
    for prefer in ("gemma4:e4b", "gemma4", "gemma3", "gemma2", "gemma"):
        for name in names:
            if name == prefer or name.startswith(prefer + ":") or name.startswith(prefer):
                return name
    if names:
        # embedding (bge-*) xulosa uchun emas
        chat = [n for n in names if not n.lower().startswith(("bge-", "nomic-", "mxbai-"))]
        return chat[0] if chat else names[0]
    return req or "gemma4:e4b"


def _extract_text(data: Any, keys: tuple[str, ...]) -> str:
    if data is None:
        return ""
    if isinstance(data, str):
        text = data.strip()
        if text.startswith(("Hypothesis(", "NBestHypotheses(", "tensor(", "array(")):
            return ""
        return text
    if isinstance(data, list):
        parts = [_extract_text(item, keys) for item in data]
        return "\n".join(p for p in parts if p).strip()
    if not isinstance(data, dict):
        return str(data).strip()
    for key in keys:
        if key in data and data[key] not in (None, ""):
            got = _extract_text(data[key], keys)
            if got:
                return got
    choices = data.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0] if isinstance(choices[0], dict) else {}
        msg = first.get("message") if isinstance(first, dict) else {}
        if isinstance(msg, dict):
            content = msg.get("content")
            if isinstance(content, str) and content.strip():
                return content.strip()
            if isinstance(content, list):
                bits: list[str] = []
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        bits.append(str(part.get("text") or ""))
                    elif isinstance(part, str):
                        bits.append(part)
                joined = "\n".join(b for b in bits if b).strip()
                if joined:
                    return joined
        if first.get("text"):
            return str(first["text"]).strip()
    msg = data.get("message")
    if isinstance(msg, dict):
        content = msg.get("content")
        if isinstance(content, str) and content.strip():
            return content.strip()
    resp = data.get("response")
    if isinstance(resp, str) and resp.strip():
        return resp.strip()
    return ""


def _headers(api_key: str, extra: dict[str, str] | None = None) -> dict[str, str]:
    headers = {
        "Accept": "application/json",
        "User-Agent": "summarizatsiya-ai-client/1.0",
    }
    if extra:
        headers.update(extra)
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
        headers["X-API-Key"] = api_key
    return headers


def _connect_error(url: str, exc: BaseException) -> RuntimeError:
    text = str(exc)
    low = (url or "").lower()
    if "deepcore.uz" in low and (
        "ssl" in text.lower() or "eof" in text.lower() or "104" in text or "reset" in text.lower()
    ):
        return RuntimeError(
            "Deepcore bu yo‘lni ochmaydi. Faqat uz, en, ru ishlaydi: "
            "https://speach.deepcore.uz/v1/uz/audio/transcriptions"
        )
    return RuntimeError(f"API manziliga ulanilmadi ({url}): {exc}")


def _http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    *,
    method: str = "POST",
    api_key: str = "",
    timeout: float = 30,
) -> dict[str, Any]:
    if _is_local_worker(url) and not api_key:
        from backend.services.rpc import rpc_json

        return rpc_json(url, payload, method=method, timeout=timeout)

    body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        method=method,
        headers=_headers(api_key, {"Content-Type": "application/json"}),
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            status = getattr(resp, "status", 200)
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:800]
        raise RuntimeError(f"API {exc.code}: {err_body or exc.reason}") from exc
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
        raise _connect_error(url, exc) from exc
    if not raw:
        return {"ok": True, "status": status}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {"text": raw, "status": status}
    if isinstance(parsed, dict):
        parsed.setdefault("status", status)
        return parsed
    return {"result": parsed, "status": status}


def _http_multipart(
    url: str,
    fields: dict[str, str],
    file_path: Path,
    *,
    field_name: str = "file",
    api_key: str = "",
    timeout: float = 900,
) -> dict[str, Any]:
    boundary = f"----AIBound{int(time.time() * 1000)}"
    mime = mimetypes.guess_type(str(file_path))[0] or "application/octet-stream"
    chunks: list[bytes] = []
    for key, value in fields.items():
        chunks.append(f"--{boundary}\r\n".encode())
        chunks.append(f'Content-Disposition: form-data; name="{key}"\r\n\r\n'.encode())
        chunks.append(f"{value}\r\n".encode())
    data = file_path.read_bytes()
    chunks.append(f"--{boundary}\r\n".encode())
    chunks.append(
        (
            f'Content-Disposition: form-data; name="{field_name}"; '
            f'filename="{file_path.name}"\r\n'
            f"Content-Type: {mime}\r\n\r\n"
        ).encode()
    )
    chunks.append(data)
    chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode())
    body = b"".join(chunks)
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers=_headers(api_key, {"Content-Type": f"multipart/form-data; boundary={boundary}"}),
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:800]
        raise RuntimeError(f"API {exc.code}: {err_body or exc.reason}") from exc
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
        raise _connect_error(url, exc) from exc
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {"text": raw}
    return parsed if isinstance(parsed, dict) else {"result": parsed}


def _audio_duration(path: Path) -> float:
    """Audio/video uzunligi (sekund). Aniqlanmasa 0.0."""
    try:
        import soundfile as sf

        info = sf.info(str(path))
        if info.samplerate:
            return float(info.frames) / float(info.samplerate)
    except Exception:
        pass
    try:
        import miniaudio

        decoded = miniaudio.decode_file(str(path))
        frames = len(decoded.samples) / max(int(decoded.nchannels), 1)
        return frames / float(decoded.sample_rate)
    except Exception:
        return 0.0


def _split_audio_for_stt(path: Path, seconds: float) -> list[Path]:
    """
    Uzun audioni 16 kHz mono WAV bo'laklarga ajratadi.

    Bo'lak chegarasi eng jim nuqtaga suriladi — so'z o'rtasidan kesilmasin.
    """
    import numpy as np
    import soundfile as sf

    data, sr = _read_audio_mono(path)
    if data is None or not sr:
        return []
    hop = int(seconds * sr)
    if data.size <= hop:
        return []
    search = int(min(2.0, seconds / 6.0) * sr)
    out: list[Path] = []
    start = 0
    while start < data.size:
        end = min(start + hop, data.size)
        if end < data.size and search > 0:
            window = data[max(end - search, start + 1) : end + search]
            if window.size:
                frame = max(int(0.02 * sr), 1)
                trimmed = window[: window.size - window.size % frame]
                if trimmed.size:
                    energy = np.abs(trimmed.reshape(-1, frame)).mean(axis=1)
                    end = max(end - search, start + 1) + int(energy.argmin()) * frame
        segment = data[start:end]
        if segment.size:
            tmp = Path(tempfile.mkstemp(suffix=".wav")[1])
            sf.write(str(tmp), segment, sr)
            out.append(tmp)
        start = end
    return out


def _read_audio_mono(path: Path):
    """Faylni 16 kHz mono float32 ga o'giradi (miniaudio yoki soundfile)."""
    import numpy as np

    def _mono(arr, channels: int):
        arr = np.asarray(arr, dtype="float32")
        if channels > 1 and arr.ndim == 1:
            arr = arr.reshape(-1, channels).mean(axis=1)
        elif arr.ndim > 1:
            arr = arr.mean(axis=1)
        if arr.size and float(np.max(np.abs(arr))) > 1.5:
            arr = arr / 32768.0
        return arr.astype("float32")

    def _to_target(arr, sr: int):
        if sr == AUDIO_SAMPLE_RATE:
            return arr, sr
        try:
            import librosa

            return librosa.resample(arr, orig_sr=sr, target_sr=AUDIO_SAMPLE_RATE), AUDIO_SAMPLE_RATE
        except Exception:
            return arr, sr

    try:
        import miniaudio

        decoded = miniaudio.decode_file(str(path))
        return _to_target(_mono(decoded.samples, int(decoded.nchannels)), int(decoded.sample_rate))
    except Exception:
        pass
    try:
        import soundfile as sf

        raw, sr = sf.read(str(path), always_2d=False)
        return _to_target(_mono(raw, 1), int(sr))
    except Exception as exc:
        logger.warning("Audio bo'laklash uchun o'qilmadi (%s): %s", path.name, exc)
        return None, 0


def _file_data_url(path: Path) -> str:
    mime = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


class AIServiceClient:
    """Sozlamalardagi 4 ta AI xizmatini chaqiradigan adapter."""

    not_configured_message = SERVICE_NOT_CONFIGURED

    def config(self, service: str, language: str = "auto", country: str = "") -> dict[str, str]:
        return resolve_service_config(_settings(), service, language, country)

    def is_ready(self, service: str, language: str = "auto", country: str = "") -> bool:
        try:
            cfg = self.config(service, language, country)
        except ValueError:
            return False
        return has_endpoint(cfg) or bool(cfg.get("api_key"))

    def summarize(self, text: str, model: str = "", country: str = "") -> str:
        cfg = _require(self.config("summarization", country=country))
        model = _pick_model(cfg, model)
        url = _resolve_url(cfg["endpoint"], "summarization", model)
        if _looks_ollama(cfg["endpoint"], model) or _looks_ollama(url, model):
            model = _ollama_pick_model(_origin(url), model)
        try:
            limit = int(cfg.get("context_limit") or "8192")
        except ValueError:
            limit = 8192
        clipped = text if len(text) <= limit * 4 else text[: max(1000, limit * 4)]

        if _looks_ollama(cfg["endpoint"], model) or _looks_ollama(url, model):
            payload = {
                "model": model or "gemma4:e4b",
                "stream": False,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Siz hujjat xulosasini to‘liq gaplar bilan, o‘zbek tilida yozasiz. "
                            "Joy nomlari o‘zbekcha: Eron (Iron/Iran emas), Tojikiston, BMT. "
                            "Sana va yilni matndagi raqam bilan yozing: 1993-yil 29-sentabr. "
                            "Yilni so‘z bilan yozmang. Matnda yo‘q kun va voqeani qo‘shmang."
                        ),
                    },
                    {"role": "user", "content": f"Quyidagi matnning xulosasini 5-8 ta to‘liq gapda yozing. Sanalarni raqam bilan qoldiring:\n\n{clipped}"},
                ],
            }
        elif _looks_openai(url) or "/chat/completions" in url:
            payload: dict[str, Any] = {
                "model": model or "gpt-4o-mini",
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Siz hujjat xulosasini to‘liq gaplar bilan, o‘zbek tilida yozasiz. "
                            "Joy nomlari o‘zbekcha: Eron (Iron/Iran emas), Tojikiston, BMT. "
                            "Sana va yilni matndagi raqam bilan yozing: 1993-yil 29-sentabr. "
                            "Yilni so‘z bilan yozmang. Matnda yo‘q kun va voqeani qo‘shmang."
                        ),
                    },
                    {"role": "user", "content": f"Quyidagi matnning xulosasini 5-8 ta to‘liq gapda yozing. Sanalarni raqam bilan qoldiring:\n\n{clipped}"},
                ],
                "max_tokens": min(2048, max(256, limit // 4)),
                "temperature": 0.2,
            }
        else:
            # Gemma /summarize eski promptni o'zida saqlaydi va yilni so'z bilan buzadi.
            # /complete so'rovdagi qoidani oladi.
            if url.rstrip("/").endswith("/summarize"):
                url = _join(_origin(url), "/complete")
                payload = {
                    "system": (
                        "Faqat o'zbek lotin alifbosida yoz. To'liq, tugallangan gaplar. "
                        "Sana va yilni MATNDAGI RAQAM bilan yoz: «1993-yil 29-sentabr», "
                        "«1997-yil iyun». Yilni so'z bilan yozma. "
                        "Matnda yo'q kun, oy, tashkilot va voqeani qo'shma. "
                        "Nutq, tashrif yoki qo'shilishni boshqa voqeaga almashtirma. "
                        "Joy nomlari: Eron, Tojikiston, BMT."
                    ),
                    "user": (
                        "Quyidagi matnning qisqacha mazmunini 5-8 ta to'liq gapda yoz. "
                        "Sanalarni raqam bilan, matndagidek qoldir.\n\n"
                        f"{clipped}\n\nXulosa:"
                    ),
                    "model": model,
                    "model_key": model,
                    "max_new_tokens": 512,
                }
            else:
                payload = {
                    "text": clipped,
                    "model": model,
                    "model_key": model,
                    "task": "summarize",
                    "context_limit": limit,
                }
        data = _http_json(url, payload, api_key=cfg["api_key"], timeout=MODEL_RPC_TIMEOUT)
        return _extract_text(data, ("summary", "text", "result", "content", "output"))

    def chat(
        self,
        question: str,
        context: str,
        country: str = "",
        *,
        prior_question: str = "",
    ) -> str:
        cfg = _require(self.config("summarization", country=country))
        model = cfg.get("model") or ""
        url = _resolve_url(cfg["endpoint"], "chat", model)
        from backend.config import RAG_CHAT_TEMPERATURE

        system = (
            "Siz FAQAT hujjatlar RAG KONTEKSTi bo'yicha javob berasiz. "
            "Ensiklopediya EMASSIZ. Kontekstda yo'q fakt, sabab, sana, "
            "ism yoki raqamni o'ylab yozmang. Javob BITTA paragraf: "
            "savolga tegishli faktlarni 2–5 to'liq gapda yig'ing. Ro'yxat "
            "va sarlavha yasamang. Sana va yilni kontekstdagi raqam bilan "
            "yozing, so'zga aylantirmang. «SAVOLGA ENG MOS JUMLAR» va shu "
            "savolni tushuntiradigan qo'shni jumlalardan foydalaning; "
            "aloqasiz bosh jumlani ko'chirmang. Aniq javob bo'lmasa: "
            "«Iltimos, ma'lumotlar asosida aniq savol bering — men aniq "
            "savolga aniq faktlar bilan javob berishga mo‘ljallanganman.» "
            "Javobni savol tilida yozing."
        )
        prior = (prior_question or "").strip()
        prior_block = f"Oldingi savol: {prior}\n" if prior else ""
        user = (
            f"KONTEKST:\n{context}\n\n"
            f"{prior_block}"
            f"SAVOL: {question}\n\n"
            "SAVOLGA bitta mazmunli paragraf yozing. Faqat KONTEKSTDA "
            "bor faktlar. Sanalarni raqam bilan qoldiring. Yangi ma'no "
            "qo'shmang. Ro'yxat yozmang."
        )
        max_tokens = int(LLM_MAX_NEW_TOKENS_CHAT)
        temp = float(RAG_CHAT_TEMPERATURE)
        target = url
        if _looks_ollama(cfg["endpoint"], model) or _looks_ollama(url, model):
            model = _ollama_pick_model(_origin(url), model)
            payload = {
                "model": model or "gemma4:e4b",
                "stream": False,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "options": {
                    "temperature": temp,
                    "num_predict": max_tokens,
                },
            }
        elif _looks_openai(url) or "/chat/completions" in url:
            payload: dict[str, Any] = {
                "model": model or "gpt-4o-mini",
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "temperature": temp,
                "max_tokens": max_tokens,
            }
        else:
            # Mahalliy Gemma /chat o'ziga yozilgan qisqa promptni ishlatadi.
            # /complete so'rovdagi paragraf qoidasini oladi — modelni qayta yuklamasdan.
            target = url
            if url.rstrip("/").endswith("/chat"):
                target = _join(_origin(url), "/complete")
                payload = {
                    "system": system,
                    "user": user,
                    "model": model,
                    "model_key": model,
                    "max_new_tokens": max_tokens,
                }
            else:
                payload = {
                    "question": question,
                    "context": context,
                    "model": model,
                    "model_key": model,
                }
                if prior:
                    payload["prior_question"] = prior
                target = url
        data = _http_json(target, payload, api_key=cfg["api_key"], timeout=MODEL_RPC_TIMEOUT)
        return _extract_text(data, ("reply", "text", "result", "content", "answer", "output"))

    def complete(self, system: str, user: str, country: str = "") -> str:
        """Xulosa API orqali erkin prompt (alifbo tuzatish)."""
        cfg = _require(self.config("summarization", country=country))
        model = _pick_model(cfg, "")
        url = _resolve_url(cfg["endpoint"], "summarization", model)
        if _looks_ollama(cfg["endpoint"], model) or _looks_ollama(url, model):
            model = _ollama_pick_model(_origin(url), model)
            data = _http_json(
                url,
                {
                    "model": model or "gemma4:e4b",
                    "stream": False,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                },
                api_key=cfg["api_key"],
                timeout=MODEL_RPC_TIMEOUT,
            )
            return _extract_text(data, ("text", "result", "content", "output", "response"))
        if _looks_openai(url) or "/chat/completions" in url:
            payload: dict[str, Any] = {
                "model": model or "gpt-4o-mini",
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "temperature": 0.1,
            }
            data = _http_json(url, payload, api_key=cfg["api_key"], timeout=MODEL_RPC_TIMEOUT)
            return _extract_text(data, ("text", "result", "content", "output"))
        complete_url = _join(_origin(url), "/complete")
        data = _http_json(
            complete_url,
            {"system": system, "user": user, "model": model, "model_key": model},
            api_key=cfg["api_key"],
            timeout=MODEL_RPC_TIMEOUT,
        )
        return _extract_text(data, ("text", "reply", "result", "content", "output"))

    def transcribe(
        self,
        filepath: str | Path,
        language: str = "auto",
        country: str = "",
    ) -> str:
        cfg = _require(self.config("transcription", language, country))
        url = rewrite_deepcore_stt_url(_resolve_url(cfg["endpoint"], "transcription"))
        path = Path(filepath)
        lang = (cfg.get("language") or language or "auto").strip() or "auto"
        model = _pick_model(cfg, "")

        if _is_local_worker(url):
            data = _http_json(
                url,
                {
                    "path": str(path),
                    "language": lang,
                    "model": model,
                    "model_key": model,
                    "country": country,
                },
                api_key=cfg["api_key"],
                timeout=MODEL_RPC_TIMEOUT,
            )
            return sanitize_transcription(
                _extract_text(data, ("text", "transcription", "result", "content"))
            )

        # Deepcore /v1/uz|en|ru/... faqat file qabul qiladi. "STT" kabi qisqa nom 404 beradi.
        fields: dict[str, str] = {}
        path_low = url.lower()
        lang_locked = any(p in path_low for p in ("/v1/uz/", "/v1/en/", "/v1/ru/", "/transcribe/"))
        generic_placeholder = model.lower() in {"stt", "asr", "whisper", "whisper-1", "model"}
        if not lang_locked and model and not generic_placeholder:
            fields["model"] = model
        if not lang_locked and lang in {"uz", "en", "ru"}:
            fields["language"] = lang
        if _looks_openai(url) and "model" not in fields:
            fields["model"] = model or "whisper-1"

        duration = _audio_duration(path)
        if duration > REMOTE_STT_MAX_SECONDS:
            parts = _split_audio_for_stt(path, REMOTE_STT_CHUNK_SECONDS)
            if parts:
                logger.info(
                    "Audio %.0f s — STT API uchun %s bo'lakka bo'linadi",
                    duration,
                    len(parts),
                )
                return self._transcribe_parts(parts, url, fields, cfg["api_key"])

        return self._transcribe_one(path, url, fields, cfg["api_key"])

    def _transcribe_parts(
        self,
        parts: list[Path],
        url: str,
        fields: dict[str, str],
        api_key: str,
    ) -> str:
        """Bo'laklarni ketma-ket yuborib, matnni birlashtiradi."""
        texts: list[str] = []
        try:
            for idx, part in enumerate(parts, start=1):
                piece = self._transcribe_one(part, url, fields, api_key)
                logger.info("Transkripsiya %s/%s (%s belgi)", idx, len(parts), len(piece))
                if piece and not looks_like_broken_transcription(piece):
                    texts.append(piece)
                elif piece:
                    logger.warning(
                        "Transkripsiya %s/%s yaroqsiz — o‘tkazib yuborildi",
                        idx,
                        len(parts),
                    )
        finally:
            for part in parts:
                part.unlink(missing_ok=True)
        return " ".join(texts).strip()

    @staticmethod
    def _transcribe_one(
        path: Path,
        url: str,
        fields: dict[str, str],
        api_key: str,
        attempts: int = 3,
    ) -> str:
        """Bitta faylni yuboradi; ulanish uzilsa qayta uriniladi."""
        last: Exception | None = None
        for attempt in range(1, attempts + 1):
            try:
                data = _http_multipart(
                    url,
                    fields,
                    path,
                    api_key=api_key,
                    timeout=MODEL_RPC_TIMEOUT,
                )
                raw = _extract_text(data, ("text", "transcription", "result", "content"))
                if has_junk_repr(raw):
                    logger.warning(
                        "STT API matn o'rniga obyekt qaytardi (%s) — tashlanadi", path.name
                    )
                    return ""
                return salvage_transcription(raw) or sanitize_transcription(raw)
            except Exception as exc:
                last = exc
                if attempt < attempts:
                    logger.warning(
                        "STT %s-urinish muvaffaqiyatsiz (%s), qayta uriniladi",
                        attempt,
                        str(exc)[:120],
                    )
                    time.sleep(2.0 * attempt)
        raise last if last else RuntimeError("STT so'rovi bajarilmadi")

    def translate(
        self,
        text: str,
        *,
        source_lang: str = "",
        target_lang: str = "",
        country: str = "",
        model: str = "",
    ) -> str:
        cfg = _require(self.config("translation", country=country))
        model = _pick_model(cfg, model)
        url = _resolve_url(cfg["endpoint"], "translation", model)
        src = (source_lang or cfg.get("source_lang") or "auto").strip() or "auto"
        tgt = (target_lang or cfg.get("target_lang") or "uz").strip() or "uz"

        if _looks_ollama(cfg["endpoint"], model) or _looks_ollama(url, model):
            model = _ollama_pick_model(_origin(url), model)
            src, tgt = _deepcore_nllb_langs(text, src, tgt, country)
            payload = {
                "model": model or "gemma4:e4b",
                "stream": False,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            f"Matnni {tgt} tiliga tarjima qiling. "
                            "Faqat tarjimani qaytaring, izoh qo‘shmang."
                        ),
                    },
                    {"role": "user", "content": text},
                ],
            }
        elif _looks_openai(url) or "/chat/completions" in url:
            payload: dict[str, Any] = {
                "model": model or "gpt-4o-mini",
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            f"Matnni {tgt} tiliga tarjima qiling. "
                            "Faqat tarjimani qaytaring, izoh qo‘shmang."
                        ),
                    },
                    {"role": "user", "content": text},
                ],
                "temperature": 0.1,
            }
        elif _is_deepcore_translate(url):
            src, tgt = _deepcore_nllb_langs(text, src, tgt, country)
            logger.info("Deepcore tarjima %s → %s", src, tgt)
            payload = {
                "text": text,
                "source_lang": src,
                "target_lang": tgt,
            }
        else:
            payload = {
                "text": text,
                "src_lang": src,
                "tgt_lang": tgt,
                "source_lang": src,
                "target_lang": tgt,
                "country": country,
                "model": model,
                "model_key": model,
            }
        data = _http_json(url, payload, api_key=cfg["api_key"], timeout=MODEL_RPC_TIMEOUT)
        return _extract_text(data, ("translation", "text", "result", "content", "output"))

    def ocr(
        self,
        filepath: str | Path,
        vision_params: str = "",
        model: str = "",
        country: str = "",
    ) -> str:
        path = Path(filepath)
        suffix = path.suffix.lower()
        # Oddiy matn/Word — tashqi OCR shart emas
        if suffix in {".txt", ".md", ".rtf", ".docx"}:
            from backend.services.ocr_parser import ocr_parser

            return ocr_parser.extract(path)

        cfg = _require(self.config("ocr", country=country))
        url = _resolve_url(cfg["endpoint"], "ocr")
        model = _pick_model(cfg, model)
        vision = vision_params or cfg.get("vision_params") or ""

        if _is_local_worker(url) or url.rstrip("/").endswith("/extract"):
            payload: dict[str, Any] = {
                "path": str(path),
                "model": model,
                "model_key": model,
                "vision_params": vision,
            }
            data = _http_json(url, payload, api_key=cfg["api_key"], timeout=MODEL_RPC_TIMEOUT)
            text = _extract_text(data, ("text", "result", "content", "output"))
            if text:
                return text
            from backend.services.ocr_parser import ocr_parser

            return ocr_parser.extract(path)

        if _looks_openai(url) or "/chat/completions" in url:
            instruction = vision or "Rasmdagi barcha matnni aniq ko‘chirib yozing. Izoh qo‘shmang."
            payload = {
                "model": model or "gpt-4o-mini",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": instruction},
                            {"type": "image_url", "image_url": {"url": _file_data_url(path)}},
                        ],
                    }
                ],
                "max_tokens": 4096,
            }
            data = _http_json(url, payload, api_key=cfg["api_key"], timeout=MODEL_RPC_TIMEOUT)
            return _extract_text(data, ("text", "result", "content", "output"))

        data = _http_multipart(
            url,
            {"model": model, "vision_params": vision},
            path,
            api_key=cfg["api_key"],
            timeout=MODEL_RPC_TIMEOUT,
        )
        return _extract_text(data, ("text", "result", "content", "output"))

    def test_connection(
        self,
        service: str,
        *,
        language: str = "auto",
        endpoint: str = "",
        api_key: str = "",
        model: str = "",
    ) -> dict[str, Any]:
        """
        Saqlanmagan (modal) qiymatlar bilan ham tekshiradi.

        Avval /health yoki /status, so‘ng /v1/models, oxirida asosiy URL.
        """
        sid = (service or "").strip().lower()
        draft_endpoint = rewrite_deepcore_stt_url(normalize_endpoint(endpoint))
        draft_key = (api_key or "").strip()
        if not draft_endpoint:
            try:
                cfg = self.config(sid, language)
            except ValueError as exc:
                return {"ok": False, "message": str(exc)}
            draft_endpoint = cfg.get("endpoint") or ""
            draft_key = draft_key or cfg.get("api_key") or ""
            model = model or cfg.get("model") or ""
        if not draft_endpoint:
            return {"ok": False, "message": SERVICE_NOT_CONFIGURED}

        # Lokal worker fayl kelganda ko'tariladi — hozir o'chiq bo'lsa ham xato emas
        if sid == "transcription" and is_local_endpoint(draft_endpoint):
            return {
                "ok": True,
                "message": "Shu kompyuterdagi Seamless — fayl kelganda avtomatik ko‘tariladi",
                "url": draft_endpoint,
                "model": model or "seamless-m4t-v2",
            }

        # Lokal OCR: /health yetarli emas — model diskda/xotirada bormi?
        if sid == "ocr" and is_local_endpoint(draft_endpoint):
            started = time.perf_counter()
            try:
                data = _http_json(
                    _join(_origin(draft_endpoint), "/status"),
                    None,
                    method="GET",
                    api_key=draft_key,
                    timeout=8,
                )
                ms = int((time.perf_counter() - started) * 1000)
                ready = bool(isinstance(data, dict) and data.get("ready"))
                if ready:
                    return {
                        "ok": True,
                        "message": "Surya OCR model yuklangan",
                        "latency_ms": ms,
                        "url": draft_endpoint,
                        "model": model or "surya",
                        "detail": data if isinstance(data, dict) else {},
                    }
                err = ""
                if isinstance(data, dict):
                    err = str(data.get("error") or "")
                return {
                    "ok": False,
                    "message": (
                        "OCR worker ochiq, lekin model yo‘q. "
                        "Yuklang: `.venv/bin/python -u scripts/download_models.py surya`"
                        + (f" ({err})" if err else "")
                    ),
                    "latency_ms": ms,
                    "url": draft_endpoint,
                    "model": model or "surya",
                    "detail": data if isinstance(data, dict) else {},
                }
            except Exception as exc:
                return {
                    "ok": False,
                    "message": f"OCR worker bilan ulanish yo‘q: {exc}"[:400],
                    "url": draft_endpoint,
                    "model": model or "surya",
                }

        # Deepcore STT yo'llari ma'lum — GET 404 chiqmasin
        if sid == "transcription" and _is_deepcore_stt(draft_endpoint):
            origin = _origin(draft_endpoint)
            started = time.perf_counter()
            try:
                data = _http_json(
                    _join(origin, "/health"), None, method="GET", api_key=draft_key, timeout=8
                )
                ms = int((time.perf_counter() - started) * 1000)
                return {
                    "ok": True,
                    "message": "Deepcore STT manzili to‘g‘ri (faqat uz/en/ru)",
                    "latency_ms": ms,
                    "url": draft_endpoint,
                    "model": model,
                    "detail": {"status": data.get("status")},
                }
            except Exception:
                return {
                    "ok": True,
                    "message": (
                        "Deepcore STT manzili to‘g‘ri. "
                        "Ulanishni tekshirish GET qiladi; transkripsiya POST / file bilan ishlaydi."
                    ),
                    "url": draft_endpoint,
                    "model": model,
                }

        origin = _origin(draft_endpoint)
        candidates: list[tuple[str, str]] = [
            (_join(origin, "/health"), "GET"),
            (_join(origin, "/healthz"), "GET"),
        ]
        if _looks_ollama(draft_endpoint, model):
            candidates = [
                (_join(origin, "/api/tags"), "GET"),
                (_join(origin, "/api/version"), "GET"),
            ]
        if _looks_openai_compat(draft_endpoint) or draft_key:
            candidates.append((_join(origin, "/v1/models"), "GET"))
        if not _is_http_stt_url(draft_endpoint):
            candidates.append((draft_endpoint.rstrip("/"), "GET"))
        seen: set[str] = set()
        last_error = "Ulanib bo‘lmadi"
        started = time.perf_counter()
        for url, method in candidates:
            if url in seen:
                continue
            seen.add(url)
            try:
                data = _http_json(url, None, method=method, api_key=draft_key, timeout=8)
                ms = int((time.perf_counter() - started) * 1000)
                models = []
                if isinstance(data, dict):
                    for item in data.get("models") or []:
                        if isinstance(item, dict):
                            name = str(item.get("name") or item.get("model") or "").strip()
                            if name:
                                models.append(name)
                picked = model
                if _looks_ollama(draft_endpoint, model) and not picked:
                    picked = _ollama_pick_model(origin, model)
                detail = {
                    k: data.get(k)
                    for k in ("ready", "status", "backend", "model_key")
                    if isinstance(data, dict) and k in data
                }
                if models:
                    detail["models"] = models
                return {
                    "ok": True,
                    "message": (
                        "Ulanish muvaffaqiyatli"
                        + (f". Modellar: {', '.join(models[:8])}" if models else "")
                    ),
                    "latency_ms": ms,
                    "url": url,
                    "model": picked or model,
                    "detail": detail,
                }
            except Exception as exc:
                last_error = str(exc)[:400]
        # STT endpoint faqat POST — GET 404/405 bo'lishi normal
        if _is_http_stt_url(draft_endpoint) and any(code in last_error for code in ("404", "405")):
            return {
                "ok": True,
                "message": "Endpoint topildi (transkripsiya POST orqali ishlaydi)",
                "url": draft_endpoint,
                "model": model,
            }
        hint = ""
        if "404" in last_error:
            hint = (
                " 404 — manzil yoki model topilmadi. Deepcore uchun model nomi "
                "`nvidia/stt_uz_fastconformer_hybrid_large_pc` (STT emas)."
            )
        return {"ok": False, "message": last_error + hint, "url": draft_endpoint}


ai_client = AIServiceClient()


def services_snapshot() -> dict[str, Any]:
    return parse_ai_services(_settings())
