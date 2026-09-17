"""
To'rtta AI xizmati sozlamalari: xulosa, transkripsiya, tarjima, OCR.

Saqlash: SQLite `settings.ai_services` (JSON).
Holat: API kaliti bor — «Sozlangan»; yo'q — «Sozlanmagan».
Chaqiriq: endpoint (va transkripsiyada til) bo'lsa, o'sha manzilga yuboriladi.
"""

from __future__ import annotations

import json
import os
from copy import deepcopy
from typing import Any
from urllib.parse import urlparse, urlunparse

from backend.config import (
    ASR_LANGUAGES,
    COUNTRY_KEYS,
    LAN_STT_BASE_URL,
    LLM_SERVER_URL,
    OCR_SERVER_URL,
    OLLAMA_BASE_URL,
    OLLAMA_CHAT_MODEL,
    SEAMLESS_SERVER_URL,
    TRANSLATION_SERVER_URL,
)


def use_offline_local() -> bool:
    """
    Loyihadagi lokal workerlar (Gemma / Seamless / NLLB / Surya) default.

    DOC_USE_LAN_AI=1 — LAN Ollama/NeMo defaultiga o'tadi.
    DOC_OFFLINE_LOCAL yoki DOC_FORCE_LOCAL_AI — aniq lokal.
    """
    if os.environ.get("DOC_USE_LAN_AI", "").strip().lower() in {"1", "true", "yes", "on"}:
        return False
    for key in ("DOC_OFFLINE_LOCAL", "DOC_FORCE_LOCAL_AI"):
        if os.environ.get(key, "").strip().lower() in {"1", "true", "yes", "on"}:
            return True
    # Shu loyiha defaulti — models/ ostidagi workerlar
    return True


AI_SERVICE_IDS = ("summarization", "transcription", "translation", "ocr")

SERVICE_NOT_CONFIGURED = (
    "Ushbu xizmatdan foydalanish uchun avval Sozlamalar bo'limida API kiriting"
)

SERVICE_META: dict[str, dict[str, str]] = {
    "summarization": {
        "label": "Xulosa",
        "hint": (
            f"Shu kompyuter · Gemma ({LLM_SERVER_URL}, model: gemma-4)"
            if use_offline_local()
            else f"LAN Ollama ({OLLAMA_BASE_URL}) — model: {OLLAMA_CHAT_MODEL}"
        ),
    },
    "transcription": {
        "label": "Transkripsiya",
        "hint": (
            f"Shu kompyuter · SeamlessM4T ({SEAMLESS_SERVER_URL})"
            if use_offline_local()
            else f"LAN NeMo STT ({LAN_STT_BASE_URL}) — uz/en/ru FastConformer"
        ),
    },
    "translation": {
        "label": "Tarjima",
        "hint": (
            f"Shu kompyuter · NLLB ({TRANSLATION_SERVER_URL}, model: nllb-200)"
            if use_offline_local()
            else f"LAN Ollama ({OLLAMA_CHAT_MODEL}). Tojik: Source=tgk_Cyrl → Target=uzn_Latn"
        ),
    },
    "ocr": {
        "label": "OCR",
        "hint": "Mahalliy Surya OCR worker — tashqi API shart emas",
    },
}

# Davlat → NeMo STT til yo'li (serverda faqat uz/en/ru bor)
COUNTRY_STT_PATH_LANG: dict[str, str] = {
    "uz": "uz",
    "kz": "ru",
    "tj": "ru",
    "kg": "ru",
    "tm": "ru",
    "af": "en",
}

# NeMo da yo'q tillar — lokal SeamlessM4T (tgk/kaz/kir/...)
COUNTRY_USE_SEAMLESS_STT: frozenset[str] = frozenset({"tj"})


def default_ollama_endpoint(model: str = "") -> dict[str, str]:
    """LAN Ollama (xulosa / tarjima / chat)."""
    return {
        "endpoint": OLLAMA_BASE_URL,
        "api_key": "",
        "model": (model or OLLAMA_CHAT_MODEL).strip() or OLLAMA_CHAT_MODEL,
    }


def default_stt_endpoint(country: str = "") -> dict[str, str]:
    """
    Transkripsiya manzili.

    Offline: barcha davlatlar — lokal SeamlessM4T v2.
    Online/LAN: Tojik Seamless; boshqalar NeMo /v1/{uz|en|ru}/...
    """
    key = (country or "").strip().lower()
    if use_offline_local() or key in COUNTRY_USE_SEAMLESS_STT:
        return {
            "endpoint": SEAMLESS_SERVER_URL,
            "api_key": "",
            "model": "seamless-m4t-v2",
        }
    if key in {"uz", "en", "ru"}:
        code = key
    else:
        code = COUNTRY_STT_PATH_LANG.get(key, "uz")
    return {
        "endpoint": f"{LAN_STT_BASE_URL}/v1/{code}/audio/transcriptions",
        "api_key": "",
        "model": "",
    }


def offline_local_endpoint(service: str, country: str = "") -> dict[str, str]:
    """Docker / yopiq serverdagi lokal worker manzillari."""
    langs = translation_lang_defaults(country)
    if service == "summarization":
        return {
            "endpoint": LLM_SERVER_URL,
            "api_key": "",
            "model": "gemma-4",
            "context_limit": "8192",
        }
    if service == "transcription":
        return {
            "endpoint": SEAMLESS_SERVER_URL,
            "api_key": "",
            "model": "seamless-m4t-v2",
        }
    if service == "translation":
        return {
            "endpoint": TRANSLATION_SERVER_URL,
            "api_key": "",
            "model": "nllb-200",
            "source_lang": langs["source_lang"],
            "target_lang": langs["target_lang"],
        }
    if service == "ocr":
        return {
            "endpoint": OCR_SERVER_URL,
            "api_key": "",
            "model": "surya",
            "vision_params": "",
        }
    return _blank_endpoint()

FOLDER_AI_INHERIT = ""
FOLDER_AI_USE_API = "__api__"

# Deepcore / NLLB: Tojik = tgk_Cyrl
TAJIK_NLLB = "tgk_Cyrl"
TAJIK_LANG_ALIASES = {"tg", "tj", "tgk", "tojik", "tajik", "тоҷик", "тоҷикӣ"}

# Davlat → tarjima tillari (Deepcore FLORES-200)
COUNTRY_TRANSLATION_LANGS: dict[str, dict[str, str]] = {
    "tj": {"source_lang": TAJIK_NLLB, "target_lang": "uzn_Latn"},
}


def translation_lang_defaults(country: str = "") -> dict[str, str]:
    """Davlat uchun Source / Target. Tojikiston — tgk_Cyrl → uzn_Latn."""
    spec = COUNTRY_TRANSLATION_LANGS.get((country or "").strip().lower())
    if spec:
        return dict(spec)
    return {"source_lang": "auto", "target_lang": "uz"}


def normalize_translation_lang(value: str, *, role: str = "source", country: str = "") -> str:
    """ISO / nom / qisqa kod → Deepcore FLORES. Tojik har doim tgk_Cyrl."""
    raw = "" if value is None else str(value).strip()
    key = raw.lower().replace("ʻ", "'").replace("‘", "'")
    if key in TAJIK_LANG_ALIASES or key == "tgk_cyrl":
        return TAJIK_NLLB
    defaults = translation_lang_defaults(country)
    if role == "source":
        if (country or "").strip().lower() == "tj" and key in {"", "auto"}:
            return TAJIK_NLLB
        return raw or defaults["source_lang"]
    if key in {"uz", "uzb", "uzbek", "o'zbek", "ozbek"}:
        return "uzn_Latn"
    return raw or defaults["target_lang"]


# Davlat → tavsiya etiladigan transkripsiya tili
COUNTRY_TRANSCRIPTION_LANG: dict[str, str] = {
    "uz": "uz",
    "kz": "kk",
    "tj": "tg",
    "kg": "ky",
    "tm": "tr",
    "af": "ar",
}

# Transkripsiya tillari: avval standart, so'ng aniq tillar
TRANSCRIPTION_LANGS: dict[str, str] = {
    "auto": "Standart (barcha tillar)",
    **{k: v for k, v in ASR_LANGUAGES.items() if k != "auto"},
}


def _blank_endpoint() -> dict[str, str]:
    return {"endpoint": "", "api_key": "", "model": ""}


def default_ai_services() -> dict[str, Any]:
    """
    Standart AI sozlamalari.

    DOC_OFFLINE_LOCAL=1: lokal Gemma / Seamless / NLLB / Surya.
    Aks holda: LAN Ollama + NeMo STT (ixtiyoriy).
    """
    if use_offline_local():
        langs = {code: _blank_endpoint() for code in TRANSCRIPTION_LANGS}
        stt = offline_local_endpoint("transcription")
        for code in ("auto", "uz", "ru", "en", "tg", "kk", "ky"):
            if code in langs:
                langs[code] = dict(stt)
        return {
            "summarization": offline_local_endpoint("summarization"),
            "transcription": {"languages": langs},
            "translation": offline_local_endpoint("translation"),
            "ocr": offline_local_endpoint("ocr"),
        }

    langs = {code: _blank_endpoint() for code in TRANSCRIPTION_LANGS}
    for code in ("auto", "uz", "ru", "en"):
        if code in langs or code == "auto":
            stt = default_stt_endpoint("uz" if code == "auto" else code)
            langs[code] = stt
    ollama = default_ollama_endpoint()
    return {
        "summarization": {
            **ollama,
            "context_limit": "8192",
        },
        "transcription": {"languages": langs},
        "translation": {
            **ollama,
            "source_lang": "auto",
            "target_lang": "uz",
        },
        "ocr": {
            "endpoint": OCR_SERVER_URL,
            "api_key": "",
            "model": "surya",
            "vision_params": "",
        },
    }


def dumps_ai_services(data: dict[str, Any] | None = None) -> str:
    """JSON qatoriga yozadi."""
    return json.dumps(data or default_ai_services(), ensure_ascii=False)


def ensure_priority_country_local_ai(countries: tuple[str, ...] = ("uz", "tj")) -> dict[str, Any]:
    """
    Oʻzbekiston / Tojikiston uchun 4 ta AI xizmatini lokal workerlarga bogʻlaydi
    va SQLite ga yozadi.
    """
    from backend.database import get_all_settings, set_setting

    settings = get_all_settings()
    current = parse_country_services(settings)
    for code in countries:
        key = (code or "").strip().lower()
        if key not in COUNTRY_KEYS:
            continue
        current[key] = {
            "summarization": offline_local_endpoint("summarization", key),
            "transcription": offline_local_endpoint("transcription", key),
            "translation": offline_local_endpoint("translation", key),
            "ocr": offline_local_endpoint("ocr", key),
        }
    set_setting("ai_country_services", dumps_ai_services(current))
    return {c: current.get(c) for c in countries}


def _as_str(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


DEEPCORE_STT_LANGS = ("uz", "en", "ru")


def rewrite_deepcore_stt_url(url: str) -> str:
    """
    Deepcore faqat uz/en/ru. /v1/tg/ yoki /v1/kk/ kabi yo'llar SSL ni uzadi.
    Noma'lum til kodini uz ga almashtiramiz.
    """
    raw = _as_str(url).rstrip("/")
    if "deepcore.uz" not in raw.lower():
        return raw
    parsed = urlparse(raw)
    parts = [p for p in (parsed.path or "").split("/") if p]
    changed = False
    if (
        len(parts) >= 4
        and parts[0].lower() == "v1"
        and parts[2].lower() == "audio"
        and parts[3].lower() == "transcriptions"
    ):
        code = parts[1].lower()
        if code not in DEEPCORE_STT_LANGS:
            parts[1] = "uz"
            changed = True
    elif len(parts) == 2 and parts[0].lower() == "transcribe":
        if parts[1].lower() not in DEEPCORE_STT_LANGS:
            parts = ["transcribe"]
            changed = True
    if not changed:
        return raw
    path = "/" + "/".join(parts)
    return urlunparse((parsed.scheme, parsed.netloc, path, "", parsed.query, ""))


def _normalize_saved_endpoint(url: str) -> str:
    """Saqlashda /docs va /api/tags ni olib tashlaydi — LAN Ollama ham ishlaydi."""
    raw = rewrite_deepcore_stt_url(_as_str(url))
    if "#" in raw:
        raw = raw.split("#", 1)[0]
    for suffix in ("/api/tags", "/docs"):
        if raw.endswith(suffix):
            raw = raw[: -len(suffix)]
    return raw.rstrip("/")


def _clean_endpoint_cfg(raw: Any, extra: dict[str, str] | None = None) -> dict[str, str]:
    src = raw if isinstance(raw, dict) else {}
    out = {
        "endpoint": _normalize_saved_endpoint(src.get("endpoint")),
        "api_key": _as_str(src.get("api_key")),
        "model": _as_str(src.get("model")),
    }
    if extra:
        for key, fallback in extra.items():
            out[key] = _as_str(src.get(key)) or fallback
    return out


def _filled_endpoint_cfg(
    default: dict[str, Any],
    raw: Any,
    extra: dict[str, str] | None = None,
) -> dict[str, Any]:
    """
    Saqlangan qiymat bo'sh bo'lsa LAN defaultni saqlaydi.
    Foydalanuvchi ataylab to'ldirgan endpoint/model ustunlik qiladi.
    """
    cleaned = _clean_endpoint_cfg(raw, extra)
    out = dict(default)
    if cleaned.get("endpoint") or cleaned.get("api_key"):
        out["endpoint"] = cleaned.get("endpoint") or out.get("endpoint", "")
        out["api_key"] = cleaned.get("api_key", "")
        if cleaned.get("model"):
            out["model"] = cleaned["model"]
    elif cleaned.get("model"):
        out["model"] = cleaned["model"]
    if extra:
        for key, fallback in extra.items():
            out[key] = cleaned.get(key) or out.get(key) or fallback
    return out


def parse_ai_services(settings: dict[str, Any] | None = None) -> dict[str, Any]:
    """Sozlamalardan to'liq, tozalangan AI konfiguratsiyasini qaytaradi."""
    base = default_ai_services()
    raw = (settings or {}).get("ai_services")
    data: Any = raw
    if isinstance(raw, str) and raw.strip():
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = {}
    if not isinstance(data, dict):
        data = {}

    base["summarization"] = _filled_endpoint_cfg(
        base["summarization"],
        data.get("summarization"),
        {"context_limit": "8192"},
    )
    base["translation"] = _filled_endpoint_cfg(
        base["translation"],
        data.get("translation"),
        {"source_lang": "auto", "target_lang": "uz"},
    )
    base["ocr"] = _filled_endpoint_cfg(
        base["ocr"],
        data.get("ocr"),
        {"vision_params": "", "model": "surya"},
    )

    incoming_tr = data.get("transcription")
    langs_in: dict[str, Any] = {}
    if isinstance(incoming_tr, dict):
        maybe_langs = incoming_tr.get("languages")
        if isinstance(maybe_langs, dict):
            langs_in = maybe_langs
        else:
            langs_in = {
                k: v for k, v in incoming_tr.items() if isinstance(v, dict) and k != "languages"
            }
    merged_langs = base["transcription"]["languages"]
    for code in TRANSCRIPTION_LANGS:
        if code in langs_in:
            merged_langs[code] = _filled_endpoint_cfg(merged_langs.get(code, _blank_endpoint()), langs_in[code])
    for code, cfg in langs_in.items():
        if code not in merged_langs and isinstance(cfg, dict):
            merged_langs[code] = _filled_endpoint_cfg(_blank_endpoint(), cfg)
    base["transcription"] = {"languages": merged_langs}
    return base


def has_api_key(cfg: dict[str, Any] | None) -> bool:
    """Badge: API kaliti kiritilganmi."""
    return bool(_as_str((cfg or {}).get("api_key")))


def has_endpoint(cfg: dict[str, Any] | None) -> bool:
    """Chaqiriq: manzil kiritilganmi."""
    return bool(_as_str((cfg or {}).get("endpoint")))


def transcription_languages(services: dict[str, Any] | None = None) -> dict[str, dict[str, str]]:
    block = (services or {}).get("transcription") or {}
    langs = block.get("languages") if isinstance(block, dict) else {}
    return langs if isinstance(langs, dict) else {}


def resolve_transcription_config(
    services: dict[str, Any],
    language: str = "auto",
) -> dict[str, str]:
    """
    Tanlangan til konfiguratsiyasi.

    Tartib: aniq til → auto/standart → birinchi sozlangan til.
    """
    langs = transcription_languages(services)
    lang = (language or "auto").strip().lower() or "auto"
    for key in (lang, "auto"):
        cfg = langs.get(key)
        if isinstance(cfg, dict) and (has_endpoint(cfg) or has_api_key(cfg)):
            return {
                "endpoint": _as_str(cfg.get("endpoint")),
                "api_key": _as_str(cfg.get("api_key")),
                "model": _as_str(cfg.get("model")),
                "language": key,
            }
    for key, cfg in langs.items():
        if isinstance(cfg, dict) and (has_endpoint(cfg) or has_api_key(cfg)):
            return {
                "endpoint": _as_str(cfg.get("endpoint")),
                "api_key": _as_str(cfg.get("api_key")),
                "model": _as_str(cfg.get("model")),
                "language": str(key),
            }
    empty = langs.get(lang) if isinstance(langs.get(lang), dict) else _blank_endpoint()
    return {
        "endpoint": _as_str(empty.get("endpoint")),
        "api_key": _as_str(empty.get("api_key")),
        "model": _as_str(empty.get("model")),
        "language": lang,
    }


def empty_country_bundle(country: str = "") -> dict[str, Any]:
    """Bitta davlat uchun 4 ta AI xizmati."""
    if use_offline_local():
        return {
            "summarization": offline_local_endpoint("summarization", country),
            "transcription": offline_local_endpoint("transcription", country),
            "translation": offline_local_endpoint("translation", country),
            "ocr": offline_local_endpoint("ocr", country),
        }
    langs = translation_lang_defaults(country)
    ollama = default_ollama_endpoint()
    return {
        "summarization": {
            **ollama,
            "context_limit": "8192",
        },
        "transcription": default_stt_endpoint(country),
        "translation": {
            **ollama,
            "source_lang": langs["source_lang"],
            "target_lang": langs["target_lang"],
        },
        "ocr": {
            "endpoint": OCR_SERVER_URL,
            "api_key": "",
            "model": "surya",
            "vision_params": "",
        },
    }


def _clean_country_bundle(raw: Any, country: str = "") -> dict[str, Any]:
    base = empty_country_bundle(country)
    src = raw if isinstance(raw, dict) else {}
    langs = translation_lang_defaults(country)
    base["summarization"] = _filled_endpoint_cfg(
        base["summarization"],
        src.get("summarization"),
        {"context_limit": "8192"},
    )
    # Davlat transkripsiyasi — bitta API (til tab emas)
    tr = src.get("transcription")
    if isinstance(tr, dict) and isinstance(tr.get("languages"), dict):
        langs_tr = tr["languages"]
        picked = langs_tr.get("auto") or next(iter(langs_tr.values()), {})
        base["transcription"] = _filled_endpoint_cfg(base["transcription"], picked)
    else:
        base["transcription"] = _filled_endpoint_cfg(base["transcription"], tr)
    base["translation"] = _filled_endpoint_cfg(
        base["translation"],
        src.get("translation"),
        {"source_lang": langs["source_lang"], "target_lang": langs["target_lang"]},
    )
    trans = base["translation"]
    trans["source_lang"] = normalize_translation_lang(
        trans.get("source_lang"), role="source", country=country
    )
    trans["target_lang"] = normalize_translation_lang(
        trans.get("target_lang"), role="target", country=country
    )
    base["ocr"] = _filled_endpoint_cfg(
        base["ocr"],
        src.get("ocr"),
        {"vision_params": "", "model": "surya"},
    )
    if not base["ocr"].get("endpoint"):
        base["ocr"]["endpoint"] = OCR_SERVER_URL
    if not base["ocr"].get("model"):
        base["ocr"]["model"] = "surya"
    return base


def parse_country_services(settings: dict[str, Any] | None = None) -> dict[str, Any]:
    """Davlat → 4 AI xizmati."""
    out = {key: empty_country_bundle(key) for key in sorted(COUNTRY_KEYS)}
    raw = (settings or {}).get("ai_country_services")
    data: Any = raw
    if isinstance(raw, str) and raw.strip():
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = {}
    if not isinstance(data, dict):
        return out
    for key, bundle in data.items():
        code = _as_str(key).lower()
        if not code:
            continue
        out[code] = _clean_country_bundle(bundle, country=code)
    return out


def country_bundle(settings: dict[str, Any], country: str) -> dict[str, Any]:
    code = (country or "").strip().lower()
    return parse_country_services(settings).get(code) or empty_country_bundle(code)


def _bundle_service_cfg(bundle: dict[str, Any], service: str, country: str = "") -> dict[str, str]:
    sid = (service or "").strip().lower()
    cfg = bundle.get(sid) if isinstance(bundle.get(sid), dict) else {}
    out = {
        "endpoint": _as_str(cfg.get("endpoint")),
        "api_key": _as_str(cfg.get("api_key")),
        "model": _as_str(cfg.get("model")),
    }
    if sid == "summarization":
        out["context_limit"] = _as_str(cfg.get("context_limit")) or "8192"
    if sid == "translation":
        out["source_lang"] = normalize_translation_lang(
            cfg.get("source_lang"), role="source", country=country
        )
        out["target_lang"] = normalize_translation_lang(
            cfg.get("target_lang"), role="target", country=country
        )
    if sid == "ocr":
        out["vision_params"] = _as_str(cfg.get("vision_params"))
    if sid == "transcription":
        out["language"] = "auto"
    return out


def country_service_statuses(settings: dict[str, Any] | None = None) -> dict[str, dict[str, dict[str, Any]]]:
    """Har davlat / har xizmat holati."""
    all_c = parse_country_services(settings)
    result: dict[str, dict[str, dict[str, Any]]] = {}
    for country, bundle in all_c.items():
        result[country] = {}
        for sid, meta in SERVICE_META.items():
            cfg = _bundle_service_cfg(bundle, sid, country=country)
            ready = has_endpoint(cfg) or has_api_key(cfg)
            result[country][sid] = {
                "id": sid,
                "label": meta["label"],
                "configured": ready,
                "ready": ready,
                "ok": ready,
                "status_label": "Sozlangan" if ready else "Sozlanmagan",
                "model": _as_str(cfg.get("model")) or ("surya" if sid == "ocr" else ""),
            }
    return result


def merge_country_services(
    current: dict[str, Any],
    patch: dict[str, Any] | None,
) -> dict[str, Any]:
    merged = parse_country_services({"ai_country_services": current})
    if not isinstance(patch, dict):
        return merged
    for country, bundle in patch.items():
        code = _as_str(country).lower()
        if not code:
            continue
        base = _clean_country_bundle(merged.get(code), country=code)
        incoming = bundle if isinstance(bundle, dict) else {}
        for sid in AI_SERVICE_IDS:
            if sid in incoming and incoming[sid] is not None:
                extra = {}
                if sid == "summarization":
                    extra = {"context_limit": base[sid].get("context_limit", "8192")}
                elif sid == "translation":
                    extra = {
                        "source_lang": base[sid].get("source_lang")
                        or translation_lang_defaults(code)["source_lang"],
                        "target_lang": base[sid].get("target_lang")
                        or translation_lang_defaults(code)["target_lang"],
                    }
                elif sid == "ocr":
                    extra = {
                        "vision_params": base[sid].get("vision_params", ""),
                        "model": base[sid].get("model") or "surya",
                    }
                base[sid] = _clean_endpoint_cfg(incoming[sid], extra)
                if sid == "translation":
                    base[sid]["source_lang"] = normalize_translation_lang(
                        base[sid].get("source_lang"), role="source", country=code
                    )
                    base[sid]["target_lang"] = normalize_translation_lang(
                        base[sid].get("target_lang"), role="target", country=code
                    )
                if sid == "ocr":
                    if not base[sid].get("endpoint"):
                        base[sid]["endpoint"] = OCR_SERVER_URL
                    if not base[sid].get("model"):
                        base[sid]["model"] = "surya"
        merged[code] = base
    return merged


def resolve_service_config(
    settings: dict[str, Any],
    service: str,
    language: str = "auto",
    country: str = "",
) -> dict[str, str]:
    """Avval davlat sozlamasi, bo'lmasa umumiy AI sozlama."""
    sid = (service or "").strip().lower()
    if sid not in AI_SERVICE_IDS:
        raise ValueError(f"Noma'lum AI xizmati: {service}")
    code = (country or "").strip().lower()
    if code:
        local = _bundle_service_cfg(country_bundle(settings, code), sid, country=code)
        if has_endpoint(local) or has_api_key(local):
            if sid == "transcription":
                local["language"] = (
                    (language or "").strip().lower()
                    or COUNTRY_TRANSCRIPTION_LANG.get(code, "auto")
                )
            if sid == "ocr" and not local.get("model"):
                local["model"] = "surya"
            return local
    services = parse_ai_services(settings)
    if sid == "transcription":
        lang = language or COUNTRY_TRANSCRIPTION_LANG.get(code, "auto")
        return resolve_transcription_config(services, lang)
    cfg = services.get(sid) or {}
    out = {
        "endpoint": _as_str(cfg.get("endpoint")),
        "api_key": _as_str(cfg.get("api_key")),
        "model": _as_str(cfg.get("model")),
    }
    if sid == "summarization":
        out["context_limit"] = _as_str(cfg.get("context_limit")) or "8192"
    if sid == "translation":
        out["source_lang"] = normalize_translation_lang(
            cfg.get("source_lang"), role="source", country=code
        )
        out["target_lang"] = normalize_translation_lang(
            cfg.get("target_lang"), role="target", country=code
        )
    if sid == "ocr":
        out["vision_params"] = _as_str(cfg.get("vision_params"))
        if not out["endpoint"]:
            out["endpoint"] = OCR_SERVER_URL
        if not out["model"]:
            out["model"] = "surya"
    return out


def is_service_configured(services: dict[str, Any], service: str) -> bool:
    """UI badge: endpoint yoki kalit bor (LAN Ollama kalitsiz ham Faol)."""
    sid = (service or "").strip().lower()
    if sid == "transcription":
        return any(
            has_endpoint(cfg) or has_api_key(cfg)
            for cfg in transcription_languages(services).values()
        )
    cfg = services.get(sid) if isinstance(services.get(sid), dict) else {}
    return has_endpoint(cfg) or has_api_key(cfg)


def is_service_ready(
    settings: dict[str, Any],
    service: str,
    language: str = "auto",
    country: str = "",
) -> bool:
    """Pipeline: endpoint yoki kalit bo'lsa, so'rov yuborish mumkin."""
    try:
        cfg = resolve_service_config(settings, service, language, country)
    except ValueError:
        return False
    return has_endpoint(cfg) or has_api_key(cfg)


def service_statuses(services: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """UI kartalari uchun qisqa holat."""
    out: dict[str, dict[str, Any]] = {}
    for sid, meta in SERVICE_META.items():
        configured = is_service_configured(services, sid)
        if sid == "transcription":
            ready_langs = [
                code
                for code, cfg in transcription_languages(services).items()
                if has_endpoint(cfg) or has_api_key(cfg)
            ]
            ready = bool(ready_langs)
        else:
            cfg = services.get(sid) if isinstance(services.get(sid), dict) else {}
            ready = has_endpoint(cfg) or has_api_key(cfg)
            ready_langs = []
        out[sid] = {
            "id": sid,
            "label": meta["label"],
            "hint": meta["hint"],
            "configured": configured,
            "ready": ready,
            "status_label": "Faol" if configured else "Sozlanmagan",
            "languages": ready_langs,
        }
    return out


def merge_ai_services(
    current: dict[str, Any],
    patch: dict[str, Any] | None,
) -> dict[str, Any]:
    """Mavjud sozlamaga qisman yangilash (boshqa tillar o'chmaydi)."""
    merged = deepcopy(parse_ai_services({"ai_services": current}))
    if not isinstance(patch, dict):
        return merged

    for sid in ("summarization", "translation", "ocr"):
        if sid in patch and patch[sid] is not None:
            extra = {}
            if sid == "summarization":
                extra = {"context_limit": merged[sid].get("context_limit", "8192")}
            elif sid == "translation":
                extra = {
                    "source_lang": merged[sid].get("source_lang", "auto"),
                    "target_lang": merged[sid].get("target_lang", "uz"),
                }
            elif sid == "ocr":
                extra = {"vision_params": merged[sid].get("vision_params", "")}
            merged[sid] = _clean_endpoint_cfg(patch[sid], extra)

    if "transcription" in patch and patch["transcription"] is not None:
        block = patch["transcription"]
        langs_in: dict[str, Any] = {}
        if isinstance(block, dict):
            if isinstance(block.get("languages"), dict):
                langs_in = block["languages"]
            else:
                langs_in = {k: v for k, v in block.items() if isinstance(v, dict)}
        for code, cfg in langs_in.items():
            key = _as_str(code).lower()
            if not key:
                continue
            merged["transcription"]["languages"][key] = _clean_endpoint_cfg(cfg)
    return merged


def connection_presets() -> dict[str, Any]:
    """UI: shu kompyuter yoki IP/LAN ulanish namunalari."""
    return {
        "summarization": {
            "local": {
                "endpoint": LLM_SERVER_URL,
                "model": "gemma-4",
                "label": "Shu kompyuter · Gemma worker",
            },
            "lan": {
                "host": "192.168.1.88",
                "port": "11434",
                "model": OLLAMA_CHAT_MODEL,
                "label": "LAN Ollama",
            },
        },
        "transcription": {
            "local": {
                "endpoint": SEAMLESS_SERVER_URL,
                "model": "seamless-m4t-v2",
                "label": "Shu kompyuter · Seamless",
            },
            "lan": {
                "host": "192.168.1.88",
                "port": "8001",
                "path": "/v1/uz/audio/transcriptions",
                "model": "",
                "label": "LAN NeMo STT",
            },
        },
        "translation": {
            "local": {
                "endpoint": TRANSLATION_SERVER_URL,
                "model": "nllb-200",
                "label": "Shu kompyuter · NLLB",
            },
            "lan": {
                "host": "192.168.1.88",
                "port": "11434",
                "model": OLLAMA_CHAT_MODEL,
                "label": "LAN Ollama",
            },
        },
        "ocr": {
            "local": {
                "endpoint": OCR_SERVER_URL,
                "model": "surya",
                "label": "Shu kompyuter · Surya",
            },
            "lan": {
                "host": "192.168.1.88",
                "port": "8004",
                "model": "surya",
                "label": "LAN OCR worker",
            },
        },
    }


def public_settings(raw: dict[str, str] | None = None) -> dict[str, Any]:
    """API javobi: tekis sozlamalar + tuzilgan ai_services va holat."""
    from backend.database import get_all_settings

    data = dict(raw if raw is not None else get_all_settings())
    services = parse_ai_services(data)
    data.pop("ai_services", None)
    data["ai_services"] = services
    data["ai_status"] = service_statuses(services)
    data["ai_languages"] = dict(TRANSCRIPTION_LANGS)
    data["ai_folder_options"] = folder_ai_options(services)
    countries = parse_country_services(data)
    data.pop("ai_country_services", None)
    data["ai_country_services"] = countries
    data["ai_country_status"] = country_service_statuses({"ai_country_services": countries})
    data["ai_connection_presets"] = connection_presets()
    data["ai_prefer_local"] = use_offline_local()
    return data


def empty_folder_ai_config() -> dict[str, str]:
    return {
        "summarization": FOLDER_AI_INHERIT,
        "transcription": FOLDER_AI_INHERIT,
        "translation": FOLDER_AI_INHERIT,
        "ocr": "surya",
    }


def parse_folder_ai_config(raw: Any) -> dict[str, str]:
    """Papka / davlat uchun AI tanlovini tozalaydi."""
    out = empty_folder_ai_config()
    data: Any = raw
    if isinstance(raw, str) and raw.strip():
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = {}
    if not isinstance(data, dict):
        return out
    for key in out:
        out[key] = _as_str(data.get(key))
    if out["ocr"] in {"", FOLDER_AI_INHERIT, FOLDER_AI_USE_API}:
        out["ocr"] = "surya"
    return out


def _host_label(url: str) -> str:
    raw = _as_str(url)
    if not raw:
        return ""
    try:
        host = (urlparse(raw).netloc or "").strip()
        return host or raw
    except Exception:
        return raw


def _option_label(model: str, endpoint: str, fallback: str) -> str:
    host = _host_label(endpoint)
    if model and host:
        return f"{model} · {host}"
    if model:
        return model
    if host:
        return f"{fallback} · {host}"
    return fallback


def folder_ai_options(services: dict[str, Any] | None = None) -> dict[str, list[dict[str, str]]]:
    """
    Davlat fayllari selectlari: faqat kiritilgan API lardan variantlar.

    Qiymat bo'sh — umumiy sozlama; transkripsiyada til kodi; boshqalarida model.
    """
    svc = services or default_ai_services()
    inherit = {"value": FOLDER_AI_INHERIT, "label": "Umumiy sozlama"}
    out: dict[str, list[dict[str, str]]] = {
        "summarization": [dict(inherit)],
        "transcription": [dict(inherit)],
        "translation": [dict(inherit)],
        "ocr": [
            {
                "value": "surya",
                "label": "Surya OCR",
                "model": "surya",
                "endpoint": OCR_SERVER_URL,
            }
        ],
    }

    for sid in ("summarization", "translation"):
        cfg = svc.get(sid) if isinstance(svc.get(sid), dict) else {}
        if not (has_endpoint(cfg) or has_api_key(cfg)):
            continue
        model = _as_str(cfg.get("model"))
        out[sid].append(
            {
                "value": model or FOLDER_AI_USE_API,
                "label": _option_label(model, _as_str(cfg.get("endpoint")), SERVICE_META[sid]["label"]),
                "model": model,
                "endpoint": _as_str(cfg.get("endpoint")),
            }
        )

    labels = dict(TRANSCRIPTION_LANGS)
    for code, cfg in transcription_languages(svc).items():
        if not isinstance(cfg, dict):
            continue
        if not (has_endpoint(cfg) or has_api_key(cfg)):
            continue
        model = _as_str(cfg.get("model"))
        lang_name = labels.get(code, code)
        extra = f" · {model}" if model else ""
        host = _host_label(_as_str(cfg.get("endpoint")))
        host_bit = f" · {host}" if host and not model else ""
        out["transcription"].append(
            {
                "value": str(code),
                "label": f"{lang_name}{extra}{host_bit}",
                "model": model,
                "endpoint": _as_str(cfg.get("endpoint")),
            }
        )
    return out


def resolve_country_ai(
    settings: dict[str, Any],
    folder_cfg: dict[str, Any] | None = None,
    country: str = "",
) -> dict[str, str]:
    """Pipeline: davlat tanlovi + umumiy sozlama."""
    cfg = parse_folder_ai_config(folder_cfg)
    asr_lang = cfg.get("transcription") or _as_str(settings.get("asr_language")) or "auto"
    if asr_lang == FOLDER_AI_USE_API:
        asr_lang = "auto"
    return {
        "transcription_lang": asr_lang,
        "summarization_model": cfg.get("summarization") or "",
        "translation_model": cfg.get("translation") or "",
        "ocr_model": cfg.get("ocr") or "",
        "suggested_lang": COUNTRY_TRANSCRIPTION_LANG.get((country or "").strip().lower(), "auto"),
    }
