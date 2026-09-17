"""
Transkripsiyani audio tili alifbosiga keltirish.

Deepcore STT prompt qabul qilmaydi va faqat uz/en/ru yozadi (ko'pincha lotin).
Shuning uchun STT dan keyin LLM prompt yoki NLLB bilan alifbo tuzatiladi.
"""

from __future__ import annotations

import logging
import re
from backend.config import TRANSLATE_CHUNK_CHARS
from backend.services.translation_text import iter_document_units, join_document_units

logger = logging.getLogger(__name__)

# Davlat → nutq tili + yozuv. Deepcore yo'q tillar shu yerda tuzatiladi.
COUNTRY_NATIVE: dict[str, dict[str, str]] = {
    "uz": {
        "script": "latn",
        "language": "o‘zbek",
        "alphabet": "o‘zbek lotin alifbosi",
        "nllb": "uzn_Latn",
    },
    "kz": {
        "script": "cyrl",
        "language": "qozoq",
        "alphabet": "qozoq kirill alifbosi",
        "nllb": "kaz_Cyrl",
    },
    "tj": {
        "script": "cyrl",
        "language": "tojik",
        "alphabet": "tojik kirill alifbosi",
        "nllb": "tgk_Cyrl",
    },
    "kg": {
        "script": "cyrl",
        "language": "qirg‘iz",
        "alphabet": "qirg‘iz kirill alifbosi",
        "nllb": "kir_Cyrl",
    },
    "tm": {
        "script": "latn",
        "language": "turkman",
        "alphabet": "turkman lotin alifbosi",
        "nllb": "tuk_Latn",
    },
    "af": {
        "script": "arab",
        "language": "dari",
        "alphabet": "arab (fors) alifbosi",
        "nllb": "pes_Arab",
    },
}


def detect_script(text: str) -> str:
    """latn | cyrl | arab | mixed."""
    letters = [c for c in (text or "") if c.isalpha()]
    if len(letters) < 8:
        return "mixed"
    cyr = sum(1 for c in letters if "\u0400" <= c <= "\u04ff")
    arab = sum(1 for c in letters if "\u0600" <= c <= "\u06ff")
    latn = sum(1 for c in letters if ("A" <= c <= "Z") or ("a" <= c <= "z"))
    n = len(letters)
    if cyr / n >= 0.35:
        return "cyrl"
    if arab / n >= 0.35:
        return "arab"
    if latn / n >= 0.45:
        return "latn"
    return "mixed"


def needs_script_fix(text: str, country: str) -> bool:
    spec = COUNTRY_NATIVE.get((country or "").strip().lower())
    if not spec or not (text or "").strip():
        return False
    return detect_script(text) != spec["script"]


def _script_prompt(text: str, spec: dict[str, str]) -> tuple[str, str]:
    system = (
        f"Siz transkripsiya tahrirchisisiz. Matnni {spec['language']} tilida, "
        f"{spec['alphabet']} da qayta yozasiz. Boshqa tilga tarjima qilmaysiz. "
        "Yangi ma'no, izoh, yorliq, HTML yoki qisqartirish qo'shmaysiz. "
        "Faqat qayta yozilgan matn."
    )
    user = (
        f"Quyidagi transkripsiyani {spec['language']} tilida va "
        f"{spec['alphabet']} da yozing.\n\n{text}\n\nQayta yozilgan matn:"
    )
    return system, user


_PREAMBLE_RE = re.compile(
    r"^\s*(?:qayta yozilgan matn|here is|rewritten|translation|tarjima)\s*[:.\-–—]?\s*",
    re.IGNORECASE,
)


def _clean_rewrite(text: str) -> str:
    out = (text or "").strip()
    out = _PREAMBLE_RE.sub("", out).strip()
    return out


def _via_external_api(text: str, spec: dict[str, str], country: str) -> str:
    """Faqat Sozlamadagi tashqi Xulosa API. Lokal Gemma/NLLB chaqirilmaydi."""
    from backend.database import get_all_settings
    from backend.services.ai_client import ai_client, is_local_endpoint
    from backend.services.ai_settings import is_service_ready

    settings = get_all_settings()
    if not is_service_ready(settings, "summarization", country=country):
        return ""
    cfg = ai_client.config("summarization", country=country)
    if is_local_endpoint(cfg.get("endpoint") or ""):
        return ""
    system, user = _script_prompt(text, spec)
    return _clean_rewrite(ai_client.complete(system, user, country=country))


def rewrite_transcription(text: str, country: str) -> str:
    """
    STT chiqimini davlat alifbosiga keltiradi — faqat tashqi API prompt bilan.
    Lokal model ishlatilmaydi; API yo'q bo'lsa asl transkripsiya qoladi.
    """
    raw = (text or "").strip()
    code = (country or "").strip().lower()
    spec = COUNTRY_NATIVE.get(code)
    if not raw or not spec or not needs_script_fix(raw, code):
        return raw

    logger.info(
        "Transkripsiyani tashqi API orqali %s (%s) alifbosiga o‘giramiz",
        spec["language"],
        spec["script"],
    )
    units = iter_document_units(raw, min(900, TRANSLATE_CHUNK_CHARS))
    if not units:
        units = [(raw, "\n")]

    done: list[tuple[str, str]] = []
    for chunk, sep in units:
        piece = ""
        try:
            piece = _via_external_api(chunk, spec, code)
        except Exception as exc:
            logger.warning("Skript tashqi API: %s", exc)
        done.append((piece or chunk, sep))

    out = join_document_units(done).strip()
    if out and detect_script(out) == spec["script"]:
        return out
    return raw
