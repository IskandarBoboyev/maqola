"""
Gemma 4e — Tajik HF/SSB radio phonetic auditor.

CTC (MMS tgk) + Whisper large-v3 hipotezalarini qabul qilib, faqat tojik
kirill so‘z/raqamlarni qayta tiklaydi; yangi jumlalar uydirmaydi.
"""

from __future__ import annotations

import logging
import re

from backend.services.transcription_text import (
    collapse_transcription_repeats,
    sanitize_transcription,
)

logger = logging.getLogger(__name__)

_SYSTEM = (
    "You are a Tajik military/tactical radio transcript corrector. "
    "Reconstruct exact Tajik Cyrillic words and numbers "
    "(e.g., ҳаштод, панҷоҳу чор, бисту панҷоҳ, суръат, қабул) "
    "from noisy phonetic ASR hypotheses without inventing unrelated sentences. "
    "Output ONLY the corrected Tajik Cyrillic transcript."
)

_CYR = re.compile(r"[\u0400-\u04FF]")


def audit_tajik_radio_transcript(
    *,
    ctc_text: str,
    whisper_text: str,
    model_key: str = "gemma-4",
) -> str:
    """
    Gemma 4e orqali fonetik tuzatish. Xato/bo‘sh bo‘lsa eng yaxshi CTC/Whisper
    nomzodini qaytaradi (soft-fail).
    """
    ctc = sanitize_transcription(ctc_text or "")
    wh = sanitize_transcription(whisper_text or "")
    if not ctc and not wh:
        return ""

    user = (
        "CTC phonetic hypothesis (MMS/Wav2Vec2, may be incomplete):\n"
        f"{ctc or '(empty)'}\n\n"
        "Whisper hypothesis (may contain loops/hallucinations):\n"
        f"{wh or '(empty)'}\n\n"
        "Corrected Tajik Cyrillic transcript:"
    )
    try:
        from backend.services.llm_rpc import llm_rpc

        raw = llm_rpc.complete(_SYSTEM, user, model_key=model_key, quantization="auto")
        cleaned = sanitize_transcription(raw or "")
        cleaned = collapse_transcription_repeats(cleaned)
        # Faqat kirill natija — lotin inventsiyani rad etamiz
        if cleaned and len(_CYR.findall(cleaned)) >= max(4, len(cleaned) // 4):
            # Juda uzun inventsiya: hipotezalardan 3× uzun bo‘lsa rad
            base_len = max(len(ctc), len(wh), 1)
            if len(cleaned) <= max(80, int(base_len * 3.5)):
                logger.info("Gemma radio auditor: %r → %r", (ctc or wh)[:60], cleaned[:60])
                return cleaned
            logger.warning("Gemma auditor juda uzun inventsiya — rad etildi")
        else:
            logger.warning("Gemma auditor kirill emas yoki bo‘sh — fallback")
    except Exception:
        logger.exception("Gemma radio auditor ishlamadi — CTC/Whisper fallback")

    # Prefer non-empty CTC (non-hallucinating) over Whisper
    if ctc:
        return ctc
    return wh
