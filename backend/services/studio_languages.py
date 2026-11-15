"""
Studio til xaritasi: UI ISO-639-1 ↔ Faster-Whisper ↔ NLLB FLORES-200.

Tojik HF radio uchun "auto" faqat ALLOWED_LANGS ichida aniqlanadi.
"""

from __future__ import annotations

from typing import Any

# UI / Whisper ISO → NLLB FLORES
STUDIO_LANGUAGES: dict[str, dict[str, Any]] = {
    "auto": {
        "name": "Avto (Auto-detect)",
        "whisper": None,
        "nllb": None,
    },
    "tg": {
        "name": "Tojik tili",
        "whisper": "tg",
        "nllb": "tgk_Cyrl",
    },
    "kk": {
        "name": "Qozoq tili",
        "whisper": "kk",
        "nllb": "kaz_Cyrl",
    },
    "ky": {
        "name": "Qirg'iz tili",
        "whisper": "ky",
        "nllb": "kir_Cyrl",
    },
    "tk": {
        "name": "Turkman tili",
        "whisper": "tk",
        "nllb": "tuk_Latn",
    },
    "uz": {
        "name": "O'zbek tili",
        "whisper": "uz",
        "nllb": "uzn_Latn",
    },
    "ru": {
        "name": "Rus tili",
        "whisper": "ru",
        "nllb": "rus_Cyrl",
    },
    "en": {
        "name": "Ingliz tili",
        "whisper": "en",
        "nllb": "eng_Latn",
    },
}

ALLOWED_WHISPER_LANGS: tuple[str, ...] = ("tg", "kk", "ky", "tk", "uz", "ru", "en")

WHISPER_INITIAL_PROMPTS: dict[str, str] = {
    "tg": (
        "Алоқаи радиоӣ, гузориши фаврӣ, рақамҳо: сифр, як, ду, се, чор, панҷ, шаш, "
        "ҳафт, ҳашт, нӯҳ, даҳ, бист, сӣ, чил, панҷоҳ, шаст, ҳафтод, ҳаштод, навад, сад. "
        "Диққат, қабул."
    ),
    "kk": "Радио байланыс, жедел хабарлама, сандар мен баяндама.",
    "ky": "Радио байланыш, ыкчам маалымат, сандар жана билдирүү.",
    "tk": "Radio aragatnaşyk, gyssagly habar, sanlar we hasabat.",
    "ru": "Радиосвязь, оперативная сводка, передача координат и цифр: прием.",
    "uz": "Radio aloqa, tezkor xabar, raqamlar va hisobot.",
    "en": "Radio communication, flash report, numbers and coordinates. Over.",
}


def whisper_code(ui_code: str | None) -> str | None:
    """UI/ISO kod → Whisper language yoki None (auto)."""
    raw = (ui_code or "auto").strip().lower()
    if raw in {"", "auto", "detect"}:
        return None
    row = STUDIO_LANGUAGES.get(raw)
    if row and row.get("whisper"):
        return str(row["whisper"])
    if raw in ALLOWED_WHISPER_LANGS:
        return raw
    # FLORES → ISO
    for iso, meta in STUDIO_LANGUAGES.items():
        if meta.get("nllb") and meta["nllb"].lower() == raw:
            return meta.get("whisper")
    return None


def nllb_code(ui_or_whisper: str | None) -> str | None:
    """ISO / auto → NLLB FLORES (auto → None)."""
    raw = (ui_or_whisper or "auto").strip().lower()
    if raw in {"", "auto", "detect"}:
        return None
    row = STUDIO_LANGUAGES.get(raw)
    if row and row.get("nllb"):
        return str(row["nllb"])
    # Already FLORES?
    for meta in STUDIO_LANGUAGES.values():
        if meta.get("nllb") and str(meta["nllb"]).lower() == raw:
            return str(meta["nllb"])
    return None


def ui_language_list() -> list[dict[str, str]]:
    return [
        {
            "code": code,
            "label": str(meta["name"]),
            "whisper": meta["whisper"] or "",
            "nllb": meta["nllb"] or "",
        }
        for code, meta in STUDIO_LANGUAGES.items()
    ]
