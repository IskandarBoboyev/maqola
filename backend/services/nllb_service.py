"""
Offline NLLB-200 tarjima servisi.

Model: facebook/nllb-200-distilled-1.3B
Papka: models/tarjima_model/

Matn o'zbek lotiniga (uzn_Latn) tarjima qilinadi. Manba tili
avtomatik aniqlanadi yoki ISO / FLORES kodi bilan beriladi.
"""

from __future__ import annotations

import logging
import re
import threading
from typing import Any

from backend.config import (
    NLLB_DIR,
    TRANSLATE_CHUNK_CHARS,
    detect_device,
    empty_accelerator_cache,
    find_translation_model_dir,
    TRANSLATION_MODELS,
)
from backend.services.translation_text import (
    clean_translation_output,
    collapse_translation_repeats,
    iter_document_units,
    join_document_units,
    looks_degenerate,
    looks_truncated,
    pick_translation,
    strip_translation_extras,
)

logger = logging.getLogger(__name__)

# FLORES-200 kodlari (NLLB tokenizer)
TGT_UZBEK_LATIN = "uzn_Latn"
NLLB_CHUNK_CHARS = min(720, TRANSLATE_CHUNK_CHARS)

# Distilled NLLB-200 da haqiqatan mavjud tillar (tokenizer tekshiruvi).
# uzn_Cyrl / kaz_Latn / uzb_* — UNK, shu sabab ro‘yxatda yo‘q.
NLLB_SUPPORTED_LANGS: frozenset[str] = frozenset(
    {
        "uzn_Latn",
        "eng_Latn",
        "rus_Cyrl",
        "kaz_Cyrl",
        "tgk_Cyrl",
        "kir_Cyrl",
        "tur_Latn",
        "tuk_Latn",
        "deu_Latn",
        "fra_Latn",
        "spa_Latn",
        "zho_Hans",
        "arb_Arab",
        "hin_Deva",
        "pes_Arab",
        "pbt_Arab",
    }
)

NLLB_LANG_LABELS: dict[str, str] = {
    "uzn_Latn": "O‘zbek",
    "eng_Latn": "Inglizcha",
    "rus_Cyrl": "Ruscha",
    "kaz_Cyrl": "Qozoqcha",
    "tgk_Cyrl": "Tojikcha",
    "kir_Cyrl": "Qirg‘izcha",
    "tur_Latn": "Turkcha",
    "tuk_Latn": "Turkmancha",
    "deu_Latn": "Nemischa",
    "fra_Latn": "Fransuzcha",
    "spa_Latn": "Ispancha",
    "zho_Hans": "Xitoycha",
    "arb_Arab": "Arabcha",
    "hin_Deva": "Hindcha",
    "pes_Arab": "Forscha",
    "pbt_Arab": "Pushtu",
}

ISO_TO_NLLB: dict[str, str] = {
    "uz": "uzn_Latn",
    "uzb": "uzn_Latn",
    "ru": "rus_Cyrl",
    "en": "eng_Latn",
    "kk": "kaz_Cyrl",
    "ky": "kir_Cyrl",
    "tg": "tgk_Cyrl",
    "tj": "tgk_Cyrl",
    "tgk": "tgk_Cyrl",
    "tojik": "tgk_Cyrl",
    "tajik": "tgk_Cyrl",
    "tr": "tur_Latn",
    "ar": "arb_Arab",
    "zh": "zho_Hans",
    "de": "deu_Latn",
    "fr": "fra_Latn",
    "es": "spa_Latn",
    "tk": "tuk_Latn",
    "fa": "pes_Arab",
    "ps": "pbt_Arab",
    "hi": "hin_Deva",
}

# Modelda yo‘q / UNK kodlar → eng yaqin qo‘llab-quvvatlanadigan kod
_NLLB_LANG_FALLBACK: dict[str, str] = {
    "uzn_Cyrl": "uzn_Latn",
    "uzb_Latn": "uzn_Latn",
    "uzb_Cyrl": "uzn_Latn",
    "kaz_Latn": "kaz_Cyrl",
    "kir_Latn": "kir_Cyrl",
    "tgk_Latn": "tgk_Cyrl",
}

COUNTRY_ISO_SRC: dict[str, str] = {
    "tj": "tgk_Cyrl",
    "kz": "kk",
    "kg": "ky",
    "tm": "tk",
    "af": "fa",
}


def src_lang_for_country(country: str, asr_language: str = "") -> str:
    """Davlat yoki ASR tilidan tarjima manbasi."""
    asr = (asr_language or "").strip().lower()
    if asr and asr not in {"auto", "uz"}:
        return asr
    return COUNTRY_ISO_SRC.get((country or "").strip().lower(), "auto")


COUNTRY_TO_NLLB: dict[str, dict[str, str]] = {
    "uz": {"latn": "uzn_Latn", "cyrl": "uzn_Cyrl"},
    "kz": {"latn": "kaz_Latn", "cyrl": "kaz_Cyrl"},
    "kg": {"latn": "kir_Cyrl", "cyrl": "kir_Cyrl"},
    "tj": {"latn": "tgk_Cyrl", "cyrl": "tgk_Cyrl"},
    "tm": {"latn": "tuk_Latn", "cyrl": "tuk_Latn"},
    "af": {"arab": "pes_Arab", "latn": "eng_Latn"},
}

_CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
_CJK_RE = re.compile(r"[\u4E00-\u9FFF]")


class NllbService:
    """NLLB-200 ni bir marta yuklab, xotirada ushlab turadi."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._device = detect_device()
        self._model = None
        self._tokenizer = None
        self._load_error: str | None = None

    @property
    def is_ready(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    def status(self) -> dict[str, Any]:
        spec = TRANSLATION_MODELS["nllb-200"]
        found = find_translation_model_dir(spec)
        return {
            "ready": self.is_ready,
            "backend": "nllb" if self.is_ready else None,
            "model_key": "nllb-200",
            "device": self._device,
            "model_dir": str(found or NLLB_DIR),
            "target": TGT_UZBEK_LATIN,
            "error": self._load_error,
        }

    def ensure_loaded(self) -> None:
        if self.is_ready:
            return
        with self._lock:
            if self.is_ready:
                return
            self._device = detect_device()
            self._load_error = None
            try:
                self._load()
            except Exception as exc:
                self._load_error = str(exc)[:800]
                raise

    def unload(self) -> None:
        with self._lock:
            self._model = None
            self._tokenizer = None
            empty_accelerator_cache()

    def translate_segments(
        self,
        segments: list[str],
        src_lang: str,
        tgt_lang: str = TGT_UZBEK_LATIN,
        *,
        literal: bool = True,
    ) -> list[str]:
        """
        Segment-by-segment tarjima (ASR → NLLB).

        src_lang — aniq FLORES kodi (masalan tgk_Cyrl); auto emas.
        max_new_tokens≤256, repetition_penalty=1.2, no_repeat_ngram_size=3.
        """
        self.ensure_loaded()
        src = ensure_nllb_lang(src_lang, default="eng_Latn")
        tgt = ensure_nllb_lang(tgt_lang, default=TGT_UZBEK_LATIN)
        out: list[str] = []
        for i, seg in enumerate(segments):
            chunk = (seg or "").strip()
            if not chunk:
                out.append("")
                continue
            if src == tgt:
                out.append(chunk)
                continue
            logger.info("NLLB segment %s/%s  src=%s → %s", i + 1, len(segments), src, tgt)
            raw_out = self._translate_chunk(chunk, src, tgt, literal=literal)
            piece = collapse_translation_repeats(clean_translation_output(raw_out))
            if literal:
                piece = strip_translation_extras(chunk, piece, trim_long=False)
                piece = collapse_translation_repeats(piece)
            out.append(piece or chunk)
        return out

    def translate(
        self,
        text: str,
        src_lang: str = "auto",
        tgt_lang: str = TGT_UZBEK_LATIN,
        country: str = "",
        *,
        literal: bool = False,
    ) -> str:
        """Matnni berilgan tilga tarjima qiladi (qo‘shimcha izohsiz)."""
        text = (text or "").strip()
        if not text:
            return ""
        self.ensure_loaded()
        units = iter_document_units(text, NLLB_CHUNK_CHARS)
        if not units:
            return ""
        src = ensure_nllb_lang(resolve_src_lang(text, src_lang, country), default="eng_Latn")
        tgt = ensure_nllb_lang(tgt_lang, default=TGT_UZBEK_LATIN)
        if src == tgt:
            return text
        translated: list[tuple[str, str]] = []
        for idx, (chunk, sep) in enumerate(units, start=1):
            logger.info("NLLB tarjima %s/%s  src=%s → %s", idx, len(units), src, tgt)
            raw_out = self._translate_chunk(chunk, src, tgt, literal=literal)
            piece = collapse_translation_repeats(clean_translation_output(raw_out))
            if literal:
                piece = strip_translation_extras(chunk, piece, trim_long=False)
                piece = collapse_translation_repeats(piece)
            # Chiqish kesilgan bo‘lsa — ko‘proq token bilan qayta
            if piece and looks_truncated(chunk, piece):
                logger.warning(
                    "NLLB qisqa chiqish — kengaytirib qayta (%s → %s belgi)",
                    len(chunk),
                    len(piece),
                )
                retry = self._translate_chunk(
                    chunk, src, tgt, literal=literal, expand=True
                )
                retry = collapse_translation_repeats(clean_translation_output(retry))
                if literal:
                    retry = strip_translation_extras(chunk, retry, trim_long=False)
                    retry = collapse_translation_repeats(retry)
                piece = pick_translation(chunk, piece, retry)
            # Decoder loop qolsa — qisqaroq limit bilan qayta urinish
            if piece and looks_degenerate(chunk, piece):
                logger.warning(
                    "NLLB aylanma chiqish — qayta urinish (%s belgi → %s)",
                    len(chunk),
                    len(piece),
                )
                retry = self._translate_chunk(
                    chunk, src, tgt, literal=True, strict_anti_repeat=True
                )
                retry = collapse_translation_repeats(clean_translation_output(retry))
                if literal:
                    retry = strip_translation_extras(chunk, retry, trim_long=False)
                    retry = collapse_translation_repeats(retry)
                if retry and (
                    not looks_degenerate(chunk, retry)
                    or len(retry) < len(piece)
                ):
                    piece = retry
                # Hali ham yomon — hech bo‘lmaganda takrorlarni kesilgan nusxa
                piece = collapse_translation_repeats(piece)
            translated.append((piece or chunk, sep))
        return join_document_units(translated)

    def _load(self) -> None:
        spec = TRANSLATION_MODELS["nllb-200"]
        folder = find_translation_model_dir(spec)
        if folder is None:
            raise FileNotFoundError(
                "NLLB-200 topilmadi. Modelni `models/tarjima_model/` papkasiga "
                "(config.json + og'irliklar) joylang yoki "
                "`scripts/download_models.py nllb` ni ishga tushiring."
            )

        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        logger.info("NLLB yuklanmoqda: %s", folder)
        tokenizer = AutoTokenizer.from_pretrained(str(folder), local_files_only=True)
        use_fp16 = self._device in {"cuda", "mps"}
        dtype = torch.float16 if use_fp16 else torch.float32
        model = AutoModelForSeq2SeqLM.from_pretrained(
            str(folder),
            local_files_only=True,
            torch_dtype=dtype,
        )
        model.to(self._device)
        model.eval()
        self._tokenizer = tokenizer
        self._model = model
        logger.info("NLLB yuklandi (qurilma=%s, dtype=%s)", self._device, dtype)

    def _translate_chunk(
        self,
        text: str,
        src_lang: str,
        tgt_lang: str,
        *,
        literal: bool = False,
        strict_anti_repeat: bool = False,
        expand: bool = False,
    ) -> str:
        import torch

        tokenizer = self._tokenizer
        model = self._model
        assert tokenizer is not None and model is not None

        src_lang = ensure_nllb_lang(src_lang, default="eng_Latn")
        tgt_lang = ensure_nllb_lang(tgt_lang, default=TGT_UZBEK_LATIN)
        self._set_src_lang(tokenizer, src_lang)
        # 512 — NLLB encoder limitti; chunk allaqachon qisqa
        encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        encoded = {k: v.to(self._device) for k, v in encoded.items()}
        bos = _lang_token_id(tokenizer, tgt_lang)
        inp_len = int(encoded["input_ids"].shape[-1])
        # Literal: to‘liq tarjima — chiqish manbadan qisqa bo‘lib qolmasin
        if strict_anti_repeat:
            ratio = 1.25
            floor = 48
            cap = 256
        elif expand:
            ratio = 2.0
            floor = 96
            cap = 256
        elif literal:
            ratio = 1.8
            floor = 64
            cap = 256
        else:
            ratio = 1.6
            floor = 48
            cap = 256
        # Segment / radio tarjima: max_new_tokens=256 (hallucinatsiya oldini olish)
        max_new = min(256, min(cap, max(floor, int(inp_len * ratio))))
        gen_kwargs: dict[str, Any] = {
            "forced_bos_token_id": bos,
            "max_new_tokens": max_new,
            "num_beams": 1,
            "do_sample": False,
            "repetition_penalty": 1.35 if strict_anti_repeat else 1.2,
            "no_repeat_ngram_size": 4 if strict_anti_repeat else 3,
        }
        with torch.inference_mode():
            try:
                generated = model.generate(**encoded, **gen_kwargs)
            except TypeError as exc:
                msg = str(exc).lower()
                if "no_repeat" in msg or "repetition" in msg or "unexpected" in msg:
                    gen_kwargs.pop("no_repeat_ngram_size", None)
                    gen_kwargs.pop("repetition_penalty", None)
                    generated = model.generate(**encoded, **gen_kwargs)
                else:
                    raise
        return tokenizer.batch_decode(generated, skip_special_tokens=True)[0].strip()

    @staticmethod
    def _set_src_lang(tokenizer: Any, src_lang: str) -> None:
        if hasattr(tokenizer, "src_lang"):
            tokenizer.src_lang = src_lang
        setter = getattr(tokenizer, "set_src_lang_special_tokens", None)
        if callable(setter):
            setter(src_lang)


def ensure_nllb_lang(code: str, default: str = TGT_UZBEK_LATIN) -> str:
    """Noma’lum / UNK kodni modeldagi mavjud kodga aylantiradi."""
    raw = (code or "").strip()
    if not raw or raw == "auto":
        return default
    if raw in NLLB_SUPPORTED_LANGS:
        return raw
    if raw in _NLLB_LANG_FALLBACK:
        return _NLLB_LANG_FALLBACK[raw]
    if "_" not in raw:
        mapped = ISO_TO_NLLB.get(raw.lower())
        if mapped and mapped in NLLB_SUPPORTED_LANGS:
            return mapped
    return default if default in NLLB_SUPPORTED_LANGS else TGT_UZBEK_LATIN


def list_nllb_ui_languages() -> list[dict[str, str]]:
    """UI uchun faqat NLLB qo‘llab-quvvatlaydigan tillar."""
    rows = [{"code": "auto", "label": "Avto-aniqlash"}]
    for code in (
        "uzn_Latn",
        "eng_Latn",
        "rus_Cyrl",
        "kaz_Cyrl",
        "tgk_Cyrl",
        "kir_Cyrl",
        "tur_Latn",
        "tuk_Latn",
        "deu_Latn",
        "fra_Latn",
        "spa_Latn",
        "zho_Hans",
        "arb_Arab",
        "hin_Deva",
        "pes_Arab",
        "pbt_Arab",
    ):
        if code in NLLB_SUPPORTED_LANGS:
            rows.append({"code": code, "label": NLLB_LANG_LABELS.get(code, code)})
    return rows


def _lang_token_id(tokenizer: Any, code: str) -> int:
    code = ensure_nllb_lang(code)
    mapping = getattr(tokenizer, "lang_code_to_id", None)
    if isinstance(mapping, dict) and code in mapping:
        return int(mapping[code])
    tid = tokenizer.convert_tokens_to_ids(code)
    unk = getattr(tokenizer, "unk_token_id", None)
    if tid is not None and tid != unk:
        return int(tid)
    raise RuntimeError(f"NLLB til kodi noma'lum: {code}")


def resolve_src_lang(text: str, src_lang: str = "auto", country: str = "") -> str:
    """ISO / FLORES / auto → NLLB FLORES kodi (faqat modeldagi tillar)."""
    raw = (src_lang or "auto").strip()
    cyr_share = _cyrillic_share(text)
    if raw and raw != "auto":
        mapped = raw if "_" in raw else ISO_TO_NLLB.get(raw.lower())
        if mapped:
            mapped = _NLLB_LANG_FALLBACK.get(mapped, mapped)
            # Lotin matnni kirill manba deb yubormaslik (Deepcore STT lotin yozadi)
            if mapped.endswith("_Cyrl") and cyr_share < 0.25:
                return ensure_nllb_lang(detect_src_lang(text, country))
            if mapped.endswith("_Latn") and cyr_share > 0.4:
                # O‘zbek kirill modelda yo‘q — ruscha manba eng yaqin
                if raw.lower() in {"uz", "uzb"} or mapped.startswith("uzn"):
                    return "rus_Cyrl"
                return ensure_nllb_lang(detect_src_lang(text, country))
            return ensure_nllb_lang(mapped)
    return ensure_nllb_lang(detect_src_lang(text, country))


def detect_src_lang(text: str, country: str = "") -> str:
    """Markaziy Osiyo tillari uchun sodda skript/harf aniqlash."""
    sample = text[:4000]
    n_cyr = len(_CYRILLIC_RE.findall(sample))
    n_lat = len(_LATIN_RE.findall(sample))
    n_arab = len(_ARABIC_RE.findall(sample))
    n_cjk = len(_CJK_RE.findall(sample))
    letters = max(n_cyr + n_lat + n_arab + n_cjk, 1)
    country = (country or "").lower()

    if n_cjk / letters > 0.25:
        return "zho_Hans"
    if n_arab / letters > 0.25:
        hint = COUNTRY_TO_NLLB.get(country, {}).get("arab")
        return ensure_nllb_lang(hint or ("pes_Arab" if country == "af" else "arb_Arab"))
    if n_cyr >= n_lat:
        return ensure_nllb_lang(_detect_cyrillic(sample, country))
    return ensure_nllb_lang(_detect_latin(sample, country))


def _cyrillic_share(text: str) -> float:
    sample = text[:2000]
    n_cyr = len(_CYRILLIC_RE.findall(sample))
    n_lat = len(_LATIN_RE.findall(sample))
    total = n_cyr + n_lat
    return n_cyr / total if total else 0.0


def _detect_cyrillic(sample: str, country: str) -> str:
    hint = COUNTRY_TO_NLLB.get(country, {}).get("cyrl")
    low = sample.lower()
    if any(ch in low for ch in "әұ"):
        return "kaz_Cyrl"
    if any(ch in low for ch in "ғқҳҷӣӯ"):
        return "tgk_Cyrl"
    if "ў" in low:
        # uzn_Cyrl modelda yo‘q
        return "rus_Cyrl"
    if "ң" in low and "ө" in low:
        return hint or "kir_Cyrl"
    if hint:
        return hint
    return "rus_Cyrl"


def _detect_latin(sample: str, country: str) -> str:
    hint = COUNTRY_TO_NLLB.get(country, {}).get("latn")
    low = sample.lower()
    if "o‘" in low or "g‘" in low or "o'" in low or "g'" in low or "oʻ" in low:
        return "uzn_Latn"
    if any(ch in low for ch in "ğıışçöü"):
        return "tur_Latn"
    if hint:
        return _NLLB_LANG_FALLBACK.get(hint, hint)
    return "eng_Latn"


nllb_service = NllbService()
