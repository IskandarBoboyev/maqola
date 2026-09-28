"""
SeamlessM4T v2 ovoz sintezi (TTS) — xulosani ovozli o'qish uchun.

Model: facebook/seamless-m4t-v2-large, `SeamlessM4Tv2ForTextToSpeech` qismi.
Nutq enkoderi yuklanmaydi, shuning uchun STT variantidan yengilroq (1.67B).

Seamless asli tarjima modeli — u jumla darajasida ishlaydi. Uzun xulosa
gaplarga bo'linib sintez qilinadi va bitto to'lqinga ulanadi.
"""

from __future__ import annotations

import gc
import io
import logging
import re
import subprocess
import threading
import wave
from pathlib import Path
from typing import Any

from backend.config import (
    TTS_DEVICE,
    TTS_DIR,
    TTS_LANGS,
    detect_device,
    empty_accelerator_cache,
    resolve_tts_lang,
)

logger = logging.getLogger(__name__)

# Bir martalik sintez uchun qulay uzunlik. Undan uzun gap ham bo'linadi.
MAX_CHUNK_CHARS = 240
# Gaplar orasidagi tinim
GAP_SECONDS = 0.25
# Bitta so'rovda o'qiladigan matn chegarasi — cheksiz navbat yig'ilmasin
MAX_TEXT_CHARS = 6000

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?…:;])\s+|\n+")
# Ro'yxat belgilari va markdown bezaklari ovozda "minus", "yulduzcha" bo'lib eshitiladi
_LIST_MARKER = re.compile(r"^\s*(?:[-*•·—–]+|\d+[.)])(?=\s)")
_MARKDOWN_NOISE = re.compile(r"[*_`#>|]+")
_SPEAKABLE = re.compile(r"[\w]", re.UNICODE)

# Seamless raqamlarni o'zbekcha o'qiy olmaydi ("2026" -> "dventyush"),
# shuning uchun ular sintezdan oldin so'zga aylantiriladi.
# O'zbek lotin apostrofi — ASCII ' so'zni ikkiga bo'lib, "to'qqiz"ni "to'q" qilib yubormasin
_O = "ʻ"
_ONES = ("", "bir", "ikki", "uch", f"to{_O}rt", "besh", "olti", "yetti", "sakkiz", f"to{_O}qqiz")
_TENS = ("", f"o{_O}n", "yigirma", f"o{_O}ttiz", "qirq", "ellik", "oltmish", "yetmish", "sakson", f"to{_O}qson")
_SCALES = ((1_000_000_000, "milliard"), (1_000_000, "million"), (1_000, "ming"))
_MAX_SPOKEN_NUMBER = 10**12

_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
# "1 500 000" bitta son — bo'shliq bilan ajratilgan minglik guruhlari birlashtiriladi
_SPACED_THOUSANDS = re.compile(r"(?<=\d)[ \u00a0\u202f](?=\d{3}\b)")
# "1.000.000" ko'rinishi ham uchraydi; ikkitadan kam guruh o'nlik kasr bo'lishi mumkin
_DOTTED_THOUSANDS = re.compile(r"\b\d{1,3}(?:\.\d{3}){2,}\b")
# "2026-yil", "1-chi" — chiziqcha raqam bilan so'zni ajratsa, u pauza bo'lib qolsin
_DIGIT_WORD_DASH = re.compile(r"(?<=\d)[-–](?=[^\W\d_])", re.UNICODE)
_PERCENT = re.compile(r"\s*%")
# "XIX asr" — Seamless "X I X" deb xato o'qiydi, shuning uchun so'zga yoziladi
_ROMAN_BODY = r"M{0,3}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})"
_ROMAN_TOKEN = re.compile(rf"\b(?=[IVXLCDM])({_ROMAN_BODY})\b")
_ROMAN_ASR = re.compile(
    rf"\b(?=[IVXLCDM])({_ROMAN_BODY})\s*[-–]?\s*(asr\w*)\b",
    re.IGNORECASE,
)
_ORDINAL_ONES = (
    "",
    "birinchi",
    "ikkinchi",
    "uchinchi",
    f"to{_O}rtinchi",
    "beshinchi",
    "oltinchi",
    "yettinchi",
    "sakkizinchi",
    f"to{_O}qqizinchi",
)
_ORDINAL_TENS = (
    "",
    f"o{_O}ninchi",
    "yigirmanchi",
    f"o{_O}ttizinchi",
    "qirqinchi",
    "ellikinchi",
    "oltmishinchi",
    "yetmishinchi",
    "saksoninchi",
    f"to{_O}qsoninchi",
)
_MONTHS = (
    "",
    "yanvar",
    "fevral",
    "mart",
    "aprel",
    "may",
    "iyun",
    "iyul",
    "avgust",
    "sentabr",
    "oktabr",
    "noyabr",
    "dekabr",
)
_DATE_DMY = re.compile(r"\b(\d{1,2})[./](\d{1,2})[./](\d{2,4})\b")
_DATE_YMD = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
_YEAR_RANGE = re.compile(
    r"\b(\d{4})\s*[-–—]\s*(\d{4})(?:\s*-?\s*yill?ar?)?\b",
    re.IGNORECASE,
)
_CLOCK = re.compile(r"\b(\d{1,2}):(\d{2})\b")
_DIGIT_ASR = re.compile(r"\b(\d{1,4})\s*[-–]?\s*(asr\w*)\b", re.IGNORECASE)
_MONTH_ALT = (
    "yanvar|fevral|mart|aprel|may|iyun|iyul|avgust|sentyabr|sentabr|"
    "oktyabr|oktabr|noyabr|dekabr"
)
_MONTH_CANON = {"sentyabr": "sentabr", "oktyabr": "oktabr"}
_DIGIT_MONTH = re.compile(
    rf"\b(\d{{1,2}})\s*[-–]?\s*({_MONTH_ALT})\b",
    re.IGNORECASE,
)
_DIGIT_MARTA = re.compile(r"\b(\d{1,2})\s*[-–]?\s*(marta)\b", re.IGNORECASE)
_APOS_RE = r"['ʻ’ʼ`‘]"
_BROKEN_TOQ_TENS = re.compile(
    rf"\bto{_APOS_RE}q(?=\s+(?:yigirma|o{_APOS_RE}ttiz|qirq|ellik|oltmish|yetmish|sakson|to{_APOS_RE}qson))",
    re.IGNORECASE,
)
_BROKEN_TOQIZ = re.compile(rf"\bto{_APOS_RE}qiz\b", re.IGNORECASE)
_MISSING_BIR_MING = re.compile(
    r"(?<!ming )\b((?:ikki |uch |toʻrt |to'rt |besh |olti |yetti |sakkiz |toʻqqiz |to'qqiz )yuz(?: [^\s]+){0,2})"
    r"\s+yildan\s+bir ming\b",
    re.IGNORECASE,
)
_BROKEN_ASR = re.compile(
    rf"\bo{_APOS_RE}nin(?:chi)?\s+to{_APOS_RE}qqiz\s+(asr\w*)",
    re.IGNORECASE,
)


def _under_thousand(value: int) -> list[str]:
    words: list[str] = []
    hundreds, rest = divmod(value, 100)
    if hundreds:
        if hundreds > 1:
            words.append(_ONES[hundreds])
        words.append("yuz")
    tens, ones = divmod(rest, 10)
    if tens:
        words.append(_TENS[tens])
    if ones:
        words.append(_ONES[ones])
    return words


def number_to_words(digits: str) -> str:
    """'2026' -> 'ikki ming yigirma olti'. Juda uzun yoki nol bilan boshlanadigan
    ketma-ketliklar (telefon, hisob raqami) raqamma-raqam o'qiladi."""
    if len(digits) > 1 and digits[0] == "0":
        return " ".join(_ONES[int(d)] or "nol" for d in digits)
    value = int(digits)
    if value >= _MAX_SPOKEN_NUMBER:
        return " ".join(_ONES[int(d)] or "nol" for d in digits)
    if value == 0:
        return "nol"
    words: list[str] = []
    for scale, name in _SCALES:
        count, value = divmod(value, scale)
        if count:
            if name == "ming" and count == 1:
                words.append("bir")
            else:
                words.extend(_under_thousand(count))
            words.append(name)
    words.extend(_under_thousand(value))
    return " ".join(w for w in words if w)


def roman_to_int(token: str) -> int | None:
    """'XIX' -> 19. Noto'g'ri ketma-ketlikni qabul qilmaydi."""
    raw = (token or "").strip().upper()
    if not raw or not _ROMAN_TOKEN.fullmatch(raw):
        return None
    values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    total = 0
    prev = 0
    for char in reversed(raw):
        value = values[char]
        if value < prev:
            total -= value
        else:
            total += value
            prev = value
    return total if total > 0 else None


def ordinal_uz(value: int) -> str:
    """19 -> o'n to'qqizinchi."""
    if value <= 0:
        return number_to_words(str(value))
    if value >= 100:
        rest = value % 100
        head = number_to_words(str(value - rest)) if value >= 100 else ""
        if rest == 0:
            return f"{head}inchi" if head else number_to_words(str(value))
        return f"{head} {ordinal_uz(rest)}".strip()
    if value < 10:
        return _ORDINAL_ONES[value]
    tens, ones = divmod(value, 10)
    if ones == 0:
        return _ORDINAL_TENS[tens]
    return f"{_TENS[tens]} {_ORDINAL_ONES[ones]}"


def expand_roman_numerals(text: str) -> str:
    """XIX / XIX-asr ni o'zbekcha so'zga yozadi — ovoz va xulosa uchun."""

    def asr_repl(match: re.Match[str]) -> str:
        number = roman_to_int(match.group(1))
        if number is None:
            return match.group(0)
        return f"{ordinal_uz(number)} {match.group(2)}"

    def token_repl(match: re.Match[str]) -> str:
        token = match.group(1)
        number = roman_to_int(token)
        if number is None or len(token) < 2:
            return token
        return number_to_words(str(number))

    out = _ROMAN_ASR.sub(asr_repl, text or "")
    return _ROMAN_TOKEN.sub(token_repl, out)


def _spell_number(match: re.Match[str]) -> str:
    raw = match.group(0)
    whole, sep, frac = raw.partition(",") if "," in raw else raw.partition(".")
    spoken = number_to_words(whole)
    if sep and frac:
        spoken = f"{spoken} butun {number_to_words(frac)}"
    return spoken


def _normalize_year(year: str) -> str:
    if len(year) == 2:
        value = int(year)
        year = f"20{year}" if value <= 79 else f"19{year}"
    return number_to_words(year)


def _spell_dmy(match: re.Match[str]) -> str:
    day, month, year = int(match.group(1)), int(match.group(2)), match.group(3)
    if not (1 <= day <= 31 and 1 <= month <= 12):
        return match.group(0)
    return f"{ordinal_uz(day)} {_MONTHS[month]} {_normalize_year(year)} yil"


def _spell_ymd(match: re.Match[str]) -> str:
    year, month, day = match.group(1), int(match.group(2)), int(match.group(3))
    if not (1 <= day <= 31 and 1 <= month <= 12):
        return match.group(0)
    return f"{ordinal_uz(day)} {_MONTHS[month]} {number_to_words(year)} yil"


def _spell_clock(match: re.Match[str]) -> str:
    hour, minute = int(match.group(1)), int(match.group(2))
    if hour > 23 or minute > 59:
        return match.group(0)
    if minute == 0:
        return f"soat {number_to_words(str(hour))}"
    return f"soat {number_to_words(str(hour))} {number_to_words(str(minute))} daqiqa"


def _spell_digit_asr(match: re.Match[str]) -> str:
    return f"{ordinal_uz(int(match.group(1)))} {match.group(2)}"


def _is_year(value: int) -> bool:
    return 1000 <= value <= 2099


def _spell_year_range(match: re.Match[str]) -> str:
    start, end = int(match.group(1)), int(match.group(2))
    if not (_is_year(start) and _is_year(end)):
        return match.group(0)
    return f"{number_to_words(str(start))} yildan {number_to_words(str(end))} yilgacha"


_BROKEN_TOQQAZ = re.compile(rf"\bto{_APOS_RE}qqaz\b", re.IGNORECASE)
_BROKEN_TOQQI = re.compile(
    rf"\bto{_APOS_RE}qqi(?=\s+(?:{_MONTH_ALT}|oyi\w*))",
    re.IGNORECASE,
)
_BROKEN_YILLIGI = re.compile(r"\byillig(?:ing|ining)\b", re.IGNORECASE)
_MISSING_MING_BEFORE_TOQQIZ = re.compile(
    rf"\bbir(?=\s+to{_APOS_RE}qqiz\s+yuz\b)",
    re.IGNORECASE,
)


def _canon_month(name: str) -> str:
    low = (name or "").lower()
    return _MONTH_CANON.get(low, low)


def repair_number_words(text: str) -> str:
    """Model 'toʻqqiz yuz'ni 'toʻq' / 'toʻqqaz' / 'toʻqqi' qilib yozib yuborganini tuzatadi."""
    if not (text or "").strip():
        return text or ""
    out = _BROKEN_TOQ_TENS.sub(f"to{_O}qqiz yuz", text)
    out = _BROKEN_TOQQAZ.sub(f"to{_O}qqiz", out)
    out = _BROKEN_TOQQI.sub(f"to{_O}qqizinchi", out)
    out = _BROKEN_TOQIZ.sub(f"to{_O}qqiz", out)
    out = _BROKEN_YILLIGI.sub("yilining", out)
    out = _MISSING_MING_BEFORE_TOQQIZ.sub("bir ming", out)
    out = _MISSING_BIR_MING.sub(r"bir ming \1 yildan bir ming", out)
    out = _BROKEN_ASR.sub(rf"o{_O}n to{_O}qqizinchi \1", out)
    return out


def _spell_digit_month(match: re.Match[str]) -> str:
    day = int(match.group(1))
    if not 1 <= day <= 31:
        return match.group(0)
    return f"{ordinal_uz(day)} {_canon_month(match.group(2))}"


def _spell_digit_marta(match: re.Match[str]) -> str:
    n = int(match.group(1))
    if not 1 <= n <= 99:
        return match.group(0)
    return f"{ordinal_uz(n)} {match.group(2).lower()}"


def ensure_ordinal_dates(text: str) -> str:
    """
    «o'n bir mart», «uch marta» kabi kardinal + sana/tartibni
    «o'n birinchi mart», «uchinchi marta» ga keltiradi.
    """
    if not (text or "").strip():
        return text or ""

    cards: dict[str, str] = {}
    for n in range(1, 32):
        spoken = number_to_words(str(n))
        ordinal = ordinal_uz(n)
        for key in {
            spoken.lower(),
            spoken.replace(_O, "'").lower(),
            spoken.replace(_O, "ʻ").lower(),
            spoken.replace("'", _O).lower(),
        }:
            cards[key] = ordinal

    month_re = _MONTH_ALT
    for card in sorted(cards.keys(), key=len, reverse=True):
        if not card.strip():
            continue
        # Apostroflarni moslashuvchan qilish
        parts = re.split(r"['ʻ’ʼ`‘]", card)
        esc = _APOS_RE.join(re.escape(p) for p in parts if p is not None)
        esc = esc.replace(r"\ ", r"\s+")
        pat_m = re.compile(rf"\b{esc}\s+({month_re})\b", re.IGNORECASE)
        text = pat_m.sub(
            lambda m, o=cards[card]: f"{o} {_canon_month(m.group(1))}",
            text,
        )
        pat_t = re.compile(rf"\b{esc}\s+(marta)\b", re.IGNORECASE)
        text = pat_t.sub(lambda m, o=cards[card]: f"{o} {m.group(1).lower()}", text)
    return text


# Xulosada Gemma inglizcha joy nomlarini chalkashtiradi
_UZ_PLACE_FIXES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bIron\b"), "Eron"),
    (re.compile(r"\biron\b"), "Eron"),
    (re.compile(r"\bIRAN\b"), "Eron"),
    (re.compile(r"\bIran\b"), "Eron"),
    (re.compile(r"\biran\b"), "Eron"),
    (re.compile(r"\bIslamic Republic of Iran\b", re.I), "Eron Islom Respublikasi"),
    (re.compile(r"\bTajikistan\b"), "Tojikiston"),
    (re.compile(r"\bAfghanistan\b"), "Afgʻoniston"),
    (re.compile(r"\bUnited States\b"), "AQSH"),
    (re.compile(r"\bUSA\b"), "AQSH"),
)


def normalize_uzbek_proper_names(text: str) -> str:
    """Iron/Iran → Eron kabi xulosadagi o‘zbekcha joy nomi xatolarini tuzatadi."""
    out = text or ""
    for pat, repl in _UZ_PLACE_FIXES:
        out = pat.sub(repl, out)
    return out


def spell_numbers_in_text(text: str) -> str:
    """Xulosadagi sana, yil, soat va raqamlarni o'zbekcha so'zga yozadi."""
    if not (text or "").strip():
        return text or ""
    out: list[str] = []
    for raw in text.splitlines():
        line = expand_roman_numerals(raw)
        line = _DIGIT_ASR.sub(_spell_digit_asr, line)
        line = _DATE_DMY.sub(_spell_dmy, line)
        line = _DATE_YMD.sub(_spell_ymd, line)
        line = _DIGIT_MONTH.sub(_spell_digit_month, line)
        line = _DIGIT_MARTA.sub(_spell_digit_marta, line)
        line = _YEAR_RANGE.sub(_spell_year_range, line)
        line = _CLOCK.sub(_spell_clock, line)
        line = _DIGIT_WORD_DASH.sub(" ", line)
        line = re.sub(r"\s*%\s*(?=foiz\b)", " ", line)
        line = _PERCENT.sub(" foiz", line)
        line = _SPACED_THOUSANDS.sub("", line)
        line = _DOTTED_THOUSANDS.sub(lambda m: m.group(0).replace(".", ""), line)
        line = _NUMBER.sub(_spell_number, line)
        line = re.sub(r"-(yil|chi|nchi)\b", r" \1", line)
        line = repair_number_words(line)
        line = ensure_ordinal_dates(line)
        line = normalize_uzbek_proper_names(line)
        line = re.sub(r"[ \t]{2,}", " ", line).strip()
        out.append(line)
    return "\n".join(out).strip()


def clean_for_speech(text: str) -> str:
    """Markdown bezaklari va raqamlarni ovozga yaroqli holga keltiradi."""
    lines: list[str] = []
    for raw in (text or "").splitlines():
        line = _LIST_MARKER.sub("", raw)
        line = _MARKDOWN_NOISE.sub(" ", line)
        line = re.sub(r"\s+", " ", line).strip()
        if line and _SPEAKABLE.search(line):
            lines.append(line)
    return spell_numbers_in_text("\n".join(lines))


def split_sentences(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """Matnni sintez uchun qulay bo'laklarga ajratadi."""
    chunks: list[str] = []
    buffer = ""
    for piece in _SENTENCE_SPLIT.split(text):
        piece = (piece or "").strip()
        if not piece:
            continue
        while len(piece) > max_chars:
            cut = piece.rfind(" ", 0, max_chars)
            if cut <= 0:
                cut = max_chars
            head, piece = piece[:cut].strip(), piece[cut:].strip()
            if head:
                chunks.append(head)
        if not piece:
            continue
        if not buffer:
            buffer = piece
        elif len(buffer) + 1 + len(piece) <= max_chars:
            buffer = f"{buffer} {piece}"
        else:
            chunks.append(buffer)
            buffer = piece
    if buffer:
        chunks.append(buffer)
    return chunks


def encode_wav(samples, sample_rate: int) -> bytes:
    """float32 [-1, 1] namunalarni 16-bit PCM WAV ga o'raydi (stdlib, qo'shimcha paketsiz)."""
    import numpy as np

    audio = np.asarray(samples, dtype="float32").squeeze()
    peak = float(np.abs(audio).max()) if audio.size else 0.0
    if peak > 1.0:
        audio = audio / peak
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(int(sample_rate))
        out.writeframes(pcm.tobytes())
    return buffer.getvalue()


def _is_oom(exc: BaseException) -> bool:
    name = type(exc).__name__.lower()
    if "outofmemory" in name:
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg


# 1.67B parametr fp16 + generatsiya buferlari
GPU_BYTES_NEEDED = int(3.9 * 1024**3)


def _free_vram_bytes() -> int | None:
    """Bo'sh videoxotira. nvidia-smi orqali — torch CUDA kontekstini ochmaslik uchun,
    aks holda CPU ga tushganda ham kartadan bir necha yuz MB band bo'lib qoladi."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    # torch standart holda 0-qurilmani oladi, shuning uchun birinchi qiymat
    values = [int(line) for line in out.split() if line.strip().isdigit()]
    return values[0] * 1024 * 1024 if values else None


def _gpu_has_room() -> bool:
    """Joy aniq yetmasa, OOM ga urinmaymiz — muvaffaqiyatsiz urinish kartada
    xotira qoldirib, yonidagi STT workerini ishdan chiqarishi mumkin."""
    free = _free_vram_bytes()
    if free is None:
        return True
    return free >= GPU_BYTES_NEEDED


def _load_processor(folder: Path):
    """
    Seamless protsessori. AutoProcessor transformers 5 da ishonchsiz,
    shuning uchun qismlardan yig'iladi (STT servisidagi bilan bir xil yondashuv).
    """
    from transformers.models.seamless_m4t.feature_extraction_seamless_m4t import (
        SeamlessM4TFeatureExtractor,
    )
    from transformers.models.seamless_m4t.processing_seamless_m4t import (
        SeamlessM4TProcessor,
    )

    try:
        return SeamlessM4TProcessor.from_pretrained(str(folder), local_files_only=True)
    except Exception as exc:
        logger.warning("TTS processor.from_pretrained: %s — qo'lda yig'iladi", exc)

    feature_extractor = SeamlessM4TFeatureExtractor.from_pretrained(
        str(folder), local_files_only=True
    )
    tokenizer = None
    errors: list[str] = []
    try:
        from transformers.models.seamless_m4t.tokenization_seamless_m4t import (
            SeamlessM4TTokenizer,
        )

        tokenizer = SeamlessM4TTokenizer.from_pretrained(str(folder), local_files_only=True)
    except Exception as exc:
        errors.append(f"SeamlessM4TTokenizer: {exc}")
    if tokenizer is None:
        try:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                str(folder), local_files_only=True, use_fast=False
            )
        except Exception as exc:
            errors.append(f"AutoTokenizer: {exc}")
    if tokenizer is None:
        raise RuntimeError("TTS tokenizer yuklanmadi: " + " | ".join(errors))
    return SeamlessM4TProcessor(feature_extractor, tokenizer)


class TtsService:
    """SeamlessM4T v2 vocoderini bir marta yuklab, xotirada ushlab turadi."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._device = self._wanted_device()
        self._model = None
        self._processor = None
        self._sample_rate = 16000
        self._load_error: str | None = None

    @staticmethod
    def _wanted_device() -> str:
        if TTS_DEVICE in {"cpu", "cuda", "mps"}:
            return TTS_DEVICE
        # "auto": joy aniq yetmasa torch ning CUDA sini uyg'otmaymiz. detect_device()
        # tekshirish uchun kartaga tenzor yozadi va shu bilan ~180 MB lik kontekst
        # ochiladi — to'lgan 8 GB kartada bu ham ortiqcha.
        free = _free_vram_bytes()
        if free is not None and free < GPU_BYTES_NEEDED:
            logger.info(
                "TTS: kartada %.1f GB bo'sh, %.1f GB kerak — CPU tanlandi",
                free / 1024**3,
                GPU_BYTES_NEEDED / 1024**3,
            )
            return "cpu"
        return detect_device()

    @property
    def is_ready(self) -> bool:
        return self._model is not None and self._processor is not None

    def status(self) -> dict[str, Any]:
        return {
            "ready": self.is_ready,
            "backend": "transformers" if self.is_ready else None,
            "model_key": "seamless-m4t-v2-tts",
            "device": self._device,
            "model_dir": str(TTS_DIR),
            "sample_rate": self._sample_rate,
            "languages": sorted(TTS_LANGS),
            "error": self._load_error,
        }

    def ensure_loaded(self) -> None:
        if self.is_ready:
            return
        with self._lock:
            if self.is_ready:
                return
            self._device = self._wanted_device()
            self._load_error = None
            try:
                self._load()
            except Exception as exc:
                self._load_error = str(exc)[:800]
                raise

    def _release_gpu(self) -> None:
        """CPU rejimida chaqirilmaydi: empty_accelerator_cache() ichidagi
        ipc_collect() torch da CUDA kontekstini ochib, kartadan bir necha yuz MB
        band qilib qo'yadi — 8 GB kartada bu yonidagi workerni ishdan chiqaradi."""
        if self._device == "cpu":
            return
        empty_accelerator_cache()

    def unload(self) -> None:
        with self._lock:
            self._model = None
            self._processor = None
            gc.collect()
            self._release_gpu()

    def synthesize(self, text: str, language: str = "") -> tuple[bytes, dict[str, Any]]:
        """Matnni WAV baytlariga aylantiradi."""
        import numpy as np

        source = clean_for_speech(text)
        if not source:
            raise ValueError("O'qish uchun matn bo'sh")
        if len(source) > MAX_TEXT_CHARS:
            source = source[:MAX_TEXT_CHARS].rsplit(" ", 1)[0]
        lang = resolve_tts_lang(language)

        self.ensure_loaded()
        chunks = split_sentences(source)
        gap = np.zeros(int(self._sample_rate * GAP_SECONDS), dtype="float32")
        pieces: list[Any] = []
        for idx, chunk in enumerate(chunks, start=1):
            logger.info("TTS bo'lagi %s/%s (%s belgi, %s)", idx, len(chunks), len(chunk), lang)
            wave_chunk = self._speak_chunk(chunk, lang)
            if wave_chunk.size:
                if pieces:
                    pieces.append(gap)
                pieces.append(wave_chunk)
            self._release_gpu()
        if not pieces:
            raise RuntimeError("Ovoz hosil bo'lmadi")

        audio = np.concatenate(pieces)
        meta = {
            "lang": lang,
            "chunks": len(chunks),
            "sample_rate": self._sample_rate,
            "duration": round(len(audio) / self._sample_rate, 2),
            "device": self._device,
        }
        return encode_wav(audio, self._sample_rate), meta

    def _load(self) -> None:
        folder = TTS_DIR
        if not (folder / "config.json").is_file():
            raise FileNotFoundError(
                f"SeamlessM4T v2 topilmadi: {folder}. "
                "`scripts/download_models.py seamless` ni ishga tushiring."
            )
        import torch
        from transformers import SeamlessM4Tv2ForTextToSpeech

        self._processor = None
        self._model = None
        self._release_gpu()

        logger.info("Seamless TTS yuklanmoqda: %s (qurilma=%s)", folder, self._device)
        self._processor = _load_processor(folder)

        if self._device in {"cuda", "mps"} and not _gpu_has_room():
            logger.warning(
                "TTS uchun videokartada joy yetarli emas (~%.1f GB kerak) — CPU ishlatiladi",
                GPU_BYTES_NEEDED / 1024**3,
            )
            self._device = "cpu"

        oom: str = ""
        if self._device in {"cuda", "mps"}:
            try:
                self._place_model(SeamlessM4Tv2ForTextToSpeech, folder, torch.float16, self._device)
            except Exception as exc:
                if not _is_oom(exc):
                    self._processor = None
                    self._model = None
                    empty_accelerator_cache()
                    raise
                oom = str(exc)[:200]

        # Bu yerga except blokdan chiqib kelinadi: istisno va uning traceback'i
        # yo'q qilingan, shuning uchun yarim ko'chirilgan tenzorlar endi bo'shaydi.
        # Tozalash aynan shu yerda bo'lishi shart — except ichida qilinsa,
        # traceback tenzorlarni ushlab turadi va kartada xotira qolib ketadi.
        if self._model is None:
            if oom:
                logger.warning("TTS %s ga sig'madi, CPU da yuklanadi: %s", self._device, oom)
                gc.collect()
                empty_accelerator_cache()
                self._device = "cpu"
            self._place_model(SeamlessM4Tv2ForTextToSpeech, folder, torch.float32, "cpu")
        self._model.eval()
        self._sample_rate = int(getattr(self._model.config, "sampling_rate", 16000))
        logger.info("Seamless TTS tayyor (qurilma=%s, sr=%s)", self._device, self._sample_rate)

    def _place_model(self, model_cls, folder: Path, dtype, device: str) -> None:
        model = model_cls.from_pretrained(
            str(folder),
            local_files_only=True,
            dtype=dtype,
            low_cpu_mem_usage=True,
        )
        try:
            model.to(device)
        except Exception:
            del model
            empty_accelerator_cache()
            raise
        self._model = model

    def _speak_chunk(self, chunk: str, lang: str):
        import numpy as np
        import torch

        assert self._model is not None and self._processor is not None
        inputs = self._processor(text=chunk, src_lang=lang, return_tensors="pt")
        device = next(self._model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items() if hasattr(v, "to")}
        with torch.inference_mode():
            output = self._model.generate(**inputs, tgt_lang=lang)[0]
        return np.asarray(output.to("cpu", torch.float32).numpy(), dtype="float32").squeeze()


tts_service = TtsService()
