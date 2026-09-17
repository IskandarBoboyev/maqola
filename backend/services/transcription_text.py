"""
Transkripsiya matnini tozalash va sifatini tekshirish.

Tashqi STT API lari ba'zan xato holatda matn o'rniga Python obyektining
o'zini (`Hypothesis(score=tensor(...))`) qaytaradi yoki nutqni tanimay
"Odi. Udi. O bo." kabi bo'g'in parchalarini beradi. Bunday matn xulosa va
tarjimaga o'tib ketmasligi kerak.

Seamless ba'zan decoder loop qiladi («исломии исломии…», «ба он ҷо…»)
yoki o‘rta joyida inglizcha gallyutsinatsiya qo‘shadi.
"""

from __future__ import annotations

import re

# STT javobiga tushib qoladigan obyekt reprlari
_JUNK_PREFIXES = ("Hypothesis(", "NBestHypotheses(", "tensor(", "array(")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+")
_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
_APOSTROPHE = str.maketrans({"ʻ": "'", "ʼ": "'", "‘": "'", "’": "'", "`": "'"})
_HALLUCINATION = {
    "odi",
    "udi",
    "mdi",
    "o'di",
    "o`di",
    "omoqda",
    "oinidi",
    "mdan",
    "odan",
    "mlar",
    "tdim",
    "pigmator",
    "kabeet",
}
_CYR_RE = re.compile(r"[\u0400-\u04FF]")
_LAT_WORD_RUN = re.compile(
    r"(?<![\w])[A-Za-z][A-Za-z0-9',.\-%]*"
    r"(?:\s+[A-Za-z][A-Za-z0-9',.\-%]*){3,}"
)


def collapse_transcription_repeats(text: str) -> str:
    """
    Seamless decoder loop: bir so‘z yoki 2–5 so‘zli ibora ketma-ket takrorlansa —
    bitta nusxa qoldiriladi.
    """
    raw = (text or "").strip()
    if not raw:
        return ""
    out = re.sub(r"\b(\S+)(?:\s+\1){2,}\b", r"\1", raw, flags=re.IGNORECASE)
    for n in range(5, 1, -1):
        pat = re.compile(
            rf"((?:\S+\s+){{{n - 1}}}\S+)(?:\s+\1){{2,}}",
            re.IGNORECASE,
        )
        prev = None
        while prev != out:
            prev = out
            out = pat.sub(r"\1", out)
    # Yonma-yon bir xil qisqa jumlalar
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(out) if p.strip()]
    if len(parts) >= 2:
        deduped: list[str] = []
        prev_key = ""
        for part in parts:
            key = re.sub(r"[^\w]+", "", part.lower(), flags=re.UNICODE)
            if key and key == prev_key:
                continue
            deduped.append(part)
            prev_key = key
        out = " ".join(deduped)
    return re.sub(r"\s{2,}", " ", out).strip()


def strip_foreign_script_hallucination(text: str) -> str:
    """
    Asosan kirill matnda to‘satdan uzun lotin (ingliz) bo‘lagi —
    Seamless gallyutsinatsiyasi; shu joydan kesiladi.
    """
    raw = (text or "").strip()
    if not raw:
        return ""
    cyr = len(_CYR_RE.findall(raw))
    if cyr < 16:
        return raw
    match = _LAT_WORD_RUN.search(raw)
    if not match:
        return raw
    latin_len = len(match.group(0))
    if latin_len < 24:
        return raw
    prefix = raw[: match.start()].rstrip(" ,;:-–—")
    prefix_cyr = len(_CYR_RE.findall(prefix))
    if prefix_cyr >= 12 and (match.start() > len(raw) * 0.25 or latin_len > 40):
        return prefix
    return raw


def sanitize_transcription(text: str) -> str:
    """Matn ichidagi obyekt/tenzor reprlari, takror va til aralashuvini tozalaydi."""
    cleaned = text or ""
    for prefix in _JUNK_PREFIXES:
        cleaned = _drop_balanced(cleaned, prefix)
    if has_junk_repr(cleaned):
        cleaned = re.sub(r"(Hypothesis|NBestHypotheses|tensor|array)\([^()]*\)", " ", cleaned)
        cleaned = re.sub(r"(Hypothesis|NBestHypotheses)\(.*$", " ", cleaned, flags=re.S)
    cleaned = collapse_transcription_repeats(cleaned)
    cleaned = strip_foreign_script_hallucination(cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+\n", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def has_junk_repr(text: str) -> bool:
    """Javobda obyekt repri bor edimi (log uchun)."""
    return any(prefix in (text or "") for prefix in _JUNK_PREFIXES)


def looks_like_broken_transcription(text: str) -> bool:
    """
    STT nutqni tanimaganmi.

    Belgilar: qisqa bo'g'in "so'zlar" ko'p, jumlalar bir-ikki harfdan
    iborat va takrorlanadi.
    """
    raw = (text or "").strip()
    if not raw:
        return True
    words = _WORD_RE.findall(raw)
    if len(words) < 15:
        return False

    collapsed = collapse_transcription_repeats(raw)
    if len(raw) >= 80 and len(collapsed) < 0.55 * len(raw):
        return True

    short = sum(1 for w in words if len(w) <= 2)
    if short / len(words) > 0.30:
        return True

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(raw) if s.strip()]
    if len(sentences) >= 8:
        tiny = sum(1 for s in sentences if len(_WORD_RE.findall(s)) <= 2)
        if tiny / len(sentences) > 0.45:
            return True
        counts: dict[str, int] = {}
        for sentence in sentences:
            key = re.sub(r"[^\w]", "", sentence.lower())
            if len(key) <= 6:
                counts[key] = counts.get(key, 0) + 1
        if counts and max(counts.values()) >= 4:
            return True

    long_words = [w for w in words if len(w) >= 4]
    return len(long_words) / len(words) < 0.30


def _norm_word(word: str) -> str:
    return word.translate(_APOSTROPHE).lower()


def strip_stt_hallucinations(text: str) -> str:
    """Deepcore gallyutsinatsiyasi: «Odi. Udi. O bo.» jumlalarini olib tashlaydi."""
    raw = sanitize_transcription(text)
    if not raw:
        return ""
    kept: list[str] = []
    parts = _SENTENCE_SPLIT_RE.split(raw) if _SENTENCE_SPLIT_RE.search(raw) else [raw]
    for sentence in parts:
        sentence = sentence.strip(" \t\n,;:-")
        if not sentence:
            continue
        words = _WORD_RE.findall(sentence)
        if not words:
            continue
        real = [
            w
            for w in words
            if len(w) >= 3 and _norm_word(w) not in _HALLUCINATION
        ]
        if not real:
            continue
        if len(real) == 1 and len(real[0]) <= 3:
            continue
        kept.append(sentence.rstrip("."))
    return ". ".join(kept).strip()


def salvage_transcription(text: str) -> str:
    """Yaroqsiz obyekt/bo‘g‘inlarni olib, qolgan haqiqiy jumlalarni qaytaradi."""
    return strip_stt_hallucinations(sanitize_transcription(text))


def usable_transcription(text: str) -> bool:
    """Xulosa/tarjima uchun yetarli haqiqiy so‘z bormi."""
    raw = salvage_transcription(text)
    words = [w for w in _WORD_RE.findall(raw) if len(w) >= 4]
    return len(words) >= 8 or len(raw) >= 80


def pick_better_transcription(*candidates: str) -> str:
    """Uzun haqiqiy so‘zi ko‘proq bo‘lgan variantni tanlaydi."""
    best = ""
    best_score = -1
    for raw in candidates:
        text = salvage_transcription(raw)
        if not text:
            continue
        words = _WORD_RE.findall(text)
        long_w = sum(1 for w in words if len(w) >= 4)
        score = long_w * 10 + len(text)
        if not looks_like_broken_transcription(text):
            score += 1000
        if score > best_score:
            best = text
            best_score = score
    return best


def _drop_balanced(text: str, prefix: str) -> str:
    """`prefix` dan boshlanib qavslari yopilgan bo'lakni o'chiradi."""
    out = text
    while True:
        start = out.find(prefix)
        if start < 0:
            return out
        depth = 0
        end = -1
        for i in range(start + len(prefix) - 1, len(out)):
            char = out[i]
            if char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        if end < 0:
            return out[:start].rstrip()
        out = (out[:start].rstrip() + " " + out[end:].lstrip()).strip()
