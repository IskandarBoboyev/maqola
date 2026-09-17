"""OCR chiqishini tozalash va Surya decoder-loop axlatini aniqlash."""

from __future__ import annotations

import re
from collections import Counter

_WORD = re.compile(
    r"[A-Za-zА-Яа-яЁёҒғҚқҲҳҶҷӢӣӮӯЎў]{2,}",
    re.UNICODE,
)


def collapse_ocr_repeats(text: str) -> str:
    """НИНИНИ / Хи Хи Хи kabi decoder loopni qisqartiradi."""
    if not text:
        return ""
    text = re.sub(r"(.)\1{3,}", r"\1\1", text)
    text = re.sub(r"(.{1,4}?)\1{4,}", r"\1\1", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(\S+)(?:\s+\1){3,}\b", r"\1", text, flags=re.IGNORECASE)
    return text


def _trigram_repeat_ratio(text: str) -> float:
    compact = re.sub(r"\s+", "", text.lower())
    if len(compact) < 40:
        return 0.0
    grams = [compact[i : i + 3] for i in range(len(compact) - 2)]
    return 1.0 - (len(set(grams)) / max(len(grams), 1))


def looks_like_ocr_garbage(text: str) -> bool:
    """Takrorlanuvchi bo'g'in / bir xil harf — Surya loop belgisi."""
    if not text or not text.strip():
        return True
    compact = re.sub(r"\s+", "", text)
    # Bo'sh qatorlarga sochilgan 1–2 harfli «matn» — OCR muvaffaqiyatsiz
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines:
        tiny = sum(1 for ln in lines if len(re.sub(r"\s+", "", ln)) <= 2)
        if tiny / len(lines) >= 0.55 and len(compact) <= 120:
            return True
    # Juda qisqa va so‘zsiz — haqiqiy hujjat emas
    words = _WORD.findall(text)
    if len(compact) < 24 and len(words) < 3:
        return True
    if len(compact) < 12:
        return False
    collapsed = collapse_ocr_repeats(text)
    if len(text) >= 80 and len(collapsed) < 0.65 * len(text):
        return True
    if _trigram_repeat_ratio(text) > 0.70:
        return True
    runs = sum(len(m.group(0)) for m in re.finditer(r"(.)\1{2,}", compact))
    if runs / max(len(compact), 1) > 0.18:
        return True
    window = compact[:80]
    if len(window) >= 24 and len(set(window)) <= 6:
        return True
    if len(compact) >= 30:
        grams = [compact[i : i + 2] for i in range(len(compact) - 1)]
        top = Counter(grams).most_common(1)
        if top and top[0][1] / len(grams) > 0.22:
            return True
    words = _WORD.findall(text)
    letters = sum(1 for ch in compact if ch.isalpha())
    if letters >= 40 and len(words) < 4:
        return True
    tokens = re.findall(r"\S+", text)
    if len(tokens) >= 10:
        short = Counter(tok.lower() for tok in tokens if 1 <= len(tok) <= 4)
        if short:
            top = short.most_common(1)[0][1]
            if top / len(tokens) > 0.28:
                return True
    return False


def ocr_quality_score(text: str) -> float:
    """Uzunroq, so'zli, takrorlanmagan matn — yuqori ball."""
    if not text or not text.strip():
        return 0.0
    words = _WORD.findall(text)
    real = [w for w in words if len(w) >= 3]
    unique = len({w.lower() for w in real})
    letters = sum(1 for ch in text if ch.isalpha())
    repeat = _trigram_repeat_ratio(text)
    if looks_like_ocr_garbage(text) or repeat > 0.70:
        return max(0.0, 0.15 * len(real) + 0.02 * letters)
    score = float(letters + 4 * len(real) + 2 * unique)
    return score * (1.0 - 0.85 * repeat)
