"""
Hujjat tarjimasi: struktura saqlash va model chiqimini tozalash.

NLLB va (zaxira) LLM tarjima bir xil qoidalarga bo'ysunadi:
    - xulosa yo'q
    - paragraf / ro'yxat / adabiyotlar ketma-ketligi saqlanadi
    - prompt izohlari, HTML, markdown chiqishga tushmasin
"""

from __future__ import annotations

import html
import re
from difflib import SequenceMatcher

_THINK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)
_CHANNEL_RE = re.compile(r"<\|/?[a-zA-Z0-9_]+(?:\|>|>)")
_THOUGHT_HEAD_RE = re.compile(
    r"(?:^|\n)\s*(?:thought|thinking|reasoning|here's a thinking process)"
    r"[\s\S]*?(?=\n\n|\Z)",
    re.IGNORECASE,
)
_QISM_LINE_RE = re.compile(
    r"^\s*(?:qism|part|chunk|bo['‘’`ʻ]?lak)\s+\d+\s*[:.\-–—]?\s*",
    re.IGNORECASE,
)
_PREAMBLE_RE = re.compile(
    r"^\s*(?:here is (?:the )?(?:uzbek )?translation|uzbek translation|"
    r"translation|tarjima|o['‘’`ʻ]?zbekcha tarjima|"
    r"thought|thinking|reasoning)\s*[:.\-–—]?\s*",
    re.IGNORECASE,
)
_HTML_TAG_RE = re.compile(r"</?[a-zA-Z][^>]*>")
# Haqiqiy HTML teglari — nomi belgilari (<Digital Qazaqstan>) saqlanadi
_REAL_HTML_TAGS = frozenset(
    {
        "a",
        "abbr",
        "b",
        "br",
        "code",
        "div",
        "em",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "hr",
        "i",
        "img",
        "li",
        "ol",
        "p",
        "pre",
        "script",
        "span",
        "strong",
        "style",
        "table",
        "tbody",
        "td",
        "th",
        "thead",
        "tr",
        "ul",
    }
)
_HREF_RE = re.compile(r"""(?:href|src)\s*=\s*["'][^"']*["']""", re.IGNORECASE)
# Model ba'zan &quot; ni "& quot;" qilib yozadi
_BROKEN_ENTITY_RE = re.compile(
    r"&\s*(amp|quot|lt|gt|apos|#\d+|#x[0-9a-fA-F]+)\s*;",
    re.IGNORECASE,
)
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_MD_BOLD_RE = re.compile(r"\*\*([^*]+)\*\*")
_MD_ITALIC_RE = re.compile(r"(?<!\*)\*([^*\n]+)\*(?!\*)")
_MD_HEADING_RE = re.compile(r"^#{1,6}\s+", re.MULTILINE)
_BARE_STAR_RE = re.compile(r"(?:^|\s)\*+\s*")
_URL_RE = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)
_FAKE_URL_RE = re.compile(
    r"https?://(?:example\.com|localhost|placeholder|www\.qism\.org)[^\s]*",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?。؟؛])\s+")
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[,;:،؛])\s+")
_META_LINE_RE = re.compile(
    r"^\s*(?:\*+\s*)?(?:title|context|role|goal|format|style|constraint|"
    r"analyze the (?:request|source)|source text|target language|"
    r"momlakat/tasvir)\s*[:/]",
    re.IGNORECASE,
)


def iter_document_units(text: str, max_chars: int = 600) -> list[tuple[str, str]]:
    """
    Hujjatni tarjima birliklariga ajratadi.

    Returns:
        (matn, keyingi_ajratgich) juftliklari. Ajratgich ``\\n`` yoki ``\\n\\n``.
        Bo'sh qatorlar orqali paragraf, qisqa qatorlar (adabiyotlar) saqlanadi.
    """
    raw = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    if not raw.strip():
        return []

    blocks = re.split(r"\n[ \t]*\n+", raw)
    units: list[tuple[str, str]] = []
    for block in blocks:
        block = block.strip()
        if not block:
            continue
        lines = [ln.rstrip() for ln in block.split("\n") if ln.strip()]
        if _is_line_list(lines):
            for idx, line in enumerate(lines):
                sep = "\n" if idx < len(lines) - 1 else "\n\n"
                if len(line) <= max_chars:
                    units.append((line, sep))
                else:
                    pieces = split_long_paragraph(line, max_chars)
                    for j, piece in enumerate(pieces):
                        units.append((piece, sep if j == len(pieces) - 1 else " "))
            continue
        if len(block) <= max_chars:
            units.append((block, "\n\n"))
            continue
        pieces = split_long_paragraph(block, max_chars)
        for j, piece in enumerate(pieces):
            units.append((piece, "\n\n" if j == len(pieces) - 1 else " "))
    return units


def join_document_units(pairs: list[tuple[str, str]]) -> str:
    """Tarjima birliklarini asl ajratgichlar bilan yig'adi."""
    if not pairs:
        return ""
    out: list[str] = []
    for text, sep in pairs:
        piece = (text or "").strip()
        if not piece:
            continue
        out.append(piece)
        out.append(sep)
    return "".join(out).strip()


def split_long_paragraph(text: str, max_chars: int) -> list[str]:
    """Uzun paragrafni jumla chegarasida bo'ladi — so'zlar kesilmaydi."""
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    if not sentences:
        return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]
    out: list[str] = []
    buf: list[str] = []
    size = 0
    for sent in sentences:
        extra = len(sent) + (1 if buf else 0)
        if size + extra > max_chars and buf:
            out.append(" ".join(buf))
            buf = [sent]
            size = len(sent)
        else:
            buf.append(sent)
            size += extra
    if buf:
        out.append(" ".join(buf))
    return out


_ACRONYM_MAX_LETTERS = 4
_SENTENCE_END = (".", "!", "?", ":", "…", "»", '"')

# Tarjima modeli atoqli nomlarni ba'zan ma'noga o'giradi
# (Ховар -> Xudovand) yoki alifboni buzadi (Точикистон -> Toʻxikiston).
# Manba matnida nom bo'lsa, chiqishdagi noto'g'ri shakl to'g'rilanadi.
_APOS = r"[ʻ'’`´ʼ]?"
PROPER_NOUN_FIXES: tuple[tuple[str, str, str], ...] = (
    (r"Тоҷикистон|Точикистон", "Tojikiston", rf"To{_APOS}[xqkh]ikist[oa]n|Tajikistan|Tadjikiston"),
    (r"Душанбе", "Dushanbe", r"Dushanb[ao]|Dushambe|Dushanbey"),
    (r"Ховар", "Xovar", r"Xudovand|Xudojo{_APOS}y|Rabbiy|Xovard|Xa[vw]{1,2}ar|Havar|Xavvar"),
    (r"Ӯзбекистон|Узбекистон", "Oʻzbekiston", rf"O{_APOS}zbekist[oa]n|Uzbekistan|Uzbekiston"),
    (r"Қазоқистон|Қазокистон|Казокистон", "Qozogʻiston", r"Qaz[oa]qist[oa]n|Kazakhstan|Qozogʻor"),
    (r"Қирғизистон|Кирғизистон", "Qirgʻiziston", r"Qirg{_APOS}iz[ei]st[oa]n|Kyrgyzstan"),
    (r"Афғонистон|Афгонистон", "Afgʻoniston", rf"Afg{_APOS}[oa]nist[oa]n|Afghanistan"),
    (r"Туркманистон", "Turkmaniston", r"Turkm[ae]nist[oa]n|Turkmenistan"),
    (r"Русия|Россия", "Rossiya", r"Rusiya|Russia"),
    (r"Хитой", "Xitoy", r"China|Chin\b"),
    (r"Ҷумҳурӣ|Чумхурӣ|Чумхурии|Ҷумҳурии", "Respublika", r"Jumhuriyat|Jumhuriy"),
)

_COMPILED_NOUN_FIXES = tuple(
    (re.compile(src, re.IGNORECASE), target, re.compile(rf"\b(?:{wrong})(\w*)", re.IGNORECASE))
    for src, target, wrong in PROPER_NOUN_FIXES
)


def fix_proper_nouns(source: str, output: str) -> str:
    """Manbada atoqli nom bo'lsa, tarjimadagi buzilgan shaklini to'g'rilaydi."""
    text = output or ""
    if not text.strip() or not (source or "").strip():
        return text
    for src_re, target, wrong_re in _COMPILED_NOUN_FIXES:
        if not src_re.search(source):
            continue
        text = wrong_re.sub(lambda m: _match_case(m.group(0), target + m.group(1)), text)
    return text


def _match_case(found: str, replacement: str) -> str:
    """Almashtirishda asl yozilish uslubini saqlaydi (BOSH HARF / bosh harf)."""
    letters = [c for c in found if c.isalpha()]
    if letters and all(c.isupper() for c in letters):
        return replacement.upper()
    if letters and letters[0].isupper():
        return replacement
    return replacement[:1].lower() + replacement[1:]


def normalize_caps_for_translation(text: str) -> tuple[str, bool]:
    """
    BOSH HARFLI so'zlarni gap holiga keltiradi.

    NLLB katta harfli matnni buzadi (ТОЧИКИСТОН -> TOʻXIKISTON), kichik
    harfda esa to'g'ri o'giradi. Qisqa qisqartmalar (АМИТ, СХШ) o'zgarmaydi.

    Returns:
        (tayyorlangan matn, butun matn bosh harfda edimi).
    """
    raw = text or ""
    if not raw.strip():
        return raw, False

    parts = re.split(r"(\s+)", raw)
    words = [i for i, part in enumerate(parts) if part.strip()]
    caps_idx = [i for i in words if _is_caps_word(parts[i])]
    if not caps_idx:
        return raw, False

    lowered: list[int] = []
    caps_set = set(caps_idx)
    for pos, i in enumerate(caps_idx):
        letters = [c for c in parts[i] if c.isalpha()]
        if len(letters) <= _ACRONYM_MAX_LETTERS and not _has_caps_neighbour(
            words, caps_set, i
        ):
            continue
        parts[i] = parts[i].lower()
        lowered.append(i)

    if not lowered:
        return raw, False

    for i in lowered:
        if _starts_sentence(parts, words, i):
            parts[i] = _capitalize_first(parts[i])

    letter_words = [i for i in words if any(c.isalpha() for c in parts[i])]
    all_caps = bool(letter_words) and len(caps_set) >= len(letter_words)
    return "".join(parts), all_caps


def restore_caps(text: str) -> str:
    """Sarlavha asli bosh harfda bo'lsa, tarjimani ham bosh harfga qaytaradi."""
    return (text or "").upper()


def _is_caps_word(word: str) -> bool:
    letters = [c for c in word if c.isalpha()]
    return len(letters) >= 2 and all(c.isupper() for c in letters)


def _has_caps_neighbour(words: list[int], caps: set[int], index: int) -> bool:
    """Qisqartma qatorda yolg'iz turibmi yoki bosh harfli sarlavha ichidami."""
    pos = words.index(index)
    for neighbour in (pos - 1, pos + 1):
        if 0 <= neighbour < len(words) and words[neighbour] in caps:
            return True
    return False


def _starts_sentence(parts: list[str], words: list[int], index: int) -> bool:
    pos = words.index(index)
    if pos == 0:
        return True
    prev = parts[words[pos - 1]].rstrip()
    return prev.endswith(_SENTENCE_END)


def _capitalize_first(word: str) -> str:
    for i, ch in enumerate(word):
        if ch.isalpha():
            return word[:i] + ch.upper() + word[i + 1 :]
    return word


def split_for_translation(text: str, max_chars: int) -> list[str]:
    """
    Tarjima uchun mayda bo'laklar: jumla -> ergash gap -> so'z chegarasi.

    NLLB uzun kiritmada oxirgi jumlalarni tashlab ketadi, shuning uchun
    qisqargan bo'lakni shu funksiya bilan maydalab qayta yuboriladi.
    """
    pieces: list[str] = []
    for piece in split_long_paragraph(text, max_chars):
        if len(piece) <= max_chars:
            pieces.append(piece)
            continue
        pieces.extend(_split_clauses(piece, max_chars))
    return [p.strip() for p in pieces if p.strip()]


_REPEAT_SIMILARITY = 0.80


def collapse_translation_repeats(text: str) -> str:
    """
    Tarjima modeli aylanib qolganda takrorlangan ibora/jumlalarni qisqartiradi.

    NLLB ba'zan bir bo'lakni o'nlab marta qaytaradi ("Shahid Shahid Shahid…").
    Yonma-yon kelgan o'xshash bo'laklardan biri qoladi.
    """
    raw = (text or "").strip()
    if not raw:
        return ""
    # So‘z / qisqa ibora loop (decoder sticky token)
    raw = re.sub(r"(.)\1{4,}", r"\1\1", raw)
    raw = re.sub(r"\b(\S+)(?:\s+\1){2,}\b", r"\1", raw, flags=re.IGNORECASE)
    # 2–4 so‘zlik ibora takrori
    raw = re.sub(
        r"\b((?:\S+\s+){1,3}\S+)(?:\s+\1){2,}\b",
        r"\1",
        raw,
        flags=re.IGNORECASE,
    )
    sentences = _dedupe_neighbours(
        [s for s in _SENTENCE_SPLIT_RE.split(raw) if s.strip()]
    )
    out: list[str] = []
    for sentence in sentences:
        clauses = [c for c in _CLAUSE_SPLIT_RE.split(sentence) if c.strip()]
        if len(clauses) > 1:
            sentence = " ".join(_dedupe_neighbours(clauses))
        out.append(sentence.strip())
    joined = re.sub(r"\s{2,}", " ", " ".join(out)).strip()
    # Takrorlangan bo'lak olib tashlanganda oxirida "," qolib ketadi
    trimmed = joined.rstrip(" ,;:")
    if trimmed and trimmed != joined and raw.rstrip().endswith((".", "!", "?", "»", '"')):
        trimmed += "."
    return trimmed or joined


def looks_degenerate(source: str, output: str) -> bool:
    """Tarjima aylanib ketganmi — asl matndan sezilarli uzun yoki takroriy."""
    src = (source or "").strip()
    out = (output or "").strip()
    if not out:
        return False
    if len(src) >= 60 and len(out) > 1.7 * len(src):
        return True
    collapsed = collapse_translation_repeats(out)
    return len(out) >= 120 and len(collapsed) < 0.75 * len(out)


def pick_translation(source: str, current: str, candidate: str) -> str:
    """Ikki variantdan sog'lomini, teng bo'lsa asl uzunlikka yaqinini tanlaydi."""
    if not candidate:
        return current
    if not current:
        return candidate
    cur_bad = looks_truncated(source, current) or looks_degenerate(source, current)
    cand_bad = looks_truncated(source, candidate) or looks_degenerate(source, candidate)
    if cur_bad != cand_bad:
        return candidate if cur_bad else current
    target = len(source)
    return candidate if abs(len(candidate) - target) < abs(len(current) - target) else current


def _dedupe_neighbours(pieces: list[str]) -> list[str]:
    """Yonma-yon kelgan (deyarli) bir xil bo'laklardan bittasini qoldiradi."""
    kept: list[str] = []
    for piece in pieces:
        clean = piece.strip()
        if not clean:
            continue
        if kept and _similar(kept[-1], clean):
            if len(clean) > len(kept[-1]):
                kept[-1] = clean
            continue
        kept.append(clean)
    return kept


def _similar(left: str, right: str) -> bool:
    a, b = _norm_for_compare(left), _norm_for_compare(right)
    if not a or not b:
        return False
    if a == b:
        return True
    if min(len(a), len(b)) < 12:
        return False
    return SequenceMatcher(None, a, b).ratio() >= _REPEAT_SIMILARITY


def _norm_for_compare(text: str) -> str:
    return re.sub(r"[^\w\s]", "", (text or "").lower()).strip()


def looks_truncated(source: str, output: str) -> bool:
    """
    Tarjima asl matnga nisbatan qisqarib qolganmi.

    Kirill -> lotin uzunligi taxminan 1:1, shuning uchun sezilarli
    qisqarish yoki jumlalar sonining kamayishi — tashlab ketilgan matn.
    """
    src = (source or "").strip()
    out = (output or "").strip()
    if not src:
        return False
    if not out:
        return True
    if len(src) >= 120 and len(out) < 0.62 * len(src):
        return True
    src_sents = _sentence_count(src)
    return src_sents >= 3 and _sentence_count(out) < 0.6 * src_sents


def _sentence_count(text: str) -> int:
    return len([s for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()])


def _split_clauses(text: str, max_chars: int) -> list[str]:
    """Bitta uzun jumlani vergul, so'ng so'z chegarasida bo'ladi."""
    out: list[str] = []
    buf: list[str] = []
    size = 0
    for clause in (c.strip() for c in _CLAUSE_SPLIT_RE.split(text)):
        if not clause:
            continue
        extra = len(clause) + (1 if buf else 0)
        if size + extra > max_chars and buf:
            out.append(" ".join(buf))
            buf, size = [clause], len(clause)
        else:
            buf.append(clause)
            size += extra
    if buf:
        out.append(" ".join(buf))
    final: list[str] = []
    for piece in out:
        if len(piece) <= max_chars:
            final.append(piece)
            continue
        final.extend(_split_words(piece, max_chars))
    return final


def _split_words(text: str, max_chars: int) -> list[str]:
    """Oxirgi chora — so'z chegarasida bo'lish (so'z kesilmaydi)."""
    out: list[str] = []
    buf: list[str] = []
    size = 0
    for word in text.split():
        extra = len(word) + (1 if buf else 0)
        if size + extra > max_chars and buf:
            out.append(" ".join(buf))
            buf, size = [word], len(word)
        else:
            buf.append(word)
            size += extra
    if buf:
        out.append(" ".join(buf))
    return out


def _decode_html_entities(text: str) -> str:
    """Bir necha marta kodlangan &amp;quot; / &amp;lt; ni to'liq ochadi."""
    prev = None
    out = text or ""
    while prev != out:
        prev = out
        # "& quot;" → "&quot;" (model/tozalagich bo'shliq qo'shgan)
        out = _BROKEN_ENTITY_RE.sub(r"&\1;", out)
        out = html.unescape(out)
    return out


def _normalize_spaced_quotes(text: str) -> str:
    """\" Name \" / « Name » atrofidagi ortiqcha bo'shliqlarni yumshatadi."""
    out = re.sub(r'(^|[\s(\[{])"\s+([^"\n]+?)\s+"([\s)\]}.,;:!?]|$)', r'\1"\2"\3', text)
    out = re.sub(r"(^|[\s(\[{])«\s+([^»\n]+?)\s+»([\s)\]}.,;:!?]|$)", r"\1«\2»\3", out)
    return out


def _restore_angle_name_markers(text: str) -> str:
    """Model <Digital Qazaqstan> ni \\" Digital Qazaqstan \\" qilganini qayta tiklaydi."""

    def _repl(match: re.Match[str]) -> str:
        name = match.group(1).strip()
        # Kamida 2 ta Capital so'z — dastur/loyiha nomi
        if re.fullmatch(r"[A-Z][A-Za-z0-9]*(?:[ -][A-Z][A-Za-z0-9]*)+", name):
            return f"<{name}>"
        return match.group(0)

    # Avval bo'shliqli: " Digital Qazaqstan "
    out = re.sub(r'"\s+([^"\n]+?)\s+"', _repl, text)
    return out


def _strip_html_keep_name_markers(text: str) -> str:
    """Haqiqiy HTML teglarini olib tashlaydi; <Digital Qazaqstan> kabi nomlarni saqlaydi."""

    def _replace(match: re.Match[str]) -> str:
        raw = match.group(0)
        inner = raw[1:-1].strip()
        if inner.startswith("/"):
            inner = inner[1:].strip()
        name = inner.split(None, 1)[0].lower() if inner else ""
        name = name.split("=", 1)[0].rstrip("/").lower()
        # Attributli yoki ma'lum HTML teg — o'chirish
        if "=" in raw or name in _REAL_HTML_TAGS:
            return ""
        # Lotin/raqam/bo'shliqli nom belgisi — saqlash
        if re.fullmatch(r"[A-Za-z][A-Za-z0-9 ._'’-]{0,80}", inner):
            return raw
        return ""

    return _HTML_TAG_RE.sub(_replace, text)


def clean_translation_output(text: str) -> str:
    """HTML, markdown, thought, 'Qism N' va soxta URL larni olib tashlaydi."""
    cleaned = _decode_html_entities(text or "").replace("\r\n", "\n")
    if not cleaned.strip():
        return ""
    cleaned = _THINK_RE.sub("", cleaned)
    cleaned = _CHANNEL_RE.sub("", cleaned)
    cleaned = _THOUGHT_HEAD_RE.sub("\n", cleaned)
    cleaned = _FAKE_URL_RE.sub("", cleaned)
    cleaned = _HREF_RE.sub("", cleaned)
    cleaned = _strip_html_keep_name_markers(cleaned)
    cleaned = _restore_angle_name_markers(cleaned)
    cleaned = _normalize_spaced_quotes(cleaned)
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = _MD_BOLD_RE.sub(r"\1", cleaned)
    cleaned = _MD_ITALIC_RE.sub(r"\1", cleaned)
    cleaned = _MD_HEADING_RE.sub("", cleaned)
    cleaned = _URL_RE.sub("", cleaned)

    lines: list[str] = []
    for raw_line in cleaned.split("\n"):
        line = raw_line.strip()
        if not line:
            lines.append("")
            continue
        line = _QISM_LINE_RE.sub("", line)
        line = _PREAMBLE_RE.sub("", line)
        line = _BARE_STAR_RE.sub(" ", line)
        line = re.sub(r"\s{2,}", " ", line).strip(" -*:")
        if not line:
            continue
        if line.lower() in {"thought", "thinking", "reasoning"}:
            continue
        if _META_LINE_RE.match(line):
            continue
        if _is_english_meta(line):
            continue
        lines.append(line)
    text_out = "\n".join(lines)
    text_out = re.sub(r"\n{3,}", "\n\n", text_out)
    return text_out.strip()


_EXTRA_PREAMBLE_RE = re.compile(
    r"^\s*(?:here(?:'s| is) (?:a |the )?(?:translation|result|output)|"
    r"translated(?: text)?|tarjima(?:si)?|natija|note|eslatma|"
    r"in (?:english|uzbek|russian)|o['‘’`ʻ]?zbekcha|"
    r"the (?:following|above) (?:is|text))\s*[:.\-–—]?\s*",
    re.IGNORECASE,
)
_EXTRA_TRAILER_RE = re.compile(
    r"(?:\n|\s{2,})(?:note|eslatma|explanation|tushuntirish|summary|xulosa)\s*[:.\-–—].*$",
    re.IGNORECASE | re.DOTALL,
)


def strip_translation_extras(
    source: str,
    output: str,
    *,
    trim_long: bool = False,
) -> str:
    """
    Studio / literal rejim: faqat tarjima qolsin — kirish izohi, xulosa, eslatma yo‘q.

    trim_long=False (sukut): to‘liq tarjimani kesmaydi — NLLB ba'zan manbadan
    uzunroq chiqaradi; uni qisqartirish matn yo‘qolishiga olib keladi.
    """
    text = collapse_translation_repeats(clean_translation_output(output or ""))
    if not text:
        return ""
    text = _EXTRA_PREAMBLE_RE.sub("", text).strip()
    text = _EXTRA_TRAILER_RE.sub("", text).strip()
    # Manba qayta yozilgan bo‘lsa (src: ... tgt: ...) — oxirgi blokni olamiz
    for marker in ("Translation:", "Tarjima:", "Translated text:", "Output:"):
        if marker.lower() in text.lower():
            idx = text.lower().rfind(marker.lower())
            text = text[idx + len(marker) :].strip(" :\n")
    src = (source or "").strip()
    # Faqat aniq meta-qo‘shimcha (LLM) uchun — NLLB literal da o‘chirilgan
    if trim_long and src and len(text) > max(120, int(len(src) * 3.5)):
        parts = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        if len(parts) > 1:
            text = parts[0]
        else:
            text = collapse_translation_repeats(text)
    return collapse_translation_repeats(text).strip()


def _is_english_meta(line: str) -> bool:
    """Model o'ylashi / inglizcha ko'rsatma qatorlari."""
    low = line.lower()
    markers = (
        "analyze the",
        "constraint",
        "source text",
        "target language",
        "do not use",
        "thinking process",
        "here's a thinking",
        "only return",
        "maintain the exact",
        "length/content",
        "main topic",
        "important facts",
        "must include",
    )
    return any(m in low for m in markers)


_EN_LABEL_RE = re.compile(
    r"^\s*(?:tone|style|main idea|target|audience|context|length|format|"
    r"constraint|role|goal|input text|output|summary|key point|"
    r"crucial|shift|note|analysis)\b",
    re.IGNORECASE,
)
_EN_STOP = {
    "the",
    "and",
    "of",
    "to",
    "in",
    "a",
    "is",
    "that",
    "this",
    "with",
    "for",
    "after",
    "his",
    "was",
    "were",
    "from",
    "style",
    "idea",
    "target",
    "audience",
    "summary",
}


def clean_summary_output(text: str) -> str:
    """Xulosadan yorliq, markdown va inglizcha meta qatorlarni olib tashlaydi."""
    from backend.services.tts_service import (
        normalize_uzbek_proper_names,
        spell_numbers_in_text,
    )

    cleaned = normalize_uzbek_proper_names(spell_numbers_in_text(clean_translation_output(text)))
    if not cleaned:
        return ""
    kept: list[str] = []
    for line in cleaned.split("\n"):
        raw = line.strip()
        if not raw:
            if kept and kept[-1] != "":
                kept.append("")
            continue
        if _EN_LABEL_RE.match(raw):
            # "Main Idea 1: actual sentence" — ikkinchi qismini saqlash
            parts = re.split(r":\s+", raw, maxsplit=1)
            if len(parts) == 2 and len(parts[1]) > 40 and not _EN_LABEL_RE.match(parts[1]):
                raw = parts[1]
            else:
                continue
        if looks_like_english(raw) and len(raw.split()) < 8:
            continue
        kept.append(normalize_uzbek_proper_names(raw))
    out = re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()
    return normalize_uzbek_proper_names(out)


def looks_like_english(text: str) -> bool:
    """Xulosa hali inglizcha yorliq/matnmi."""
    words = re.findall(r"[A-Za-z']+", text or "")
    if len(words) < 6:
        return False
    hits = sum(1 for w in words if w.lower() in _EN_STOP)
    return hits >= 5 or hits / len(words) >= 0.18


def looks_like_cyrillic(text: str) -> bool:
    """Xulosa kirill alifbosidami (o'zbek/tojik/rus)."""
    letters = [c for c in (text or "") if c.isalpha()]
    if len(letters) < 12:
        return False
    cyr = sum(1 for c in letters if "\u0400" <= c <= "\u04ff")
    return cyr / len(letters) >= 0.35


def _is_line_list(lines: list[str]) -> bool:
    """Adabiyotlar / raqamli ro'yxat: ko'p qisqa qator."""
    if len(lines) < 3:
        return False
    short = sum(1 for ln in lines if len(ln) <= 240)
    numbered = sum(1 for ln in lines if re.match(r"^\s*(?:\d+[\.\)]|[-*•])\s+", ln))
    return short / len(lines) >= 0.7 or numbered / len(lines) >= 0.5
