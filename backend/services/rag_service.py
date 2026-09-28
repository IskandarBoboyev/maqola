"""
Foydalanuvchi tasdiqlagan hujjatlarni RAG bazasiga yozish va qidirish.

Indeks faqat «Bazaga yozish» bosilganda to'ldiriladi.

Qidiruv gibrid: SQLite FTS5 (kalit so'z) va embedding (ma'no) ro'yxatlari
RRF bilan birlashtiriladi. Kalit so'z aniq nom, sana va raqamda kuchli;
embedding esa so'z shakli o'zgarganda yoki savol boshqa tilda berilganda
topadi. Embedding worker o'chiq bo'lsa qidiruv eski, FTS5 yo'lida davom
etadi. Internetga chiqilmaydi.
"""

from __future__ import annotations

import logging
import threading
import time

from backend.config import (
    EMBED_DIM,
    EMBED_MODEL_KEY,
    RAG_CANDIDATES,
    RAG_CHUNK_CHARS,
    RAG_MIN_COSINE,
    RAG_RRF_K,
    RAG_TOP_K,
    embed_model_ready,
)
from backend.database import (
    chunks_without_vectors,
    get_document,
    get_rag_chunks_by_ids,
    list_rag_documents,
    load_rag_vectors,
    rag_stats,
    replace_rag_chunks,
    save_rag_vectors,
    search_rag_chunks,
    vector_version,
)
from backend.services.ocr_parser import ocr_parser

logger = logging.getLogger(__name__)

# Vektorlar kichik va kam o'zgaradi — har so'rovda diskdan o'qimaymiz.
# Kalit: davlat, qiymat: (versiya, bo'lak id lari, matritsa).
_VECTOR_CACHE: dict[str, tuple[int, list[int], object]] = {}

# Worker o'chiq bo'lsa har so'rovda uni ko'tarishga urinib, chatni
# ushlab qolmaymiz — muvaffaqiyatsiz urinishdan keyin shuncha soniya kutamiz.
# Bu vaqt ichida worker orqa fonda isitiladi, keyingi savol vektorli bo'ladi.
_EMBED_COOLDOWN_SECONDS = 45.0
_embed_blocked_until = 0.0
_warming = threading.Lock()


def _source_texts(doc: dict) -> list[tuple[str, str]]:
    """Indekslanadigan matnlar: asl/transkripsiya, tarjima, xulosa."""
    parts: list[tuple[str, str]] = []
    original = (doc.get("original_text") or doc.get("transcription") or "").strip()
    if original:
        parts.append(("original", original))
    translation = (doc.get("translation_uz") or "").strip()
    if translation and translation != original:
        parts.append(("translation", translation))
    summary = (doc.get("summary") or "").strip()
    if summary and summary not in {original, translation}:
        parts.append(("summary", summary))
    return parts


def _embed_available() -> bool:
    """Og'irliklar diskda va yaqinda xato bo'lmagan bo'lsa — urinib ko'ramiz."""
    if not embed_model_ready():
        return False
    return time.monotonic() >= _embed_blocked_until


def _mark_embed_failed(exc: Exception) -> None:
    global _embed_blocked_until
    _embed_blocked_until = time.monotonic() + _EMBED_COOLDOWN_SECONDS
    logger.warning(
        "Embedding ishlamadi, %.0f soniya faqat kalit so'z qidiruvi: %s",
        _EMBED_COOLDOWN_SECONDS,
        exc,
    )


def _warm_up_async() -> None:
    """Workerni orqa fonda ko'taradi — joriy savol kutib qolmasin."""
    if not _warming.acquire(blocking=False):
        return

    def run() -> None:
        try:
            from backend.services.embed_rpc import embed_rpc

            embed_rpc.warm_up()
            logger.info("Embedding workeri isitildi")
        except Exception as exc:
            logger.info("Embedding workeri ko'tarilmadi: %s", exc)
        finally:
            _warming.release()

    threading.Thread(target=run, name="embed-warmup", daemon=True).start()


def _to_blob(vector: list[float]) -> bytes:
    import numpy as np

    return np.asarray(vector, dtype="<f4").tobytes()


def _embed_and_store(items: list[tuple[int, int, str]]) -> int:
    """(bo'lak id, hujjat id, matn) uchliklarini vektorga aylantirib saqlaydi.

    Embedding ixtiyoriy qism: xato bo'lsa 0 qaytaradi va hujjat FTS5 orqali
    baribir topiladi."""
    if not items or not _embed_available():
        return 0
    from backend.services.embed_rpc import embed_rpc

    try:
        vectors = embed_rpc.encode([text for _, _, text in items], kind="passage")
    except Exception as exc:
        _mark_embed_failed(exc)
        return 0
    if len(vectors) != len(items):
        logger.warning(
            "Embedding soni mos kelmadi: %s ta vektor, %s ta bo'lak",
            len(vectors),
            len(items),
        )
        return 0
    rows = [
        (chunk_id, doc_id, _to_blob(vec))
        for (chunk_id, doc_id, _), vec in zip(items, vectors)
    ]
    dim = len(vectors[0]) if vectors else EMBED_DIM
    return save_rag_vectors(rows, model=EMBED_MODEL_KEY, dim=dim)


def backfill_vectors(limit: int = 256) -> dict:
    """Embeddingsiz qolgan bo'laklarni to'ldiradi (eski indeks uchun)."""
    pending = chunks_without_vectors(limit=limit)
    if not pending:
        return {"pending": 0, "vectors": 0, "done": True}
    items = [
        (int(row["id"]), int(row["document_id"]), str(row["content"] or ""))
        for row in pending
    ]
    written = _embed_and_store(items)
    remaining = len(chunks_without_vectors(limit=1))
    return {"pending": len(items), "vectors": written, "done": remaining == 0}


def index_document(doc_id: int) -> dict:
    """
    Hujjat matnini RAG ga yozadi (eski yozuvlarni almashtiradi).

    Returns:
        chunks, vectors, filename, in_rag
    """
    doc = get_document(doc_id)
    if doc is None:
        raise FileNotFoundError("Hujjat topilmadi")

    pieces = _source_texts(doc)
    if not pieces:
        raise ValueError("Yozish uchun matn yo'q. Avval faylni qayta ishlang.")

    chunks: list[tuple[int, str, str]] = []
    for source, text in pieces:
        for piece in ocr_parser.iter_text_chunks(text, max_chars=RAG_CHUNK_CHARS):
            chunks.append((len(chunks), piece, source))

    if not chunks:
        raise ValueError("Matn bo'laklarga ajralmadi")

    filename = str(doc.get("filename") or "")
    chunk_ids = replace_rag_chunks(doc_id, chunks, filename)
    vectors = _embed_and_store(
        [(cid, doc_id, text) for cid, (_, text, _) in zip(chunk_ids, chunks)]
    )
    logger.info(
        "RAG ga yozildi: %s (%s bo'lak, %s vektor)", filename, len(chunk_ids), vectors
    )
    return {
        "document_id": doc_id,
        "filename": filename,
        "chunks": len(chunk_ids),
        "vectors": vectors,
        "in_rag": True,
        "country": str(doc.get("country") or ""),
    }


def _vector_matrix(country: str | None):
    """Davlat bo'yicha (id lar, matritsa). Kesh versiya raqamiga qarab yangilanadi."""
    import numpy as np

    key = country or ""
    version = vector_version()
    cached = _VECTOR_CACHE.get(key)
    if cached and cached[0] == version:
        return cached[1], cached[2]

    ids, blobs = load_rag_vectors(country)
    width = EMBED_DIM * 4
    # Model almashgan bo'lsa eski o'lchamdagi yozuvlar tushib qolsin
    usable = [(cid, blob) for cid, blob in zip(ids, blobs) if len(blob) == width]
    if not usable:
        matrix = np.zeros((0, EMBED_DIM), dtype="float32")
        _VECTOR_CACHE[key] = (version, [], matrix)
        return [], matrix

    kept_ids = [cid for cid, _ in usable]
    matrix = np.frombuffer(b"".join(blob for _, blob in usable), dtype="<f4").reshape(
        len(usable), EMBED_DIM
    )
    _VECTOR_CACHE[key] = (version, kept_ids, matrix)
    return kept_ids, matrix


def vector_search(
    question: str,
    limit: int,
    country: str | None = None,
    *,
    min_score: float | None = None,
) -> list[int]:
    """Ma'no bo'yicha eng yaqin bo'lak id lari (yaqindan uzoqqa).

    min_score: cosine past bo'lsa — zaif (savolga aloqasiz) parchalar
    tushib qoladi; LLM ularni «to'ldirish» uchun ishlatmasin.
    """
    if not _embed_available():
        return []
    ids, matrix = _vector_matrix(country)
    if not ids:
        return []

    import numpy as np

    from backend.services.embed_rpc import embed_rpc

    try:
        query = embed_rpc.encode([question], kind="query", fast=True)
    except Exception as exc:
        _mark_embed_failed(exc)
        _warm_up_async()
        return []
    if not query:
        return []

    threshold = RAG_MIN_COSINE if min_score is None else float(min_score)
    # Vektorlar normallashtirilgan — skalyar ko'paytma cosine ga teng
    scores = matrix @ np.asarray(query[0], dtype="float32")
    order = np.argsort(-scores)
    if not len(order):
        return []
    best = float(scores[int(order[0])])
    # Eng yaxshi ham past bo'lsa — savol bazaga mos emas
    if best < threshold:
        return []
    # Faqat eng yaxshiga yaqin parchalar
    margin = 0.06
    picked: list[int] = []
    for i in order:
        sc = float(scores[i])
        if sc < threshold or sc < best - margin:
            break
        picked.append(ids[int(i)])
        if len(picked) >= limit:
            break
    return picked


def _fuse(ranked_lists: list[list[int]], limit: int) -> list[int]:
    """Reciprocal Rank Fusion — ro'yxatlarni ball normalizatsiyasisiz qo'shadi."""
    scores: dict[int, float] = {}
    for ranked in ranked_lists:
        for rank, chunk_id in enumerate(ranked, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (RAG_RRF_K + rank)
    order = sorted(scores, key=lambda cid: (-scores[cid], cid))
    return order[:limit]


def retrieve(question: str, limit: int | None = None, country: str | None = None) -> list[dict]:
    """Savolga mos RAG bo'laklari: kalit so'z va ma'no qidiruvi birlashtirilgan.

    Semantik hitlar RAG_MIN_COSINE dan past bo'lsa tashlanadi. Natija bo'sh
    bo'lsa chat «topilmadi» deb javob beradi — zaif kontekst bilan
    gallyutsinatsiya qilmaslik uchun.
    """
    top_k = limit or RAG_TOP_K
    # Birinchi qatlamda ko'proq nomzod — keyin asl/tarjima xulosadan ustun turadi
    pool = max(top_k * 2, top_k)
    keyword = search_rag_chunks(question, limit=RAG_CANDIDATES, country=country)
    semantic = vector_search(question, RAG_CANDIDATES, country=country)
    if not semantic:
        return _rerank_hits(keyword, question, top_k)

    keyword_ids = [int(hit["id"]) for hit in keyword if hit.get("id") is not None]
    # Faqat yetarli kuchli semantik + kalit so'z; zaif vektorlar chiqarib tashlanadi
    order = _fuse([keyword_ids, semantic], pool) if keyword_ids else list(semantic)[:pool]
    if not order:
        return _rerank_hits(keyword, question, top_k)

    by_id = {int(hit["id"]): hit for hit in keyword if hit.get("id") is not None}
    missing = [cid for cid in order if cid not in by_id]
    for hit in get_rag_chunks_by_ids(missing):
        by_id[int(hit["id"])] = hit
    fused = [by_id[cid] for cid in order if cid in by_id]
    return _rerank_hits(fused, question, top_k)


def _query_tokens(question: str) -> list[str]:
    import re

    stop = {
        "nima", "qanday", "qayerda", "qachon", "kim", "nega", "uchun", "bilan",
        "bo'yicha", "boyicha", "haqida", "deb", "bu", "shu", "va", "yoki", "ham",
        "the", "what", "how", "when", "where", "who", "why", "about", "with",
        "что", "как", "где", "когда", "кто", "почему", "это", "для", "про",
        "o'sha", "osha", "oʻsha", "shunda", "edi", "ekan", "bo'lish", "bolish",
    }
    tokens = re.findall(r"[\w\u0400-\u04FF'-ʻʼʼ]+", question or "", flags=re.UNICODE)
    out: list[str] = []
    for t in tokens:
        nt = _norm_text(t).strip("?.!,;:\"«»")
        if len(nt) < 3:
            continue
        if nt in stop:
            continue
        out.append(nt)
    return out


def _norm_text(text: str) -> str:
    """O'zbek apostroflari / registr — solishtirish uchun."""
    s = (text or "").casefold()
    for a, b in (("ʻ", "'"), ("ʼ", "'"), ("'", "'"), ("`", "'"), ("'", "'")):
        s = s.replace(a, b)
    return s


def _lexical_overlap(content: str, tokens: list[str]) -> float:
    """Savol tokenlari bo'lakda nechta uchraydi — yillar qo'shimcha ball oladi."""
    if not tokens:
        return 0.0
    text = _norm_text(content)
    score = 0.0
    for tok in tokens:
        t = _norm_text(tok)
        if not t:
            continue
        if t in text:
            score += 2.0 if (tok.isdigit() and len(tok) == 4) else 1.0
            continue
        # Qisqa ildiz: istadilar ≈ istashardi
        if len(t) >= 5 and t[:5] in text:
            score += 0.6
    return score


def _split_sentences(text: str) -> list[str]:
    import re

    raw = (text or "").replace("\n", " ").strip()
    if not raw:
        return []
    parts = re.split(r"(?<=[.!?…])\s+|\s*;\s*", raw)
    out: list[str] = []
    for p in parts:
        s = " ".join(p.split()).strip(" \t-—")
        if len(s) >= 20:
            out.append(s)
    return out or ([raw] if len(raw) >= 20 else [])


def focused_sentences(hits: list[dict], question: str, limit: int = 4) -> list[str]:
    """Savolga eng mos jumlalarni ball bo'yicha tanlaydi."""
    tokens = _query_tokens(question)
    if not tokens or not hits:
        return []
    scored: list[tuple[float, str]] = []
    seen: set[str] = set()
    for hit in hits:
        src = str(hit.get("source") or "").lower()
        # Asl matn afzal; xulosa zaifroq
        src_w = {"original": 1.0, "transcription": 0.9, "translation": 0.55, "summary": 0.35}.get(
            src, 0.5
        )
        for sent in _split_sentences(str(hit.get("content") or "")):
            key = _norm_text(sent)
            if key in seen:
                continue
            seen.add(key)
            lex = _lexical_overlap(sent, tokens)
            if lex <= 0:
                continue
            scored.append((lex * src_w, sent))
    scored.sort(key=lambda x: -x[0])
    return [s for _, s in scored[:limit]]


def _stem_tokens(text: str) -> set[str]:
    out: set[str] = set()
    for tok in _query_tokens(text):
        t = _norm_text(tok)
        if len(t) >= 5:
            out.add(t[:5])
    return out


def extractive_answer(hits: list[dict], question: str) -> str | None:
    """Savolga mos jumlalardan bitta paragraf. Yangi gap qo'shilmaydi."""
    tokens = _query_tokens(question)
    if len(tokens) < 2 or not hits:
        return None

    located: list[tuple[int, int, str, float]] = []
    best_score = 0.0
    best_loc: tuple[int, int] | None = None
    for hi, hit in enumerate(hits):
        for si, sent in enumerate(_split_sentences(str(hit.get("content") or ""))):
            lex = _lexical_overlap(sent, tokens)
            located.append((hi, si, sent, lex))
            if lex > best_score:
                best_score = lex
                best_loc = (hi, si)
    if best_loc is None or best_score < 1.8:
        return None

    hi0, si0 = best_loc
    other_best = max((lex for hi, _si, _sent, lex in located if hi != hi0), default=0.0)
    # Ikki hujjat deyarli teng mos — noto'g'ri paragraf yopishtirmaymiz
    if other_best >= best_score - 0.5 and best_score < 2.5:
        return None

    best_sent = next(sent for hi, si, sent, _lex in located if hi == hi0 and si == si0)
    best_stems = _stem_tokens(best_sent)
    chosen: list[tuple[int, str]] = []
    seen: set[str] = set()
    for hi, si, sent, lex in located:
        if hi != hi0:
            continue
        near = abs(si - si0) <= 2
        tied = bool(best_stems & _stem_tokens(sent))
        if si != si0 and not (near and (lex >= 0.8 or tied)):
            continue
        if si != si0 and lex < 0.6 and not tied:
            continue
        key = _norm_text(sent)
        if not key or key in seen:
            continue
        seen.add(key)
        chosen.append((si, sent))
    chosen.sort()
    if len(chosen) > 4:
        chosen.sort(key=lambda item: (abs(item[0] - si0), item[0]))
        chosen = chosen[:4]
        chosen.sort()

    parts: list[str] = []
    total = 0
    for _si, sent in chosen:
        piece = sent.strip().rstrip(".") + "."
        if parts and total + len(piece) > 900:
            break
        parts.append(piece)
        total += len(piece) + 1
    if not parts:
        return None
    return " ".join(parts)


def _rerank_hits(hits: list[dict], question: str, limit: int) -> list[dict]:
    """Kalit so'z mosligi + asl matn ustuvorligi bilan qayta tartiblaydi.

    Tarjima OCR xatosi ko'p bo'lishi mumkin — bir xil hujjatda asl matn
    bo'lsa u avvalroq turadi.
    """
    if limit <= 0 or not hits:
        return []
    tokens = _query_tokens(question)
    src_bonus = {
        "original": 5.0,
        "transcription": 3.5,
        "translation": 0.0,
        "summary": -0.5,
    }
    scored: list[tuple[float, int, dict]] = []
    for idx, hit in enumerate(hits):
        src = str(hit.get("source") or "").lower()
        content = str(hit.get("content") or "")
        lex = _lexical_overlap(content, tokens)
        # Eng yaxshi jumla balli ham qo'shiladi
        sent_bonus = 0.0
        for sent in _split_sentences(content)[:12]:
            sent_bonus = max(sent_bonus, _lexical_overlap(sent, tokens))
        bonus = src_bonus.get(src, 0.0)
        scored.append((-(lex + sent_bonus * 1.5 + bonus), idx, hit))
    scored.sort()
    out = [h for _, _, h in scored[:limit]]

    # Bir hujjatdan asl matn bor bo'lsa — shu hujjat tarjima/xulosasini pastga
    # tushiramiz (kontekstdagi chalkashlik kamayadi)
    has_original: set[int] = set()
    for h in out:
        if str(h.get("source") or "").lower() == "original":
            did = int(h.get("document_id") or 0)
            if did:
                has_original.add(did)
    if has_original:
        preferred = [
            h
            for h in out
            if str(h.get("source") or "").lower() == "original"
            or int(h.get("document_id") or 0) not in has_original
        ]
        for h in out:
            if h not in preferred:
                preferred.append(h)
        out = preferred[:limit]
    return out


def build_context(hits: list[dict], question: str = "") -> str:
    """LLM ga beriladigan KONTEKST satri (savolga mos jumlalar yuqorida)."""
    source_label = {
        "original": "asl matn",
        "transcription": "transkripsiya",
        "translation": "tarjima",
        "summary": "xulosa",
    }
    focus = focused_sentences(hits, question, limit=4) if question else []
    blocks: list[str] = []
    if focus:
        blocks.append(
            "SAVOLGA ENG MOS JUMLAR (avvalo shulardan javob yozing):\n"
            + "\n".join(f"- {s}" for s in focus)
        )
    for hit in hits:
        name = hit.get("filename") or f"hujjat-{hit.get('document_id')}"
        body = (hit.get("content") or "").strip()
        if not body:
            continue
        kind = source_label.get(str(hit.get("source") or "").lower(), "matn")
        blocks.append(f"[{name} · {kind}]\n{body}")
    if not blocks:
        return ""
    header = (
        "Quyida FAQAT bazadan topilgan parchalar. "
        "Javobni bitta paragraf qiling: savolga tegishli faktlarni "
        "shu parchadan yig'ing. Parcha boshidagi aloqasiz jumlani "
        "ko'chirmang. Kontekstda yo'q fakt qo'shmang. Ro'yxat yozmang.\n\n"
    )
    return header + "\n\n---\n\n".join(blocks)


def stats(country: str | None = None) -> dict[str, int]:
    return rag_stats(country=country)


_CATALOG_HINTS = (
    "nima bor",
    "nimalar bor",
    "qanday mavzu",
    "qanday ma'lumot",
    "qanday malumot",
    "qanday hujjat",
    "qanday fayl",
    "mavzular",
    "ma'lumotlar bor",
    "malumotlar bor",
    "bazada",
    "bazadagi",
    "katalog",
    "ro'yxat",
    "royxat",
    "overview",
    "what topics",
    "what documents",
    "what's in",
    "whats in",
    "какие темы",
    "что есть",
    "какие документы",
    "hujjatlar haqida",
    "qisqacha mazmun",
    "umumiy ma'lumot",
    "umumiy malumot",
)


def is_catalog_question(question: str) -> bool:
    """Bazada nima bor / qanday mavzular — meta-savol."""
    q = (question or "").strip().casefold()
    if len(q) < 8:
        return False
    # Aniq fakt so'rovi emasligi: katalog so'zlari + umumiy so'rov
    hits = sum(1 for h in _CATALOG_HINTS if h in q)
    if hits >= 2:
        return True
    if hits >= 1 and any(
        x in q
        for x in (
            "yana",
            "qanday",
            "nima",
            "nimalar",
            "mavzu",
            "ma'lumot",
            "malumot",
            "hujjat",
            "bor",
            "list",
            "topics",
        )
    ):
        return True
    return False


def build_catalog_reply(country: str | None = None, limit: int = 20) -> tuple[str, list[dict]]:
    """RAG hujjatlarining qisqa mazmuni — meta-savol uchun."""
    docs = list_rag_documents(country=country, limit=limit)
    if not docs:
        return (
            "Tanlangan davlat RAG bazasi bo‘sh. Pipeline kartasida "
            "«Bazaga yozish» tugmasini bosing.",
            [],
        )
    lines = [
        f"Ha, bazada {len(docs)} ta hujjat bor. Qisqacha mazmunlari:",
        "",
    ]
    sources: list[dict] = []
    for i, doc in enumerate(docs, 1):
        name = (doc.get("filename") or f"hujjat-{doc.get('id')}").strip()
        blurb = (doc.get("summary") or "").strip() or (doc.get("snippet") or "").strip()
        blurb = " ".join(blurb.split())
        if len(blurb) > 220:
            blurb = blurb[:217].rstrip() + "…"
        if blurb:
            lines.append(f"{i}) {name} — {blurb}")
        else:
            lines.append(f"{i}) {name}")
        did = int(doc.get("id") or 0)
        if did:
            sources.append({"document_id": did, "filename": name})
    lines.extend(
        [
            "",
            "Aniq fakt kerak bo‘lsa — shu hujjatlar asosida aniq savol bering "
            "(ism, sana, voqea, raqam).",
        ]
    )
    return "\n".join(lines), sources


NO_HIT_REPLY = (
    "Iltimos, ma'lumotlar asosida aniq savol bering — men aniq savolga "
    "aniq faktlar bilan javob berishga mo‘ljallanganman."
)

_IDENTITY_HINTS = (
    "qaysi model",
    "qaysi ai",
    "qaysi sun'iy",
    "qaysi suniy",
    "which model",
    "what model",
    "who are you",
    "what are you",
    "kim san",
    "kim siz",
    "sen kim",
    "siz kim",
    "modelisan",
    "modelmisan",
    "modelmisiz",
    "nima model",
    "какая модель",
    "кто ты",
    "ты кто",
)


def is_identity_question(question: str) -> bool:
    """Model / yordamchi haqidagi meta-savol — RAG ga yuborilmasin."""
    q = (question or "").strip().casefold()
    if len(q) < 5:
        return False
    if any(h in q for h in _IDENTITY_HINTS):
        return True
    # «sam qaysi AI…», «sen qaysi…»
    if ("model" in q or "ai" in q or "gemma" in q) and any(
        x in q for x in ("qaysi", "kim", "nima", "who", "what", "which")
    ):
        return True
    return False


def build_identity_reply(model_key: str = "gemma-4") -> str:
    """Qaysi model ekanligi — qisqa, maxfiy javob (model nomi ochilmaydi)."""
    del model_key  # chaqiruvchi uzatishi mumkin; javobda ishlatilmaydi
    return "Men maxsus sun'iy intellekt modeliman."
