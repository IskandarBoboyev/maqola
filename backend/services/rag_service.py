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
    RAG_RRF_K,
    RAG_TOP_K,
    embed_model_ready,
)
from backend.database import (
    chunks_without_vectors,
    get_document,
    get_rag_chunks_by_ids,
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


def vector_search(question: str, limit: int, country: str | None = None) -> list[int]:
    """Ma'no bo'yicha eng yaqin bo'lak id lari (yaqindan uzoqqa)."""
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

    # Vektorlar normallashtirilgan — skalyar ko'paytma cosine ga teng
    scores = matrix @ np.asarray(query[0], dtype="float32")
    top = min(limit, scores.shape[0])
    best = np.argpartition(-scores, top - 1)[:top]
    best = best[np.argsort(-scores[best])]
    return [ids[i] for i in best]


def _fuse(ranked_lists: list[list[int]], limit: int) -> list[int]:
    """Reciprocal Rank Fusion — ro'yxatlarni ball normalizatsiyasisiz qo'shadi."""
    scores: dict[int, float] = {}
    for ranked in ranked_lists:
        for rank, chunk_id in enumerate(ranked, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (RAG_RRF_K + rank)
    order = sorted(scores, key=lambda cid: (-scores[cid], cid))
    return order[:limit]


def retrieve(question: str, limit: int | None = None, country: str | None = None) -> list[dict]:
    """Savolga mos RAG bo'laklari: kalit so'z va ma'no qidiruvi birlashtirilgan."""
    top_k = limit or RAG_TOP_K
    # Birinchi qatlamda ko'proq nomzod — keyin asl/tarjima xulosadan ustun turadi
    pool = max(top_k * 2, top_k)
    keyword = search_rag_chunks(question, limit=RAG_CANDIDATES, country=country)
    semantic = vector_search(question, RAG_CANDIDATES, country=country)
    if not semantic:
        return _prefer_full_text(keyword, top_k)

    keyword_ids = [int(hit["id"]) for hit in keyword if hit.get("id") is not None]
    order = _fuse([keyword_ids, semantic], pool)
    if not order:
        return _prefer_full_text(keyword, top_k)

    by_id = {int(hit["id"]): hit for hit in keyword if hit.get("id") is not None}
    missing = [cid for cid in order if cid not in by_id]
    for hit in get_rag_chunks_by_ids(missing):
        by_id[int(hit["id"])] = hit
    fused = [by_id[cid] for cid in order if cid in by_id]
    return _prefer_full_text(fused, top_k)


def _prefer_full_text(hits: list[dict], limit: int) -> list[dict]:
    """Asl/transkripsiya/tarjima bo'laklarini xulosadan oldin qo'yadi."""
    if limit <= 0 or not hits:
        return []
    primary: list[dict] = []
    summary: list[dict] = []
    for hit in hits:
        src = str(hit.get("source") or "").lower()
        if src == "summary":
            summary.append(hit)
        else:
            primary.append(hit)
    out = primary[:limit]
    if len(out) < limit:
        out.extend(summary[: limit - len(out)])
    return out


def build_context(hits: list[dict]) -> str:
    """LLM ga beriladigan KONTEKST satri."""
    source_label = {
        "original": "asl matn",
        "transcription": "transkripsiya",
        "translation": "tarjima",
        "summary": "xulosa",
    }
    blocks: list[str] = []
    for hit in hits:
        name = hit.get("filename") or f"hujjat-{hit.get('document_id')}"
        body = (hit.get("content") or "").strip()
        if not body:
            continue
        kind = source_label.get(str(hit.get("source") or "").lower(), "matn")
        blocks.append(f"[{name} · {kind}]\n{body}")
    return "\n\n---\n\n".join(blocks)


def stats(country: str | None = None) -> dict[str, int]:
    return rag_stats(country=country)
