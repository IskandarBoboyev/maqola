"""
AI xizmatlar — fayl suhbat / qisqa mazmun.

Muhim: kuzatuv papkalari va documents.db dan TO‘LIQ AJRATILGAN.
Baza: data/studio_docs.db
Fayllar: data/studio_docs/files/
"""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator

from backend.config import (
    AUDIO_EXTENSIONS,
    DATA_DIR,
    DOCUMENT_EXTENSIONS,
    IMAGE_EXTENSIONS,
)

logger = logging.getLogger(__name__)

_extract_lock = threading.Lock()
_extracting_ids: set[int] = set()

_HEAVY_SUFFIXES = IMAGE_EXTENSIONS | AUDIO_EXTENSIONS | {
    ".pdf",
    ".mp4",
    ".mkv",
    ".webm",
    ".mov",
}

STUDIO_DOCS_DIR: Path = DATA_DIR / "studio_docs"
STUDIO_FILES_DIR: Path = STUDIO_DOCS_DIR / "files"
STUDIO_DOCS_DB: Path = DATA_DIR / "studio_docs.db"

_ALLOWED = DOCUMENT_EXTENSIONS | IMAGE_EXTENSIONS | AUDIO_EXTENSIONS | {
    ".pdf",
    ".mp4",
    ".mkv",
    ".webm",
    ".mov",
}

_CONTEXT_CHARS = 10_000


def ensure_studio_docs_dirs() -> None:
    STUDIO_DOCS_DIR.mkdir(parents=True, exist_ok=True)
    STUDIO_FILES_DIR.mkdir(parents=True, exist_ok=True)


@contextmanager
def _conn() -> Generator[sqlite3.Connection, None, None]:
    ensure_studio_docs_dirs()
    conn = sqlite3.connect(str(STUDIO_DOCS_DB), timeout=30, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        _init_schema(conn)
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS studio_files (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            stored_name TEXT NOT NULL,
            suffix TEXT NOT NULL,
            size_bytes INTEGER NOT NULL DEFAULT 0,
            text_content TEXT NOT NULL DEFAULT '',
            summary TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL DEFAULT 'ready',
            error_message TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS studio_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            file_id INTEGER NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (file_id) REFERENCES studio_files(id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_studio_messages_file
            ON studio_messages(file_id, id);
        """
    )


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _row_file(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    d = dict(row)
    text = d.get("text_content") or ""
    return {
        "id": d["id"],
        "filename": d["filename"],
        "suffix": d["suffix"],
        "size_bytes": d["size_bytes"],
        "text_len": len(text),
        "text_preview": text[:400],
        "summary": d.get("summary") or "",
        "status": d.get("status") or "ready",
        "error_message": d.get("error_message") or "",
        "created_at": d.get("created_at"),
        "updated_at": d.get("updated_at"),
        "has_text": bool(text.strip()),
    }


def list_files(limit: int = 50) -> list[dict[str, Any]]:
    with _conn() as conn:
        rows = conn.execute(
            "SELECT * FROM studio_files ORDER BY id DESC LIMIT ?",
            (max(1, min(limit, 200)),),
        ).fetchall()
    return [x for r in rows if (x := _row_file(r))]


def get_file(file_id: int, *, include_text: bool = False) -> dict[str, Any] | None:
    with _conn() as conn:
        row = conn.execute(
            "SELECT * FROM studio_files WHERE id = ?", (file_id,)
        ).fetchone()
    if not row:
        return None
    out = _row_file(row)
    assert out is not None
    if include_text:
        out["text_content"] = row["text_content"] or ""
    return out


def delete_file(file_id: int) -> bool:
    with _conn() as conn:
        row = conn.execute(
            "SELECT stored_name FROM studio_files WHERE id = ?", (file_id,)
        ).fetchone()
        if not row:
            return False
        conn.execute("DELETE FROM studio_messages WHERE file_id = ?", (file_id,))
        conn.execute("DELETE FROM studio_files WHERE id = ?", (file_id,))
    path = STUDIO_FILES_DIR / row["stored_name"]
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass
    return True


def _enough_text(text: str) -> bool:
    return len((text or "").strip()) >= 120


def extract_text_from_path(path: Path, *, heavy: bool = True) -> str:
    """Fayldan matn — kuzatuv pipeline ga tegmaydi.

    heavy=False: faqat tez yo‘l (TXT/DOCX/PDF matn qatlami). OCR/ASR yo‘q.
    """
    suffix = path.suffix.lower()
    if suffix in AUDIO_EXTENSIONS | {".mp4", ".mkv", ".webm", ".mov"}:
        if not heavy:
            return ""
        from backend.services.job_progress import progress_callback
        from backend.services.worker_control import prepare_worker_for_job
        from backend.services.seamless_rpc import seamless_rpc

        ready = prepare_worker_for_job(
            "seamless",
            on_progress=progress_callback("studio_extract"),
            free_peers=True,
        )
        if not ready.get("ok"):
            raise RuntimeError(
                ready.get("error") or "Transkripsiya xizmati tayyor emas"
            )
        return (seamless_rpc.transcribe(path, "auto", "") or "").strip()

    from backend.services.ocr_parser import ocr_parser

    if suffix in IMAGE_EXTENSIONS:
        if not heavy:
            return ""
        return (ocr_parser.extract(path, engine="surya") or "").strip()

    if suffix == ".pdf":
        if not heavy:
            # Yuklash javobi tez bo‘lsin — faqat matn qatlami; OCR fonda.
            return (ocr_parser._extract_pdf_digital(path) or "").strip()
        # Matn qatlami tez; skaner — Surya (GPU navbati bilan)
        return (ocr_parser.extract(path, engine="surya") or "").strip()

    return (ocr_parser.extract(path, engine="gemma") or "").strip()


def _set_extract(file_id: int, text: str, status: str, err: str = "") -> None:
    with _conn() as conn:
        conn.execute(
            """
            UPDATE studio_files
            SET text_content = ?, status = ?, error_message = ?, updated_at = ?
            WHERE id = ?
            """,
            (text or "", status, err or "", _now(), file_id),
        )


def complete_extract(file_id: int) -> dict[str, Any] | None:
    """Og‘ir OCR/ASR ni fonda tugatadi."""
    with _extract_lock:
        if file_id in _extracting_ids:
            return get_file(file_id, include_text=False)
        _extracting_ids.add(file_id)
    try:
        with _conn() as conn:
            row = conn.execute(
                "SELECT stored_name, suffix, text_content, status FROM studio_files WHERE id = ?",
                (file_id,),
            ).fetchone()
        if not row:
            return None
        if (row["status"] or "") == "ready" and _enough_text(row["text_content"] or ""):
            return get_file(file_id, include_text=False)
        path = STUDIO_FILES_DIR / row["stored_name"]
        if not path.is_file():
            _set_extract(file_id, row["text_content"] or "", "error", "Fayl disktan topilmadi")
            return get_file(file_id, include_text=False)
        text = ""
        err = ""
        status = "ready"
        try:
            text = extract_text_from_path(path, heavy=True)
            if not (text or "").strip():
                status = "error"
                err = "Matn ajratilmadi"
        except Exception as exc:
            logger.exception("Studio docs extract")
            status = "error"
            err = str(exc)[:500]
            text = (row["text_content"] or "").strip()
            if text:
                status = "ready"
                err = ""
        _set_extract(file_id, text, status, err)
        return get_file(file_id, include_text=False)
    finally:
        with _extract_lock:
            _extracting_ids.discard(file_id)


def save_upload(filename: str, raw: bytes) -> dict[str, Any]:
    """Faylni darhol bazaga yozadi; og‘ir OCR ni keyinga qoldiradi."""
    ensure_studio_docs_dirs()
    name = Path(filename or "file.bin").name
    suffix = Path(name).suffix.lower() or ".bin"
    if suffix not in _ALLOWED:
        raise ValueError("Qo‘llab-quvvatlanmaydigan fayl turi")
    if not raw:
        raise ValueError("Bo‘sh fayl")
    if len(raw) > 80 * 1024 * 1024:
        raise ValueError("Fayl juda katta (max 80 MB)")

    ts = int(time.time() * 1000)
    stored = f"{ts}{suffix}"
    path = STUDIO_FILES_DIR / stored
    path.write_bytes(raw)
    now = _now()

    with _conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO studio_files
            (filename, stored_name, suffix, size_bytes, text_content, summary,
             status, error_message, created_at, updated_at)
            VALUES (?, ?, ?, ?, '', '', 'extracting', '', ?, ?)
            """,
            (name, stored, suffix, len(raw), now, now),
        )
        file_id = int(cur.lastrowid)

    text = ""
    try:
        text = extract_text_from_path(path, heavy=False)
    except Exception as exc:
        logger.warning("Studio docs tez matn: %s", exc)

    needs_heavy = suffix in _HEAVY_SUFFIXES and not _enough_text(text)
    if (text or "").strip() and not needs_heavy:
        _set_extract(file_id, text, "ready")
    elif (text or "").strip():
        _set_extract(file_id, text, "extracting")
    else:
        _set_extract(file_id, "", "extracting")

    out = get_file(file_id, include_text=False)
    assert out is not None
    out["needs_extract"] = (out.get("status") == "extracting")
    return out


def set_summary(file_id: int, summary: str) -> dict[str, Any] | None:
    with _conn() as conn:
        cur = conn.execute(
            """
            UPDATE studio_files
            SET summary = ?, updated_at = ?
            WHERE id = ?
            """,
            ((summary or "").strip(), _now(), file_id),
        )
        if cur.rowcount <= 0:
            return None
    return get_file(file_id)


def build_context(file_id: int) -> tuple[str, dict[str, Any]]:
    """Savol-javob uchun kontekst (faqat shu fayl)."""
    with _conn() as conn:
        row = conn.execute(
            "SELECT * FROM studio_files WHERE id = ?", (file_id,)
        ).fetchone()
    if not row:
        raise FileNotFoundError("Fayl topilmadi")
    meta = _row_file(row)
    assert meta is not None
    text = (row["text_content"] or "").strip()
    summary = (row["summary"] or "").strip()
    if not text and not summary:
        if (row["status"] or "") == "extracting":
            raise ValueError("Matn hali ajratilmoqda — biroz kuting, so‘ng savol bering")
        raise ValueError("Faylda matn yo‘q — avval yuklang / matn ajrating")
    parts: list[str] = []
    if summary:
        parts.append(f"QISQA MAZMUN:\n{summary}")
    if text:
        body = text if len(text) <= _CONTEXT_CHARS else text[:_CONTEXT_CHARS] + "\n…"
        parts.append(f"FAYL MATNI ({row['filename']}):\n{body}")
    return "\n\n".join(parts), meta


def list_messages(file_id: int, limit: int = 100) -> list[dict[str, Any]]:
    with _conn() as conn:
        rows = conn.execute(
            """
            SELECT id, role, content, created_at FROM studio_messages
            WHERE file_id = ? ORDER BY id ASC LIMIT ?
            """,
            (file_id, max(1, min(limit, 500))),
        ).fetchall()
    return [dict(r) for r in rows]


def add_message(file_id: int, role: str, content: str) -> dict[str, Any]:
    now = _now()
    with _conn() as conn:
        exists = conn.execute(
            "SELECT 1 FROM studio_files WHERE id = ?", (file_id,)
        ).fetchone()
        if not exists:
            raise FileNotFoundError("Fayl topilmadi")
        cur = conn.execute(
            """
            INSERT INTO studio_messages (file_id, role, content, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (file_id, role, content, now),
        )
        mid = int(cur.lastrowid)
    return {"id": mid, "file_id": file_id, "role": role, "content": content, "created_at": now}
