"""
RAG embedding mikroserveri — matnni vektorga aylantiradi, model bir marta yuklanadi.

    .venv/bin/python -m uvicorn backend.workers.embed_app:app --host 127.0.0.1 --port 8008

Faqat CPU da ishlaydi, shuning uchun videokartadagi workerlarga xalaqit bermaydi.
Javob JSON: normallashtirilgan float ro'yxatlari.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from backend.config import EMBED_SERVER_PORT, ensure_runtime_dirs
from backend.services.embed_service import MAX_TEXTS, embed_service

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("embed_worker")


class EmbedIn(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=MAX_TEXTS)
    kind: str = "passage"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_runtime_dirs()
    try:
        embed_service.ensure_loaded()
        logger.info("Embedding tayyor: %s", embed_service.status())
    except Exception:
        logger.exception("Embedding ishga tushishda yuklanmadi — birinchi so'rovda qayta uriniladi")
    yield


app = FastAPI(title="RAG embedding worker", docs_url=None, redoc_url=None, lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"ok": True, "service": "embed"}


@app.get("/status")
def status() -> dict:
    return embed_service.status()


@app.post("/embed")
def embed(body: EmbedIn) -> dict:
    kind = "query" if body.kind == "query" else "passage"
    try:
        vectors = embed_service.encode(body.texts, kind=kind)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(500, str(exc)[:800]) from exc
    return {
        "vectors": vectors,
        "dim": len(vectors[0]) if vectors else 0,
        "kind": kind,
        "model": embed_service.status()["model_key"],
    }


@app.post("/unload")
def unload() -> dict:
    embed_service.unload()
    return {"ok": True, "status": embed_service.status()}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "backend.workers.embed_app:app",
        host="127.0.0.1",
        port=EMBED_SERVER_PORT,
        reload=False,
    )
