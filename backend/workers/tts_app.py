"""
Seamless TTS mikroserveri — xulosani ovozga aylantiradi, model bir marta yuklanadi.

    .venv/bin/python -m uvicorn backend.workers.tts_app:app --host 127.0.0.1 --port 8007

Javob sifatida WAV baytlari qaytadi (umumiy fayl tizimi kerak emas),
shuning uchun worker boshqa kompyuterda yoki Docker ichida tursa ham ishlayveradi.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

from backend.config import TTS_SERVER_PORT, ensure_runtime_dirs
from backend.services.tts_service import MAX_TEXT_CHARS, tts_service

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("tts_worker")


class SpeakIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_TEXT_CHARS)
    language: str = ""


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_runtime_dirs()
    try:
        tts_service.ensure_loaded()
        logger.info("Seamless TTS tayyor: %s", tts_service.status())
    except Exception:
        logger.exception("TTS ishga tushishda yuklanmadi — birinchi so'rovda qayta uriniladi")
    yield


app = FastAPI(title="Seamless TTS worker", docs_url=None, redoc_url=None, lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"ok": True, "service": "tts"}


@app.get("/status")
def status() -> dict:
    return tts_service.status()


@app.post("/speak")
def speak(body: SpeakIn) -> Response:
    try:
        audio, meta = tts_service.synthesize(body.text, language=body.language)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(500, str(exc)[:800]) from exc
    return Response(
        content=audio,
        media_type="audio/wav",
        headers={
            "X-Tts-Lang": str(meta["lang"]),
            "X-Tts-Duration": str(meta["duration"]),
            "X-Tts-Chunks": str(meta["chunks"]),
            "X-Tts-Device": str(meta["device"]),
        },
    )


@app.post("/unload")
def unload() -> dict:
    tts_service.unload()
    return {"ok": True, "status": tts_service.status()}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.workers.tts_app:app", host="127.0.0.1", port=TTS_SERVER_PORT, reload=False)
