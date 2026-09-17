"""Asosiy ilova Seamless TTS mikroserverini chaqiradi."""

from __future__ import annotations

from typing import Any

from backend.config import MODEL_RPC_TIMEOUT, TTS_SERVER_URL, USE_MODEL_SERVERS
from backend.services.rpc import rpc_bytes, rpc_json


class TtsRpc:
    """TTS worker (port 8007) uchun HTTP mijoz."""

    def status(self) -> dict[str, Any]:
        if not USE_MODEL_SERVERS:
            from backend.services.tts_service import tts_service

            return {**tts_service.status(), "mode": "in-process"}
        try:
            data = rpc_json(f"{TTS_SERVER_URL}/status", method="GET", timeout=5)
            data["mode"] = "microservice"
            data["url"] = TTS_SERVER_URL
            return data
        except Exception as exc:
            return {
                "ready": False,
                "backend": None,
                "model_key": "seamless-m4t-v2-tts",
                "mode": "microservice",
                "url": TTS_SERVER_URL,
                "error": str(exc),
            }

    def speak(self, text: str, language: str = "") -> tuple[bytes, dict[str, Any]]:
        """Matndan WAV baytlari. Worker uzoq mashinada bo'lsa ham ishlaydi."""
        if not USE_MODEL_SERVERS:
            from backend.services.tts_service import tts_service

            return tts_service.synthesize(text, language=language)
        audio, headers = rpc_bytes(
            f"{TTS_SERVER_URL}/speak",
            {"text": text, "language": language},
            timeout=MODEL_RPC_TIMEOUT,
        )
        meta = {
            "lang": headers.get("X-Tts-Lang", ""),
            "duration": float(headers.get("X-Tts-Duration") or 0),
            "chunks": int(headers.get("X-Tts-Chunks") or 0),
            "device": headers.get("X-Tts-Device", ""),
        }
        return audio, meta


tts_rpc = TtsRpc()
