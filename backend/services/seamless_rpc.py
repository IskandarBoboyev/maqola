"""Asosiy ilova SeamlessM4T v2 mikroserverini chaqiradi."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from backend.config import ASR_RPC_TIMEOUT, MODEL_RPC_TIMEOUT, SEAMLESS_SERVER_URL, USE_MODEL_SERVERS
from backend.services.rpc import rpc_json


class SeamlessRpc:
    """SeamlessM4T worker (port 8006) uchun HTTP mijoz."""

    def status(self) -> dict[str, Any]:
        if not USE_MODEL_SERVERS:
            from backend.services.seamless_service import seamless_service

            return {**seamless_service.status(), "mode": "in-process"}
        try:
            data = rpc_json(f"{SEAMLESS_SERVER_URL}/status", method="GET", timeout=5)
            data["mode"] = "microservice"
            data["url"] = SEAMLESS_SERVER_URL
            return data
        except Exception as exc:
            return {
                "ready": False,
                "backend": None,
                "model_key": "seamless-m4t-v2",
                "mode": "microservice",
                "url": SEAMLESS_SERVER_URL,
                "error": str(exc),
            }

    @staticmethod
    def _timeout_for(filepath: str | Path) -> float:
        """Uzun audio uchun timeout — bo‘laklar soniga qarab (kamida MODEL_RPC_TIMEOUT)."""
        try:
            from backend.services.ai_client import _audio_duration

            dur = float(_audio_duration(Path(filepath)) or 0.0)
        except Exception:
            dur = 0.0
        # ~3× realtime + 10 daqiqa zaxira (til aniqlash, GPU kutish)
        budget = max(float(MODEL_RPC_TIMEOUT), dur * 3.0 + 600.0)
        return min(budget, float(ASR_RPC_TIMEOUT))

    def transcribe(
        self,
        filepath: str | Path,
        language: str = "auto",
        country: str = "",
    ) -> str:
        if not USE_MODEL_SERVERS:
            from backend.services.seamless_service import seamless_service

            return seamless_service.transcribe(filepath, language=language, country=country)
        data = rpc_json(
            f"{SEAMLESS_SERVER_URL}/transcribe",
            {"path": str(filepath), "language": language, "country": country},
            timeout=self._timeout_for(filepath),
        )
        return str(data.get("text") or "")

    def progress(self) -> dict[str, Any]:
        if not USE_MODEL_SERVERS:
            from backend.services.seamless_service import seamless_service

            return seamless_service.progress()
        try:
            return rpc_json(
                f"{SEAMLESS_SERVER_URL}/progress",
                method="GET",
                timeout=3,
                retries=1,
                autostart=False,
            )
        except Exception as exc:
            return {"pct": 0, "stage": "down", "detail": str(exc)[:200], "busy": False}


seamless_rpc = SeamlessRpc()
