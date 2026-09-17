"""Asosiy ilova RAG embedding mikroserverini chaqiradi."""

from __future__ import annotations

from typing import Any, Sequence

from backend.config import (
    EMBED_MODEL_KEY,
    EMBED_SERVER_URL,
    MODEL_RPC_TIMEOUT,
    USE_MODEL_SERVERS,
)
from backend.services.rpc import rpc_json


class EmbedRpc:
    """Embedding worker (port 8008) uchun HTTP mijoz."""

    def status(self) -> dict[str, Any]:
        if not USE_MODEL_SERVERS:
            from backend.services.embed_service import embed_service

            return {**embed_service.status(), "mode": "in-process"}
        try:
            data = rpc_json(f"{EMBED_SERVER_URL}/status", method="GET", timeout=5)
            data["mode"] = "microservice"
            data["url"] = EMBED_SERVER_URL
            return data
        except Exception as exc:
            return {
                "ready": False,
                "backend": None,
                "model_key": EMBED_MODEL_KEY,
                "mode": "microservice",
                "url": EMBED_SERVER_URL,
                "error": str(exc),
            }

    def encode(
        self, texts: Sequence[str], kind: str = "passage", *, fast: bool = False
    ) -> list[list[float]]:
        """
        Matnlarni normallashtirilgan vektorlarga aylantiradi.

        fast=True — foydalanuvchi kutib turgan qidiruv uchun: worker o'chiq
        bo'lsa darhol xato beradi, uni ko'tarishni kutmaydi.
        """
        items = [t for t in texts if (t or "").strip()]
        if not items:
            return []
        if not USE_MODEL_SERVERS:
            from backend.services.embed_service import embed_service

            return embed_service.encode(items, kind=kind)
        data = rpc_json(
            f"{EMBED_SERVER_URL}/embed",
            {"texts": list(items), "kind": kind},
            timeout=30 if fast else MODEL_RPC_TIMEOUT,
            retries=1 if fast else 5,
            autostart=not fast,
        )
        vectors = data.get("vectors") or []
        return [[float(x) for x in vec] for vec in vectors]

    def warm_up(self) -> None:
        """Workerni ko'taradi (orqa fonda chaqirish uchun)."""
        if not USE_MODEL_SERVERS:
            from backend.services.embed_service import embed_service

            embed_service.ensure_loaded()
            return
        rpc_json(f"{EMBED_SERVER_URL}/status", method="GET", timeout=60)


embed_rpc = EmbedRpc()
