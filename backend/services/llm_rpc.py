"""Asosiy ilova Gemma mikroserverini chaqiradi — model shu jarayonda yuklanmaydi."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, TypeVar

from backend.config import LLM_SERVER_URL, MODEL_RPC_TIMEOUT, USE_MODEL_SERVERS
from backend.services.rpc import rpc_json

logger = logging.getLogger(__name__)

T = TypeVar("T")


def _ensure_gemma(*, force_restart: bool = False) -> None:
    if not USE_MODEL_SERVERS:
        return
    from backend.services.job_progress import get_progress, progress_callback, set_progress
    from backend.services.worker_control import prepare_worker_for_job

    op = str((get_progress() or {}).get("op") or "gemma")
    set_progress(
        op,
        15,
        "prepare",
        "Xulosa modeli ishga tushirilmoqda…",
        worker="gemma",
    )
    res = prepare_worker_for_job(
        "gemma",
        on_progress=progress_callback(op),
        free_peers=True,
        force_restart=force_restart,
    )
    if not res.get("ok"):
        err = res.get("error") or "Gemma ishga tushmadi"
        raise RuntimeError(err)


def _needs_gemma_restart(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return any(
        n in msg
        for n in (
            "ulanilmadi",
            "connection refused",
            "errno 111",
            "model server 502",
            "model server 503",
            "model server 504",
        )
    )


def _call_with_gemma_retry(fn: Callable[[], T]) -> T:
    """Connection refused / worker o‘lik bo‘lsa bir marta force-restart."""
    try:
        return fn()
    except RuntimeError as exc:
        if not _needs_gemma_restart(exc):
            raise
        logger.warning("Gemma ulanishi uzildi — qayta ishga tushiriladi: %s", exc)
        _ensure_gemma(force_restart=True)
        return fn()


class LlmRpc:
    """Gemma worker (port 8001) uchun HTTP mijoz."""

    def status(self) -> dict[str, Any]:
        if not USE_MODEL_SERVERS:
            from backend.services.llm_service import llm_service

            return {**llm_service.status(), "mode": "in-process"}
        try:
            data = rpc_json(
                f"{LLM_SERVER_URL}/status",
                method="GET",
                timeout=5,
                retries=2,
                autostart=True,
            )
            data["mode"] = "microservice"
            data["url"] = LLM_SERVER_URL
            return data
        except Exception as exc:
            return {
                "ready": False,
                "backend": None,
                "model_key": None,
                "mode": "microservice",
                "url": LLM_SERVER_URL,
                "error": str(exc),
            }

    def ensure_loaded(self, model_key: str, quantization: str = "auto") -> None:
        if not USE_MODEL_SERVERS:
            from backend.services.llm_service import llm_service

            llm_service.ensure_loaded(model_key, quantization)
            return
        _ensure_gemma()
        rpc_json(
            f"{LLM_SERVER_URL}/load",
            {"model_key": model_key, "quantization": quantization},
            timeout=MODEL_RPC_TIMEOUT,
        )

    def unload(self) -> None:
        if not USE_MODEL_SERVERS:
            from backend.services.llm_service import llm_service

            llm_service.unload()

    def summarize(self, text: str, model_key: str = "gemma-4", quantization: str = "auto") -> str:
        if not USE_MODEL_SERVERS:
            from backend.services.llm_service import llm_service

            llm_service.ensure_loaded(model_key, quantization)
            return llm_service.summarize(text)

        def _once() -> str:
            _ensure_gemma()
            data = rpc_json(
                f"{LLM_SERVER_URL}/summarize",
                {"text": text, "model_key": model_key, "quantization": quantization},
                timeout=MODEL_RPC_TIMEOUT,
            )
            return str(data.get("summary") or "")

        return _call_with_gemma_retry(_once)

    def translate(self, text: str, model_key: str = "gemma-4", quantization: str = "auto") -> str:
        if not USE_MODEL_SERVERS:
            from backend.services.llm_service import llm_service

            llm_service.ensure_loaded(model_key, quantization)
            return llm_service.translate_to_uzbek(text)

        def _once() -> str:
            _ensure_gemma()
            data = rpc_json(
                f"{LLM_SERVER_URL}/translate",
                {"text": text, "model_key": model_key, "quantization": quantization},
                timeout=MODEL_RPC_TIMEOUT,
            )
            return str(data.get("translation") or "")

        return _call_with_gemma_retry(_once)

    def process_text(self, text: str, model_key: str = "gemma-4", quantization: str = "auto") -> tuple[str, str]:
        return (
            self.summarize(text, model_key, quantization),
            self.translate(text, model_key, quantization),
        )

    def answer_with_context(
        self,
        question: str,
        context: str,
        model_key: str = "gemma-4",
        quantization: str = "auto",
        *,
        prior_question: str = "",
    ) -> str:
        if not USE_MODEL_SERVERS:
            from backend.services.llm_service import llm_service

            llm_service.ensure_loaded(model_key, quantization)
            return llm_service.answer_with_context(
                question, context, prior_question=prior_question
            )

        def _once() -> str:
            _ensure_gemma()
            payload = {
                "question": question,
                "context": context,
                "model_key": model_key,
                "quantization": quantization,
            }
            if (prior_question or "").strip():
                payload["prior_question"] = prior_question.strip()
            data = rpc_json(
                f"{LLM_SERVER_URL}/chat",
                payload,
                timeout=MODEL_RPC_TIMEOUT,
            )
            return str(data.get("reply") or "")

        return _call_with_gemma_retry(_once)

    def complete(
        self,
        system: str,
        user: str,
        model_key: str = "gemma-4",
        quantization: str = "auto",
    ) -> str:
        if not USE_MODEL_SERVERS:
            from backend.services.llm_service import llm_service

            llm_service.ensure_loaded(model_key, quantization)
            return llm_service.complete(system, user)

        def _once() -> str:
            _ensure_gemma()
            data = rpc_json(
                f"{LLM_SERVER_URL}/complete",
                {
                    "system": system,
                    "user": user,
                    "model_key": model_key,
                    "quantization": quantization,
                },
                timeout=MODEL_RPC_TIMEOUT,
            )
            return str(data.get("text") or data.get("reply") or "")

        return _call_with_gemma_retry(_once)


llm_rpc = LlmRpc()
