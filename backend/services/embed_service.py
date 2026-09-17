"""
RAG uchun matn embeddinglari — multilingual-e5-base.

Ataylab faqat CPU da ishlaydi: 8 GB kartada Gemma, Seamless va Surya joy
talashadi, embedding esa qisqa va kechikishga chidamli yuk. 278M parametr
fp32 da ~1.1 GB RAM oladi.

E5 asimmetrik model: savol "query: ", hujjat bo'lagi "passage: " prefiksi
bilan kodlanadi. Vektorlar normallashtirilgan holda qaytadi, shuning uchun
o'xshashlik oddiy skalyar ko'paytma bo'ladi.

`sentence-transformers` qo'shilmagan — pooling va normalizatsiya shu yerda,
mavjud `transformers` ustida bajariladi.
"""

from __future__ import annotations

import gc
import logging
import threading
from typing import Any, Iterable, Sequence

from backend.config import (
    EMBED_BATCH,
    EMBED_DEVICE,
    EMBED_DIM,
    EMBED_DIR,
    EMBED_MAX_TOKENS,
    EMBED_MODEL_KEY,
    EMBED_PASSAGE_PREFIX,
    EMBED_QUERY_PREFIX,
    embed_model_ready,
)

logger = logging.getLogger(__name__)

# Bitta so'rovda kodlanadigan matnlar chegarasi — navbat cheksiz o'smasin
MAX_TEXTS = 512
# Uzun bo'lak baribir EMBED_MAX_TOKENS da kesiladi; oldindan qisqartirish
# tokenizatsiyani tejaydi (o'rtacha 1 token ≈ 3 belgi, ehtiyot uchun 6×)
MAX_TEXT_CHARS = EMBED_MAX_TOKENS * 6


def prefixed(texts: Sequence[str], kind: str) -> list[str]:
    """E5 prefikslarini qo'yadi va haddan uzun matnni kesadi."""
    prefix = EMBED_QUERY_PREFIX if kind == "query" else EMBED_PASSAGE_PREFIX
    out: list[str] = []
    for text in texts:
        body = (text or "").strip()
        if len(body) > MAX_TEXT_CHARS:
            body = body[:MAX_TEXT_CHARS]
        out.append(prefix + body)
    return out


class EmbedService:
    """multilingual-e5-base ni bir marta yuklab, xotirada ushlab turadi."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._model = None
        self._tokenizer = None
        self._device = EMBED_DEVICE or "cpu"
        self._load_error: str | None = None

    @property
    def is_ready(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    def status(self) -> dict[str, Any]:
        return {
            "ready": self.is_ready,
            "backend": "transformers" if self.is_ready else None,
            "model_key": EMBED_MODEL_KEY,
            "device": self._device,
            "model_dir": str(EMBED_DIR),
            "dim": EMBED_DIM,
            "max_tokens": EMBED_MAX_TOKENS,
            "disk_ready": embed_model_ready(),
            "error": self._load_error,
        }

    def ensure_loaded(self) -> None:
        if self.is_ready:
            return
        with self._lock:
            if self.is_ready:
                return
            self._load_error = None
            try:
                self._load()
            except Exception as exc:
                self._load_error = str(exc)[:800]
                raise

    def unload(self) -> None:
        with self._lock:
            self._model = None
            self._tokenizer = None
            gc.collect()

    def encode(self, texts: Iterable[str], kind: str = "passage") -> list[list[float]]:
        """Matnlarni normallashtirilgan vektorlarga aylantiradi."""
        items = [t for t in texts]
        if not items:
            return []
        if len(items) > MAX_TEXTS:
            raise ValueError(f"Bir so'rovda ko'pi bilan {MAX_TEXTS} matn kodlanadi")

        import torch

        self.ensure_loaded()
        assert self._model is not None and self._tokenizer is not None

        prepared = prefixed(items, kind)
        vectors: list[list[float]] = []
        for start in range(0, len(prepared), EMBED_BATCH):
            batch = prepared[start : start + EMBED_BATCH]
            encoded = self._tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=EMBED_MAX_TOKENS,
                return_tensors="pt",
            )
            with torch.inference_mode():
                output = self._model(**encoded)
            pooled = self._mean_pool(output.last_hidden_state, encoded["attention_mask"])
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            vectors.extend(pooled.to("cpu", torch.float32).tolist())
        return vectors

    @staticmethod
    def _mean_pool(hidden, attention_mask):
        """To'ldiruvchi (padding) tokenlarni hisobga olmagan o'rtacha."""
        import torch

        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        summed = (hidden * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        return summed / counts

    def _load(self) -> None:
        if not (EMBED_DIR / "config.json").is_file():
            raise FileNotFoundError(
                f"Embedding modeli topilmadi: {EMBED_DIR}. "
                "`scripts/download_models.py embed` ni ishga tushiring."
            )
        import torch
        from transformers import AutoModel, AutoTokenizer

        logger.info("Embedding yuklanmoqda: %s (qurilma=%s)", EMBED_DIR, self._device)
        self._tokenizer = AutoTokenizer.from_pretrained(str(EMBED_DIR), local_files_only=True)
        model = AutoModel.from_pretrained(
            str(EMBED_DIR),
            local_files_only=True,
            dtype=torch.float32,
            low_cpu_mem_usage=True,
        )
        model.to(self._device)
        model.eval()
        self._model = model

        dim = int(getattr(model.config, "hidden_size", EMBED_DIM))
        if dim != EMBED_DIM:
            logger.warning("Model o'lchami %s, kutilgani %s", dim, EMBED_DIM)
        logger.info("Embedding tayyor (qurilma=%s, dim=%s)", self._device, dim)


embed_service = EmbedService()
