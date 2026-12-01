"""
MMS-1b-all / Wav2Vec2-Tajik CTC ASR — non-hallucinating Studio fallback.

Autoregressive Whisper/Seamless SSB da loop yasaydi; CTC frame-by-frame
dekodlaydi — «Неште бисползав…» tipidagi gallyutsinatsiya bo‘lmaydi.

Prioritet:
  1) fine-tuned `asr-tg` (rifkat/asr-tg mos Wav2Vec2ForCTC)
  2) `facebook/mms-1b-all` + adapter (tgk, kaz, kir, tuk, uzn-*, rus, eng)
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from backend.config import (
    ASR_TG_DIR,
    MMS_1B_ALL_DIR,
    WHISPER_DEVICE,
    mms_model_ready,
)

logger = logging.getLogger(__name__)

# UI / Whisper ISO → MMS adapter id
MMS_ADAPTERS: dict[str, str] = {
    "tg": "tgk",
    "tgk": "tgk",
    "kk": "kaz",
    "kaz": "kaz",
    "ky": "kir",
    "kir": "kir",
    "tk": "tuk",
    "tuk": "tuk",
    "uz": "uzb-script_latin",
    "uzn": "uzb-script_latin",
    "uzn-latn": "uzb-script_latin",
    "uzb": "uzb-script_latin",
    "uzb-script_latin": "uzb-script_latin",
    "uzn-cyrl": "uzb-script_cyrillic",
    "uzb-script_cyrillic": "uzb-script_cyrillic",
    "ru": "rus",
    "rus": "rus",
    "en": "eng",
    "eng": "eng",
}


@dataclass
class MmsAsrResult:
    text: str
    language: str | None = None
    adapter: str | None = None
    backend: str = ""
    model_dir: str = ""
    device: str = ""
    elapsed: float = 0.0
    chunks: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "language": self.language,
            "adapter": self.adapter,
            "backend": self.backend,
            "model_dir": self.model_dir,
            "device": self.device,
            "elapsed": round(self.elapsed, 3),
            "chunks": self.chunks,
        }


def _resolve_torch_device(request: str | None = None) -> str:
    raw = (request or WHISPER_DEVICE or "cuda:1").strip().lower()
    try:
        import torch
    except Exception:
        return "cpu"
    if raw.startswith("cuda") and torch.cuda.is_available():
        idx = 0
        if ":" in raw:
            try:
                idx = int(raw.split(":", 1)[1])
            except ValueError:
                idx = 0
        if idx >= torch.cuda.device_count():
            idx = 0
        return f"cuda:{idx}"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _find_model_root(root: Path) -> Path | None:
    if not root.is_dir():
        return None
    if (root / "config.json").is_file():
        return root
    snaps = sorted(root.glob("snapshots/*/config.json"))
    if snaps:
        return snaps[-1].parent
    nested = list(root.rglob("config.json"))
    return nested[0].parent if nested else None


class MmsTajikAsrService:
    """Offline CTC ASR for Central-Asian radio (MMS adapters + asr-tg)."""

    def __init__(
        self,
        mms_dir: Path | str | None = None,
        asr_tg_dir: Path | str | None = None,
        device: str | None = None,
    ) -> None:
        self.mms_dir = Path(mms_dir or MMS_1B_ALL_DIR)
        self.asr_tg_dir = Path(asr_tg_dir or ASR_TG_DIR)
        self.device_request = device
        self._lock = threading.Lock()
        self._model = None
        self._processor = None
        self._backend: str | None = None  # "asr-tg" | "mms-1b-all"
        self._model_root: Path | None = None
        self._device = "cpu"
        self._loaded_adapter: str | None = None
        self._torch_dtype = None
        self._load_error: str | None = None

    @property
    def ready(self) -> bool:
        return self._model is not None

    def status(self) -> dict[str, Any]:
        return {
            "ready": self.ready,
            "disk_ready": mms_model_ready(),
            "mms_dir": str(self.mms_dir),
            "asr_tg_dir": str(self.asr_tg_dir),
            "model_root": str(self._model_root) if self._model_root else "",
            "backend": self._backend,
            "device": self._device,
            "adapter": self._loaded_adapter,
            "error": self._load_error,
        }

    def ensure_loaded(self, *, language: str | None = "tg") -> None:
        adapter = MMS_ADAPTERS.get((language or "tg").strip().lower(), "tgk")
        with self._lock:
            if self.ready and self._backend == "asr-tg":
                return
            if self.ready and self._backend == "mms-1b-all" and self._loaded_adapter == adapter:
                return
            if self.ready and self._backend == "mms-1b-all":
                self._switch_adapter(adapter)
                return
            self._load_error = None
            tg_root = _find_model_root(self.asr_tg_dir)
            mms_root = _find_model_root(self.mms_dir)
            if tg_root is None and mms_root is None:
                raise FileNotFoundError(
                    "MMS/asr-tg model topilmadi. "
                    "`python scripts/download_tajik_radio_asr.py mms` "
                    f"({self.mms_dir} yoki {self.asr_tg_dir})."
                )
            self._device = _resolve_torch_device(self.device_request)
            if tg_root is not None:
                self._load_wav2vec(tg_root, backend="asr-tg", adapter=None)
            else:
                assert mms_root is not None
                self._load_wav2vec(mms_root, backend="mms-1b-all", adapter=adapter)

    def _load_wav2vec(
        self,
        root: Path,
        *,
        backend: str,
        adapter: str | None,
    ) -> None:
        import torch
        from transformers import AutoProcessor, Wav2Vec2ForCTC

        logger.info("CTC ASR yuklanmoqda: %s backend=%s adapter=%s device=%s", root, backend, adapter, self._device)
        # MPS: float32 — Wav2Vec2 LayerNorm/feature proj fp16 da beqaror + dtype mismatch
        # CUDA: float16; CPU: float32
        if self._device.startswith("cuda"):
            dtype = torch.float16
        else:
            dtype = torch.float32
        try:
            if adapter:
                processor = AutoProcessor.from_pretrained(str(root), target_lang=adapter, local_files_only=True)
                model = Wav2Vec2ForCTC.from_pretrained(
                    str(root),
                    target_lang=adapter,
                    ignore_mismatched_sizes=True,
                    local_files_only=True,
                    torch_dtype=dtype,
                )
                try:
                    model.load_adapter(adapter)
                except Exception:
                    logger.exception("MMS adapter load_adapter(%s) — target_lang bilan davom", adapter)
            else:
                processor = AutoProcessor.from_pretrained(str(root), local_files_only=True)
                model = Wav2Vec2ForCTC.from_pretrained(
                    str(root),
                    local_files_only=True,
                    torch_dtype=dtype,
                )
        except TypeError:
            # Older transformers without target_lang / torch_dtype
            processor = AutoProcessor.from_pretrained(str(root), local_files_only=True)
            model = Wav2Vec2ForCTC.from_pretrained(str(root), local_files_only=True)
            if adapter:
                try:
                    model.load_adapter(adapter)
                except Exception:
                    logger.exception("adapter %s yuklanmadi", adapter)
                    raise

        model.eval()
        model.to(device=self._device, dtype=dtype)
        self._torch_dtype = dtype
        self._processor = processor
        self._model = model
        self._backend = backend
        self._model_root = root
        self._loaded_adapter = adapter
        logger.info(
            "CTC ASR tayyor (%s, %s, dtype=%s, adapter=%s)",
            backend,
            self._device,
            dtype,
            adapter,
        )

    def _switch_adapter(self, adapter: str) -> None:
        if not self.ready or self._backend != "mms-1b-all" or self._model_root is None:
            return
        if self._loaded_adapter == adapter:
            return
        logger.info("MMS adapter almashtirish: %s → %s", self._loaded_adapter, adapter)
        try:
            from transformers import AutoProcessor

            self._processor = AutoProcessor.from_pretrained(
                str(self._model_root),
                target_lang=adapter,
                local_files_only=True,
            )
            self._model.load_adapter(adapter)
            self._loaded_adapter = adapter
        except Exception:
            logger.exception("Adapter switch ishlamadi — qayta yuklash")
            self._model = None
            self._processor = None
            self._load_wav2vec(self._model_root, backend="mms-1b-all", adapter=adapter)

    def transcribe(
        self,
        audio: np.ndarray | str | Path,
        *,
        sample_rate: int = 16_000,
        language: str | None = "tg",
    ) -> MmsAsrResult:
        self.ensure_loaded(language=language or "tg")
        t0 = time.perf_counter()
        mono = self._to_mono16k(audio, sample_rate)
        text = self._decode(mono) if mono.size else ""
        adapter = self._loaded_adapter
        lang = (language or "tg").strip().lower() or "tg"
        return MmsAsrResult(
            text=text.strip(),
            language=lang,
            adapter=adapter,
            backend=self._backend or "",
            model_dir=str(self._model_root or ""),
            device=self._device,
            elapsed=time.perf_counter() - t0,
            chunks=1 if mono.size else 0,
        )

    def transcribe_chunks(
        self,
        chunks: list[np.ndarray],
        *,
        sample_rate: int = 16_000,
        language: str | None = "tg",
        gap_ms: int = 200,
    ) -> MmsAsrResult:
        self.ensure_loaded(language=language or "tg")
        t0 = time.perf_counter()
        parts: list[str] = []
        for raw in chunks:
            piece = np.asarray(raw, dtype=np.float32).reshape(-1)
            if piece.size < int(0.15 * sample_rate):
                continue
            text = self._decode(piece)
            if text.strip():
                parts.append(text.strip())
        joined = " ".join(parts).strip()
        # Oddiy bo‘sh joy birlashmasi; gap faqat log uchun
        _ = gap_ms
        return MmsAsrResult(
            text=joined,
            language=(language or "tg").strip().lower() or "tg",
            adapter=self._loaded_adapter,
            backend=self._backend or "",
            model_dir=str(self._model_root or ""),
            device=self._device,
            elapsed=time.perf_counter() - t0,
            chunks=len(parts),
        )

    def _decode(self, mono: np.ndarray) -> str:
        import torch

        assert self._model is not None and self._processor is not None
        wav = np.asarray(mono, dtype=np.float32).reshape(-1)
        peak = float(np.max(np.abs(wav))) if wav.size else 0.0
        if peak > 1.0:
            wav = wav / peak
        inputs = self._processor(
            wav,
            sampling_rate=16_000,
            return_tensors="pt",
            padding=True,
        )
        # Model device/dtype ga moslashtirish (float vs Half mismatch oldini olish)
        model_dtype = getattr(self._model, "dtype", None) or self._torch_dtype or torch.float32
        model_device = next(self._model.parameters()).device
        input_values = inputs.input_values.to(device=model_device, dtype=model_dtype)
        attention_mask = getattr(inputs, "attention_mask", None)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device=model_device)
        with torch.inference_mode():
            if attention_mask is not None:
                logits = self._model(input_values, attention_mask=attention_mask).logits
            else:
                logits = self._model(input_values).logits
            predicted = torch.argmax(logits, dim=-1)
        ids = predicted[0].detach().cpu().tolist()
        try:
            text = self._processor.batch_decode(predicted)[0]
        except Exception:
            text = self._processor.decode(ids)
        return (text or "").strip()

    @staticmethod
    def _to_mono16k(audio: np.ndarray | str | Path, sample_rate: int) -> np.ndarray:
        if isinstance(audio, (str, Path)):
            import soundfile as sf

            data, sr = sf.read(str(audio), always_2d=False, dtype="float32")
            arr = np.asarray(data, dtype=np.float32)
            if arr.ndim > 1:
                arr = arr.mean(axis=-1)
            if int(sr) != 16_000:
                from backend.services.resemble_enhance_service import _resample_mono

                arr = _resample_mono(arr, int(sr), 16_000)
            return arr.reshape(-1)
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        if int(sample_rate) != 16_000:
            from backend.services.resemble_enhance_service import _resample_mono

            arr = _resample_mono(arr, int(sample_rate), 16_000)
        return arr


mms_tajik_asr_service = MmsTajikAsrService()
