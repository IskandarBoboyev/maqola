"""
VAD Cascade — Silero VAD bilan sukut / dropout kesish.

Maqsad (air-gapped Ubuntu ASR):
    - 16 kHz mono audio ichidagi >300 ms o'lik havo, uzoq sukut va shovqinli
      tanaffuslarni kesib tashlash (Faster-Whisper gallyutsinatsiyasini kamaytiradi).
    - Siqilgan (trimlangan) vaqt → asl vaqt xaritasini saqlash (timestamp map).

Model manbalari (ketma-ket, tarmoq yo'q):
    1. DOC_SILERO_VAD_DIR / silero_vad.jit
    2. Lokal torch.hub papkasi (hubconf.py)
    3. `silero_vad` pip paketi (agar o'rnatilgan bo'lsa)
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from backend.config import (
    AUDIO_SAMPLE_RATE,
    SILERO_VAD_DIR,
    VAD_FADE_MS,
    VAD_GAP_MS,
    VAD_MIN_SILENCE_MS,
    VAD_SPEECH_PAD_MS,
    silero_vad_ready,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SpeechSegment:
    """Asl audio dagi nutq oralig'i (namuna + soniya)."""

    start_sample: int
    end_sample: int
    start_sec: float
    end_sec: float

    @property
    def duration_sec(self) -> float:
        return max(0.0, self.end_sec - self.start_sec)


@dataclass
class TimestampSpan:
    """Trimlangan oqimdagi bir bo'lak ↔ asl audio oralig'i."""

    compressed_start: int
    compressed_end: int
    original_start: int
    original_end: int


@dataclass
class TimestampMap:
    """
    VAD dan keyin hosil bo'lgan siqilgan audio vaqtini asl vaqtga qaytaradi.

    Whisper segmentlari trimlangan oqim bo'yicha keladi; UI / alignment uchun
    `map_time` / `map_interval` asl fayl vaqtiga aylantiradi.
    """

    sample_rate: int
    spans: list[TimestampSpan] = field(default_factory=list)
    original_samples: int = 0
    compressed_samples: int = 0

    def map_sample(self, compressed_sample: int) -> int:
        if not self.spans:
            return int(compressed_sample)
        s = int(compressed_sample)
        for span in self.spans:
            if span.compressed_start <= s < span.compressed_end:
                offset = s - span.compressed_start
                return span.original_start + offset
            if s == span.compressed_end:
                return span.original_end
        # oxirgi span dan tashqari
        last = self.spans[-1]
        if s >= last.compressed_end:
            return last.original_end
        return self.spans[0].original_start

    def map_time(self, compressed_sec: float) -> float:
        sample = int(round(float(compressed_sec) * self.sample_rate))
        return self.map_sample(sample) / float(self.sample_rate)

    def map_interval(self, start_sec: float, end_sec: float) -> tuple[float, float]:
        return self.map_time(start_sec), self.map_time(end_sec)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_rate": self.sample_rate,
            "original_samples": self.original_samples,
            "compressed_samples": self.compressed_samples,
            "spans": [
                {
                    "compressed_start": s.compressed_start,
                    "compressed_end": s.compressed_end,
                    "original_start": s.original_start,
                    "original_end": s.original_end,
                }
                for s in self.spans
            ],
        }


def apply_edge_fade(chunk: np.ndarray, sample_rate: int, fade_ms: int) -> np.ndarray:
    """Har bo‘lakka chiziqli fade-in / fade-out (click/pop yo‘q)."""
    out = np.asarray(chunk, dtype=np.float32).reshape(-1).copy()
    n = int(max(0, fade_ms) * sample_rate / 1000)
    if n <= 0 or out.size == 0:
        return out
    n = min(n, out.size // 2) if out.size >= 2 else min(n, out.size)
    if n <= 0:
        return out
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    out[:n] *= ramp
    out[-n:] *= ramp[::-1]
    return out


def stitch_speech_chunks(
    pieces: list[np.ndarray],
    sample_rate: int,
    *,
    fade_ms: int | None = None,
    gap_ms: int | None = None,
) -> np.ndarray:
    """Fade + bo‘laklar orasiga sof raqamli sukut qo‘shib birlashtiradi."""
    fade = VAD_FADE_MS if fade_ms is None else int(fade_ms)
    gap = VAD_GAP_MS if gap_ms is None else int(gap_ms)
    gap_n = max(0, int(gap * sample_rate / 1000))
    out: list[np.ndarray] = []
    for i, piece in enumerate(pieces):
        faded = apply_edge_fade(piece, sample_rate, fade)
        if faded.size == 0:
            continue
        if out and gap_n > 0:
            out.append(np.zeros(gap_n, dtype=np.float32))
        out.append(faded)
    if not out:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(out).astype(np.float32)


class VadCascade:
    """Silero asosidagi VAD cascade — sukutni kesadi, timestamp map qaytaradi."""

    def __init__(
        self,
        model_dir: Path | str | None = None,
        sample_rate: int = AUDIO_SAMPLE_RATE,
        min_silence_ms: int | None = None,
        speech_pad_ms: int | None = None,
        threshold: float = 0.5,
        device: str = "cpu",
        fade_ms: int | None = None,
        gap_ms: int | None = None,
    ) -> None:
        self.model_dir = Path(model_dir or SILERO_VAD_DIR)
        self.sample_rate = int(sample_rate)
        if self.sample_rate != 16_000:
            raise ValueError("Silero VAD uchun sample_rate=16000 kerak")
        self.min_silence_ms = int(
            min_silence_ms if min_silence_ms is not None else VAD_MIN_SILENCE_MS
        )
        self.speech_pad_ms = int(
            speech_pad_ms if speech_pad_ms is not None else VAD_SPEECH_PAD_MS
        )
        self.fade_ms = int(fade_ms if fade_ms is not None else VAD_FADE_MS)
        self.gap_ms = int(gap_ms if gap_ms is not None else VAD_GAP_MS)
        self.threshold = float(threshold)
        self.device = device
        self._lock = threading.Lock()
        self._model = None
        self._get_speech_timestamps = None
        self._backend: str | None = None
        self._load_error: str | None = None

    @property
    def ready(self) -> bool:
        return self._model is not None and self._get_speech_timestamps is not None

    def status(self) -> dict[str, Any]:
        return {
            "ready": self.ready,
            "disk_ready": silero_vad_ready() or self.model_dir.is_dir(),
            "model_dir": str(self.model_dir),
            "backend": self._backend,
            "sample_rate": self.sample_rate,
            "min_silence_ms": self.min_silence_ms,
            "speech_pad_ms": self.speech_pad_ms,
            "fade_ms": self.fade_ms,
            "gap_ms": self.gap_ms,
            "threshold": self.threshold,
            "device": self.device,
            "error": self._load_error,
        }

    def ensure_loaded(self) -> None:
        if self.ready:
            return
        with self._lock:
            if self.ready:
                return
            self._load_error = None
            errors: list[str] = []
            for loader in (
                self._try_load_jit,
                self._try_load_hub_local,
                self._try_load_package,
            ):
                try:
                    if loader():
                        logger.info(
                            "Silero VAD tayyor (backend=%s, dir=%s, min_silence=%sms)",
                            self._backend,
                            self.model_dir,
                            self.min_silence_ms,
                        )
                        return
                except Exception as exc:
                    errors.append(f"{loader.__name__}: {exc}")
                    logger.debug("VAD yuklash urinishi: %s", exc)
            self._load_error = "; ".join(errors)[:500] or "Silero VAD topilmadi"
            raise FileNotFoundError(
                f"Silero VAD offline yuklanmadi ({self.model_dir}). "
                f"silero_vad.jit yoki hubconf.py qo‘ying. {self._load_error}"
            )

    def analyze(self, audio: np.ndarray) -> list[SpeechSegment]:
        """Nutq oraliqlarini topadi (asl sample indekslari)."""
        self.ensure_loaded()
        mono = self._as_mono(audio)
        if mono.size == 0:
            return []

        import torch

        wav = torch.from_numpy(mono).float()
        with self._lock:
            raw = self._get_speech_timestamps(
                wav,
                self._model,
                sampling_rate=self.sample_rate,
                threshold=self.threshold,
                min_silence_duration_ms=self.min_silence_ms,
                speech_pad_ms=self.speech_pad_ms,
                return_seconds=False,
            )
        segments: list[SpeechSegment] = []
        for item in raw or []:
            start = int(item["start"])
            end = int(item["end"])
            if end <= start:
                continue
            segments.append(
                SpeechSegment(
                    start_sample=start,
                    end_sample=end,
                    start_sec=start / float(self.sample_rate),
                    end_sec=end / float(self.sample_rate),
                )
            )
        logger.info(
            "VAD: %s nutq bo‘lagi, jami nutq=%.2fs / asl=%.2fs",
            len(segments),
            sum(s.duration_sec for s in segments),
            mono.size / float(self.sample_rate),
        )
        return segments

    def trim(
        self,
        audio: np.ndarray,
        *,
        keep_min_speech_ms: int = 80,
    ) -> tuple[np.ndarray, TimestampMap, list[SpeechSegment]]:
        """
        Sukutlarni kesadi, trimlangan audio + TimestampMap + segmentlar qaytaradi.

        Agar nutq topilmasa — asl audioni o'zgartirmasdan qaytaradi (xarita 1:1).
        """
        mono = self._as_mono(audio)
        segments = self.analyze(mono)
        min_samples = max(1, int(keep_min_speech_ms * self.sample_rate / 1000))
        usable = [s for s in segments if (s.end_sample - s.start_sample) >= min_samples]

        if not usable:
            logger.warning("VAD nutq topmadi — asl audio saqlanadi")
            tmap = TimestampMap(
                sample_rate=self.sample_rate,
                spans=[
                    TimestampSpan(0, mono.size, 0, mono.size),
                ]
                if mono.size
                else [],
                original_samples=int(mono.size),
                compressed_samples=int(mono.size),
            )
            return mono.copy(), tmap, []

        raw_pieces: list[np.ndarray] = []
        spans: list[TimestampSpan] = []
        cursor = 0
        gap_n = max(0, int(self.gap_ms * self.sample_rate / 1000))
        for i, seg in enumerate(usable):
            chunk = mono[seg.start_sample : seg.end_sample]
            if chunk.size == 0:
                continue
            faded = apply_edge_fade(chunk, self.sample_rate, self.fade_ms)
            if i > 0 and gap_n > 0 and raw_pieces:
                # Oraliq sukut — asl vaqtda nuqta (Whisper chegarasi uchun)
                gap_start = cursor
                cursor += gap_n
                spans.append(
                    TimestampSpan(
                        compressed_start=gap_start,
                        compressed_end=cursor,
                        original_start=usable[i - 1].end_sample,
                        original_end=usable[i - 1].end_sample,
                    )
                )
            start_c = cursor
            end_c = cursor + faded.size
            raw_pieces.append(faded)
            spans.append(
                TimestampSpan(
                    compressed_start=start_c,
                    compressed_end=end_c,
                    original_start=seg.start_sample,
                    original_end=seg.end_sample,
                )
            )
            cursor = end_c

        if not raw_pieces:
            return mono.copy(), TimestampMap(
                sample_rate=self.sample_rate,
                spans=[],
                original_samples=int(mono.size),
                compressed_samples=int(mono.size),
            ), []

        # Gap allaqachon spans ga qo‘yilgan — stitch_speech_chunks yana gap qo‘shmasin
        trimmed = stitch_speech_chunks(
            raw_pieces,
            self.sample_rate,
            fade_ms=0,  # fade allaqachon qo‘llangan
            gap_ms=self.gap_ms,
        )
        tmap = TimestampMap(
            sample_rate=self.sample_rate,
            spans=spans,
            original_samples=int(mono.size),
            compressed_samples=int(trimmed.size),
        )
        speech_only = sum(len(p) for p in raw_pieces)
        removed = max(0, mono.size - speech_only)
        logger.info(
            "VAD trim: %.2fs → %.2fs (nutq=%.2fs, gap=%sms×%s, fade=%sms, pad=%sms, kesilgan≈%.2fs, %s span)",
            mono.size / float(self.sample_rate),
            trimmed.size / float(self.sample_rate),
            speech_only / float(self.sample_rate),
            self.gap_ms,
            max(0, len(raw_pieces) - 1),
            self.fade_ms,
            self.speech_pad_ms,
            removed / float(self.sample_rate),
            len(spans),
        )
        return trimmed, tmap, usable

    def split_speech_chunks(
        self,
        audio: np.ndarray,
        *,
        max_chunk_sec: float = 30.0,
    ) -> tuple[list[np.ndarray], TimestampMap, list[SpeechSegment]]:
        """
        Asl audiodan nutq bo‘laklarini ajratadi (Resemble uchun).

        Fade/gap shu yerda qo‘llanmaydi — enhance dan keyin `stitch_speech_chunks`
        yoki `trim` qilinsin. TimestampMap gaplarsiz (faqat nutq spanlari).
        """
        mono = self._as_mono(audio)
        segments = self.analyze(mono)
        min_samples = max(1, int(80 * self.sample_rate / 1000))
        usable = [s for s in segments if (s.end_sample - s.start_sample) >= min_samples]
        if not usable:
            logger.warning("VAD nutq topmadi — to‘liq audio bitta chunk")
            tmap = TimestampMap(
                sample_rate=self.sample_rate,
                spans=[TimestampSpan(0, mono.size, 0, mono.size)] if mono.size else [],
                original_samples=int(mono.size),
                compressed_samples=int(mono.size),
            )
            return [mono.copy()], tmap, []

        max_samples = max(self.sample_rate, int(max_chunk_sec * self.sample_rate))
        chunks: list[np.ndarray] = []
        spans: list[TimestampSpan] = []
        cursor = 0
        for seg in usable:
            piece = mono[seg.start_sample : seg.end_sample]
            if piece.size == 0:
                continue
            if piece.size <= max_samples:
                parts = [piece]
                part_origins = [(seg.start_sample, seg.end_sample)]
            else:
                parts = []
                part_origins = []
                for start in range(0, piece.size, max_samples):
                    sl = piece[start : start + max_samples]
                    parts.append(sl)
                    o0 = seg.start_sample + start
                    o1 = seg.start_sample + start + sl.size
                    part_origins.append((o0, o1))
            for sl, (o0, o1) in zip(parts, part_origins):
                spans.append(
                    TimestampSpan(
                        compressed_start=cursor,
                        compressed_end=cursor + sl.size,
                        original_start=o0,
                        original_end=o1,
                    )
                )
                chunks.append(sl.astype(np.float32))
                cursor += sl.size

        tmap = TimestampMap(
            sample_rate=self.sample_rate,
            spans=spans,
            original_samples=int(mono.size),
            compressed_samples=int(cursor),
        )
        logger.info(
            "VAD chunks: %s bo‘lak (max %.1fs), jami nutq=%.2fs / asl=%.2fs",
            len(chunks),
            max_chunk_sec,
            cursor / float(self.sample_rate),
            mono.size / float(self.sample_rate),
        )
        return chunks, tmap, usable

    # ------------------------------------------------------------------
    # Yuklash
    # ------------------------------------------------------------------

    def _try_load_jit(self) -> bool:
        import torch

        candidates = [
            self.model_dir / "silero_vad.jit",
            self.model_dir / "model.jit",
            *sorted(self.model_dir.glob("*.jit")),
        ]
        path = next((p for p in candidates if p.is_file()), None)
        if path is None:
            return False
        model = torch.jit.load(str(path), map_location=self.device)
        model.eval()
        self._model = model
        self._get_speech_timestamps = self._timestamps_from_jit
        self._backend = f"jit:{path.name}"
        return True

    def _try_load_hub_local(self) -> bool:
        import torch

        hub_root = self.model_dir
        if not (hub_root / "hubconf.py").is_file():
            nested = list(hub_root.glob("**/hubconf.py"))
            if not nested:
                return False
            hub_root = nested[0].parent
        model, utils = torch.hub.load(
            repo_or_dir=str(hub_root),
            model="silero_vad",
            source="local",
            force_reload=False,
            onnx=False,
            trust_repo=True,
        )
        get_speech_timestamps = utils[0] if isinstance(utils, (tuple, list)) else utils.get_speech_timestamps
        self._model = model
        self._get_speech_timestamps = get_speech_timestamps
        self._backend = f"hub:{hub_root.name}"
        return True

    def _try_load_package(self) -> bool:
        try:
            from silero_vad import get_speech_timestamps, load_silero_vad
        except ImportError:
            return False
        model = load_silero_vad()
        self._model = model
        self._get_speech_timestamps = get_speech_timestamps
        self._backend = "silero_vad_package"
        return True

    def _timestamps_from_jit(self, wav, model, **kwargs):
        """JIT model uchun soddalashtirilgan windowed VAD (utils yo'q bo'lsa)."""
        import torch

        sampling_rate = int(kwargs.get("sampling_rate") or self.sample_rate)
        threshold = float(kwargs.get("threshold") or self.threshold)
        min_silence = int(kwargs.get("min_silence_duration_ms") or self.min_silence_ms)
        pad_ms = int(kwargs.get("speech_pad_ms") or self.speech_pad_ms)

        window = 512 if sampling_rate == 16000 else 256
        audio = wav if isinstance(wav, torch.Tensor) else torch.as_tensor(wav)
        audio = audio.squeeze().float()
        if audio.numel() < window:
            return []

        probs: list[float] = []
        with torch.inference_mode():
            for i in range(0, audio.numel() - window + 1, window):
                chunk = audio[i : i + window]
                try:
                    out = model(chunk, sampling_rate)
                except TypeError:
                    out = model(chunk.unsqueeze(0), torch.tensor(sampling_rate))
                if isinstance(out, (tuple, list)):
                    out = out[0]
                probs.append(float(torch.as_tensor(out).reshape(-1)[0]))

        speech = [p >= threshold for p in probs]
        min_silence_windows = max(1, int(min_silence / (1000 * window / sampling_rate)))
        pad_samples = int(pad_ms * sampling_rate / 1000)

        segments: list[dict[str, int]] = []
        start_i: int | None = None
        silence_run = 0
        for i, is_speech in enumerate(speech):
            if is_speech:
                if start_i is None:
                    start_i = i
                silence_run = 0
            elif start_i is not None:
                silence_run += 1
                if silence_run >= min_silence_windows:
                    end_i = i - silence_run + 1
                    start = max(0, start_i * window - pad_samples)
                    end = min(audio.numel(), end_i * window + pad_samples)
                    segments.append({"start": start, "end": end})
                    start_i = None
                    silence_run = 0
        if start_i is not None:
            start = max(0, start_i * window - pad_samples)
            end = min(audio.numel(), len(speech) * window + pad_samples)
            segments.append({"start": start, "end": end})
        return segments

    @staticmethod
    def _as_mono(audio: np.ndarray) -> np.ndarray:
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        return arr.reshape(-1)


vad_cascade = VadCascade()
