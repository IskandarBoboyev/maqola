"""
Faster-Whisper ASR — VAD + Resemble dan keyin.

Qurilma: cuda:1 (DOC_WHISPER_DEVICE), compute_type=float16.

Anti-hallucination (tojik HF radio):
  - auto: faqat ALLOWED_LANGS ichida detect_language
  - temperature fallback, condition_on_previous_text=False
  - compression_ratio / log_prob / no_speech thresholdlari
  - segment dedupe + loop gallyutsinatsiya filtri
  - tilga mos initial_prompt (faqat ≥30s)
"""

from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from backend.config import (
    WHISPER_COMPUTE_TYPE,
    WHISPER_DEVICE,
    resolve_whisper_compute_type,
    resolve_whisper_model_dir,
    whisper_model_ready,
)
from backend.services.studio_languages import (
    ALLOWED_WHISPER_LANGS,
    WHISPER_INITIAL_PROMPTS,
    nllb_code,
    whisper_code,
)
from backend.services.transcription_text import (
    collapse_transcription_repeats,
    looks_like_whisper_loop,
    sanitize_transcription,
)
from backend.services.vad_cascade import TimestampMap

logger = logging.getLogger(__name__)

_NORM_SEG = re.compile(r"[^\w]+", re.UNICODE)


@dataclass
class WhisperSegment:
    start: float
    end: float
    text: str
    original_start: float | None = None
    original_end: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "text": self.text,
            "original_start": None
            if self.original_start is None
            else round(self.original_start, 3),
            "original_end": None
            if self.original_end is None
            else round(self.original_end, 3),
        }


@dataclass
class WhisperResult:
    text: str
    language: str | None = None
    nllb_lang: str | None = None
    duration: float = 0.0
    segments: list[WhisperSegment] = field(default_factory=list)
    elapsed: float = 0.0
    device: str = ""
    model_dir: str = ""
    language_probs: dict[str, float] = field(default_factory=dict)
    low_confidence: bool = False
    warning: str = ""
    avg_logprob: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "language": self.language,
            "nllb_lang": self.nllb_lang,
            "duration": round(self.duration, 3),
            "elapsed": round(self.elapsed, 3),
            "device": self.device,
            "model_dir": self.model_dir,
            "language_probs": {k: round(v, 4) for k, v in self.language_probs.items()},
            "segments": [s.to_dict() for s in self.segments],
            "low_confidence": self.low_confidence,
            "warning": self.warning,
            "avg_logprob": None
            if self.avg_logprob is None
            else round(float(self.avg_logprob), 4),
        }


def _seg_key(text: str) -> str:
    return _NORM_SEG.sub("", (text or "").lower())


def _dedupe_segments(segments: list[WhisperSegment]) -> list[WhisperSegment]:
    """Ketma-ket bir xil matnli segmentlarni birlashtirish (Whisper loop)."""
    if not segments:
        return []
    out: list[WhisperSegment] = []
    for seg in segments:
        key = _seg_key(seg.text)
        if out and key and key == _seg_key(out[-1].text):
            prev = out[-1]
            out[-1] = WhisperSegment(
                start=prev.start,
                end=max(prev.end, seg.end),
                text=prev.text,
                original_start=prev.original_start
                if prev.original_start is not None
                else seg.original_start,
                original_end=seg.original_end
                if seg.original_end is not None
                else prev.original_end,
            )
            continue
        out.append(seg)
    return out


def _finalize_whisper_text(
    segments: list[WhisperSegment],
    *,
    raw_logprobs: list[float] | None = None,
) -> tuple[list[WhisperSegment], str, bool, str, float | None]:
    """
    Sanitize + loop salvage.

    Takroriy jumlalarni avval dedupe qiladi; butun matnni darhol o‘chirmaydi.
    Salvage qilingan matn hali loop bo‘lsa — low_confidence=True, lekin
    CTC/Gemma uchun qisqa hipoteza saqlanadi (bo‘sh string emas).
    """
    cleaned_segs: list[WhisperSegment] = []
    for seg in _dedupe_segments(segments):
        text = sanitize_transcription(seg.text or "")
        text = collapse_transcription_repeats(text)
        if not text:
            continue
        cleaned_segs.append(
            WhisperSegment(
                start=seg.start,
                end=seg.end,
                text=text,
                original_start=seg.original_start,
                original_end=seg.original_end,
            )
        )
    cleaned_segs = _dedupe_segments(cleaned_segs)
    raw_join = sanitize_transcription(" ".join(s.text for s in cleaned_segs))
    full = collapse_transcription_repeats(raw_join)
    avg_lp = float(np.mean(raw_logprobs)) if raw_logprobs else None
    low = False
    warning = ""
    loopish = looks_like_whisper_loop(raw_join) or looks_like_whisper_loop(full) or (
        len(cleaned_segs) >= 2
        and len({_seg_key(s.text) for s in cleaned_segs}) == 1
        and len(_seg_key(cleaned_segs[0].text)) >= 8
    )
    if loopish:
        low = True
        warning = (
            "Past ishonch: Whisper radio nutqni taniolmadi "
            "(takroriy gallyutsinatsiya — dedupe/salvage)."
        )
        logger.warning(
            "Whisper loop/hallucination (salvage): raw=%r → kept=%r",
            raw_join[:120],
            full[:120],
        )
        # Segmentlarni salvaged matnga moslashtirish (bitta segment)
        if full:
            cleaned_segs = [
                WhisperSegment(
                    start=cleaned_segs[0].start if cleaned_segs else 0.0,
                    end=cleaned_segs[-1].end if cleaned_segs else 0.0,
                    text=full,
                    original_start=cleaned_segs[0].original_start if cleaned_segs else None,
                    original_end=cleaned_segs[-1].original_end if cleaned_segs else None,
                )
            ]
        else:
            cleaned_segs = []
        # Faqat salvage ham bo‘sh / hali to‘liq loop bo‘lsa tozalash
        if not full or (looks_like_whisper_loop(full) and len(full) < 12):
            full = ""
            cleaned_segs = []
    elif avg_lp is not None and avg_lp < -1.05 and len(full) < 80:
        low = True
        warning = "Past ishonch: Whisper avg_logprob past — natija ishonchsiz."
    return cleaned_segs, full, low, warning, avg_lp


def _parse_device(device: str) -> tuple[str, int | list[int]]:
    """faster-whisper: device + device_index."""
    raw = (device or "cuda:1").strip().lower()
    if raw in {"cpu", "auto"}:
        return "cpu", 0
    if raw == "mps":
        return "mps", 0
    if raw.isdigit():
        return "cuda", int(raw)
    if raw.startswith("cuda"):
        if ":" in raw:
            try:
                return "cuda", int(raw.split(":", 1)[1])
            except ValueError:
                return "cuda", 0
        return "cuda", 0
    return "cpu", 0


def _pick_runtime(device_request: str, compute_request: str) -> tuple[str, int | list[int], str]:
    """
    Prefer cuda float16.

    macOS/Darwin (no CUDA): NEVER use experimental ctranslate2 MPS float16 —
    it drifts on narrowband tg and produces loops like «зе ползавис ползав».
    Use CPU float32 + Apple Accelerate/AMX instead.
    """
    import platform
    import os

    device, device_index = _parse_device(device_request)
    try:
        import torch
    except Exception:
        torch = None  # type: ignore

    cuda_ok = bool(torch is not None and torch.cuda.is_available())
    if device == "cuda" and cuda_ok:
        if isinstance(device_index, int) and device_index >= torch.cuda.device_count():
            logger.warning("Whisper cuda:%s yo‘q — cuda:0", device_index)
            device_index = 0
        compute = resolve_whisper_compute_type("cuda", compute_request)
        return "cuda", device_index, compute

    # Darwin / no CUDA: CPU float32 (AMX) — experimental MPS taqiqlangan
    is_darwin = platform.system() == "Darwin"
    force_mps = (os.environ.get("DOC_WHISPER_ALLOW_MPS") or "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    if is_darwin or not cuda_ok:
        if device == "cuda" and not cuda_ok:
            logger.warning(
                "CUDA yo‘q — Faster-Whisper CPU float32 (MPS experimental o‘chirilgan)"
            )
        if force_mps:
            mps_ok = bool(
                torch is not None
                and getattr(torch.backends, "mps", None)
                and torch.backends.mps.is_available()
            )
            if mps_ok:
                logger.warning("DOC_WHISPER_ALLOW_MPS=1 — experimental MPS float16")
                return "mps", 0, resolve_whisper_compute_type("mps", compute_request)
        # Prefer float32 on macOS CPU for acoustic stability
        req = (compute_request or "").strip().lower()
        compute = "float32" if req in {"", "float16", "int8", "int8_float16", "auto"} else req
        if compute == "int8":
            compute = "float32"
        return "cpu", 0, compute

    compute = resolve_whisper_compute_type("cpu", compute_request)
    return "cpu", 0, compute


def _audio_for_detect(audio: np.ndarray | str | Path) -> np.ndarray:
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
    return np.asarray(audio, dtype=np.float32).reshape(-1)


def _ct2_has_weights(root: Path) -> bool:
    if not root.is_dir():
        return False
    return any(root.rglob("model.bin")) or any(root.glob("*.bin"))


class FasterWhisperService:
    """Offline Faster-Whisper wrapper."""

    def __init__(
        self,
        model_dir: Path | str | None = None,
        device: str | None = None,
        compute_type: str | None = None,
    ) -> None:
        # Resolve large-v3 / tajik-ct2 preference at construct time
        self.model_dir = Path(model_dir) if model_dir else resolve_whisper_model_dir()
        self.device_request = (device or WHISPER_DEVICE).strip() or "cuda:1"
        self.compute_type = (compute_type or WHISPER_COMPUTE_TYPE).strip() or "float16"
        self._lock = threading.Lock()
        self._model = None
        self._device = self.device_request
        self._load_error: str | None = None

    @property
    def ready(self) -> bool:
        return self._model is not None

    def status(self) -> dict[str, Any]:
        return {
            "ready": self.ready,
            "disk_ready": whisper_model_ready(),
            "model_dir": str(self.model_dir),
            "resolved_model_dir": str(resolve_whisper_model_dir()),
            "device": self._device,
            "device_request": self.device_request,
            "compute_type": self.compute_type,
            "allowed_langs": list(ALLOWED_WHISPER_LANGS),
            "condition_on_previous_text": False,
            "temperature": [0.0, 0.2, 0.4],
            "error": self._load_error,
        }

    def ensure_loaded(self) -> None:
        if self.ready:
            return
        with self._lock:
            if self.ready:
                return
            self._load_error = None
            # Re-resolve in case large-v3 was downloaded after process start
            resolved = resolve_whisper_model_dir()
            if resolved != self.model_dir and _ct2_has_weights(resolved):
                logger.info("Whisper model yangilandi: %s → %s", self.model_dir, resolved)
                self.model_dir = resolved
            if not self.model_dir.is_dir() or not _ct2_has_weights(self.model_dir):
                raise FileNotFoundError(
                    f"Faster-Whisper model topilmadi: {self.model_dir}. "
                    "Yuklang: `python scripts/download_tajik_radio_asr.py whisper` "
                    "yoki DOC_WHISPER_LARGE_V3_DIR / DOC_WHISPER_TAJIK_MODEL_DIR."
                )
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise RuntimeError(
                    "faster-whisper o‘rnatilmagan. "
                    "`pip install faster-whisper` (offline wheel)."
                ) from exc

            device, device_index, compute = _pick_runtime(
                self.device_request, self.compute_type
            )
            self.compute_type = compute

            logger.info(
                "Faster-Whisper yuklanmoqda: %s device=%s index=%s compute=%s",
                self.model_dir,
                device,
                device_index,
                self.compute_type,
            )
            load_kwargs: dict[str, Any] = {
                "device": device,
                "compute_type": self.compute_type,
            }
            if device == "cuda":
                load_kwargs["device_index"] = device_index
            if device == "cpu":
                # Apple Accelerate/AMX — experimental MPS o‘rniga
                import os

                try:
                    threads = int(os.environ.get("DOC_WHISPER_CPU_THREADS", "8") or "8")
                except ValueError:
                    threads = 8
                load_kwargs["cpu_threads"] = max(1, threads)
            try:
                self._model = WhisperModel(str(self.model_dir), **load_kwargs)
            except Exception as exc:
                # GPU/MPS saqlanadi — faqat compute_type ni yumshatamiz (int8 TAQIQLANGAN)
                if device in {"cuda", "mps"} and self.compute_type != "float32":
                    logger.warning(
                        "Whisper %s@%s yuklanmadi (%s) — float32 sinov",
                        self.compute_type,
                        device,
                        exc,
                    )
                    self.compute_type = "float32"
                    load_kwargs["compute_type"] = "float32"
                    try:
                        self._model = WhisperModel(str(self.model_dir), **load_kwargs)
                    except Exception as exc2:
                        if device == "mps":
                            logger.warning("MPS ishlamadi (%s) — CPU int8_float16", exc2)
                            device, device_index = "cpu", 0
                            self.compute_type = "int8_float16"
                            self._model = WhisperModel(
                                str(self.model_dir),
                                device="cpu",
                                compute_type="int8_float16",
                            )
                        else:
                            self._load_error = str(exc2)[:500]
                            raise
                elif device == "cpu" and self.compute_type != "int8":
                    # Oxirgi chora: sof int8 faqat CPU da
                    logger.warning(
                        "Whisper %s CPU da yuklanmadi (%s) — int8 (oxirgi chora)",
                        self.compute_type,
                        exc,
                    )
                    self.compute_type = "int8"
                    self._model = WhisperModel(
                        str(self.model_dir),
                        device="cpu",
                        compute_type="int8",
                    )
                else:
                    self._load_error = str(exc)[:500]
                    raise
            self._device = f"{device}:{device_index}" if device == "cuda" else device
            logger.info("Faster-Whisper tayyor (%s, %s)", self._device, self.compute_type)

    def detect_language_restricted(
        self,
        audio: np.ndarray | str | Path,
        *,
        allowed: tuple[str, ...] | list[str] | None = None,
    ) -> tuple[str, dict[str, float]]:
        """
        detect_language natijasini faqat ALLOWED_LANGS ga filtrlash.

        Narrowband radio da Whisper tez-tez `uz` deb xato qiladi — faqat
        Markaziy Osiyo + ru/en ichidan eng yuqori ehtimollikni olamiz.
        """
        self.ensure_loaded()
        allow = tuple(allowed or ALLOWED_WHISPER_LANGS)
        mono = _audio_for_detect(audio)
        if mono.size == 0:
            return "tg", {lang: 0.0 for lang in allow}

        probs: dict[str, float] = {}
        detected: str | None = None

        with self._lock:
            assert self._model is not None
            # 1) model.detect_language(mel) — tez yo‘l
            try:
                extractor = getattr(self._model, "feature_extractor", None)
                if extractor is not None:
                    mel = extractor(mono)
                    # (n_mels, time) yoki batch
                    lang_info = self._model.detect_language(mel)
                    if isinstance(lang_info, tuple):
                        detected = str(lang_info[0]) if lang_info[0] else None
                        rest = lang_info[1] if len(lang_info) > 1 else None
                        if isinstance(rest, dict):
                            probs = {str(k): float(v) for k, v in rest.items()}
                        elif isinstance(rest, (list, tuple)):
                            # [(lang, prob), ...]
                            probs = {str(k): float(v) for k, v in rest}
                        if len(lang_info) > 2 and isinstance(lang_info[2], (list, tuple)):
                            probs = {str(k): float(v) for k, v in lang_info[2]}
            except Exception as exc:
                logger.warning("detect_language(mel) ishlamadi: %s — transcribe fallback", exc)

            # 2) Fallback: qisqa detect-only transcribe (language=None)
            if not probs:
                try:
                    # Faqat birinchi ~30 s — til aniqlash uchun yetarli
                    clip = mono[: 16_000 * 30]
                    _segs, info = self._model.transcribe(
                        clip,
                        language=None,
                        beam_size=1,
                        best_of=1,
                        temperature=0.0,
                        condition_on_previous_text=False,
                        vad_filter=False,
                        without_timestamps=True,
                    )
                    # iteratorni iste’mol qilish shart (encode tugashi uchun)
                    for _ in _segs:
                        break
                    detected = getattr(info, "language", None)
                    raw_probs = getattr(info, "all_language_probs", None)
                    if isinstance(raw_probs, dict):
                        probs = {str(k): float(v) for k, v in raw_probs.items()}
                    elif isinstance(raw_probs, (list, tuple)):
                        probs = {str(k): float(v) for k, v in raw_probs}
                    elif detected:
                        p = float(getattr(info, "language_probability", 0.0) or 0.0)
                        probs = {str(detected): p}
                except Exception:
                    logger.exception("Til aniqlash fallback xato")

        filtered = {lang: float(probs.get(lang, 0.0)) for lang in allow}
        if not any(filtered.values()) and detected and detected in allow:
            filtered[str(detected)] = 1.0

        if not any(filtered.values()):
            best = "tg"
            logger.warning(
                "Restricted detect: allowed ichida ehtimollik yo‘q (raw=%s) — default=%s",
                detected,
                best,
            )
        else:
            best = max(filtered.items(), key=lambda kv: kv[1])[0]

        # uz vs tg noaniq — HF radio uchun acoustic prior (+0.20 tg)
        ca = {"uz", "tg", "kk", "ky", "tk"}
        top_ca = sorted(
            ((k, filtered.get(k, 0.0)) for k in ca),
            key=lambda kv: kv[1],
            reverse=True,
        )
        if best in {"uz", "tg"} and len(top_ca) >= 2:
            p_uz = filtered.get("uz", 0.0)
            p_tg = filtered.get("tg", 0.0)
            if abs(p_uz - p_tg) < 0.25 or (best == "uz" and p_tg > 0.05):
                try:
                    best = self._resolve_tg_uz_ambiguous(mono, p_uz=p_uz, p_tg=p_tg)
                    filtered["_acoustic_pick"] = 1.0 if best == "tg" else 0.0
                except Exception:
                    logger.exception("tg/uz acoustic check xato — prior tg")
                    if abs(p_uz - p_tg) < 0.15:
                        best = "tg"

        logger.info(
            "Restricted language detect: best=%s filtered=%s raw=%s",
            best,
            {k: round(v, 4) for k, v in sorted(filtered.items(), key=lambda x: -x[1]) if not k.startswith("_")},
            detected,
        )
        return best, filtered

    def _resolve_tg_uz_ambiguous(
        self,
        mono: np.ndarray,
        *,
        p_uz: float,
        p_tg: float,
    ) -> str:
        """Qisqa decode: avg_logprob taqqoslash + HF radio uchun +0.20 tg prior."""
        clip = np.asarray(mono, dtype=np.float32).reshape(-1)
        clip = clip[: 16_000 * 12]  # max 12s probe
        scores: dict[str, float] = {}
        for lang in ("tg", "uz"):
            kwargs = {
                "language": lang,
                "beam_size": 1,
                "best_of": 1,
                "temperature": 0.0,
                "condition_on_previous_text": False,
                "vad_filter": False,
                "without_timestamps": True,
            }
            with self._lock:
                assert self._model is not None
                try:
                    segs, _info = self._model.transcribe(clip, **kwargs)
                except TypeError:
                    kwargs.pop("best_of", None)
                    segs, _info = self._model.transcribe(clip, **kwargs)
                lps: list[float] = []
                for s in segs:
                    lp = getattr(s, "avg_logprob", None)
                    if lp is not None:
                        lps.append(float(lp))
                    if len(lps) >= 3:
                        break
            scores[lang] = float(np.mean(lps)) if lps else -99.0
        # +0.20 acoustic prior for Tajik on HF/SSB radio
        tg_score = scores.get("tg", -99.0) + 0.20
        uz_score = scores.get("uz", -99.0)
        pick = "tg" if tg_score >= uz_score else "uz"
        logger.info(
            "tg/uz acoustic: tg_lp=%.3f(+0.20→%.3f) uz_lp=%.3f p_tg=%.3f p_uz=%.3f → %s",
            scores.get("tg", -99.0),
            tg_score,
            uz_score,
            p_tg,
            p_uz,
            pick,
        )
        return pick

    def _build_transcribe_kwargs(
        self,
        *,
        lang: str | None,
        audio_sec: float,
        beam_size: int,
        best_of: int,
        vad_filter: bool,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "language": lang,
            "beam_size": int(beam_size),
            "best_of": int(best_of),
            "temperature": [0.0, 0.2],
            "condition_on_previous_text": False,
            "repetition_penalty": 1.2,
            "no_repeat_ngram_size": 3,
            "compression_ratio_threshold": 2.2,
            "log_prob_threshold": -0.9,
            "no_speech_threshold": 0.6,
            "vad_filter": bool(vad_filter),
            "without_timestamps": False,
            "word_timestamps": False,
        }
        # Qisqa radio (<30s): long initial_prompt fonetik hallucinatsiya beradi
        if audio_sec >= 30.0 and lang:
            prompt = WHISPER_INITIAL_PROMPTS.get(lang, "")
            if prompt:
                kwargs["initial_prompt"] = prompt
        return kwargs

    def _run_model_transcribe(self, audio: np.ndarray | str, kwargs: dict[str, Any]):
        assert self._model is not None
        try:
            return self._model.transcribe(audio, **kwargs)
        except TypeError:
            # Ba'zi versiyalarda list temperature / best_of / ngram qo‘llab-quvvatlanmaydi
            soft = dict(kwargs)
            soft.pop("best_of", None)
            temp = soft.get("temperature")
            if isinstance(temp, (list, tuple)):
                soft["temperature"] = float(temp[0]) if temp else 0.0
            for k in ("compression_ratio_threshold", "log_prob_threshold"):
                if soft.get(k) is None:
                    soft.pop(k, None)
            try:
                return self._model.transcribe(audio, **soft)
            except TypeError:
                for drop in (
                    "without_timestamps",
                    "repetition_penalty",
                    "no_repeat_ngram_size",
                ):
                    soft.pop(drop, None)
                return self._model.transcribe(audio, **soft)

    def transcribe(
        self,
        audio: np.ndarray | str | Path,
        *,
        sample_rate: int = 16_000,
        language: str | None = None,
        timestamp_map: TimestampMap | None = None,
        beam_size: int = 5,
        best_of: int = 5,
        vad_filter: bool = False,
    ) -> WhisperResult:
        """
        Audio (numpy 16k mono yoki fayl yo‘li) → matn + segmentlar.

        `vad_filter=False` — tashqi VAD Cascade allaqachon ishlatilgan.
        `language=auto` — faqat ALLOWED_LANGS ichida aniqlanadi.
        """
        self.ensure_loaded()
        t0 = time.perf_counter()

        if isinstance(audio, (str, Path)):
            mono = _audio_for_detect(audio)
            audio_arg: np.ndarray | str = str(audio)
        else:
            mono = np.asarray(audio, dtype=np.float32).reshape(-1)
            audio_arg = mono
        audio_sec = mono.size / float(sample_rate or 16_000)

        lang_probs: dict[str, float] = {}
        lang = whisper_code(language)
        if lang is None:
            lang, lang_probs = self.detect_language_restricted(mono)
        elif "-" in lang:
            lang = lang.split("-", 1)[0].lower()

        kwargs = self._build_transcribe_kwargs(
            lang=lang,
            audio_sec=audio_sec,
            beam_size=beam_size,
            best_of=best_of,
            vad_filter=vad_filter,
        )
        logger.info(
            "Whisper transcribe: lang=%s sec=%.1f beam=%s "
            "no_speech=0.6 cr=2.2 prompt=%s path=%s",
            lang,
            audio_sec,
            beam_size,
            "yes" if "initial_prompt" in kwargs else "no",
            self.model_dir,
        )

        with self._lock:
            segments_iter, info = self._run_model_transcribe(audio_arg, kwargs)
            raw_segments = list(segments_iter)

        segments: list[WhisperSegment] = []
        logprobs: list[float] = []
        for seg in raw_segments:
            text = (seg.text or "").strip()
            if not text:
                continue
            lp = getattr(seg, "avg_logprob", None)
            if lp is not None:
                logprobs.append(float(lp))
            start = float(seg.start or 0.0)
            end = float(seg.end or start)
            original_start = original_end = None
            if timestamp_map is not None:
                original_start, original_end = timestamp_map.map_interval(start, end)
            segments.append(
                WhisperSegment(
                    start=start,
                    end=end,
                    text=text,
                    original_start=original_start,
                    original_end=original_end,
                )
            )

        segments, full, low, warning, avg_lp = _finalize_whisper_text(
            segments, raw_logprobs=logprobs
        )
        elapsed = time.perf_counter() - t0
        duration = float(getattr(info, "duration", 0.0) or audio_sec)
        detected = lang or getattr(info, "language", None)
        nllb = nllb_code(detected)
        logger.info(
            "Whisper: %s belgi, %s segment, lang=%s nllb=%s low=%s, %.2fs "
            "(device=%s model=%s)",
            len(full),
            len(segments),
            detected,
            nllb,
            low,
            elapsed,
            self._device,
            self.model_dir,
        )
        return WhisperResult(
            text=full,
            language=detected,
            nllb_lang=nllb,
            duration=duration,
            segments=segments,
            elapsed=elapsed,
            device=self._device,
            model_dir=str(self.model_dir),
            language_probs=lang_probs,
            low_confidence=low,
            warning=warning,
            avg_logprob=avg_lp,
        )

    def transcribe_chunks(
        self,
        chunks: list[np.ndarray],
        *,
        sample_rate: int = 16_000,
        language: str | None = None,
        gap_ms: int = 200,
        timestamp_map: TimestampMap | None = None,
    ) -> WhisperResult:
        """
        Har bir VAD nutq bo‘lagini alohida transcribe qiladi + 200ms zero-pad.

        Natija: har burst alohida timestamp (00:00, 00:03, …) — merged tensor
        ichida segment drop bo‘lmasin.
        """
        self.ensure_loaded()
        t0 = time.perf_counter()
        if not chunks:
            return WhisperResult(text="", language=None, device=self._device, model_dir=str(self.model_dir))

        # Tilni bir marta aniqlash (barcha chunklar uchun)
        probe = np.concatenate(
            [np.asarray(c, dtype=np.float32).reshape(-1) for c in chunks[:3]]
        )
        lang_probs: dict[str, float] = {}
        lang = whisper_code(language)
        if lang is None:
            lang, lang_probs = self.detect_language_restricted(probe)
        elif "-" in lang:
            lang = lang.split("-", 1)[0].lower()

        pad_n = max(0, int(gap_ms * sample_rate / 1000))
        pad = np.zeros(pad_n, dtype=np.float32)
        segments: list[WhisperSegment] = []
        logprobs: list[float] = []
        cursor_sec = 0.0
        total_dur = 0.0

        for i, raw in enumerate(chunks):
            piece = np.asarray(raw, dtype=np.float32).reshape(-1)
            if piece.size == 0:
                continue
            # 200ms zero-pad at edges — Whisper chegarasi
            padded = np.concatenate([pad, piece, pad]) if pad_n else piece
            piece_sec = piece.size / float(sample_rate)
            kwargs = self._build_transcribe_kwargs(
                lang=lang,
                audio_sec=piece_sec,
                beam_size=5,
                best_of=5,
                vad_filter=False,
            )
            with self._lock:
                segs_iter, info = self._run_model_transcribe(padded, kwargs)
                raw_segs = list(segs_iter)

            chunk_texts: list[str] = []
            for seg in raw_segs:
                text = (seg.text or "").strip()
                if not text:
                    continue
                lp = getattr(seg, "avg_logprob", None)
                if lp is not None:
                    logprobs.append(float(lp))
                # Pad offsetini ayirish
                local_start = max(0.0, float(seg.start or 0.0) - (pad_n / float(sample_rate)))
                local_end = min(
                    piece_sec,
                    float(seg.end or local_start) - (pad_n / float(sample_rate)),
                )
                if local_end <= local_start:
                    local_end = local_start + max(0.05, piece_sec * 0.5)
                abs_start = cursor_sec + local_start
                abs_end = cursor_sec + local_end
                original_start = original_end = None
                if timestamp_map is not None:
                    original_start, original_end = timestamp_map.map_interval(
                        abs_start, abs_end
                    )
                segments.append(
                    WhisperSegment(
                        start=abs_start,
                        end=abs_end,
                        text=text,
                        original_start=original_start,
                        original_end=original_end,
                    )
                )
                chunk_texts.append(text)

            total_dur = cursor_sec + piece_sec
            cursor_sec = total_dur + (gap_ms / 1000.0)
            logger.info(
                "Whisper chunk %s/%s: %.2fs → %r",
                i + 1,
                len(chunks),
                piece_sec,
                (" ".join(chunk_texts))[:80],
            )

        segments, full, low, warning, avg_lp = _finalize_whisper_text(
            segments, raw_logprobs=logprobs
        )
        elapsed = time.perf_counter() - t0
        nllb = nllb_code(lang)
        logger.info(
            "Whisper chunks: %s bo‘lak, %s segment, lang=%s low=%s, %.2fs model=%s",
            len(chunks),
            len(segments),
            lang,
            low,
            elapsed,
            self.model_dir,
        )
        return WhisperResult(
            text=full,
            language=lang,
            nllb_lang=nllb,
            duration=total_dur,
            segments=segments,
            elapsed=elapsed,
            device=self._device,
            model_dir=str(self.model_dir),
            language_probs=lang_probs,
            low_confidence=low,
            warning=warning,
            avg_logprob=avg_lp,
        )


faster_whisper_service = FasterWhisperService()
