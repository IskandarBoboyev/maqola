"""
Audio preprocessing + transcription pipeline (Studio STT ensemble).

Zanjir (air-gapped, dual-GPU / Apple Silicon):
    1. 16 kHz mono yuklash
    2. Butterworth bandpass 120–3800 Hz (2nd-order)
    3. VAD Cascade (Silero) — pad=100ms, fade=20ms, gap=200ms
    4. Resemble sof denoise() (cuda:0); ixtiyoriy light enhance
    5. Peak −1 dBFS + LUFS −16
    6. SSB bandwidth extend (Whisper mel) → Faster-Whisper large-v3 float16
    7. CTC fallback: MMS-1b-all tgk / asr-tg (tg yoki Whisper low-confidence)
    8. Gemma 4e phonetic auditor (tg radio)

DeepFilterNet / og‘ir enhance() / Seamless default fallback ishlatilmaydi.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from backend.config import (
    AUDIO_SAMPLE_RATE,
    SSB_BANDWIDTH_EXTEND,
    STUDIO_CTC_FALLBACK,
    STUDIO_GEMMA_AUDITOR,
    VAD_FADE_MS,
    VAD_GAP_MS,
    VAD_SPEECH_PAD_MS,
    mms_model_ready,
)
from backend.services.mms_tajik_asr_service import (
    MmsAsrResult,
    MmsTajikAsrService,
    mms_tajik_asr_service,
)
from backend.services.radio_prefilter import butterworth_bandpass
from backend.services.resemble_enhance_service import (
    ResembleAudioEnhancer,
    resemble_enhancer,
)
from backend.services.studio_languages import whisper_code
from backend.services.vad_cascade import TimestampMap, VadCascade, vad_cascade
from backend.services.whisper_asr_service import (
    FasterWhisperService,
    WhisperResult,
    faster_whisper_service,
)

logger = logging.getLogger(__name__)

_PRECLEANED_NAME_MARKERS = (
    "03_vad",
    "02_denoised",
    "_vad",
    "_denoised",
    "vad_sukutsiz",
    "tozalangan",
)

_CA_RADIO_LANGS = frozenset({"tg", "kk", "ky", "tk", "uz"})


def looks_preprocessed(name: str | None) -> bool:
    """Fayl nomi allaqachon denoise/VAD dan o‘tganligini bildiradi."""
    low = (name or "").lower()
    return any(m in low for m in _PRECLEANED_NAME_MARKERS)


@dataclass
class PipelineResult:
    text: str
    language: str | None = None
    whisper: WhisperResult | None = None
    mms: MmsAsrResult | None = None
    timestamp_map: TimestampMap | None = None
    stats: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "language": self.language,
            "whisper": None if self.whisper is None else self.whisper.to_dict(),
            "mms": None if self.mms is None else self.mms.to_dict(),
            "timestamp_map": None
            if self.timestamp_map is None
            else self.timestamp_map.to_dict(),
            "stats": self.stats,
        }


class AudioAsrPipeline:
    """VAD → Resemble → Whisper large-v3 + MMS CTC + Gemma auditor."""

    def __init__(
        self,
        vad: VadCascade | None = None,
        enhancer: ResembleAudioEnhancer | None = None,
        whisper: FasterWhisperService | None = None,
        mms: MmsTajikAsrService | None = None,
        *,
        enhance: bool = True,
        max_chunk_sec: float = 28.0,
    ) -> None:
        self.vad = vad or vad_cascade
        self.enhancer = enhancer or resemble_enhancer
        self.whisper = whisper or faster_whisper_service
        self.mms = mms or mms_tajik_asr_service
        self.enhance = bool(enhance)
        self.max_chunk_sec = float(max_chunk_sec)

    def status(self) -> dict[str, Any]:
        return {
            "vad": self.vad.status(),
            "resemble": self.enhancer.status(),
            "whisper": self.whisper.status(),
            "mms": self.mms.status(),
            "enhance_enabled": self.enhance,
            "ctc_fallback": STUDIO_CTC_FALLBACK,
            "gemma_auditor": STUDIO_GEMMA_AUDITOR,
            "sample_rate": AUDIO_SAMPLE_RATE,
        }

    def ensure_ready(self, *, need_enhance: bool | None = None) -> None:
        """Modellarni oldindan yuklash (xatolarni erta ko‘rsatish)."""
        self.vad.ensure_loaded()
        if need_enhance if need_enhance is not None else self.enhance:
            self.enhancer.ensure_loaded()
        self.whisper.ensure_loaded()

    def process_file(
        self,
        path: str | Path,
        *,
        language: str | None = None,
        enhance: bool | None = None,
        skip_preprocessing: bool = False,
    ) -> PipelineResult:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Audio/video topilmadi: {path}")
        t0 = time.perf_counter()
        auto_skip = looks_preprocessed(path.name)
        skip = bool(skip_preprocessing) or auto_skip
        audio, sr = self._load_16k_mono(path)
        result = self.process_waveform(
            audio,
            sample_rate=sr,
            language=language,
            enhance=enhance,
            source_name=path.name,
            skip_preprocessing=skip,
        )
        result.stats["source"] = str(path)
        result.stats["skip_preprocessing"] = skip
        result.stats["skip_reason"] = (
            "flag" if skip_preprocessing else ("filename" if auto_skip else None)
        )
        result.stats["wall_sec"] = round(time.perf_counter() - t0, 3)
        return result

    def process_waveform(
        self,
        audio: np.ndarray,
        *,
        sample_rate: int = AUDIO_SAMPLE_RATE,
        language: str | None = None,
        enhance: bool | None = None,
        source_name: str = "waveform",
        skip_preprocessing: bool = False,
    ) -> PipelineResult:
        do_enhance = self.enhance if enhance is None else bool(enhance)
        skip = bool(skip_preprocessing) or looks_preprocessed(source_name)
        stats: dict[str, Any] = {
            "source_name": source_name,
            "input_sec": round(len(np.asarray(audio).reshape(-1)) / float(sample_rate), 3),
            "enhance": do_enhance and not skip,
            "skip_preprocessing": skip,
        }
        t_pipeline = time.perf_counter()

        mono = np.asarray(audio, dtype=np.float32).reshape(-1)
        if int(sample_rate) != AUDIO_SAMPLE_RATE:
            from backend.services.resemble_enhance_service import _resample_mono

            mono = _resample_mono(mono, int(sample_rate), AUDIO_SAMPLE_RATE)
            sample_rate = AUDIO_SAMPLE_RATE

        from backend.services.vad_cascade import TimestampSpan

        asr_chunks: list[np.ndarray] = []

        if skip:
            logger.info(
                "Preprocessing SKIP (%s) — tozalangan audio to‘g‘ridan STT ga",
                source_name,
            )
            stats["bandpass_sec"] = 0.0
            stats["vad_sec"] = 0.0
            stats["enhance_sec"] = 0.0
            stats["enhance_backend"] = "skipped_preprocessed"
            stats["chunks"] = 1
            tmap = TimestampMap(
                sample_rate=sample_rate,
                spans=[TimestampSpan(0, mono.size, 0, mono.size)] if mono.size else [],
                original_samples=int(mono.size),
                compressed_samples=int(mono.size),
            )
            asr_chunks = [mono] if mono.size else []
        else:
            t_bp = time.perf_counter()
            mono = butterworth_bandpass(mono, sample_rate)
            stats["bandpass_sec"] = round(time.perf_counter() - t_bp, 3)

            self.vad.speech_pad_ms = VAD_SPEECH_PAD_MS
            self.vad.fade_ms = VAD_FADE_MS
            self.vad.gap_ms = VAD_GAP_MS
            t_vad = time.perf_counter()
            try:
                chunks, tmap, speech_segments = self.vad.split_speech_chunks(
                    mono, max_chunk_sec=self.max_chunk_sec
                )
            except Exception:
                logger.exception("VAD Cascade ishlamadi — to‘liq audio saqlanadi")
                chunks = [mono]
                tmap = TimestampMap(
                    sample_rate=sample_rate,
                    spans=[],
                    original_samples=int(mono.size),
                    compressed_samples=int(mono.size),
                )
                if mono.size:
                    tmap.spans = [TimestampSpan(0, mono.size, 0, mono.size)]
                speech_segments = []
            stats["vad_sec"] = round(time.perf_counter() - t_vad, 3)
            stats["speech_segments"] = len(speech_segments)
            stats["chunks"] = len(chunks)
            stats["trimmed_sec"] = round(
                sum(len(c) for c in chunks) / float(sample_rate), 3
            )
            stats["vad_pad_ms"] = VAD_SPEECH_PAD_MS
            stats["vad_fade_ms"] = VAD_FADE_MS
            stats["vad_gap_ms"] = VAD_GAP_MS

            t_enh = time.perf_counter()
            if do_enhance:
                try:
                    enhanced_chunks = self.enhancer.enhance_chunks(
                        chunks, sample_rate, target_sr=AUDIO_SAMPLE_RATE
                    )
                    stats["enhance_backend"] = f"resemble-{self.enhancer.mode}"
                except Exception:
                    logger.exception("Resemble-Enhance ishlamadi — VAD audio")
                    enhanced_chunks = chunks
                    stats["enhance_backend"] = "skipped_error"
            else:
                enhanced_chunks = chunks
                stats["enhance_backend"] = "disabled"
            stats["enhance_sec"] = round(time.perf_counter() - t_enh, 3)

            if not enhanced_chunks:
                logger.warning("Bo‘sh audio — transkripsiya yo‘q (%s)", source_name)
                return PipelineResult(
                    text="",
                    language=language,
                    timestamp_map=tmap,
                    stats=stats,
                )
            asr_chunks = [
                np.asarray(c, dtype=np.float32).reshape(-1) for c in enhanced_chunks
            ]

        # ASR input: SSB bandwidth extend O‘CHIRILGAN (sun'iy sibilant/hallucination)
        # DOC_SSB_BANDWIDTH_EXTEND=1 faqat playback uchun — STT ga bermaymiz
        whisper_chunks = asr_chunks
        stats["ssb_bandwidth_extend"] = False
        stats["ssb_extend_skipped"] = True
        if SSB_BANDWIDTH_EXTEND:
            logger.info(
                "SSB bandwidth extend ASR inputdan o‘chirilgan "
                "(DOC_SSB_BANDWIDTH_EXTEND e’tiborsiz — faqat playback)"
            )

        t_asr = time.perf_counter()
        if len(whisper_chunks) > 1:
            whisper_result = self.whisper.transcribe_chunks(
                whisper_chunks,
                sample_rate=AUDIO_SAMPLE_RATE,
                language=language,
                gap_ms=VAD_GAP_MS,
                timestamp_map=tmap,
            )
        elif whisper_chunks:
            whisper_result = self.whisper.transcribe(
                whisper_chunks[0],
                sample_rate=AUDIO_SAMPLE_RATE,
                language=language,
                timestamp_map=tmap,
                vad_filter=False,
            )
        else:
            whisper_result = WhisperResult(
                text="",
                language=whisper_code(language),
                device=self.whisper._device,
                model_dir=str(self.whisper.model_dir),
            )
        stats["whisper_sec"] = round(time.perf_counter() - t_asr, 3)
        stats["device_enhance"] = self.enhancer.device
        stats["device_whisper"] = self.whisper._device
        stats["whisper_language"] = whisper_result.language
        stats["nllb_lang"] = whisper_result.nllb_lang
        stats["whisper_low_confidence"] = bool(whisper_result.low_confidence)
        stats["whisper_warning"] = whisper_result.warning or ""
        if whisper_result.language_probs:
            stats["language_probs"] = whisper_result.language_probs

        # --- CTC + Gemma ensemble ---
        final_text, mms_result, ensemble_meta = self._ensemble_decode(
            asr_chunks,
            whisper_result=whisper_result,
            language=language,
        )
        stats.update(ensemble_meta)
        stats["pipeline_sec"] = round(time.perf_counter() - t_pipeline, 3)

        logger.info(
            "AudioAsrPipeline tayyor (%s): skip=%s backend=%s '%s…' (%s belgi)",
            source_name,
            skip,
            stats.get("backend_used"),
            (final_text or "")[:80],
            len(final_text or ""),
        )
        return PipelineResult(
            text=final_text,
            language=whisper_result.language or language,
            whisper=whisper_result,
            mms=mms_result,
            timestamp_map=tmap,
            stats=stats,
        )

    def _ensemble_decode(
        self,
        chunks: list[np.ndarray],
        *,
        whisper_result: WhisperResult,
        language: str | None,
    ) -> tuple[str, MmsAsrResult | None, dict[str, Any]]:
        """
        tg / low-confidence → MMS CTC; keyin Gemma auditor.
        """
        meta: dict[str, Any] = {
            "backend_used": "faster-whisper",
            "ctc_used": False,
            "gemma_used": False,
        }
        lang = whisper_code(language) or whisper_result.language or "tg"
        lang = (lang or "tg").split("-", 1)[0].lower()
        wh_text = (whisper_result.text or "").strip()
        need_ctc = bool(STUDIO_CTC_FALLBACK) and (
            lang in _CA_RADIO_LANGS
            or whisper_result.low_confidence
            or not wh_text
        )

        mms_result: MmsAsrResult | None = None
        ctc_text = ""
        if need_ctc and mms_model_ready():
            t_ctc = time.perf_counter()
            try:
                if len(chunks) > 1:
                    mms_result = self.mms.transcribe_chunks(
                        chunks,
                        sample_rate=AUDIO_SAMPLE_RATE,
                        language=lang,
                        gap_ms=VAD_GAP_MS,
                    )
                elif chunks:
                    mms_result = self.mms.transcribe(
                        chunks[0],
                        sample_rate=AUDIO_SAMPLE_RATE,
                        language=lang,
                    )
                ctc_text = (mms_result.text if mms_result else "") or ""
                meta["ctc_used"] = bool(ctc_text or mms_result)
                meta["ctc_backend"] = mms_result.backend if mms_result else ""
                meta["ctc_adapter"] = mms_result.adapter if mms_result else ""
                meta["mms_sec"] = round(time.perf_counter() - t_ctc, 3)
                logger.info(
                    "CTC ASR: backend=%s adapter=%s text=%r",
                    meta.get("ctc_backend"),
                    meta.get("ctc_adapter"),
                    ctc_text[:80],
                )
            except Exception as exc:
                logger.warning("CTC ASR ishlamadi: %s", exc)
                meta["ctc_error"] = str(exc)[:300]
                meta["mms_sec"] = round(time.perf_counter() - t_ctc, 3)
        elif need_ctc:
            meta["ctc_skipped"] = "mms_weights_missing"

        # Final text: CTC muvaffaqiyatli bo‘lsa — birinchi tanlov (non-hallucinating)
        if ctc_text and (whisper_result.low_confidence or not wh_text):
            final = ctc_text
            meta["backend_used"] = f"mms-ctc/{mms_result.backend}" if mms_result else "mms-ctc"
            meta["whisper_salvage"] = wh_text[:120] if wh_text else ""
        elif ctc_text and wh_text and lang == "tg":
            final = ctc_text  # CTC prior; Gemma keyin merge qilishi mumkin
            meta["backend_used"] = "faster-whisper+mms"
        elif wh_text:
            final = wh_text
            meta["backend_used"] = "faster-whisper"
        else:
            final = ""

        use_gemma = bool(STUDIO_GEMMA_AUDITOR) and lang == "tg" and (ctc_text or wh_text)
        if use_gemma and (whisper_result.low_confidence or ctc_text):
            t_g = time.perf_counter()
            try:
                from backend.services.radio_gemma_auditor import audit_tajik_radio_transcript

                audited = audit_tajik_radio_transcript(
                    ctc_text=ctc_text,
                    whisper_text=wh_text,
                )
                if audited:
                    final = audited
                    meta["gemma_used"] = True
                    meta["backend_used"] = (
                        f"{meta['backend_used']}+gemma"
                        if meta.get("backend_used")
                        else "gemma"
                    )
            except Exception as exc:
                logger.warning("Gemma auditor skip: %s", exc)
                meta["gemma_error"] = str(exc)[:300]
            meta["gemma_sec"] = round(time.perf_counter() - t_g, 3)

        if not final and ctc_text:
            final = ctc_text
            meta["backend_used"] = f"mms-ctc/{mms_result.backend}" if mms_result else "mms-ctc"
        if not final and wh_text:
            # CTC yiqilgan bo‘lsa — salvaged Whisper hipotezasini saqlash
            final = wh_text
            meta["backend_used"] = "faster-whisper-salvage"

        # Preserve whisper warning when still empty after ensemble
        if not final and whisper_result.low_confidence:
            meta["warning"] = whisper_result.warning or (
                "Past ishonch: Whisper radio nutqni taniolmadi; CTC og‘irliklari yo‘q."
            )

        return final, mms_result, meta

    def transcribe(self, path: str | Path, language: str | None = None) -> str:
        """Pipeline matnini qaytaradi (pipeline.py uchun oddiy API)."""
        return self.process_file(path, language=language).text

    def _load_16k_mono(self, path: Path) -> tuple[np.ndarray, int]:
        """Video/audio → 16 kHz mono float32 (mavjud ASR yordamchilaridan)."""
        from backend.services.asr_service import asr_service

        work = path
        tmp: Path | None = None
        try:
            from backend.config import VIDEO_EXTENSIONS

            if path.suffix.lower() in VIDEO_EXTENSIONS:
                tmp = asr_service._to_wav_16k(path)
                work = tmp
            waveform, sr = asr_service._load_audio(work)
            audio = np.asarray(waveform, dtype=np.float32).reshape(-1)
            if int(sr) != AUDIO_SAMPLE_RATE:
                from backend.services.resemble_enhance_service import _resample_mono

                audio = _resample_mono(audio, int(sr), AUDIO_SAMPLE_RATE)
                sr = AUDIO_SAMPLE_RATE
            return audio, int(sr)
        finally:
            if tmp is not None:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass


audio_asr_pipeline = AudioAsrPipeline()
