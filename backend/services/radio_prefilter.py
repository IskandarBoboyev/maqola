"""
HF/SSB radio pre-filter — denoise oldidan bandpass + Whisper uchun bandwidth extend.

2nd-order Butterworth 120–3800 Hz: tojik frikativlar va vocal fundamental saqlanadi.
SSB cliff (~3.2–3.4 kHz) Whisper 80/128-mel yuqori binlarini log-zero qiladi —
shuning uchun Whisper oldidan yumshoq harmonic excitation + past pink dither
(3.4–7.6 kHz) qo‘llanadi.
"""

from __future__ import annotations

import logging

import numpy as np

from backend.config import (
    RADIO_BANDPASS_HIGH_HZ,
    RADIO_BANDPASS_LOW_HZ,
    RADIO_BANDPASS_ORDER,
    SSB_BANDWIDTH_EXTEND,
)

logger = logging.getLogger(__name__)


def butterworth_bandpass(
    audio: np.ndarray,
    sample_rate: int,
    *,
    low_hz: float | None = None,
    high_hz: float | None = None,
    order: int | None = None,
) -> np.ndarray:
    """Mono float → bandpass (sosfilt)."""
    from scipy.signal import butter, sosfilt

    mono = np.asarray(audio, dtype=np.float32).reshape(-1)
    if mono.size == 0:
        return mono

    sr = int(sample_rate)
    nyq = 0.5 * sr
    lo = float(low_hz if low_hz is not None else RADIO_BANDPASS_LOW_HZ)
    hi = float(high_hz if high_hz is not None else RADIO_BANDPASS_HIGH_HZ)
    ord_n = int(order if order is not None else RADIO_BANDPASS_ORDER)
    lo = max(10.0, min(lo, nyq * 0.45))
    hi = max(lo + 20.0, min(hi, nyq * 0.98))
    wn = [lo / nyq, hi / nyq]
    sos = butter(ord_n, wn, btype="bandpass", output="sos")
    filtered = sosfilt(sos, mono.astype(np.float64)).astype(np.float32)
    logger.info(
        "Radio bandpass: order=%s %.0f–%.0f Hz @ %s Hz (%.2fs)",
        ord_n,
        lo,
        hi,
        sr,
        mono.size / float(sr),
    )
    return filtered


def _pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """Oddiy Voss-McCartney uslubidagi taxminiy pink noise."""
    white = rng.standard_normal(n).astype(np.float64)
    # 1/f via cumulative running average of octaves
    out = np.zeros(n, dtype=np.float64)
    for stride in (1, 2, 4, 8, 16, 32):
        for i in range(0, n, stride):
            end = min(n, i + stride)
            out[i:end] += white[i]
    std = float(np.std(out) + 1e-12)
    return (out / std).astype(np.float32)


def extend_ssb_bandwidth(
    audio: np.ndarray,
    sample_rate: int,
    *,
    cliff_hz: float = 3400.0,
    top_hz: float = 7600.0,
    dither_dbfs: float = -45.0,
    harmonic_gain: float = 0.12,
) -> np.ndarray:
    """
    SSB cliff dan keyin yuqori mel-binlarni to‘ldirish.

    - Soft tanh saturation → odd harmonics (yumshoq excitation)
    - -45 dBFS pink dither, faqat cliff_hz…top_hz oralig‘ida
    Brickwall yuqori kesish yo‘q — Whisper mel normalizatsiyasi log-zero
    singularityga tushmasin.
    """
    from scipy.signal import butter, sosfilt

    mono = np.asarray(audio, dtype=np.float32).reshape(-1)
    if mono.size == 0:
        return mono
    sr = int(sample_rate)
    nyq = 0.5 * sr
    if sr < 12_000 or cliff_hz >= nyq * 0.95:
        return mono

    peak = float(np.max(np.abs(mono)) + 1e-9)
    norm = mono / peak

    # Soft harmonic excitation (keeps speech envelope, adds odd harmonics)
    excited = np.tanh(norm * 1.8).astype(np.float32)
    blend = (norm * (1.0 - harmonic_gain) + excited * harmonic_gain).astype(np.float32)

    # High-shelf band: pink dither only above cliff
    hi = min(float(top_hz), nyq * 0.98)
    lo = min(float(cliff_hz), hi - 50.0)
    lo = max(100.0, lo)
    sos = butter(2, [lo / nyq, hi / nyq], btype="bandpass", output="sos")
    rng = np.random.default_rng(0x5A11)  # deterministic — reproducible STT
    pink = _pink_noise(blend.size, rng)
    band = sosfilt(sos, pink.astype(np.float64)).astype(np.float32)
    amp = float(10.0 ** (dither_dbfs / 20.0))
    filled = blend + band * amp

    # Restore original peak scale
    out_peak = float(np.max(np.abs(filled)) + 1e-9)
    out = (filled * (peak / out_peak)).astype(np.float32)
    logger.info(
        "SSB bandwidth extend: cliff=%.0f top=%.0f dither=%.1f dBFS harm=%.2f (%.2fs)",
        lo,
        hi,
        dither_dbfs,
        harmonic_gain,
        mono.size / float(sr),
    )
    return out


def prepare_whisper_audio(
    audio: np.ndarray,
    sample_rate: int,
    *,
    extend: bool | None = None,
) -> np.ndarray:
    """Bandpass-dan keyin Whisper uchun ixtiyoriy SSB bandwidth extend."""
    mono = np.asarray(audio, dtype=np.float32).reshape(-1)
    do_ext = SSB_BANDWIDTH_EXTEND if extend is None else bool(extend)
    if do_ext:
        return extend_ssb_bandwidth(mono, sample_rate)
    return mono
