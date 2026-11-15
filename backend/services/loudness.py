"""
Peak + LUFS normalizatsiya (air-gapped, tashqi paket shart emas).

ITU-R BS.1770-4 ga yaqin K-weighting + integrated loudness.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


def _k_weight_sos(sample_rate: int) -> np.ndarray:
    """BS.1770 K-weighting (pre-filter + RLB) — scipy SOS."""
    from scipy.signal import bilinear, tf2sos

    sr = float(sample_rate)
    # Stage 1: high shelf ≈ +4 dB above ~1500 Hz
    f0 = 1681.974450955533
    G = 3.999843853973347
    Q = 0.7071752369554196
    K = np.tan(np.pi * f0 / sr)
    Vh = 10 ** (G / 20.0)
    Vb = Vh**0.4996667741545416
    a0 = 1.0 + K / Q + K * K
    b0 = (Vh + Vb * K / Q + K * K) / a0
    b1 = 2.0 * (K * K - Vh) / a0
    b2 = (Vh - Vb * K / Q + K * K) / a0
    a1 = 2.0 * (K * K - 1.0) / a0
    a2 = (1.0 - K / Q + K * K) / a0
    sos1 = tf2sos([b0, b1, b2], [1.0, a1, a2])

    # Stage 2: high-pass ≈ 38 Hz
    f1 = 38.13547087602444
    Q1 = 0.5003270373238773
    K1 = np.tan(np.pi * f1 / sr)
    a0_2 = 1.0 + K1 / Q1 + K1 * K1
    b0_2 = 1.0 / a0_2
    b1_2 = -2.0 / a0_2
    b2_2 = 1.0 / a0_2
    a1_2 = 2.0 * (K1 * K1 - 1.0) / a0_2
    a2_2 = (1.0 - K1 / Q1 + K1 * K1) / a0_2
    sos2 = tf2sos([b0_2, b1_2, b2_2], [1.0, a1_2, a2_2])
    return np.vstack([sos1, sos2])


def measure_lufs(audio: np.ndarray, sample_rate: int) -> float:
    """Integrated LUFS (mono). Juda qisqa / sukut uchun -70."""
    from scipy.signal import sosfilt

    mono = np.asarray(audio, dtype=np.float64).reshape(-1)
    if mono.size < max(16, int(sample_rate * 0.05)):
        return -70.0
    sos = _k_weight_sos(int(sample_rate))
    weighted = sosfilt(sos, mono)
    # 400 ms blocks, 75% overlap (BS.1770)
    block = max(1, int(0.4 * sample_rate))
    hop = max(1, int(0.1 * sample_rate))
    powers: list[float] = []
    for i in range(0, mono.size - block + 1, hop):
        chunk = weighted[i : i + block]
        powers.append(float(np.mean(chunk * chunk)))
    if not powers:
        ms = float(np.mean(weighted * weighted))
        return -70.0 if ms < 1e-12 else float(-0.691 + 10.0 * np.log10(ms))

    abs_thresh = 10 ** ((-70.0 + 0.691) / 10.0)
    gated = [p for p in powers if p > abs_thresh]
    if not gated:
        return -70.0
    mean1 = float(np.mean(gated))
    rel = mean1 * (10 ** (-10.0 / 10.0))
    gated2 = [p for p in gated if p > rel]
    if not gated2:
        gated2 = gated
    mean2 = float(np.mean(gated2))
    if mean2 < 1e-12:
        return -70.0
    return float(-0.691 + 10.0 * np.log10(mean2))


def peak_ceiling(audio: np.ndarray, peak_dbfs: float = -1.0) -> tuple[np.ndarray, float]:
    """Peak −1 dBFS dan oshsa — pasaytiradi (ceiling). Past audio ni kuchaytirmaydi."""
    mono = np.asarray(audio, dtype=np.float32).reshape(-1)
    if mono.size == 0:
        return mono, 0.0
    peak = float(np.max(np.abs(mono)))
    if peak < 1e-12:
        return mono, 0.0
    target = float(10.0 ** (peak_dbfs / 20.0))
    if peak <= target:
        return mono, 0.0
    scale = target / peak
    return (mono * scale).astype(np.float32), float(20.0 * np.log10(scale))


def normalize_loudness(
    audio: np.ndarray,
    sample_rate: int,
    *,
    target_lufs: float = -16.0,
    peak_dbfs: float = -1.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    1) Integrated LUFS → target (−16)
    2) Peak ceiling (−1 dBFS) — faqat kerak bo‘lsa

    Returns: (normalized float32 mono, stats)
    """
    mono = np.asarray(audio, dtype=np.float32).reshape(-1)
    if mono.size == 0:
        return mono, {"lufs_in": None, "lufs_out": None, "gain_db": 0.0, "peak_dbfs": None}

    lufs_in = measure_lufs(mono, sample_rate)
    if lufs_in <= -70.0:
        out, ceil_db = peak_ceiling(mono, peak_dbfs=peak_dbfs)
        peak = float(np.max(np.abs(out))) if out.size else 0.0
        return out, {
            "lufs_in": round(lufs_in, 2),
            "lufs_out": round(measure_lufs(out, sample_rate), 2),
            "gain_db": 0.0,
            "peak_ceiling_db": round(ceil_db, 2),
            "peak_dbfs": round(float(20.0 * np.log10(max(peak, 1e-12))), 2),
            "note": "too_quiet",
        }

    gain_db = float(target_lufs - lufs_in)
    # Haddan tashqari kuchaytirishni cheklash (sukutli radio)
    gain_db = float(np.clip(gain_db, -24.0, 24.0))
    gain = float(10.0 ** (gain_db / 20.0))
    gained = (mono * gain).astype(np.float32)
    out, ceil_db = peak_ceiling(gained, peak_dbfs=peak_dbfs)
    lufs_out = measure_lufs(out, sample_rate)
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    stats = {
        "lufs_in": round(lufs_in, 2),
        "lufs_out": round(lufs_out, 2),
        "gain_db": round(gain_db, 2),
        "peak_ceiling_db": round(ceil_db, 2),
        "peak_dbfs": round(float(20.0 * np.log10(max(peak, 1e-12))), 2),
        "target_lufs": target_lufs,
        "target_peak_dbfs": peak_dbfs,
    }
    logger.info(
        "Loudness: %.1f LUFS → %.1f LUFS (gain %+.1f dB, peak ceiling %.1f dB, peak %.1f dBFS)",
        lufs_in,
        lufs_out,
        gain_db,
        ceil_db,
        stats["peak_dbfs"],
    )
    return out, stats
