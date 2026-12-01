#!/usr/bin/env python3
"""
Acoustic, ASR and statistical metrics for radio/channel speech enhancement.

Publication-grade formulations (IEEE/Elsevier): SNR, SI-SDR, PESQ, STOI,
WER/CER, hallucination rate, multi-criteria score Sm, paired bootstrap + Holm.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Sequence

import numpy as np

EPS = 1e-8
DEFAULT_SM_WEIGHTS = (0.40, 0.25, 0.20, 0.15)  # WER, Halluc, SI-SDR, RTF


# ---------------------------------------------------------------------------
# DSP building blocks
# ---------------------------------------------------------------------------

def apply_butterworth_bandpass(
    wav: np.ndarray,
    sr: int = 16_000,
    lowcut: float = 300.0,
    highcut: float = 3400.0,
    order: int = 5,
) -> np.ndarray:
    """5th-order zero-phase Butterworth bandpass (sosfiltfilt)."""
    from scipy.signal import butter, sosfiltfilt

    x = np.asarray(wav, dtype=np.float64).reshape(-1)
    if x.size == 0:
        return x.astype(np.float32)
    nyq = 0.5 * float(sr)
    lo = max(20.0, min(float(lowcut), nyq * 0.45))
    hi = max(lo + 50.0, min(float(highcut), nyq * 0.98))
    sos = butter(int(order), [lo / nyq, hi / nyq], btype="bandpass", output="sos")
    y = sosfiltfilt(sos, x)
    return np.asarray(y, dtype=np.float32)


def stitch_micro_dropouts(
    wav: np.ndarray,
    sr: int = 16_000,
    min_gap_ms: float = 50.0,
    max_gap_ms: float = 350.0,
    crossfade_ms: float = 15.0,
) -> np.ndarray:
    """Detect near-zero packet dropouts and Hann-crossfade interpolate."""
    x = np.asarray(wav, dtype=np.float32).reshape(-1).copy()
    if x.size == 0:
        return x
    energy = x * x
    thr = float(np.percentile(energy, 5) + 1e-12) * 0.05
    silent = energy <= thr
    min_g = max(1, int(min_gap_ms * sr / 1000.0))
    max_g = max(min_g, int(max_gap_ms * sr / 1000.0))
    fade = max(1, int(crossfade_ms * sr / 1000.0))

    i = 0
    n = x.size
    while i < n:
        if not silent[i]:
            i += 1
            continue
        j = i
        while j < n and silent[j]:
            j += 1
        gap = j - i
        if min_g <= gap <= max_g:
            left = x[max(0, i - fade) : i]
            right = x[j : min(n, j + fade)]
            if left.size and right.size:
                L = min(gap, fade, left.size, right.size)
                win = np.hanning(2 * L).astype(np.float32)
                w1, w2 = win[:L], win[L:]
                # linear interp fill + edge crossfade
                t = np.linspace(0.0, 1.0, gap, dtype=np.float32)
                fill = (1.0 - t) * float(left[-1]) + t * float(right[0])
                x[i:j] = fill
                a0, a1 = i, i + L
                b0, b1 = j - L, j
                if a1 > a0 and left.size >= L:
                    x[a0:a1] = w1 * left[-L:] + w2 * x[a0:a1]
                if b1 > b0 and right.size >= L:
                    x[b0:b1] = w1 * x[b0:b1] + w2 * right[:L]
        i = j
    return x


def detect_silence(wav: np.ndarray, sr: int = 16_000, energy_thresh_db: float = -45.0) -> np.ndarray:
    """Frame-wise energy gate → boolean speech mask (True = speech)."""
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    frame = max(1, int(0.025 * sr))
    hop = max(1, int(0.010 * sr))
    if x.size < frame:
        return np.ones(1, dtype=bool)
    n = 1 + (x.size - frame) // hop
    mask = np.zeros(n, dtype=bool)
    thr = 10.0 ** (energy_thresh_db / 10.0)
    for i in range(n):
        seg = x[i * hop : i * hop + frame]
        mask[i] = float(np.mean(seg * seg)) >= thr
    return mask


def contains_speech_silero(
    wav: np.ndarray,
    sr: int = 16_000,
    silero_prob_thresh: float = 0.60,
) -> bool:
    """Silero VAD if available; else energy-mask majority vote."""
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return False
    try:
        from backend.services.vad_cascade import vad_cascade

        vad_cascade.ensure_loaded()
        segs = vad_cascade.analyze(x)
        if segs:
            speech = sum(s.duration_sec for s in segs)
            return (speech / max(1e-6, x.size / float(sr))) >= 0.05
    except Exception:
        pass
    mask = detect_silence(x, sr=sr, energy_thresh_db=-45.0)
    return float(np.mean(mask)) >= float(silero_prob_thresh) * 0.5


def cascade_vad_filter(
    wav: np.ndarray,
    sr: int = 16_000,
    energy_thresh_db: float = -45.0,
    silero_prob_thresh: float = 0.60,
) -> np.ndarray:
    """Two-stage Cascade VAD: energy gate → Silero speech keep."""
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return x
    mask = detect_silence(x, sr=sr, energy_thresh_db=energy_thresh_db)
    frame = max(1, int(0.025 * sr))
    hop = max(1, int(0.010 * sr))
    keep = np.zeros_like(x, dtype=bool)
    for i, m in enumerate(mask):
        if not m:
            continue
        a = i * hop
        b = min(x.size, a + frame)
        keep[a:b] = True
    # Silero soft veto on near-empty
    if not contains_speech_silero(x, sr=sr, silero_prob_thresh=silero_prob_thresh):
        # keep energy islands anyway if any
        if not np.any(keep):
            return x
    if not np.any(keep):
        return x
    # pad islands
    pad = int(0.05 * sr)
    out_chunks: list[np.ndarray] = []
    i = 0
    n = x.size
    while i < n:
        if not keep[i]:
            i += 1
            continue
        j = i
        while j < n and keep[j]:
            j += 1
        a = max(0, i - pad)
        b = min(n, j + pad)
        chunk = x[a:b]
        # edge fade
        f = min(pad, chunk.size // 4)
        if f > 1:
            w = np.hanning(2 * f).astype(np.float32)
            chunk = chunk.copy()
            chunk[:f] *= w[:f]
            chunk[-f:] *= w[-f:]
        out_chunks.append(chunk)
        i = j
    if not out_chunks:
        return x
    return np.concatenate(out_chunks).astype(np.float32)


# ---------------------------------------------------------------------------
# Intrusive acoustic metrics
# ---------------------------------------------------------------------------

def _match_length(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = min(a.size, b.size)
    return a[:n].astype(np.float64), b[:n].astype(np.float64)


def snr_db(s: np.ndarray, s_hat: np.ndarray) -> float:
    """SNR_dB = 10 log10( sum s^2 / sum (s - s_hat)^2 )."""
    s, sh = _match_length(np.asarray(s).reshape(-1), np.asarray(s_hat).reshape(-1))
    num = float(np.sum(s * s))
    den = float(np.sum((s - sh) ** 2)) + EPS
    return float(10.0 * math.log10((num + EPS) / den))


def si_sdr_db(s: np.ndarray, s_hat: np.ndarray) -> float:
    """Scale-invariant SDR (dB)."""
    s, sh = _match_length(np.asarray(s).reshape(-1), np.asarray(s_hat).reshape(-1))
    alpha = float(np.dot(sh, s) / (np.dot(s, s) + EPS))
    s_target = alpha * s
    e_noise = sh - s_target
    return float(10.0 * math.log10((np.dot(s_target, s_target) + EPS) / (np.dot(e_noise, e_noise) + EPS)))


def pesq_wb(s: np.ndarray, s_hat: np.ndarray, sr: int = 16_000) -> float:
    """Wideband PESQ; spectral proxy fallback if C-extension unavailable."""
    s, sh = _match_length(np.asarray(s, dtype=np.float32).reshape(-1), np.asarray(s_hat, dtype=np.float32).reshape(-1))
    if s.size < sr // 2:
        return float("nan")
    try:
        from pesq import pesq as _pesq

        return float(_pesq(int(sr), s.astype(np.float32), sh.astype(np.float32), "wb"))
    except Exception:
        return _pesq_spectral_proxy(s, sh, sr)


def _pesq_spectral_proxy(s: np.ndarray, sh: np.ndarray, sr: int) -> float:
    """Log-spectral distance mapped roughly into PESQ-like [1, 4.5] range."""
    n = 2 ** int(math.floor(math.log2(min(s.size, 8192))))
    if n < 256:
        return 1.5
    S = np.abs(np.fft.rfft(s[:n] * np.hanning(n)))
    H = np.abs(np.fft.rfft(sh[:n] * np.hanning(n)))
    lsd = float(np.mean((np.log10(S + EPS) - np.log10(H + EPS)) ** 2))
    # map LSD→PESQ-ish
    score = 4.5 - 1.8 * math.sqrt(lsd)
    return float(max(1.0, min(4.5, score)))


def stoi_score(s: np.ndarray, s_hat: np.ndarray, sr: int = 16_000) -> float:
    """STOI intelligibility; correlation proxy fallback."""
    s, sh = _match_length(np.asarray(s, dtype=np.float64).reshape(-1), np.asarray(s_hat, dtype=np.float64).reshape(-1))
    if s.size < sr // 2:
        return float("nan")
    try:
        from pystoi import stoi as _stoi

        return float(_stoi(s, sh, int(sr), extended=False))
    except Exception:
        # band correlation proxy
        s = s - s.mean()
        sh = sh - sh.mean()
        denom = math.sqrt(float(np.dot(s, s) * np.dot(sh, sh))) + EPS
        return float(max(0.0, min(1.0, np.dot(s, sh) / denom)))


# ---------------------------------------------------------------------------
# ASR / hallucination metrics
# ---------------------------------------------------------------------------

_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
_SPACE_RE = re.compile(r"\s+")
_HOMO = str.maketrans(
    {
        "ә": "а",
        "ғ": "г",
        "қ": "к",
        "ң": "н",
        "ө": "о",
        "ұ": "у",
        "ү": "у",
        "һ": "х",
        "ӣ": "и",
        "ӯ": "у",
        "ҳ": "х",
        "ҷ": "ч",
        "ў": "у",
        "ʻ": "",
        "ʼ": "",
        "’": "",
        "'": "",
    }
)


def normalize_text(text: str) -> str:
    t = (text or "").lower().translate(_HOMO)
    t = _PUNCT_RE.sub(" ", t)
    t = _SPACE_RE.sub(" ", t).strip()
    return t


def _levenshtein(a: Sequence[str], b: Sequence[str]) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            ins = cur[j - 1] + 1
            delete = prev[j] + 1
            sub = prev[j - 1] + (ca != cb)
            cur.append(min(ins, delete, sub))
        prev = cur
    return prev[-1]


def wer_cer(ref: str, hyp: str) -> tuple[float, float]:
    """WER (%) and CER (%) after normalization."""
    r = normalize_text(ref)
    h = normalize_text(hyp)
    try:
        import jiwer

        w = float(jiwer.wer(r or " ", h or " ")) * 100.0
        c = float(jiwer.cer(r or " ", h or " ")) * 100.0
        return w, c
    except Exception:
        rw, hw = (r.split() or [""]), (h.split() or [""])
        w = 100.0 * _levenshtein(rw, hw) / max(1, len(rw))
        rc, hc = list(r.replace(" ", "")), list(h.replace(" ", ""))
        c = 100.0 * _levenshtein(rc or [""], hc or [""]) / max(1, len(rc) or 1)
        return float(w), float(c)


def halluc_rate(
    hyp: str,
    ref: str | None = None,
    *,
    compression_ratio_thr: float = 1.8,
    insertion_burst_thr: float = 1.4,
) -> float:
    """
    Return 100 if utterance looks hallucinated else 0 (per-utt indicator).
    Batch mean → halluc_rate (%).
    """
    h = normalize_text(hyp)
    if not h:
        return 0.0
    words = h.split()
    # n-gram looping n=1..4 repeated ≥3 consecutive
    for n in (1, 2, 3, 4):
        if len(words) < n * 3:
            continue
        for i in range(len(words) - n * 3 + 1):
            gram = tuple(words[i : i + n])
            if (
                tuple(words[i + n : i + 2 * n]) == gram
                and tuple(words[i + 2 * n : i + 3 * n]) == gram
            ):
                return 100.0
    # compression ratio proxy: chars / unique-char-run
    compact = re.sub(r"(.)\1{2,}", r"\1", h.replace(" ", ""))
    if len(h.replace(" ", "")) > 0:
        cr = len(h.replace(" ", "")) / max(1, len(compact))
        if cr > compression_ratio_thr:
            return 100.0
    if ref is not None:
        r = normalize_text(ref)
        if r and len(h) > insertion_burst_thr * max(1, len(r)):
            return 100.0
    return 0.0


def minmax_norm(values: Sequence[float], higher_better: bool = True) -> list[float]:
    arr = np.asarray(values, dtype=np.float64)
    lo, hi = float(np.nanmin(arr)), float(np.nanmax(arr))
    if not math.isfinite(lo) or not math.isfinite(hi) or abs(hi - lo) < 1e-12:
        return [0.5 for _ in arr]
    z = (arr - lo) / (hi - lo)
    if not higher_better:
        z = 1.0 - z
    return [float(v) if math.isfinite(v) else 0.5 for v in z]


def selection_score_sm(
    wer_pct: float,
    halluc_pct: float,
    si_sdr: float,
    rtf: float,
    *,
    wer_pool: Sequence[float] | None = None,
    halluc_pool: Sequence[float] | None = None,
    si_pool: Sequence[float] | None = None,
    rtf_pool: Sequence[float] | None = None,
    weights: tuple[float, float, float, float] = DEFAULT_SM_WEIGHTS,
) -> float:
    """
    Sm = w1(1 - WER~) + w2(1 - Halluc~) + w3 SI-SDR~ + w4(1 - RTF~)
    tilde = min-max within provided pools (or self singleton → 0.5).
    """
    w1, w2, w3, w4 = weights
    wp = list(wer_pool or [wer_pct])
    hp = list(halluc_pool or [halluc_pct])
    sp = list(si_pool or [si_sdr])
    rp = list(rtf_pool or [rtf])

    def _one(val: float, pool: list[float], higher_better: bool) -> float:
        norms = minmax_norm(pool, higher_better=higher_better)
        # find matching index (last occurrence)
        idx = len(pool) - 1 - pool[::-1].index(val) if val in pool else -1
        return norms[idx] if idx >= 0 else 0.5

    # For WER/Halluc/RTF lower is better → use higher_better=False so tilde high when metric low
    wer_t = _one(wer_pct, wp, higher_better=False)
    hal_t = _one(halluc_pct, hp, higher_better=False)
    si_t = _one(si_sdr, sp, higher_better=True)
    rtf_t = _one(rtf, rp, higher_better=False)
    return float(w1 * wer_t + w2 * hal_t + w3 * si_t + w4 * rtf_t)


# ---------------------------------------------------------------------------
# Bootstrap + Holm-Bonferroni
# ---------------------------------------------------------------------------

@dataclass
class BootstrapResult:
    delta_mean: float
    ci_low: float
    ci_high: float
    p_raw: float


def paired_bootstrap_ci(
    a: Sequence[float],
    b: Sequence[float],
    *,
    B: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> BootstrapResult:
    """Paired bootstrap for mean(a-b); two-sided p against H0: delta=0."""
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    n = min(x.size, y.size)
    x, y = x[:n], y[:n]
    d = x - y
    rng = np.random.default_rng(seed)
    if n == 0:
        return BootstrapResult(0.0, 0.0, 0.0, 1.0)
    boots = np.empty(B, dtype=np.float64)
    for i in range(B):
        idx = rng.integers(0, n, size=n)
        boots[i] = float(np.mean(d[idx]))
    lo = float(np.quantile(boots, alpha / 2))
    hi = float(np.quantile(boots, 1 - alpha / 2))
    # two-sided p: proportion of bootstrap means on opposite side of 0 including both
    mean_d = float(np.mean(d))
    p = float(2.0 * min(np.mean(boots >= 0.0), np.mean(boots <= 0.0)))
    p = min(1.0, max(0.0, p))
    return BootstrapResult(mean_d, lo, hi, p)


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values."""
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    adj = np.zeros(m, dtype=np.float64)
    prev = 0.0
    for rank, idx in enumerate(order):
        factor = m - rank
        val = min(1.0, float(p_values[idx]) * factor)
        val = max(val, prev)
        adj[idx] = val
        prev = val
    return [float(v) for v in adj]


def paired_bootstrap_holm(
    comparisons: list[dict[str, Any]],
    *,
    B: int = 1000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """
    comparisons: each dict has keys
      comparison_pair, language, snr_tier, metric, values_a, values_b
    Returns rows with delta, CI95, p_raw, p_holm, significant_at_005.
    """
    raw_rows: list[dict[str, Any]] = []
    p_list: list[float] = []
    for c in comparisons:
        br = paired_bootstrap_ci(c["values_a"], c["values_b"], B=B, seed=seed)
        row = {
            "comparison_pair": c.get("comparison_pair", ""),
            "language": c.get("language", ""),
            "snr_tier": c.get("snr_tier", ""),
            "metric": c.get("metric", ""),
            "delta": br.delta_mean,
            "ci_95_low": br.ci_low,
            "ci_95_high": br.ci_high,
            "p_raw": br.p_raw,
        }
        raw_rows.append(row)
        p_list.append(br.p_raw)
    adj = holm_bonferroni(p_list)
    out = []
    for row, p_h in zip(raw_rows, adj):
        row = dict(row)
        row["p_holm"] = p_h
        row["significant_at_005"] = bool(p_h < 0.05)
        out.append(row)
    return out


def radio_channel_degrade(
    clean: np.ndarray,
    sr: int,
    snr_db_target: float,
    *,
    seed: int = 42,
    dropouts: bool = False,
) -> np.ndarray:
    """
    Composite radio degradation: AWGN + 5% burst impulse + optional RF dropouts
    + 300–3400 Hz passband coloration.
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(clean, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return x
    # passband coloration first
    colored = apply_butterworth_bandpass(x, sr=sr, lowcut=300.0, highcut=3400.0, order=5)
    sig_pow = float(np.mean(colored**2) + EPS)
    noise_pow = sig_pow / (10.0 ** (snr_db_target / 10.0))
    awgn = rng.normal(0.0, math.sqrt(noise_pow), size=colored.size).astype(np.float32)
    y = colored + awgn
    # 5% burst impulse noise
    n_imp = max(1, int(0.05 * y.size / max(1, int(0.01 * sr))))
    for _ in range(n_imp):
        pos = int(rng.integers(0, max(1, y.size - int(0.005 * sr))))
        width = int(rng.integers(max(1, int(0.001 * sr)), max(2, int(0.008 * sr))))
        amp = float(rng.uniform(2.0, 6.0) * math.sqrt(sig_pow))
        y[pos : pos + width] += amp * rng.choice([-1.0, 1.0])
    if dropouts:
        # 80–250 ms packet drops
        n_drop = max(1, y.size // (sr * 2))
        for k in range(n_drop):
            dur = int(rng.integers(int(0.08 * sr), int(0.25 * sr)))
            pos = int(rng.integers(0, max(1, y.size - dur)))
            y[pos : pos + dur] = 0.0
    peak = float(np.max(np.abs(y)) + EPS)
    if peak > 0.99:
        y = y * (0.99 / peak)
    return y.astype(np.float32)


def wiener_denoise_proxy(wav: np.ndarray, sr: int = 16_000) -> np.ndarray:
    """Spectral Wiener proxy used when DeepFilterNet3 weights are absent."""
    from scipy.signal import stft, istft

    x = np.asarray(wav, dtype=np.float64).reshape(-1)
    if x.size < 256:
        return x.astype(np.float32)
    f, t, Z = stft(x, fs=sr, nperseg=512, noverlap=384)
    mag = np.abs(Z)
    noise = np.percentile(mag, 20, axis=1, keepdims=True) + EPS
    snr = np.maximum(mag**2 / (noise**2) - 1.0, 0.0)
    gain = snr / (snr + 1.0)
    _, y = istft(gain * Z, fs=sr, nperseg=512, noverlap=384)
    y = y[: x.size]
    return y.astype(np.float32)
