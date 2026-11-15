"""
Studio audio zanjiri (tojik HF/SSB radio — fonetika saqlash):

    1) 16 kHz mono
    2) Butterworth bandpass 120–3800 Hz (2nd-order)
    3) Resemble sof denoise() (cuda:0) → 02_denoised.wav (+ LUFS −16)
       ixtiyoriy: use_light_enhancer → enhance(lambd=0.15, tau=0.5, nfe=32)
    4) Silero VAD: pad=100ms, fade=20ms, gap=200ms → 03_vad.wav (+ LUFS −16)

DeepFilterNet / og‘ir enhance() ishlatilmaydi (ingliz fonema hallucinatsiyasi).
"""

from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from backend.config import (
    AUDIO_SAMPLE_RATE,
    DATA_DIR,
    RESEMBLE_MODE,
    RESEMBLE_USE_LIGHT_ENHANCER,
    TARGET_LUFS,
    TARGET_PEAK_DBFS,
    VAD_FADE_MS,
    VAD_GAP_MS,
    VAD_SPEECH_PAD_MS,
    resemble_enhance_ready,
)

logger = logging.getLogger(__name__)


def _write_wav(path: Path, audio: np.ndarray, sr: int) -> dict[str, Any]:
    import soundfile as sf

    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak > 1.0:
        arr = (arr / peak).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), arr, int(sr), subtype="PCM_16")
    dur = len(arr) / float(sr) if sr else 0.0
    return {
        "path": str(path),
        "filename": path.name,
        "sample_rate": int(sr),
        "duration": round(dur, 3),
        "bytes": path.stat().st_size if path.is_file() else 0,
    }


def _energy_vad_trim(
    mono: np.ndarray,
    sample_rate: int,
    *,
    min_silence_ms: int = 300,
    pad_ms: int | None = None,
    frame_ms: int = 30,
    threshold_db: float = -40.0,
) -> tuple[np.ndarray, list[dict[str, float]], str]:
    """Silero yo‘q bo‘lsa — energiya VAD + fade/gap stitch."""
    from backend.services.vad_cascade import apply_edge_fade, stitch_speech_chunks

    audio = np.asarray(mono, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        return audio, [], "energy"
    pad = VAD_SPEECH_PAD_MS if pad_ms is None else int(pad_ms)
    frame = max(1, int(sample_rate * frame_ms / 1000))
    hop = frame
    energies: list[float] = []
    for i in range(0, audio.size, hop):
        chunk = audio[i : i + frame]
        if chunk.size == 0:
            continue
        rms = float(np.sqrt(np.mean(np.square(chunk))) + 1e-12)
        energies.append(20.0 * np.log10(rms))
    if not energies:
        return audio.copy(), [], "energy"

    peak = float(np.max(energies))
    p20 = float(np.percentile(energies, 20))
    adaptive = max(threshold_db, peak - 18.0, p20 + 6.0)
    thr = min(adaptive, peak - 3.0) if peak > threshold_db else threshold_db
    speech_flags = [e >= thr for e in energies]
    min_sil_frames = max(1, int(min_silence_ms / frame_ms))
    pad_samples = int(pad * sample_rate / 1000)

    segments: list[tuple[int, int]] = []
    start_i: int | None = None
    sil_run = 0
    for i, is_speech in enumerate(speech_flags):
        if is_speech:
            if start_i is None:
                start_i = i
            sil_run = 0
        elif start_i is not None:
            sil_run += 1
            if sil_run >= min_sil_frames:
                end_i = i - sil_run + 1
                s0 = max(0, start_i * hop - pad_samples)
                s1 = min(audio.size, end_i * hop + pad_samples)
                if s1 > s0:
                    segments.append((s0, s1))
                start_i = None
                sil_run = 0
    if start_i is not None:
        s0 = max(0, start_i * hop - pad_samples)
        s1 = min(audio.size, len(speech_flags) * hop + pad_samples)
        if s1 > s0:
            segments.append((s0, s1))

    if not segments:
        return audio.copy(), [], "energy"

    pieces = [
        apply_edge_fade(audio[a:b], sample_rate, VAD_FADE_MS) for a, b in segments
    ]
    trimmed = stitch_speech_chunks(
        pieces, sample_rate, fade_ms=0, gap_ms=VAD_GAP_MS
    )
    meta = [
        {
            "start_sec": a / float(sample_rate),
            "end_sec": b / float(sample_rate),
            "duration_sec": (b - a) / float(sample_rate),
        }
        for a, b in segments
    ]
    return trimmed, meta, "energy"


def _vad_trim(mono: np.ndarray, sample_rate: int) -> tuple[np.ndarray, dict[str, Any]]:
    """Silero VAD (pad/fade/gap), bo‘lmasa energiya VAD."""
    from backend.services.resemble_enhance_service import _resample_mono
    from backend.services.vad_cascade import vad_cascade

    audio = np.asarray(mono, dtype=np.float32).reshape(-1)
    sr = int(sample_rate)
    if sr != AUDIO_SAMPLE_RATE:
        audio = _resample_mono(audio, sr, AUDIO_SAMPLE_RATE)
        sr = AUDIO_SAMPLE_RATE

    # Studio trim: speech_pad / fade / gap config bilan
    vad_cascade.speech_pad_ms = VAD_SPEECH_PAD_MS
    vad_cascade.fade_ms = VAD_FADE_MS
    vad_cascade.gap_ms = VAD_GAP_MS

    backend = "none"
    segments_meta: list[dict[str, float]] = []
    trimmed = audio
    silence_removed = 0.0
    use_energy = False
    t0 = time.perf_counter()
    try:
        vad_cascade.ensure_loaded()
        trimmed, tmap, segs = vad_cascade.trim(audio)
        backend = vad_cascade._backend or "silero"
        segments_meta = [
            {
                "start_sec": s.start_sec,
                "end_sec": s.end_sec,
                "duration_sec": s.duration_sec,
            }
            for s in segs
        ]
        silence_removed = max(
            0.0, (tmap.original_samples - sum(s.end_sample - s.start_sample for s in segs))
            / float(sr)
        )
        if not segs or (len(segs) == 0):
            use_energy = True
    except Exception as exc:
        logger.warning("Silero VAD ishlamadi (%s) — energiya VAD", exc)
        use_energy = True

    if use_energy:
        e_trim, e_meta, e_backend = _energy_vad_trim(audio, sr, pad_ms=VAD_SPEECH_PAD_MS)
        e_removed = max(0.0, (len(audio) - len(e_trim)) / float(sr))
        if e_meta and (not segments_meta or e_removed >= 0.05):
            trimmed, segments_meta = e_trim, e_meta
            silence_removed = e_removed
            backend = e_backend if backend == "none" else f"{backend}+{e_backend}"

    vad_sec = time.perf_counter() - t0
    speech_sec = sum(s.get("duration_sec", 0.0) for s in segments_meta)
    logger.info(
        "VAD segmentation: backend=%s segs=%s speech=%.2fs out=%.2fs "
        "removed≈%.2fs pad=%sms fade=%sms gap=%sms wall=%.2fs",
        backend,
        len(segments_meta),
        speech_sec,
        len(trimmed) / float(sr),
        silence_removed,
        VAD_SPEECH_PAD_MS,
        VAD_FADE_MS,
        VAD_GAP_MS,
        vad_sec,
    )

    return trimmed, {
        "backend": backend,
        "speech_segments": len(segments_meta),
        "segments": segments_meta,
        "input_sec": round(len(audio) / float(sr), 3),
        "output_sec": round(len(trimmed) / float(sr), 3),
        "silence_removed_sec": round(silence_removed, 3),
        "speech_pad_ms": VAD_SPEECH_PAD_MS,
        "fade_ms": VAD_FADE_MS,
        "gap_ms": VAD_GAP_MS,
        "vad_wall_sec": round(vad_sec, 3),
        "sample_rate": sr,
    }


def process_studio_audio(src: Path, *, mode: str | None = None) -> dict[str, Any]:
    """
    Bandpass → Resemble → smooth VAD → LUFS/peak.

    Natija: job_id + 01_original / 02_denoised / 03_vad.
    """
    from backend.services.deepfilter_service import _load_mono
    from backend.services.loudness import normalize_loudness
    from backend.services.radio_prefilter import butterworth_bandpass
    from backend.services.resemble_enhance_service import (
        _resample_mono,
        resemble_enhancer,
    )

    job_id = uuid.uuid4().hex[:12]
    out_dir = DATA_DIR / "studio_denoise" / job_id
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    mono, file_sr = _load_mono(Path(src))
    orig_16k = mono
    orig_sr = int(file_sr)
    if orig_sr != AUDIO_SAMPLE_RATE:
        orig_16k = _resample_mono(mono, orig_sr, AUDIO_SAMPLE_RATE)
        orig_sr = AUDIO_SAMPLE_RATE
    stage_orig = _write_wav(out_dir / "01_original.wav", orig_16k, orig_sr)

    # --- Bandpass pre-filter (tojik frikativlar + fundamental) ---
    filtered = butterworth_bandpass(orig_16k, orig_sr)

    # --- Resemble: sof denoise() (default) yoki light enhance ---
    use_mode = (mode or RESEMBLE_MODE or "denoise").strip().lower()
    if use_mode in {"studio", "default", ""}:
        use_mode = "denoise"
    if RESEMBLE_USE_LIGHT_ENHANCER and use_mode in {"denoise", "auto"}:
        use_mode = "light"
    # Og‘ir enhance so‘ralgan bo‘lsa ham — light flag yo‘qligida denoise
    if use_mode in {"enhance", "radio", "full"} and not RESEMBLE_USE_LIGHT_ENHANCER:
        use_mode = "denoise"

    denoise_meta: dict[str, Any]
    den_loud: dict[str, Any] = {}
    if resemble_enhance_ready():
        t_enh = time.perf_counter()
        enhanced, out_sr = resemble_enhancer.enhance_waveform(
            filtered, orig_sr, target_sr=AUDIO_SAMPLE_RATE, mode=use_mode
        )
        # 02_denoised: 16 kHz mono + LUFS −16
        enhanced, den_loud = normalize_loudness(
            enhanced, out_sr, target_lufs=TARGET_LUFS, peak_dbfs=TARGET_PEAK_DBFS
        )
        den_path = out_dir / "02_denoised.wav"
        denoise_meta = _write_wav(den_path, enhanced, out_sr)
        denoise_meta.update(
            {
                "backend": "resemble-enhance",
                "mode": use_mode,
                "device": resemble_enhancer.device,
                "solver": resemble_enhancer.solver,
                "nfe": resemble_enhancer.nfe if use_mode != "denoise" else None,
                "lambd": min(resemble_enhancer.lambd, 0.15) if use_mode != "denoise" else None,
                "tau": resemble_enhancer.tau if use_mode != "denoise" else None,
                "use_light_enhancer": RESEMBLE_USE_LIGHT_ENHANCER,
                "loudness": den_loud,
                "enhance_wall_sec": round(time.perf_counter() - t_enh, 3),
            }
        )
        denoise_backend = "resemble-denoise" if use_mode == "denoise" else "resemble-light"
        logger.info(
            "Resemble studio: mode=%s light=%s wall=%.2fs loud=%s",
            use_mode,
            RESEMBLE_USE_LIGHT_ENHANCER,
            denoise_meta["enhance_wall_sec"],
            den_loud,
        )
    else:
        logger.warning("Resemble yo‘q — bandpass natijasi 02_denoised sifatida saqlanadi")
        filtered_n, den_loud = normalize_loudness(
            filtered, orig_sr, target_lufs=TARGET_LUFS, peak_dbfs=TARGET_PEAK_DBFS
        )
        den_path = out_dir / "02_denoised.wav"
        denoise_meta = _write_wav(den_path, filtered_n, orig_sr)
        denoise_meta.update(
            {"backend": "bandpass-only", "mode": "passthrough", "loudness": den_loud}
        )
        denoise_backend = "bandpass-only"

    denoise_path = Path(denoise_meta["path"])
    denoised, den_sr = _load_mono(denoise_path)
    if int(den_sr) != AUDIO_SAMPLE_RATE:
        denoised = _resample_mono(denoised, int(den_sr), AUDIO_SAMPLE_RATE)
        den_sr = AUDIO_SAMPLE_RATE
        denoised, den_loud = normalize_loudness(
            denoised, den_sr, target_lufs=TARGET_LUFS, peak_dbfs=TARGET_PEAK_DBFS
        )
        denoise_meta["loudness"] = den_loud
        _write_wav(denoise_path, denoised, den_sr)
        denoise_meta["sample_rate"] = den_sr
        denoise_meta["duration"] = round(len(denoised) / float(den_sr), 3)

    # --- Smooth VAD (pad/fade/gap saqlanadi) ---
    trimmed, vad_stats = _vad_trim(denoised, int(den_sr))

    # --- 03_vad: Peak −1 dBFS + LUFS −16 ---
    normalized, loud_stats = normalize_loudness(
        trimmed,
        int(vad_stats["sample_rate"]),
        target_lufs=TARGET_LUFS,
        peak_dbfs=TARGET_PEAK_DBFS,
    )
    vad_stats["loudness"] = loud_stats
    stage_vad = _write_wav(
        out_dir / "03_vad.wav", normalized, int(vad_stats["sample_rate"])
    )

    elapsed = time.perf_counter() - t0
    return {
        "ok": True,
        "job_id": job_id,
        "elapsed": round(elapsed, 3),
        "denoise_backend": denoise_backend,
        "stages": {
            "original": {
                **stage_orig,
                "id": "original",
                "label": "Asl",
                "download": f"/api/studio/denoise/file/{job_id}/01_original.wav",
            },
            "denoised": {
                "id": "denoised",
                "label": "Shovqinsiz",
                "path": str(denoise_path),
                "filename": denoise_path.name,
                "sample_rate": denoise_meta.get("sample_rate"),
                "duration": denoise_meta.get("duration"),
                "bytes": denoise_path.stat().st_size if denoise_path.is_file() else 0,
                "backend": denoise_backend,
                "mode": denoise_meta.get("mode"),
                "nfe": denoise_meta.get("nfe"),
                "lambd": denoise_meta.get("lambd"),
                "tau": denoise_meta.get("tau"),
                "use_light_enhancer": denoise_meta.get("use_light_enhancer"),
                "loudness": denoise_meta.get("loudness"),
                "download": f"/api/studio/denoise/file/{job_id}/02_denoised.wav",
            },
            "vad": {
                **stage_vad,
                "id": "vad",
                "label": "VAD (sukutsiz)",
                "vad": vad_stats,
                "download": f"/api/studio/denoise/file/{job_id}/03_vad.wav",
            },
        },
        "path": stage_vad["path"],
        "sample_rate": stage_vad["sample_rate"],
        "duration": stage_vad["duration"],
        "backend": denoise_backend,
        "device": denoise_meta.get("device"),
    }
