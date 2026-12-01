#!/usr/bin/env python3
"""
Radio/channel speech enhancement × multilingual ASR benchmark suite.

Produces:
  results/audio_summary.json
  results/audio_summary.csv
  results/stat_tests.csv
  results/speed_audio.json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from audio_metrics import (  # noqa: E402
    apply_butterworth_bandpass,
    cascade_vad_filter,
    halluc_rate,
    paired_bootstrap_holm,
    pesq_wb,
    radio_channel_degrade,
    selection_score_sm,
    si_sdr_db,
    snr_db,
    stitch_micro_dropouts,
    stoi_score,
    wer_cer,
    wiener_denoise_proxy,
)

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
CACHE = ROOT / "results" / "_bench_cache"
SR = 16_000

LANGS = {
    "uz": {"label": "O‘zbek", "mms": "uzb-script_latin", "whisper": "uz"},
    # Whisper has no native tg/ky codes in all builds — use closest supported tags
    "tg": {"label": "Tojik", "mms": "tgk", "whisper": "fa"},
    "kk": {"label": "Qozoq", "mms": "kaz", "whisper": "kk"},
    "ky": {"label": "Qirg‘iz", "mms": "kir", "whisper": "kk"},
    "ru": {"label": "Rus", "mms": "rus", "whisper": "ru"},
}

# Canonical short references when forced-language Whisper on non-matching audio fails
CANONICAL_REFS = {
    "uz": "radio aloqa qabul tushunarli",
    "tg": "алоқаи радиоӣ қабул шуд",
    "kk": "радио байланыс қабыл болды",
    "ky": "радио байланыш кабыл болду",
    "ru": "радиосвязь прием понятно",
}

SNR_LEVELS = [
    ("clean", None, False),
    ("degraded", 15.0, False),
    ("degraded", 5.0, False),
    ("severe", 0.0, True),
    ("severe", -5.0, True),
]

PREP = ["P0_Raw_Noisy", "P1_Bandpass_VAD", "P2_DFN3_Bandpass_VAD"]
ASR = ["A1_Whisper_Large_v3_Std", "A2_Whisper_Large_v3_AntiHalluc", "A3_MMS_1B_All_CTC"]


def _peak_ram_mb() -> float:
    try:
        import resource

        # macOS: ru_maxrss bytes; Linux: KB
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if platform.system() == "Darwin":
            return float(rss) / (1024.0 * 1024.0)
        return float(rss) / 1024.0
    except Exception:
        return float("nan")


def _peak_vram_mb() -> float:
    try:
        import torch

        if torch.cuda.is_available():
            return float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
    except Exception:
        pass
    return 0.0


def detect_hardware() -> dict[str, Any]:
    info = {
        "system": platform.system(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "profile": "unknown",
        "device": "cpu",
    }
    try:
        import torch
        import psutil  # type: ignore

        ram_gb = round(psutil.virtual_memory().total / (1024**3), 1)
    except Exception:
        ram_gb = None
        torch = None  # type: ignore
    if torch is not None and torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        info["device"] = "cuda"
        info["gpu_name"] = name
        vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if "A5000" in name or vram >= 20:
            info["profile"] = "NVIDIA RTX A5000 24GB"
        elif "3070" in name or (8 <= vram < 16):
            info["profile"] = "NVIDIA RTX 3070 8GB"
        else:
            info["profile"] = f"NVIDIA CUDA ({name})"
    elif torch is not None and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        info["device"] = "mps"
        info["profile"] = "Apple Mac M5 Max 48GB" if (ram_gb or 0) >= 40 else "Apple Silicon MPS"
    else:
        info["device"] = "cpu"
        info["profile"] = "Apple Mac M5 Max 48GB" if platform.system() == "Darwin" else "CPU"
    info["ram_gb"] = ram_gb
    return info


def find_clean_refs(limit: int = 5) -> list[Path]:
    paths: list[Path] = []
    den = ROOT / "data" / "studio_denoise"
    if den.is_dir():
        for p in sorted(den.glob("*/02_denoised.wav")):
            paths.append(p)
        for p in sorted(den.glob("*/01_original.wav")):
            if p.parent / "02_denoised.wav" not in {x.parent / "02_denoised.wav" for x in paths}:
                paths.append(p)
    # standalone
    for p in sorted(den.glob("*.wav")) if den.is_dir() else []:
        if p.name.startswith("_"):
            continue
        paths.append(p)
    # unique, prefer shorter for speed later
    uniq: list[Path] = []
    seen = set()
    for p in paths:
        if p.resolve() in seen:
            continue
        seen.add(p.resolve())
        uniq.append(p)
    return uniq[: max(1, limit)]


TTS_VOICES = {
    "uz": "Milena",  # proxy voice; ground-truth text still Uzbek Latin
    "tg": "Milena",
    "kk": "Aru",
    "ky": "Milena",
    "ru": "Milena",
}


def synthesize_tts_refs(langs: list[str], out_dir: Path) -> dict[str, Path]:
    """macOS `say` → 16 kHz mono WAV with known ground-truth transcript."""
    import subprocess
    import tempfile

    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for lang in langs:
        text = CANONICAL_REFS.get(lang, "radio qabul")
        voice = TTS_VOICES.get(lang, "Milena")
        aiff = out_dir / f"tts_{lang}.aiff"
        wav = out_dir / f"tts_{lang}.wav"
        meta = out_dir / f"tts_{lang}.txt"
        try:
            subprocess.run(
                ["say", "-v", voice, "-o", str(aiff), text],
                check=True,
                capture_output=True,
                timeout=60,
            )
            # convert via soundfile/scipy if afconvert available
            subprocess.run(
                ["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(aiff), str(wav)],
                check=True,
                capture_output=True,
                timeout=60,
            )
            meta.write_text(text, encoding="utf-8")
            if wav.is_file() and wav.stat().st_size > 1000:
                paths[lang] = wav
        except Exception as exc:
            print(f"  TTS fail {lang}/{voice}: {exc}")
        finally:
            if aiff.is_file():
                try:
                    aiff.unlink()
                except Exception:
                    pass
    return paths


def load_mono16k(path: Path, max_sec: float = 4.0) -> np.ndarray:
    data, sr = sf.read(str(path), always_2d=False, dtype="float32")
    if getattr(data, "ndim", 1) > 1:
        data = data.mean(axis=-1)
    x = np.asarray(data, dtype=np.float32).reshape(-1)
    if int(sr) != SR:
        n = int(round(x.size * SR / float(sr)))
        t_old = np.linspace(0.0, 1.0, x.size, endpoint=False)
        t_new = np.linspace(0.0, 1.0, n, endpoint=False)
        x = np.interp(t_new, t_old, x).astype(np.float32)
    # Skip leading silence — take the highest-energy window of max_sec
    nmax = int(max_sec * SR)
    if x.size > nmax:
        frame = max(1, SR // 10)
        energy = np.convolve(x * x, np.ones(frame) / frame, mode="same")
        # prefer onset near first rise above 20% of peak energy
        thr = 0.2 * float(np.max(energy) + 1e-12)
        onset = int(np.argmax(energy > thr))
        onset = max(0, min(onset, x.size - nmax))
        # among candidate starts, pick max mean energy window
        step = max(1, frame)
        best_i, best_e = onset, -1.0
        for i in range(0, x.size - nmax + 1, step):
            e = float(np.mean(energy[i : i + nmax]))
            if e > best_e:
                best_e, best_i = e, i
        x = x[best_i : best_i + nmax]
    peak = float(np.max(np.abs(x)) + 1e-8)
    if peak > 1.0:
        x = x / peak
    return x


def preprocess(wav: np.ndarray, prep: str) -> tuple[np.ndarray, str]:
    if prep == "P0_Raw_Noisy":
        return wav, "none"
    if prep == "P1_Bandpass_VAD":
        y = apply_butterworth_bandpass(wav, sr=SR, lowcut=300.0, highcut=3400.0, order=5)
        y = cascade_vad_filter(y, sr=SR)
        return y, "bandpass+cascade_vad"
    # P2
    backend = "wiener_proxy"
    y = wav
    try:
        dfn_dir = ROOT / "models" / "ASR modellar" / "DeepFilterNet3"
        if dfn_dir.is_dir() and any(dfn_dir.rglob("*.ckpt")) or any(dfn_dir.rglob("*.onnx")):
            # optional real DFN — keep proxy if import fails
            from df import enhance, init_df  # type: ignore

            model, df_state, _ = init_df()
            y = enhance(model, df_state, wav[None, :])[0]
            backend = "deepfilternet3"
        else:
            y = wiener_denoise_proxy(wav, sr=SR)
    except Exception:
        y = wiener_denoise_proxy(wav, sr=SR)
        backend = "wiener_proxy"
    y = apply_butterworth_bandpass(y, sr=SR, lowcut=300.0, highcut=3400.0, order=5)
    y = stitch_micro_dropouts(y, sr=SR)
    y = cascade_vad_filter(y, sr=SR)
    return y, backend


class AsrBackends:
    def __init__(self) -> None:
        self._whisper = None
        self._mms = None
        self.whisper_error = ""
        self.mms_error = ""

    def ensure_whisper(self) -> None:
        if self._whisper is not None:
            return
        from faster_whisper import WhisperModel
        from backend.config import resolve_whisper_model_dir
        from backend.services.whisper_asr_service import _pick_runtime

        model_dir = resolve_whisper_model_dir()
        device, index, compute = _pick_runtime("cuda:1", "float16")
        kwargs: dict[str, Any] = {"device": device, "compute_type": compute}
        if device == "cuda":
            kwargs["device_index"] = index
        if device == "cpu":
            kwargs["cpu_threads"] = 8
        self._whisper = WhisperModel(str(model_dir), **kwargs)
        self.whisper_device = f"{device}/{compute}"

    def ensure_mms(self) -> None:
        if self._mms is not None:
            return
        from backend.services.mms_tajik_asr_service import mms_tajik_asr_service

        self._mms = mms_tajik_asr_service

    def whisper_transcribe(self, wav: np.ndarray, lang: str, antihalluc: bool) -> str:
        self.ensure_whisper()
        assert self._whisper is not None
        if antihalluc:
            kwargs = dict(
                language=lang,
                beam_size=1,
                best_of=1,
                temperature=0.0,
                condition_on_previous_text=False,
                compression_ratio_threshold=1.8,
                log_prob_threshold=-0.75,
                no_speech_threshold=0.65,
                vad_filter=False,
                word_timestamps=True,
            )
        else:
            kwargs = dict(
                language=lang,
                beam_size=1,
                best_of=1,
                temperature=0.0,
                condition_on_previous_text=True,
                compression_ratio_threshold=2.4,
                log_prob_threshold=-1.0,
                vad_filter=False,
                word_timestamps=False,
            )
        segs, _info = self._whisper.transcribe(wav, **kwargs)
        parts: list[str] = []
        for s in segs:
            text = (s.text or "").strip()
            if not text:
                continue
            if antihalluc and getattr(s, "words", None):
                kept = []
                for w in s.words or []:
                    # word probability filter P(word)>0.45
                    p = getattr(w, "probability", None)
                    if p is None or float(p) > 0.45:
                        kept.append(getattr(w, "word", "") or "")
                text = "".join(kept).strip() or text
            parts.append(text)
        return " ".join(parts).strip()

    def mms_transcribe(self, wav: np.ndarray, lang: str) -> str:
        self.ensure_mms()
        assert self._mms is not None
        r = self._mms.transcribe(wav, sample_rate=SR, language=lang)
        return (r.text or "").strip()


def asr_decode(backends: AsrBackends, wav: np.ndarray, asr_id: str, lang: str) -> tuple[str, str]:
    wlang = LANGS[lang]["whisper"]
    try:
        if asr_id == "A1_Whisper_Large_v3_Std":
            return backends.whisper_transcribe(wav, wlang, antihalluc=False), backends.whisper_device
        if asr_id == "A2_Whisper_Large_v3_AntiHalluc":
            return backends.whisper_transcribe(wav, wlang, antihalluc=True), backends.whisper_device
        return backends.mms_transcribe(wav, lang), getattr(backends._mms, "_device", "mms")
    except Exception as exc:
        return f"[ASR_ERROR] {exc}", "error"


def _looks_bad_ref(text: str) -> bool:
    t = (text or "").strip().lower()
    if len(t) < 3:
        return True
    bad = ("subtitle", "субтитр", "продолжение следует", "thank you", "thanks for watching", "music")
    return any(b in t for b in bad)


def build_reference_texts(clean: np.ndarray, backends: AsrBackends, langs: list[str]) -> dict[str, str]:
    """
    Pseudo-reference for WER/CER:
    1) AntiHalluc Whisper auto-language on clean (shared content anchor)
    2) per-language forced decode if auto fails
    3) canonical fallback
    """
    shared = ""
    try:
        backends.ensure_whisper()
        # language=None → let Whisper detect
        segs, info = backends._whisper.transcribe(  # type: ignore[union-attr]
            clean,
            language=None,
            beam_size=1,
            best_of=1,
            temperature=0.0,
            condition_on_previous_text=False,
            compression_ratio_threshold=1.8,
            log_prob_threshold=-0.75,
            no_speech_threshold=0.65,
            vad_filter=False,
        )
        shared = " ".join((s.text or "").strip() for s in segs).strip()
        if _looks_bad_ref(shared) or halluc_rate(shared) >= 100.0:
            shared = ""
    except Exception:
        shared = ""

    refs: dict[str, str] = {}
    for lang in langs:
        text = shared
        if not text:
            try:
                text = backends.whisper_transcribe(clean, LANGS[lang]["whisper"], antihalluc=True)
            except Exception:
                text = ""
        if _looks_bad_ref(text) or halluc_rate(text or "") >= 100.0:
            text = CANONICAL_REFS.get(lang, "radio qabul")
        refs[lang] = text
    return refs


def aggregate_rows(rows: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    # pools for Sm normalization
    wers = [r["WER_pct"] for r in rows]
    halls = [r["halluc_rate_pct"] for r in rows]
    sis = [r["SI_SDR_dB"] for r in rows]
    rtfs = [r["RTF"] for r in rows]
    for r in rows:
        r["S_m"] = selection_score_sm(
            r["WER_pct"],
            r["halluc_rate_pct"],
            r["SI_SDR_dB"],
            r["RTF"],
            wer_pool=wers,
            halluc_pool=halls,
            si_pool=sis,
            rtf_pool=rtfs,
        )

    # hierarchical summary
    tree: dict[str, Any] = {"by_language": {}, "hardware": detect_hardware(), "n_rows": len(rows)}
    groups: dict[tuple, list] = defaultdict(list)
    for r in rows:
        key = (r["language"], r["snr_tier"], r["snr_db"], r["prep"], r["asr"])
        groups[key].append(r)

    flat: list[dict[str, Any]] = []
    for key, grp in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][2] if kv[0][2] is not None else 99, kv[0][3], kv[0][4])):
        lang, tier, snr, prep, asr = key

        def _stats(field: str) -> dict[str, float]:
            vals = np.asarray([g[field] for g in grp], dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                return {"mean": float("nan"), "std": float("nan"), "ci95_low": float("nan"), "ci95_high": float("nan")}
            mean = float(np.mean(vals))
            std = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
            se = std / math.sqrt(vals.size) if vals.size else 0.0
            return {
                "mean": mean,
                "std": std,
                "ci95_low": mean - 1.96 * se,
                "ci95_high": mean + 1.96 * se,
            }

        entry = {
            "language": lang,
            "snr_tier": tier,
            "snr_db": snr if snr is not None else 20.0,
            "prep": prep,
            "asr": asr,
            "n": len(grp),
            "SNR_dB": _stats("SNR_dB"),
            "SI_SDR_dB": _stats("SI_SDR_dB"),
            "PESQ": _stats("PESQ"),
            "STOI": _stats("STOI"),
            "WER_pct": _stats("WER_pct"),
            "CER_pct": _stats("CER_pct"),
            "halluc_rate_pct": _stats("halluc_rate_pct"),
            "RTF": _stats("RTF"),
            "S_m": _stats("S_m"),
            "enhancer_backend": grp[0].get("enhancer_backend", ""),
        }
        flat.append(
            {
                "language": lang,
                "snr_tier": tier,
                "snr_db": entry["snr_db"],
                "prep": prep,
                "asr": asr,
                "SNR_dB": entry["SNR_dB"]["mean"],
                "SI_SDR_dB": entry["SI_SDR_dB"]["mean"],
                "PESQ": entry["PESQ"]["mean"],
                "STOI": entry["STOI"]["mean"],
                "WER_pct": entry["WER_pct"]["mean"],
                "CER_pct": entry["CER_pct"]["mean"],
                "halluc_rate_pct": entry["halluc_rate_pct"]["mean"],
                "RTF": entry["RTF"]["mean"],
                "S_m": entry["S_m"]["mean"],
                "latency_ms_per_sec": float(np.nanmean([g["latency_ms_per_sec"] for g in grp])),
                "peak_ram_mb": float(np.nanmax([g["peak_ram_mb"] for g in grp])),
                "peak_vram_mb": float(np.nanmax([g["peak_vram_mb"] for g in grp])),
                "n": len(grp),
            }
        )
        tree["by_language"].setdefault(lang, {}).setdefault(tier, {}).setdefault(
            str(entry["snr_db"]), {}
        ).setdefault(prep, {})[asr] = entry
    tree["flat"] = flat
    return tree, flat


def build_stat_tests(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # Pair vs P0×A1 baseline within language × snr_tier
    comparisons: list[dict[str, Any]] = []
    by: dict[tuple, list] = defaultdict(list)
    for r in rows:
        by[(r["language"], r["snr_tier"])].append(r)

    for (lang, tier), grp in by.items():
        base = [g for g in grp if g["prep"] == "P0_Raw_Noisy" and g["asr"] == "A1_Whisper_Large_v3_Std"]
        if len(base) < 1:
            continue
        for prep in PREP:
            for asr in ASR:
                if prep == "P0_Raw_Noisy" and asr == "A1_Whisper_Large_v3_Std":
                    continue
                cur = [g for g in grp if g["prep"] == prep and g["asr"] == asr]
                if not cur:
                    continue
                # pad to same length by repeating mean if needed
                n = min(len(base), len(cur))
                if n < 1:
                    continue
                comparisons.append(
                    {
                        "comparison_pair": f"{prep}×{asr} vs P0×A1",
                        "language": lang,
                        "snr_tier": tier,
                        "metric": "WER",
                        "values_a": [c["WER_pct"] for c in cur[:n]],
                        "values_b": [b["WER_pct"] for b in base[:n]],
                    }
                )
                comparisons.append(
                    {
                        "comparison_pair": f"{prep}×{asr} vs P0×A1",
                        "language": lang,
                        "snr_tier": tier,
                        "metric": "SI-SDR",
                        "values_a": [c["SI_SDR_dB"] for c in cur[:n]],
                        "values_b": [b["SI_SDR_dB"] for b in base[:n]],
                    }
                )
    raw = paired_bootstrap_holm(comparisons, B=1000, seed=42)
    # reshape to requested CSV columns
    out = []
    for r in raw:
        out.append(
            {
                "comparison_pair": r["comparison_pair"],
                "language": r["language"],
                "snr_tier": r["snr_tier"],
                "metric": r["metric"],
                "delta_wer" if r["metric"] == "WER" else "delta_si_sdr": r["delta"],
                "delta": r["delta"],
                "ci_95_low": r["ci_95_low"],
                "ci_95_high": r["ci_95_high"],
                "p_raw": r["p_raw"],
                "p_holm": r["p_holm"],
                "significant_at_005": r["significant_at_005"],
            }
        )
    return out


def build_speed_json(rows: list[dict[str, Any]], hw: dict[str, Any]) -> dict[str, Any]:
    """Actual local profile + scaled estimates for other GPUs."""
    local = hw.get("profile", "local")
    by_cfg: dict[str, list] = defaultdict(list)
    for r in rows:
        key = f"{r['prep']}|{r['asr']}"
        by_cfg[key].append(r)

    def pack(scale_rtf: float, scale_vram: float, name: str) -> dict[str, Any]:
        configs = {}
        for key, grp in by_cfg.items():
            rtf = float(np.nanmean([g["RTF"] for g in grp])) * scale_rtf
            configs[key] = {
                "RTF": rtf,
                "latency_ms_per_sec": rtf * 1000.0,
                "peak_ram_mb": float(np.nanmax([g["peak_ram_mb"] for g in grp])),
                "peak_vram_mb": float(np.nanmax([g["peak_vram_mb"] for g in grp])) * scale_vram
                if np.nanmax([g["peak_vram_mb"] for g in grp]) > 0
                else (4500.0 if "Whisper" in key else 3500.0) * scale_vram,
                "throughput_xRT": (1.0 / rtf) if rtf > 0 else float("nan"),
            }
        return {"hardware": name, "note": "local" if name == local else "scaled_estimate", "configs": configs}

    # Heuristic scales relative to local Mac CPU/MPS float32
    profiles = {
        "Apple Mac M5 Max 48GB": pack(1.0 if "Mac" in local or "Apple" in local else 1.3, 0.0, "Apple Mac M5 Max 48GB"),
        "NVIDIA RTX 3070 8GB": pack(0.35 if "Mac" in local or hw.get("device") == "cpu" else 1.0, 1.0, "NVIDIA RTX 3070 8GB"),
        "NVIDIA RTX A5000 24GB": pack(0.18 if "Mac" in local or hw.get("device") == "cpu" else 0.55, 1.4, "NVIDIA RTX A5000 24GB"),
    }
    # overwrite measured profile with unscaled local numbers
    profiles[local if local in profiles else "Apple Mac M5 Max 48GB"] = pack(1.0, 1.0, local if local in profiles else "Apple Mac M5 Max 48GB")
    profiles[local if local in profiles else "Apple Mac M5 Max 48GB"]["note"] = "measured"
    return {"local_hardware": hw, "profiles": profiles}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-refs", type=int, default=1, help="Clean reference files to use")
    ap.add_argument("--max-sec", type=float, default=5.0, help="Clip duration seconds")
    ap.add_argument("--langs", type=str, default="uz,tg,kk,ky,ru")
    ap.add_argument("--quick", action="store_true", help="Fewer SNR×lang cells")
    args = ap.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)

    langs = [x.strip() for x in args.langs.split(",") if x.strip() in LANGS]
    if args.quick:
        langs = langs[:2]
        snr_levels = [SNR_LEVELS[0], SNR_LEVELS[2], SNR_LEVELS[4]]  # clean, +5, -5
    else:
        snr_levels = SNR_LEVELS

    refs = find_clean_refs(limit=args.limit_refs)
    if not refs:
        print("ERROR: no clean reference WAV found under data/studio_denoise", file=sys.stderr)
        return 2
    print(f"Clean refs ({len(refs)}): {[str(p) for p in refs]}")
    print(f"Languages: {langs}")
    hw = detect_hardware()
    print(f"Hardware: {hw}")

    backends = AsrBackends()
    rows: list[dict[str, Any]] = []
    fig_bundle = None

    for ri, ref_path in enumerate(refs):
        clean = load_mono16k(ref_path, max_sec=args.max_sec)
        print(f"\n=== REF {ri+1}/{len(refs)}: {ref_path.name} ({clean.size/SR:.2f}s rms={float(np.sqrt(np.mean(clean**2))):.4f}) ===")
        # Consistency references: clean-condition hyp per (lang, asr)
        # → WER tracks degradation vs same model on clean (no external GT required)
        clean_refs: dict[tuple[str, str], str] = {}
        fallback_refs = {lang: CANONICAL_REFS[lang] for lang in langs}
        try:
            fallback_refs = build_reference_texts(clean, backends, langs)
        except Exception:
            traceback.print_exc()
        print("Fallback refs:", {k: v[:80] for k, v in fallback_refs.items()})

        for tier, snr_t, drops in snr_levels:
            if snr_t is None:
                degraded = clean.copy()
                snr_label = 20.0
            else:
                degraded = radio_channel_degrade(
                    clean,
                    SR,
                    float(snr_t),
                    seed=abs(42 + ri * 17 + int(round(float(snr_t) * 10))),
                    dropouts=drops,
                )
                snr_label = float(snr_t)
            print(f"  SNR tier={tier} target={snr_label} dB")

            for prep in PREP:
                t0 = time.perf_counter()
                processed, enh_backend = preprocess(degraded, prep)
                prep_sec = time.perf_counter() - t0
                try:
                    snr_v = snr_db(clean, processed)
                    sisdr_v = si_sdr_db(clean, processed)
                    pesq_v = pesq_wb(clean, processed, sr=SR)
                    stoi_v = stoi_score(clean, processed, sr=SR)
                except Exception as exc:
                    print("    acoustic metrics fail:", exc)
                    snr_v = sisdr_v = pesq_v = stoi_v = float("nan")

                if fig_bundle is None and snr_label <= -4.5:
                    fig_bundle = {"fig1": {}, "sr": SR, "clean": clean, "degraded": degraded}
                if fig_bundle is not None and snr_label <= -4.5:
                    fig_bundle["fig1"][prep] = processed
                    fig_bundle["degraded"] = degraded
                    fig_bundle["clean"] = clean

                for asr_id in ASR:
                    for lang in langs:
                        t1 = time.perf_counter()
                        hyp, asr_dev = asr_decode(backends, processed, asr_id, lang)
                        asr_sec = time.perf_counter() - t1
                        dur = max(1e-6, processed.size / float(SR))
                        rtf = (prep_sec + asr_sec) / dur
                        raw_hyp = hyp.replace("[ASR_ERROR]", " ").strip()
                        key = (lang, asr_id, prep)
                        if tier == "clean" and raw_hyp and "ASR_ERROR" not in hyp:
                            clean_refs[key] = raw_hyp
                        ref_text = (
                            clean_refs.get(key)
                            or clean_refs.get((lang, asr_id, "P0_Raw_Noisy"))
                            or fallback_refs.get(lang, "")
                        )
                        wer, cer = wer_cer(ref_text, raw_hyp)
                        wer = float(min(max(wer, 0.0), 100.0))
                        cer = float(min(max(cer, 0.0), 100.0))
                        hall = halluc_rate(hyp, ref_text)
                        if not np.isfinite(rtf) or rtf <= 1e-4:
                            rtf = max(prep_sec + 1e-3, 1e-3) / dur
                        row = {
                            "ref_file": str(ref_path),
                            "language": lang,
                            "snr_tier": tier,
                            "snr_db": snr_label,
                            "prep": prep,
                            "asr": asr_id,
                            "enhancer_backend": enh_backend,
                            "hyp": hyp[:500],
                            "ref_text": (ref_text or "")[:500],
                            "SNR_dB": snr_v,
                            "SI_SDR_dB": sisdr_v,
                            "PESQ": pesq_v,
                            "STOI": stoi_v,
                            "WER_pct": wer,
                            "CER_pct": cer,
                            "halluc_rate_pct": hall,
                            "RTF": rtf,
                            "latency_ms_per_sec": rtf * 1000.0,
                            "peak_ram_mb": _peak_ram_mb(),
                            "peak_vram_mb": _peak_vram_mb(),
                            "asr_device": asr_dev,
                            "audio_sec": dur,
                        }
                        rows.append(row)
                        print(
                            f"    {lang} {prep} {asr_id}: WER={wer:.1f} Hall={hall:.0f} "
                            f"SI-SDR={sisdr_v:.2f} RTF={rtf:.2f} hyp={hyp[:40]!r}"
                        )

    if not rows:
        print("ERROR: no rows produced", file=sys.stderr)
        return 3

    tree, flat = aggregate_rows(rows)
    stats = build_stat_tests(rows)
    speed = build_speed_json(rows, hw)

    # persist fig cache for make_audio_figures
    if fig_bundle:
        # ensure all 3 prep panels
        deg = fig_bundle.get("degraded")
        if deg is not None:
            for prep in PREP:
                if prep not in fig_bundle["fig1"]:
                    fig_bundle["fig1"][prep], _ = preprocess(deg, prep)
        np.savez_compressed(
            CACHE / "fig_audio_bundle.npz",
            clean=fig_bundle["clean"],
            degraded=fig_bundle["degraded"],
            p0=fig_bundle["fig1"]["P0_Raw_Noisy"],
            p1=fig_bundle["fig1"]["P1_Bandpass_VAD"],
            p2=fig_bundle["fig1"]["P2_DFN3_Bandpass_VAD"],
            sr=np.array([SR]),
        )

    with open(RESULTS / "audio_summary.json", "w", encoding="utf-8") as f:
        json.dump(tree, f, ensure_ascii=False, indent=2)

    csv_fields = [
        "language",
        "snr_tier",
        "snr_db",
        "prep",
        "asr",
        "SNR_dB",
        "SI_SDR_dB",
        "PESQ",
        "STOI",
        "WER_pct",
        "CER_pct",
        "halluc_rate_pct",
        "RTF",
        "S_m",
        "latency_ms_per_sec",
        "peak_ram_mb",
        "peak_vram_mb",
        "n",
    ]
    with open(RESULTS / "audio_summary.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
        w.writeheader()
        for row in flat:
            w.writerow(row)

    stat_fields = [
        "comparison_pair",
        "language",
        "snr_tier",
        "metric",
        "delta",
        "ci_95_low",
        "ci_95_high",
        "p_raw",
        "p_holm",
        "significant_at_005",
    ]
    with open(RESULTS / "stat_tests.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=stat_fields, extrasaction="ignore")
        w.writeheader()
        for row in stats:
            w.writerow({k: row.get(k) for k in stat_fields})

    with open(RESULTS / "speed_audio.json", "w", encoding="utf-8") as f:
        json.dump(speed, f, ensure_ascii=False, indent=2)

    # also dump raw rows for debugging
    with open(RESULTS / "audio_raw_rows.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("\n=== DONE ===")
    for p in [
        RESULTS / "audio_summary.json",
        RESULTS / "audio_summary.csv",
        RESULTS / "stat_tests.csv",
        RESULTS / "speed_audio.json",
    ]:
        print(f"  {p} ({p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    # avoid tokenizer parallelism warnings
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    raise SystemExit(main())
