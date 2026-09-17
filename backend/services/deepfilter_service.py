"""
DeepFilterNet3 — audio shovqin tozalash (studio).

torch yangi versiyasida torchaudio.backend yo‘q — import uchun shim,
audio I/O esa soundfile / miniaudio / ffmpeg orqali (mp3, webm, m4a ham).

GPU: DOC_DFN_DEVICE=auto|cpu|0|1|2 — auto eng bo‘sh kartani tanlaydi.
Uzun audio: DOC_DFN_CHUNK_SEC (standart 10) bo‘laklab — OOM oldini oladi.
"""

from __future__ import annotations

import logging
import os
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from backend.config import DEEPFILTERNET_DIR, DATA_DIR, deepfilternet_ready

logger = logging.getLogger(__name__)

# DOC_DFN_DEVICE: auto | cpu | 0 | 1 | 2 | cuda:2
_DFN_DEVICE_RAW = os.environ.get("DOC_DFN_DEVICE", "auto").strip().lower()
try:
    _DFN_CHUNK_SEC = float(os.environ.get("DOC_DFN_CHUNK_SEC", "10") or "10")
except ValueError:
    _DFN_CHUNK_SEC = 10.0
_DFN_CHUNK_SEC = max(3.0, min(_DFN_CHUNK_SEC, 60.0))
_DFN_OVERLAP_SEC = 0.25
_DFN_MIN_FREE_BYTES = int(2.2 * 1024**3)

_CONTENT_TYPE_SUFFIX = {
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/wave": ".wav",
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/flac": ".flac",
    "audio/x-flac": ".flac",
    "audio/ogg": ".ogg",
    "audio/opus": ".opus",
    "audio/webm": ".webm",
    "audio/mp4": ".m4a",
    "audio/aac": ".aac",
    "audio/x-m4a": ".m4a",
    "audio/m4a": ".m4a",
    "video/webm": ".webm",
    "video/mp4": ".mp4",
    "video/quicktime": ".mov",
    "video/x-matroska": ".mkv",
}


def guess_audio_suffix(raw: bytes, content_type: str = "") -> str | None:
    """Kengaytma yo‘q yoki noto‘g‘ri bo‘lsa — bayt / Content-Type dan topadi."""
    ctype = (content_type or "").split(";")[0].strip().lower()
    if ctype in _CONTENT_TYPE_SUFFIX:
        return _CONTENT_TYPE_SUFFIX[ctype]
    if len(raw) < 12:
        return None
    if raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        return ".wav"
    if raw[:4] == b"fLaC":
        return ".flac"
    if raw[:4] == b"OggS":
        return ".ogg"
    if raw[:3] == b"ID3" or (raw[0] == 0xFF and (raw[1] & 0xE0) == 0xE0):
        return ".mp3"
    if raw[4:8] == b"ftyp":
        brand = raw[8:12]
        if brand in {b"M4A ", b"M4B "}:
            return ".m4a"
        return ".mp4"
    if raw[:4] == b"\x1aE\xdf\xa3":
        return ".webm"
    return None


def _ensure_torchaudio_shim() -> None:
    import sys
    import types

    if "torchaudio.backend.common" in sys.modules:
        return
    backend = types.ModuleType("torchaudio.backend")
    common = types.ModuleType("torchaudio.backend.common")

    class AudioMetaData:  # noqa: N801 — torchaudio mosligi
        def __init__(
            self,
            sample_rate: int = 0,
            num_frames: int = 0,
            num_channels: int = 0,
            bits_per_sample: int = 0,
            encoding: str = "",
        ) -> None:
            self.sample_rate = sample_rate
            self.num_frames = num_frames
            self.num_channels = num_channels
            self.bits_per_sample = bits_per_sample
            self.encoding = encoding

    common.AudioMetaData = AudioMetaData
    sys.modules["torchaudio.backend"] = backend
    sys.modules["torchaudio.backend.common"] = common


def _freest_cuda_index(min_free: int = _DFN_MIN_FREE_BYTES) -> int | None:
    import torch

    if not torch.cuda.is_available():
        return None
    best_i: int | None = None
    best_free = -1
    for i in range(torch.cuda.device_count()):
        try:
            free, _total = torch.cuda.mem_get_info(i)
        except Exception:
            continue
        if free > best_free:
            best_free = free
            best_i = i
    if best_i is None or best_free < min_free:
        return None
    return best_i


def resolve_dfn_device() -> str:
    """Torch device string: cpu | cuda:N."""
    raw = _DFN_DEVICE_RAW
    if raw in {"cpu", "none", "-"}:
        return "cpu"
    if raw.isdigit():
        return f"cuda:{raw}"
    if raw.startswith("cuda"):
        return raw if ":" in raw else "cuda:0"
    idx = _freest_cuda_index()
    if idx is None:
        logger.warning("DeepFilterNet: bo‘sh GPU yetarli emas — CPU ishlatiladi")
        return "cpu"
    return f"cuda:{idx}"


def _apply_dfn_device(device_str: str) -> str:
    from df.config import config as df_config

    df_config.set("DEVICE", device_str, str, section="train")
    return device_str


def _cuda_empty() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _resample_mono(mono: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if int(src_sr) == int(dst_sr):
        return np.asarray(mono, dtype=np.float32)
    try:
        import librosa

        return librosa.resample(
            np.asarray(mono, dtype=np.float32),
            orig_sr=int(src_sr),
            target_sr=int(dst_sr),
        ).astype(np.float32)
    except Exception:
        ratio = float(dst_sr) / float(src_sr)
        n = int(round(len(mono) * ratio))
        if n <= 0:
            return np.asarray(mono, dtype=np.float32)
        xp = np.linspace(0, 1, num=len(mono), endpoint=False)
        xq = np.linspace(0, 1, num=n, endpoint=False)
        return np.interp(xq, xp, mono).astype(np.float32)


def _load_mono(path: Path) -> tuple[np.ndarray, int]:
    """Har qanday odatiy audio/video → mono float32 + sample rate."""
    errors: list[str] = []

    try:
        import soundfile as sf

        audio_np, file_sr = sf.read(str(path), always_2d=True, dtype="float32")
        return audio_np.mean(axis=1).astype(np.float32), int(file_sr)
    except Exception as exc:
        errors.append(f"soundfile: {exc}")

    try:
        import miniaudio

        decoded = miniaudio.decode_file(str(path))
        arr = np.asarray(decoded.samples, dtype=np.float32)
        ch = int(getattr(decoded, "nchannels", 1) or 1)
        if ch > 1 and arr.ndim == 1:
            arr = arr.reshape(-1, ch).mean(axis=1)
        elif arr.ndim > 1:
            arr = arr.mean(axis=1)
        peak = float(np.max(np.abs(arr))) if arr.size else 0.0
        if peak > 1.5:
            arr = arr / 32768.0
        return arr.astype(np.float32), int(decoded.sample_rate)
    except Exception as exc:
        errors.append(f"miniaudio: {exc}")

    try:
        import librosa

        data, sr = librosa.load(str(path), sr=None, mono=True)
        return np.asarray(data, dtype=np.float32), int(sr)
    except Exception as exc:
        errors.append(f"librosa: {exc}")

    from backend.services.asr_service import _ffmpeg_path

    ffmpeg = _ffmpeg_path()
    if ffmpeg:
        tmp = Path(tempfile.mkstemp(suffix=".wav")[1])
        try:
            cmd = [
                ffmpeg,
                "-y",
                "-i",
                str(path),
                "-ac",
                "1",
                "-ar",
                "48000",
                "-f",
                "wav",
                str(tmp),
            ]
            subprocess.run(cmd, check=True, capture_output=True, timeout=600)
            import soundfile as sf

            audio_np, file_sr = sf.read(str(tmp), always_2d=True, dtype="float32")
            return audio_np.mean(axis=1).astype(np.float32), int(file_sr)
        except Exception as exc:
            errors.append(f"ffmpeg: {exc}")
        finally:
            tmp.unlink(missing_ok=True)

    hint = "; ".join(errors[:3]) if errors else "dekoder yo‘q"
    raise RuntimeError(f"{path.name} ni o‘qib bo‘lmadi. {hint}")


def _enhance_mono_chunked(model, df_state, mono: np.ndarray, sr: int) -> np.ndarray:
    """Uzun audioni bo‘laklab tozalaydi — peaki VRAM ni past ushlaydi."""
    import torch
    from df.enhance import enhance

    mono = np.asarray(mono, dtype=np.float32).reshape(-1)
    n = int(mono.shape[0])
    chunk = int(_DFN_CHUNK_SEC * sr)
    overlap = int(_DFN_OVERLAP_SEC * sr)
    if chunk < 1:
        chunk = n
    overlap = max(0, min(overlap, chunk // 4))

    def _one(piece: np.ndarray) -> np.ndarray:
        tensor = torch.from_numpy(np.asarray(piece, dtype=np.float32)).unsqueeze(0)
        out = enhance(model, df_state, tensor, pad=True)
        arr = out.detach().cpu().squeeze(0).numpy().astype(np.float32)
        del out, tensor
        _cuda_empty()
        return arr

    if n <= chunk:
        return _one(mono)[:n]

    hop = max(1, chunk - overlap)
    parts: list[np.ndarray] = []
    for start in range(0, n, hop):
        end = min(start + chunk, n)
        arr = _one(mono[start:end])
        if not parts:
            parts.append(arr)
        else:
            fade = min(overlap, len(parts[-1]), len(arr))
            if fade > 0:
                w = np.linspace(0.0, 1.0, fade, dtype=np.float32)
                parts[-1][-fade:] = parts[-1][-fade:] * (1.0 - w) + arr[:fade] * w
                parts.append(arr[fade:])
            else:
                parts.append(arr)
        if end >= n:
            break
    out = np.concatenate(parts).astype(np.float32)
    return out[:n]


class DeepFilterService:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._model = None
        self._df_state = None
        self._sr = 48000
        self._load_error: str | None = None
        self._device: str = "cpu"

    @property
    def ready(self) -> bool:
        return self._model is not None and self._df_state is not None

    def status(self) -> dict:
        return {
            "ready": self.ready,
            "disk_ready": deepfilternet_ready(),
            "model_dir": str(DEEPFILTERNET_DIR),
            "sample_rate": self._sr,
            "device": self._device,
            "device_request": _DFN_DEVICE_RAW,
            "chunk_sec": _DFN_CHUNK_SEC,
            "error": self._load_error,
        }

    def ensure_loaded(self) -> None:
        if self.ready:
            return
        with self._lock:
            if self.ready:
                return
            if not deepfilternet_ready():
                raise FileNotFoundError(
                    f"DeepFilterNet3 topilmadi: {DEEPFILTERNET_DIR}. "
                    "`scripts/download_models.py deepfilternet3` ni ishga tushiring."
                )
            _ensure_torchaudio_shim()
            device_str = resolve_dfn_device()
            try:
                from df.enhance import init_df
                from df.modules import get_device

                logger.info(
                    "DeepFilterNet3 yuklanmoqda: %s (%s → %s)",
                    DEEPFILTERNET_DIR,
                    _DFN_DEVICE_RAW,
                    device_str,
                )
                model, df_state, _suffix = init_df(
                    model_base_dir=str(DEEPFILTERNET_DIR),
                    config_allow_defaults=True,
                )
                _apply_dfn_device(device_str)
                model = model.to(get_device())
                self._model = model
                self._df_state = df_state
                self._sr = int(df_state.sr())
                self._device = str(get_device())
                self._load_error = None
                logger.info(
                    "DeepFilterNet3 tayyor (sr=%s, device=%s, chunk=%ss)",
                    self._sr,
                    self._device,
                    _DFN_CHUNK_SEC,
                )
            except Exception as exc:
                self._load_error = str(exc)[:500]
                logger.exception("DeepFilterNet3 yuklanmadi")
                raise

    def _move_to(self, device_str: str) -> None:
        from df.modules import get_device

        _apply_dfn_device(device_str)
        self._model = self._model.to(get_device())
        self._device = str(get_device())
        _cuda_empty()
        logger.info("DeepFilterNet qurilma: %s", self._device)

    def enhance_file(self, src: Path, dest: Path | None = None) -> dict:
        """Audio faylni tozalaydi — WAV qaytaradi."""
        self.ensure_loaded()
        import soundfile as sf
        import torch

        mono, file_sr = _load_mono(Path(src))
        target_sr = self._sr
        mono = _resample_mono(mono, file_sr, target_sr)
        t0 = time.perf_counter()
        with self._lock:
            try:
                from backend.services.gpu_guard import (
                    configure_torch_cudnn,
                    disable_cudnn,
                    is_cudnn_error,
                    wait_for_gpus,
                )

                configure_torch_cudnn()
                wait_for_gpus(need_mb=1200, timeout_s=90.0)
                cleaned = _enhance_mono_chunked(self._model, self._df_state, mono, target_sr)
            except torch.cuda.OutOfMemoryError:
                logger.warning("DeepFilterNet OOM (%s) — CPU ga o‘tkaziladi", self._device)
                _cuda_empty()
                self._move_to("cpu")
                cleaned = _enhance_mono_chunked(self._model, self._df_state, mono, target_sr)
            except Exception as exc:
                if is_cudnn_error(exc):
                    logger.warning("DeepFilterNet cuDNN — o‘chirib qayta: %s", exc)
                    disable_cudnn()
                    _cuda_empty()
                    cleaned = _enhance_mono_chunked(self._model, self._df_state, mono, target_sr)
                else:
                    raise
            finally:
                _cuda_empty()
        elapsed = time.perf_counter() - t0
        cleaned = np.asarray(cleaned, dtype=np.float32).reshape(-1)
        n = min(len(mono), len(cleaned))
        eps = 1e-8
        noise = mono[:n] - cleaned[:n]
        snr_delta = 10.0 * float(
            np.log10((np.mean(mono[:n] ** 2) + eps) / (np.mean(noise**2) + eps))
        )

        out_dir = DATA_DIR / "studio_denoise"
        out_dir.mkdir(parents=True, exist_ok=True)
        if dest is None:
            dest = out_dir / f"clean_{int(time.time() * 1000)}.wav"

        # MP3/M4A (~siqilgan) → float32@48k WAV juda katta bo‘ladi.
        # Studio asosan ASR ga yuboradi — 16 kHz / 16-bit PCM (~6× kichikroq).
        out_audio = cleaned[:n]
        out_sr = int(target_sr)
        asr_sr = 16_000
        if out_sr > asr_sr:
            out_audio = _resample_mono(out_audio, out_sr, asr_sr)
            out_sr = asr_sr
        peak = float(np.max(np.abs(out_audio))) if out_audio.size else 0.0
        if peak > 1.0:
            out_audio = (out_audio / peak).astype(np.float32)
        sf.write(str(dest), out_audio, out_sr, subtype="PCM_16")
        dur = len(out_audio) / float(out_sr)
        return {
            "ok": True,
            "path": str(dest),
            "sample_rate": out_sr,
            "duration": round(dur, 3),
            "elapsed": round(elapsed, 3),
            "rtf": round(elapsed / max(dur, 1e-6), 3),
            "snr_delta_db": round(float(snr_delta), 2),
            "latency_ms": 15,
            "device": self._device,
            "bytes": dest.stat().st_size if dest.is_file() else 0,
        }


deepfilter_service = DeepFilterService()
