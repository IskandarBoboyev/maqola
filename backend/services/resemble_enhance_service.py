"""
ResembleAudioEnhancer — generativ nutq tiklash (DeepFilterNet o‘rniga).

Air-gapped Ubuntu (NVIDIA RTX A5000):
    - Og‘irliklar: /mnt/models/resemble_enhance (yoki DOC_RESEMBLE_ENHANCE_DIR)
    - Qurilma: cuda:0 (DOC_RESEMBLE_DEVICE)
    - Parametrlar: solver=rk4, nfe=32, tau=0.5, denoise=True (lambd>0)

Faqat VAD dan o‘tgan aktiv nutq bo‘laklarida ishlatiladi.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from backend.config import (
    DATA_DIR,
    RESEMBLE_DEVICE,
    RESEMBLE_ENHANCE_DIR,
    RESEMBLE_LAMBD,
    RESEMBLE_MODE,
    RESEMBLE_NFE,
    RESEMBLE_SOLVER,
    RESEMBLE_TAU,
    RESEMBLE_USE_LIGHT_ENHANCER,
    RESEMBLE_WET,
    resemble_enhance_ready,
)

logger = logging.getLogger(__name__)

# Offline: HF download bloklansin
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def resolve_resemble_run_dir(root: Path | None = None) -> Path:
    """
    resemble-enhance `run_dir` ni topadi.

    Kutiladigan struktura:
        run_dir/hparams.yaml
        run_dir/ds/G/default/mp_rank_00_model_states.pt
    """
    base = Path(root or RESEMBLE_ENHANCE_DIR)
    if not base.is_dir():
        raise FileNotFoundError(f"Resemble-Enhance papkasi yo‘q: {base}")

    direct = base / "ds" / "G" / "default" / "mp_rank_00_model_states.pt"
    if direct.is_file():
        return base

    stage2 = base / "enhancer_stage2"
    if (stage2 / "ds" / "G" / "default" / "mp_rank_00_model_states.pt").is_file():
        return stage2

    matches = sorted(base.rglob("mp_rank_00_model_states.pt"))
    for weight in matches:
        # .../ds/G/default/mp_rank_00_model_states.pt → run_dir = parents[3]
        try:
            run_dir = weight.parents[3]
        except IndexError:
            continue
        if (run_dir / "ds" / "G" / "default" / "mp_rank_00_model_states.pt").is_file():
            return run_dir
    raise FileNotFoundError(
        f"Resemble-Enhance og‘irligi topilmadi ({base}). "
        "Kutiladi: ds/G/default/mp_rank_00_model_states.pt"
    )


def _cuda_empty() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _patch_resemble_inference_imports() -> None:
    """
    resemble-enhance */inference.py train orqali deepspeed ni tortadi.
    Air-gapped / macOS da deepspeed shart emas — model klasslarini to‘g‘ridan import.
    """
    patches = (
        (
            "resemble_enhance.enhancer.inference",
            "from .train import Enhancer, HParams",
            (
                "# Patched by local_doc_platform (inference-only, no deepspeed)\n"
                "from .enhancer import Enhancer\n"
                "from .hparams import HParams"
            ),
        ),
        (
            "resemble_enhance.denoiser.inference",
            "from .train import Denoiser, HParams",
            (
                "# Patched by local_doc_platform (inference-only, no deepspeed)\n"
                "from .denoiser import Denoiser\n"
                "from .hparams import HParams"
            ),
        ),
    )
    for mod_name, old, new in patches:
        try:
            mod = __import__(mod_name, fromlist=["*"])
        except Exception:
            # Modul hali import qilinmagan — fayl yo‘lini paketdan topamiz
            try:
                import resemble_enhance

                root = Path(resemble_enhance.__file__).resolve().parent
                rel = "/".join(mod_name.split(".")[1:]) + ".py"
                path = root / rel
            except Exception:
                continue
        else:
            path = Path(getattr(mod, "__file__", "") or "")
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        if old not in text:
            continue
        try:
            path.write_text(text.replace(old, new, 1), encoding="utf-8")
            logger.info("resemble-enhance patch: %s", path)
        except OSError as exc:
            logger.warning("resemble-enhance patch yozilmadi (%s): %s", path, exc)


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
        n = max(1, int(round(len(mono) * ratio)))
        xp = np.linspace(0.0, 1.0, num=len(mono), endpoint=False)
        xq = np.linspace(0.0, 1.0, num=n, endpoint=False)
        return np.interp(xq, xp, mono).astype(np.float32)


class ResembleAudioEnhancer:
    """Lokal Resemble-Enhance wrapper — faqat aktiv nutq bo‘laklari."""

    def __init__(
        self,
        model_dir: Path | str | None = None,
        device: str | None = None,
        *,
        solver: str | None = None,
        nfe: int | None = None,
        tau: float | None = None,
        denoise: bool = True,
        lambd: float | None = None,
        mode: str | None = None,
        wet: float | None = None,
    ) -> None:
        self.model_dir = Path(model_dir or RESEMBLE_ENHANCE_DIR)
        self.device = (device or RESEMBLE_DEVICE).strip() or "cuda:0"
        self.solver = (solver or RESEMBLE_SOLVER or "rk4").strip() or "rk4"
        self.nfe = int(nfe if nfe is not None else RESEMBLE_NFE)
        self.use_light_enhancer = bool(RESEMBLE_USE_LIGHT_ENHANCER)
        # Default: sof denoise() — tojik undoshlari saqlanadi
        default_mode = RESEMBLE_MODE or "denoise"
        if self.use_light_enhancer and default_mode == "denoise":
            default_mode = "light"
        self.mode = (mode or default_mode).strip().lower()
        self.tau = float(RESEMBLE_TAU if tau is None else tau)
        self.denoise = bool(denoise)
        self.lambd = float(RESEMBLE_LAMBD if lambd is None else lambd)
        if not self.denoise:
            self.lambd = 0.0
        self.wet = float(np.clip(RESEMBLE_WET if wet is None else wet, 0.0, 1.0))
        self._lock = threading.Lock()
        self._run_dir: Path | None = None
        self._load_error: str | None = None
        self._ready = False

    @property
    def ready(self) -> bool:
        return self._ready

    def status(self) -> dict[str, Any]:
        return {
            "ready": self.ready,
            "disk_ready": resemble_enhance_ready(),
            "model_dir": str(self.model_dir),
            "run_dir": str(self._run_dir) if self._run_dir else None,
            "device": self.device,
            "mode": self.mode,
            "use_light_enhancer": self.use_light_enhancer,
            "solver": self.solver,
            "nfe": self.nfe,
            "tau": self.tau,
            "denoise": self.denoise,
            "lambd": self.lambd,
            "wet": self.wet,
            "error": self._load_error,
        }

    def ensure_loaded(self) -> None:
        if self.ready:
            return
        with self._lock:
            if self.ready:
                return
            self._load_error = None
            try:
                self._run_dir = resolve_resemble_run_dir(self.model_dir)
                self._resolve_device()
                # Modelni bir marta isitib olish (cache load_enhancer)
                import torch

                _patch_resemble_inference_imports()
                from resemble_enhance.enhancer.inference import load_enhancer

                logger.info(
                    "Resemble-Enhance yuklanmoqda: run_dir=%s device=%s solver=%s nfe=%s tau=%s denoise=%s",
                    self._run_dir,
                    self.device,
                    self.solver,
                    self.nfe,
                    self.tau,
                    self.denoise,
                )
                load_enhancer(Path(self._run_dir), torch.device(self.device))
                self._ready = True
                logger.info("Resemble-Enhance tayyor (%s)", self.device)
            except Exception as exc:
                self._load_error = str(exc)[:500]
                logger.exception("Resemble-Enhance yuklanmadi")
                raise

    def enhance_waveform(
        self,
        audio: np.ndarray,
        sample_rate: int,
        *,
        target_sr: int | None = None,
        mode: str | None = None,
    ) -> tuple[np.ndarray, int]:
        """Bitta mono waveform ni tozalaydi/tiklaydi → (float32 mono, sr).

        mode=denoise: faqat shovqin (fonetikani saqlaydi — studio uchun default).
        mode=gentle/enhance: generative enhance + asl bilan wet mix.
        """
        self.ensure_loaded()
        import torch
        from resemble_enhance.enhancer.inference import denoise, enhance

        mono = np.asarray(audio, dtype=np.float32).reshape(-1)
        if mono.size == 0:
            return mono, int(sample_rate)

        use_mode = (mode or self.mode or "denoise").strip().lower()
        # Og‘ir generative enhance taqiqlangan — faqat light flag bilan yumshoq enhance
        if use_mode in {"enhance", "radio", "full", "restore"} and not self.use_light_enhancer:
            logger.warning(
                "Resemble mode=%s so‘raldi, lekin use_light_enhancer=False — sof denoise() ishlatiladi "
                "(tojik fonemalari hallucinatsiyasini oldini olish)",
                use_mode,
            )
            use_mode = "denoise"
        if use_mode in {"light", "gentle", "soft"} and not self.use_light_enhancer:
            # Explicit light mode API orqali kelishi mumkin — ruxsat, lekin qattiq cheklov
            pass
        dwav = torch.from_numpy(mono).float()
        run_dir = Path(self._run_dir) if self._run_dir else None
        t0 = time.perf_counter()

        def _run(device: str):
            # Default / denoise — sof denoise() (fonetikani o‘zgartirmaydi)
            if use_mode in {"denoise", "noise", "clean", "primary"}:
                logger.info("Resemble denoise() (pure): device=%s", device)
                return denoise(dwav, int(sample_rate), device=device, run_dir=run_dir)
            # Light enhancer: lambd≤0.15, tau=0.5, nfe≤32 — formantlar ~85% saqlanadi
            if use_mode in {"light", "gentle", "soft", "enhance", "radio", "full", "restore"}:
                lambd = min(float(self.lambd), 0.15)
                tau = float(self.tau) if self.tau > 0 else 0.5
                nfe = min(int(self.nfe), 32)
                logger.info(
                    "Resemble light enhance(): nfe=%s solver=%s lambd=%.2f tau=%.2f wet=%.2f device=%s",
                    nfe,
                    self.solver,
                    lambd,
                    tau,
                    self.wet,
                    device,
                )
                return enhance(
                    dwav,
                    int(sample_rate),
                    device=device,
                    nfe=nfe,
                    solver=self.solver,
                    lambd=lambd,
                    tau=tau,
                    run_dir=run_dir,
                )
            logger.info("Resemble fallback denoise(): mode=%s device=%s", use_mode, device)
            return denoise(dwav, int(sample_rate), device=device, run_dir=run_dir)

        with self._lock:
            try:
                out, out_sr = _run(self.device)
            except torch.cuda.OutOfMemoryError:
                logger.warning("Resemble OOM (%s) — CPU ga o‘tiladi", self.device)
                _cuda_empty()
                self.device = "cpu"
                out, out_sr = _run(self.device)
            finally:
                _cuda_empty()

        enhanced = np.asarray(out.detach().cpu().numpy(), dtype=np.float32).reshape(-1)
        out_sr = int(out_sr)
        # Asl bilan aralashtirish — generative buzilishni kamaytiradi
        if use_mode not in {"denoise", "noise", "clean"} and self.wet < 0.999:
            orig = mono
            if int(sample_rate) != out_sr:
                orig = _resample_mono(orig, int(sample_rate), out_sr)
            n = min(len(orig), len(enhanced))
            if n > 0:
                w = float(self.wet)
                enhanced = (w * enhanced[:n] + (1.0 - w) * orig[:n]).astype(np.float32)
        if target_sr and int(target_sr) != out_sr:
            enhanced = _resample_mono(enhanced, out_sr, int(target_sr))
            out_sr = int(target_sr)
        peak = float(np.max(np.abs(enhanced))) if enhanced.size else 0.0
        if peak > 1.0:
            enhanced = (enhanced / peak).astype(np.float32)
        logger.info(
            "Resemble %s: %.2fs audio → %.2fs wall (rtf=%.2f, sr=%s→%s, wet=%.2f)",
            use_mode,
            mono.size / float(sample_rate),
            time.perf_counter() - t0,
            (time.perf_counter() - t0) / max(mono.size / float(sample_rate), 1e-6),
            sample_rate,
            out_sr,
            self.wet if use_mode not in {"denoise", "noise", "clean"} else 1.0,
        )
        return enhanced, out_sr

    def enhance_chunks(
        self,
        chunks: list[np.ndarray],
        sample_rate: int,
        *,
        target_sr: int | None = 16_000,
    ) -> list[np.ndarray]:
        """VAD nutq bo‘laklarini ketma-ket tiklaydi (cuda:0)."""
        if not chunks:
            return []
        out: list[np.ndarray] = []
        total_audio = 0.0
        total_wall = 0.0
        for i, chunk in enumerate(chunks):
            dur = len(np.asarray(chunk).reshape(-1)) / float(sample_rate)
            t0 = time.perf_counter()
            try:
                enhanced, _sr = self.enhance_waveform(
                    chunk, sample_rate, target_sr=target_sr
                )
                out.append(enhanced)
            except Exception:
                logger.exception("Resemble chunk #%s xato — asl bo‘lak saqlanadi", i)
                fallback = np.asarray(chunk, dtype=np.float32).reshape(-1)
                if target_sr and int(target_sr) != int(sample_rate):
                    fallback = _resample_mono(fallback, int(sample_rate), int(target_sr))
                out.append(fallback)
            wall = time.perf_counter() - t0
            total_audio += dur
            total_wall += wall
            logger.info(
                "Resemble chunk %s/%s: audio=%.2fs wall=%.2fs rtf=%.2f",
                i + 1,
                len(chunks),
                dur,
                wall,
                wall / max(dur, 1e-6),
            )
        logger.info(
            "Resemble chunks jami: %s bo‘lak, audio=%.2fs wall=%.2fs rtf=%.2f",
            len(chunks),
            total_audio,
            total_wall,
            total_wall / max(total_audio, 1e-6),
        )
        return out

    def enhance_file(
        self,
        src: Path,
        dest: Path | None = None,
        *,
        mode: str | None = None,
    ) -> dict[str, Any]:
        """Faylni tozalaydi — 16 kHz WAV (studio / ASR). Default: denoise (so‘z saqlash)."""
        import soundfile as sf

        from backend.services.deepfilter_service import _load_mono

        use_mode = (mode or self.mode or "denoise").strip().lower()
        mono, file_sr = _load_mono(Path(src))
        # Studio: asl sample rate yaqinida qolish yaxshiroq eshitiladi (kam resampling)
        target = 16_000 if int(file_sr) >= 16_000 else int(file_sr)
        enhanced, out_sr = self.enhance_waveform(
            mono, file_sr, target_sr=target, mode=use_mode
        )
        out_dir = DATA_DIR / "studio_denoise"
        out_dir.mkdir(parents=True, exist_ok=True)
        if dest is None:
            dest = out_dir / f"resemble_{int(time.time() * 1000)}.wav"
        sf.write(str(dest), enhanced, out_sr, subtype="PCM_16")
        dur = len(enhanced) / float(out_sr) if out_sr else 0.0
        return {
            "ok": True,
            "path": str(dest),
            "sample_rate": out_sr,
            "duration": round(dur, 3),
            "device": self.device,
            "backend": "resemble-enhance",
            "mode": use_mode,
            "solver": self.solver,
            "nfe": self.nfe,
            "tau": self.tau,
            "denoise": self.denoise,
            "wet": self.wet,
            "bytes": dest.stat().st_size if dest.is_file() else 0,
        }

    def _resolve_device(self) -> None:
        import torch

        raw = self.device
        if raw == "cpu" or not torch.cuda.is_available():
            if raw != "cpu":
                logger.warning("CUDA yo‘q — Resemble CPU da ishlaydi")
            self.device = "cpu"
            return
        if raw.isdigit():
            self.device = f"cuda:{raw}"
            return
        if raw.startswith("cuda"):
            # cuda:1 mavjud emas bo‘lsa cuda:0
            try:
                idx = int(raw.split(":")[1]) if ":" in raw else 0
            except ValueError:
                idx = 0
            if idx >= torch.cuda.device_count():
                logger.warning(
                    "Resemble device %s mavjud emas (count=%s) — cuda:0",
                    raw,
                    torch.cuda.device_count(),
                )
                self.device = "cuda:0"
            else:
                self.device = f"cuda:{idx}"
            return
        self.device = "cuda:0"


resemble_enhancer = ResembleAudioEnhancer()
