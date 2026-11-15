"""
Meta SeamlessM4T v2 (Speech-to-Text) — tojik va boshqa tillar uchun.

Model: facebook/seamless-m4t-v2-large
Papka: models/ASR modellar/SeamlessM4T-v2/
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

from backend.config import (
    ASR_MODELS,
    AUDIO_SAMPLE_RATE,
    SEAMLESS_DIR,
    SEAMLESS_MAX_NEW_TOKENS,
    VIDEO_EXTENSIONS,
    detect_device,
    empty_accelerator_cache,
    find_asr_model_dir,
    resolve_seamless_tgt_lang,
)

logger = logging.getLogger(__name__)

# Auto-detect: qisqa probe da sinab ko‘riladigan tillar (mintaqa + ingliz)
_ASR_DETECT_LANGS: tuple[str, ...] = (
    "uzn",
    "rus",
    "eng",
    "tgk",
    "kaz",
    "kir",
    "tur",
    "pes",
)
_ASR_DETECT_SECONDS = 12.0
_ASR_DETECT_MAX_TOKENS = 96
# HF/SSB radio loyihasi: auto default tgk (uzn emas — tojikni o‘zbek deb yozmaslik)
_ASR_DETECT_DEFAULT = "tgk"
_ASR_CORE_LANGS = frozenset({"tgk", "uzn", "rus", "eng"})


def _transcription_score(text: str, mean_logprob: float | None = None) -> float:
    """Til tanlash: avvalo model ishonchi, keyin matn sifati."""
    from backend.services.transcription_text import (
        looks_like_broken_transcription,
        sanitize_transcription,
        usable_transcription,
    )

    raw = sanitize_transcription(text or "")
    if not raw:
        return -100.0
    if looks_like_broken_transcription(raw):
        return -50.0
    if not usable_transcription(raw):
        return -20.0
    words = raw.split()
    uniq = len(set(w.lower() for w in words))
    divers = uniq / max(len(words), 1)
    text_part = min(len(raw), 400) / 80.0 + divers * 4.0
    if len(words) < 3:
        text_part -= 4.0
    # Matching src≈tgt odatda yuqori logprob beradi (ASR); tarjima pastroq
    if mean_logprob is not None:
        return float(mean_logprob) * 12.0 + text_part
    return text_part


def _mean_token_logprob(sequences, scores) -> float | None:
    """generate(output_scores=True) dan o‘rtacha log-ehtimollik."""
    import torch.nn.functional as F

    if not scores:
        return None
    # sequences: [batch, prompt+gen]; scores — faqat yangi tokenlar
    gen_len = len(scores)
    if gen_len < 1:
        return None
    token_ids = sequences[0, -gen_len:]
    total = 0.0
    n = 0
    for step, logits in enumerate(scores):
        # logits: [batch, vocab]
        log_probs = F.log_softmax(logits[0].float(), dim=-1)
        tid = int(token_ids[step].item())
        total += float(log_probs[tid].item())
        n += 1
    return total / max(n, 1)


def _candidate_langs(country: str = "") -> list[str]:
    """Barqaror tartib: country faqat yumshoq prior (birinchi qo‘yilmaydi)."""
    return list(_ASR_DETECT_LANGS)


def _seamless_classes():
    """Concrete Seamless classes — AutoProcessor is fragile on transformers 5."""
    try:
        from transformers import SeamlessM4TProcessor, SeamlessM4Tv2ForSpeechToText

        return SeamlessM4TProcessor, SeamlessM4Tv2ForSpeechToText
    except Exception:
        from transformers.models.seamless_m4t.processing_seamless_m4t import (
            SeamlessM4TProcessor,
        )
        from transformers.models.seamless_m4t_v2.modeling_seamless_m4t_v2 import (
            SeamlessM4Tv2ForSpeechToText,
        )

        return SeamlessM4TProcessor, SeamlessM4Tv2ForSpeechToText


def _load_seamless_processor(folder: Path):
    """
    ProcessorMixin.from_pretrained transformers 5 da AutoProcessor ni qidiradi
    va 500: Could not import module 'AutoProcessor' beradi. Qismlardan yig'amiz.
    """
    from transformers.models.seamless_m4t.feature_extraction_seamless_m4t import (
        SeamlessM4TFeatureExtractor,
    )

    processor_cls, _ = _seamless_classes()
    try:
        return processor_cls.from_pretrained(str(folder), local_files_only=True)
    except Exception as exc:
        logger.warning("Seamless processor.from_pretrained: %s — qo'lda yig'iladi", exc)

    feature_extractor = SeamlessM4TFeatureExtractor.from_pretrained(
        str(folder), local_files_only=True
    )
    tokenizer = None
    errors: list[str] = []
    try:
        from transformers.models.seamless_m4t.tokenization_seamless_m4t import (
            SeamlessM4TTokenizer,
        )

        tokenizer = SeamlessM4TTokenizer.from_pretrained(str(folder), local_files_only=True)
    except Exception as exc:
        errors.append(f"SeamlessM4TTokenizer: {exc}")
    if tokenizer is None:
        try:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                str(folder), local_files_only=True, use_fast=False
            )
        except Exception as exc:
            errors.append(f"AutoTokenizer: {exc}")
    if tokenizer is None:
        raise RuntimeError("Seamless tokenizer yuklanmadi: " + " | ".join(errors))
    return processor_cls(feature_extractor, tokenizer)


def _is_oom(exc: BaseException) -> bool:
    name = type(exc).__name__.lower()
    if "outofmemory" in name:
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg


class SeamlessService:
    """SeamlessM4T v2 ni bir marta yuklab, xotirada ushlab turadi."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._device = detect_device()
        self._model = None
        self._processor = None
        self._load_error: str | None = None
        self._fatal_load_error: str | None = None
        self._progress: dict[str, Any] = {
            "pct": 0,
            "stage": "idle",
            "detail": "",
            "busy": False,
        }

    def set_progress(self, pct: int, stage: str, detail: str = "") -> None:
        self._progress = {
            "pct": max(0, min(100, int(pct))),
            "stage": stage,
            "detail": detail,
            "busy": stage not in {"idle", "done", "error"},
        }

    def progress(self) -> dict[str, Any]:
        return dict(self._progress)

    @property
    def is_ready(self) -> bool:
        return self._model is not None and self._processor is not None

    def status(self) -> dict[str, Any]:
        spec = ASR_MODELS["seamless-m4t-v2"]
        found = find_asr_model_dir(spec)
        return {
            "ready": self.is_ready,
            "backend": "transformers" if self.is_ready else None,
            "model_key": "seamless-m4t-v2",
            "device": self._device,
            "model_dir": str(found or SEAMLESS_DIR),
            "error": self._fatal_load_error or self._load_error,
            "progress": self.progress(),
        }

    @staticmethod
    def _is_fatal_load_error(exc: BaseException) -> bool:
        """Paket/konfig xatosi — har faylda qayta urinish foydasiz."""
        msg = str(exc).lower()
        needles = (
            "tiktoken",
            "protobuf",
            "sentencepiece",
            "no module named",
            "modulenotfounderror",
            "tokenizer yuklanmadi",
            "could not import",
        )
        return any(n in msg for n in needles)

    def ensure_loaded(self) -> None:
        if self.is_ready:
            return
        with self._lock:
            if self.is_ready:
                return
            if self._fatal_load_error:
                raise RuntimeError(self._fatal_load_error)
            self._device = detect_device()
            self._load_error = None
            try:
                self._load()
                self._fatal_load_error = None
            except Exception as exc:
                self._load_error = str(exc)[:800]
                if self._is_fatal_load_error(exc):
                    self._fatal_load_error = self._load_error
                    logger.error(
                        "Seamless yuklanishi fatal xato — qayta urinilmaydi: %s",
                        self._fatal_load_error,
                    )
                raise

    def unload(self) -> None:
        with self._lock:
            self._model = None
            self._processor = None
            # Fatal paket xatosini saqlaymiz — worker qayta start bo'lsa ham burn qilmasin
            empty_accelerator_cache()

    def transcribe(
        self,
        filepath: str | Path,
        language: str = "auto",
        country: str = "",
    ) -> str:
        path = Path(filepath)
        if not path.is_file():
            raise FileNotFoundError(f"Audio/video topilmadi: {path}")
        self.set_progress(2, "load", "Model tekshirilmoqda…")
        self.ensure_loaded()
        from backend.services.asr_service import asr_service
        from backend.services.gpu_guard import wait_for_gpus

        work_path = path
        tmp_wav: Path | None = None
        if path.suffix.lower() in VIDEO_EXTENSIONS:
            tmp_wav = asr_service._to_wav_16k(path)
            work_path = tmp_wav
        try:
            self.set_progress(5, "gpu_wait", "Videokarta bo‘shashi kutilmoqda…")

            def _on_wait(info: dict) -> None:
                remain = info.get("remain_s") or 0
                self.set_progress(
                    6,
                    "gpu_wait",
                    f"GPU band — bo‘shashi kutilmoqda ({remain}s)…",
                )

            wait_for_gpus(need_mb=2600, timeout_s=180.0, on_wait=_on_wait)
            self._maybe_move_to_roomy_gpu()
            waveform, sr = asr_service._load_audio(work_path)
            chunks = asr_service._split_waveform(waveform, sr)
            lang_key = (language or "auto").strip().lower()
            if lang_key in {"auto", ""}:
                self.set_progress(10, "lid", "Til aniqlanmoqda…")
                tgt = self._detect_language(waveform, sr, country=country)
                logger.info("Seamless til aniqlandi: %s (%s)", tgt, path.name)
            else:
                tgt = resolve_seamless_tgt_lang(language, country)
            from backend.services.transcription_text import sanitize_transcription

            parts: list[str] = []
            n = len(chunks)
            for idx, chunk in enumerate(chunks, start=1):
                pct = 15 + int(80 * idx / max(n, 1))
                self.set_progress(pct, "asr", f"Bo‘lak {idx}/{n} ({pct}%)")
                logger.info("Seamless bo'lagi %s/%s (%s) tgt=%s", idx, n, path.name, tgt)
                text = self._transcribe_chunk(chunk, sr, tgt)
                if text:
                    parts.append(text)
                # Har bo'lakda cache tozalash juda sekin — faqat oxirida / OOM da
                if idx == n or idx % 8 == 0:
                    empty_accelerator_cache()
            self.set_progress(100, "done", "Tayyor")
            return sanitize_transcription(" ".join(parts))
        except Exception:
            self.set_progress(0, "error", "Xato")
            raise
        finally:
            if tmp_wav is not None and tmp_wav.exists():
                try:
                    tmp_wav.unlink()
                except OSError:
                    pass

    def _detect_language(self, waveform, sample_rate: int, country: str = "") -> str:
        """Qisqa audio probe bilan eshitilgan tilni topadi.

        Country faqat yumshoq prior — chatda country bo‘sh bo‘lishi kerak,
        aks holda UI dagi davlat (masalan tj→tgk) eshitilgan tilni bosib ketadi.
        """
        import numpy as np

        from backend.config import SEAMLESS_COUNTRY_LANG

        audio = np.squeeze(np.asarray(waveform, dtype="float32"))
        if sample_rate != AUDIO_SAMPLE_RATE:
            import librosa

            audio = librosa.resample(
                audio, orig_sr=sample_rate, target_sr=AUDIO_SAMPLE_RATE
            ).astype("float32")
            sample_rate = AUDIO_SAMPLE_RATE
        n = int(_ASR_DETECT_SECONDS * sample_rate)
        if audio.size > n:
            # O‘rtadan olingan bo‘lak — intro sukutidan qochish
            start = max(0, (audio.size - n) // 5)
            probe = audio[start : start + n]
        else:
            probe = audio
        rms = float(np.sqrt(np.mean(np.square(probe)))) if probe.size else 0.0
        if rms < 0.008:
            return _ASR_DETECT_DEFAULT

        preferred = ""
        ctry = (country or "").strip().lower()
        if ctry:
            preferred = SEAMLESS_COUNTRY_LANG.get(ctry, "")

        scored: list[tuple[float, str]] = []
        for lang in _candidate_langs(country):
            try:
                text, mean_lp = self._transcribe_chunk(
                    probe,
                    sample_rate,
                    lang,
                    max_new_tokens=_ASR_DETECT_MAX_TOKENS,
                    with_score=True,
                )
            except Exception as exc:
                logger.debug("Til probe %s xato: %s", lang, exc)
                continue
            score = _transcription_score(text, mean_lp)
            if preferred and lang == preferred:
                score += 0.4
            logger.info(
                "Seamless til probe %s score=%.2f lp=%s text=%r",
                lang,
                score,
                f"{mean_lp:.3f}" if mean_lp is not None else "n/a",
                (text or "")[:80],
            )
            scored.append((score, lang))

        if not scored:
            return _ASR_DETECT_DEFAULT

        scored.sort(key=lambda x: x[0], reverse=True)
        best_score, best_lang = scored[0]
        # uzn vs tgk noaniq — HF radio uchun tgk prior (uzn ga majburan tortmaslik)
        by_lang = {lang: sc for sc, lang in scored}
        if "tgk" in by_lang and "uzn" in by_lang:
            if abs(by_lang["tgk"] - by_lang["uzn"]) < 1.5 or (
                best_lang == "uzn" and by_lang["tgk"] + 0.5 >= by_lang["uzn"]
            ):
                logger.info(
                    "Seamless til: uzn/tgk noaniq (uzn=%.2f tgk=%.2f) → tgk",
                    by_lang["uzn"],
                    by_lang["tgk"],
                )
                return "tgk"
        return best_lang

    def _load(self) -> None:
        spec = ASR_MODELS["seamless-m4t-v2"]
        folder = find_asr_model_dir(spec)
        if folder is None:
            dest = SEAMLESS_DIR
            incomplete = sorted(dest.glob("*.incomplete")) if dest.is_dir() else []
            if incomplete:
                done = sum(p.stat().st_size for p in dest.iterdir() if p.is_file())
                # model.safetensors.index.json metadata.total_size ~ 9.2 GB
                expected = 9_236_998_676
                pct = min(99, int(100 * done / expected)) if expected else 0
                raise FileNotFoundError(
                    f"SeamlessM4T v2 hali yuklanmoqda (~{pct}%, {done / 1e9:.1f}/{expected / 1e9:.1f} GB). "
                    "Tugaguncha kuting — log: data/seamless_download.log"
                )
            raise FileNotFoundError(
                "SeamlessM4T v2 topilmadi. "
                "`scripts/download_models.py seamless` ni ishga tushiring."
            )
        import torch

        from backend.services.gpu_guard import configure_torch_cudnn, wait_for_gpus

        configure_torch_cudnn()
        wait_for_gpus(need_mb=3200, timeout_s=120.0)
        _processor_cls, model_cls = _seamless_classes()
        self._processor = None
        self._model = None
        empty_accelerator_cache()

        logger.info("SeamlessM4T v2 yuklanmoqda: %s", folder)
        self._processor = _load_seamless_processor(folder)

        prefer_gpu = self._device in {"cuda", "mps"}
        dtype = torch.float16 if prefer_gpu else torch.float32
        device = self._device if prefer_gpu else "cpu"
        try:
            self._place_model(model_cls, folder, dtype, device)
        except Exception as exc:
            if prefer_gpu and _is_oom(exc):
                logger.warning("Seamless %s ga sig'madi, CPU da yuklanadi: %s", device, exc)
                self._model = None
                empty_accelerator_cache()
                self._place_model(model_cls, folder, torch.float32, "cpu")
                self._device = "cpu"
            else:
                self._processor = None
                self._model = None
                empty_accelerator_cache()
                raise
        self._model.eval()
        logger.info("SeamlessM4T v2 yuklandi (qurilma=%s)", self._device)

    def _maybe_move_to_roomy_gpu(self) -> None:
        """Joriy karta band bo‘lsa — ikkinchi ko‘rinadigan kartaga o‘tadi."""
        import torch

        if self._model is None or not torch.cuda.is_available():
            return
        if getattr(self._model, "hf_device_map", None):
            return
        from backend.services.gpu_guard import gpu_rows, local_cuda_index, visible_gpu_indices

        by = {r["index"]: r for r in gpu_rows()}
        vis = visible_gpu_indices()
        if len(vis) < 2:
            return
        need = 2200
        try:
            cur = next(self._model.parameters()).device
        except Exception:
            return
        if cur.type != "cuda":
            return
        cur_local = int(cur.index or 0)
        cur_phys = vis[cur_local] if cur_local < len(vis) else vis[0]
        cur_free = (by.get(cur_phys) or {}).get("free_mb", 0)
        if cur_free >= need:
            return
        for phys in vis:
            if phys == cur_phys:
                continue
            if (by.get(phys) or {}).get("free_mb", 0) < need:
                continue
            loc = local_cuda_index(phys)
            if loc is None:
                continue
            dest = f"cuda:{loc}"
            logger.warning(
                "Seamless GPU %s band (%s MB) — %s ga o‘tkaziladi",
                cur_phys,
                cur_free,
                dest,
            )
            self.set_progress(8, "gpu_move", f"Ikkinchi videokartaga o‘tkazilmoqda…")
            try:
                self._model.to(dest)
                self._device = dest
                empty_accelerator_cache()
            except Exception as exc:
                logger.warning("GPU ko‘chirish ishlamadi: %s", exc)
            return

    def _place_model(self, model_cls, folder, dtype, device) -> None:
        import torch

        n_vis = int(torch.cuda.device_count()) if str(device).startswith("cuda") else 0
        if n_vis >= 2:
            try:
                per = "5GiB"
                max_memory = {i: per for i in range(n_vis)}
                max_memory["cpu"] = "16GiB"
                model = model_cls.from_pretrained(
                    str(folder),
                    local_files_only=True,
                    torch_dtype=dtype,
                    low_cpu_mem_usage=True,
                    device_map="auto",
                    max_memory=max_memory,
                )
                self._model = model
                self._device = "cuda"
                logger.info("Seamless ikki GPU da (device_map=auto, %s karta)", n_vis)
                return
            except Exception as exc:
                logger.warning("Seamless device_map=auto ishlamadi: %s — bitta GPU", exc)
                empty_accelerator_cache()
        model = model_cls.from_pretrained(
            str(folder),
            local_files_only=True,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )
        try:
            model.to(device)
        except Exception:
            del model
            empty_accelerator_cache()
            raise
        self._model = model

    def _transcribe_chunk(
        self,
        waveform,
        sample_rate: int,
        tgt_lang: str,
        max_new_tokens: int | None = None,
        with_score: bool = False,
    ) -> str | tuple[str, float | None]:
        import numpy as np
        import torch

        from backend.services.transcription_text import sanitize_transcription

        assert self._model is not None and self._processor is not None
        audio = np.squeeze(np.asarray(waveform, dtype="float32"))
        if sample_rate != AUDIO_SAMPLE_RATE:
            import librosa

            audio = librosa.resample(
                audio, orig_sr=sample_rate, target_sr=AUDIO_SAMPLE_RATE
            ).astype("float32")
            sample_rate = AUDIO_SAMPLE_RATE
        # Sukut / shovqin: Seamless gallyutsinatsiya qiladi — o‘tkazib yuboramiz
        rms = float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0
        if rms < 0.008:
            return ("", None) if with_score else ""
        try:
            inputs = self._processor(
                audio=audio, sampling_rate=sample_rate, return_tensors="pt"
            )
        except TypeError:
            inputs = self._processor(
                audios=audio, sampling_rate=sample_rate, return_tensors="pt"
            )
        device = next(self._model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items() if hasattr(v, "to")}
        token_limit = int(max_new_tokens or SEAMLESS_MAX_NEW_TOKENS)
        gen_kwargs: dict[str, Any] = dict(
            tgt_lang=tgt_lang,
            max_new_tokens=token_limit,
            # Decoder loop («исломии исломии…») ni kamaytirish
            repetition_penalty=1.25,
            no_repeat_ngram_size=4,
            do_sample=False,
            num_beams=1,
        )
        if with_score:
            gen_kwargs["return_dict_in_generate"] = True
            gen_kwargs["output_scores"] = True
        try:
            with torch.inference_mode():
                out = self._model.generate(**inputs, **gen_kwargs)
        except Exception as exc:
            from backend.services.gpu_guard import (
                disable_cudnn,
                is_cuda_capacity_error,
                is_cudnn_error,
            )

            msg = str(exc).lower()
            if device.type == "cuda" and is_cudnn_error(exc):
                logger.warning("Seamless cuDNN xatosi — cuDNN o‘chirib qayta: %s", exc)
                disable_cudnn()
                empty_accelerator_cache()
                with torch.inference_mode():
                    out = self._model.generate(**inputs, **gen_kwargs)
            elif device.type == "cuda" and is_cuda_capacity_error(exc):
                moved = False
                n_vis = int(torch.cuda.device_count())
                if n_vis >= 2:
                    alt = "cuda:1" if str(device) in {"cuda", "cuda:0"} else "cuda:0"
                    logger.warning(
                        "Seamless %s sig‘madi — ikkinchi kartaga (%s): %s",
                        device,
                        alt,
                        exc,
                    )
                    try:
                        self._model.to(alt)
                        self._device = alt
                        empty_accelerator_cache()
                        inputs = {
                            k: (v.to(alt) if hasattr(v, "to") else v)
                            for k, v in inputs.items()
                        }
                        with torch.inference_mode():
                            out = self._model.generate(**inputs, **gen_kwargs)
                        moved = True
                    except Exception as exc2:
                        logger.warning("Ikkinchi GPU ham ishlamadi: %s", exc2)
                if not moved:
                    logger.warning(
                        "Seamless CUDA xatosi — model CPU ga ko‘chiriladi: %s",
                        exc,
                    )
                    self._model.to("cpu")
                    self._device = "cpu"
                    empty_accelerator_cache()
                    inputs = {
                        k: (v.to("cpu") if hasattr(v, "to") else v)
                        for k, v in inputs.items()
                    }
                    with torch.inference_mode():
                        out = self._model.generate(**inputs, **gen_kwargs)
            else:
                # Ba'zi versiyalarda no_repeat_ngram_size qo'llab-quvvatlanmasligi mumkin
                if "no_repeat_ngram" in msg or "unexpected" in msg:
                    gen_kwargs.pop("no_repeat_ngram_size", None)
                    gen_kwargs.pop("repetition_penalty", None)
                    with torch.inference_mode():
                        out = self._model.generate(**inputs, **gen_kwargs)
                else:
                    raise
        mean_lp: float | None = None
        if with_score and hasattr(out, "sequences"):
            tokens = out.sequences
            mean_lp = _mean_token_logprob(tokens, getattr(out, "scores", None) or ())
        elif hasattr(out, "sequences"):
            tokens = out.sequences
        else:
            tokens = out
        text = sanitize_transcription(
            self._processor.batch_decode(tokens, skip_special_tokens=True)[0] or ""
        )
        return (text, mean_lp) if with_score else text


seamless_service = SeamlessService()
