"""
Hujjatlarni qayta ishlash quvuri (pipeline).

Navbatdan (SQLite status=pending) fayl olinadi va:
    1. Audio/video  -> ASR transkripsiya -> original_text
    2. Hujjat/rasm  -> OCR/parser        -> original_text
    3. Matn bo'lsa  -> Gemma xulosa + NLLB o'zbekcha tarjima

Ish sinxron (CPU/GPU), FastAPI event loop ni bloklamaslik uchun
thread pool da ishlaydi. Bir vaqtda faqat bitta fayl — VRAM/RAM tejash.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Callable

from backend.config import (
    AUDIO_CHUNK_SECONDS,
    AUDIO_EXTENSIONS,
    IMAGE_EXTENSIONS,
    TRANSLATE_CHUNK_CHARS,
    USE_MODEL_SERVERS,
    VIDEO_EXTENSIONS,
    empty_accelerator_cache,
    is_junk_enqueue_name,
    resolve_asr_model_key,
)
from backend.database import (
    folder_ai_config_for_country,
    folder_asr_model_for_country,
    get_all_settings,
    get_document,
    list_pending_documents,
    public_document,
    queue_counts,
    update_document,
)
from backend.services.ai_client import (
    ServiceNotConfiguredError,
    ai_client,
    is_local_endpoint,
)
from backend.services.ai_settings import (
    SERVICE_NOT_CONFIGURED,
    is_service_ready,
    resolve_country_ai,
    resolve_service_config,
)
from backend.services.llm_rpc import llm_rpc
from backend.services.ocr_parser import ocr_parser
from backend.services.nllb_service import src_lang_for_country
from backend.services.script_normalize import rewrite_transcription
from backend.services.seamless_rpc import seamless_rpc
from backend.services.transcription_text import (
    looks_like_broken_transcription,
    pick_better_transcription,
    salvage_transcription,
    sanitize_transcription,
    usable_transcription,
)
from backend.services.translation_rpc import translate_text
from backend.services.worker_control import start_worker, stop_worker, worker_spec
from backend.services.translation_text import (
    clean_summary_output,
    clean_translation_output,
    collapse_translation_repeats,
    fix_proper_nouns,
    iter_document_units,
    join_document_units,
    looks_degenerate,
    looks_like_cyrillic,
    looks_like_english,
    looks_truncated,
    normalize_caps_for_translation,
    pick_translation,
    restore_caps,
    split_for_translation,
)

logger = logging.getLogger(__name__)

NotifyFn = Callable[[str, dict], None]

# NLLB uzun kiritmada oxirgi jumlalarni tashlaydi — qisqargan bo'lak shu
# o'lchamda maydalanib qayta yuboriladi.
TRANSLATE_RETRY_CHARS = 220
TRANSLATE_RETRY_MIN_CHARS = 90

_ASR_WORKERS = {"seamless"}
# Matn modellari: faqat BIR XIL GPU dagi workerlar to'xtatiladi (multi-GPU da
# Gemma/NLLB Seamless bilan birga ishlashi mumkin).
_TEXT_WORKERS = {"nllb", "translategemma", "gemma"}
_ALL_GPU_WORKERS = _ASR_WORKERS | _TEXT_WORKERS | {"surya", "tts"}


def _workers_sharing_gpu(worker_id: str) -> set[str]:
    """Shu worker bilan umumiy GPU dagi boshqa workerlar."""
    from backend.services.worker_control import workers_sharing_gpu

    return workers_sharing_gpu(worker_id)


def _stop_gpu_peers(worker_id: str) -> None:
    """Faqat bir xil kartadagi workerlarni to'xtatadi — boshqa GPU lar ishlayveradi."""
    from backend.services.worker_control import stop_gpu_peers

    stop_gpu_peers(worker_id)


def _start_worker_ready(worker_id: str, timeout: float = 60.0) -> bool:
    """Workerni ko'taradi va porti ochilishini kutadi."""
    if not USE_MODEL_SERVERS:
        return False
    try:
        from backend.services.worker_control import prepare_worker_for_job

        res = prepare_worker_for_job(worker_id, free_peers=False, timeout=timeout)
        return bool(res.get("ok"))
    except Exception as exc:
        logger.debug("%s worker ni ko'tarib bo'lmadi: %s", worker_id, exc)
        return False


def _start_text_worker(worker_id: str) -> None:
    """Tarjima/xulosa workerini ko'taradi (ASR dan keyin to'xtatilgan bo'lishi mumkin)."""
    _start_worker_ready(worker_id)


def _endpoint_host(endpoint: str) -> str:
    """Manzildan faqat host qoladi — hujjatda uzun URL ko'rinmasin."""
    raw = (endpoint or "").split("//", 1)[-1]
    return raw.split("/", 1)[0] or endpoint


def _stop_worker_quietly(worker_id: str) -> None:
    """Workerni videokartani bo'shatish uchun to'xtatadi; ishlamayotgan bo'lsa jim."""
    try:
        result = stop_worker(worker_id)
    except Exception as exc:
        logger.debug("%s worker ni to'xtatib bo'lmadi: %s", worker_id, exc)
        return
    if not result.get("already"):
        logger.info("%s worker to'xtatildi — videokarta bo'shatildi", worker_id)


class PipelineCancelled(Exception):
    """Foydalanuvchi jarayonni to‘xtatdi."""


class DocumentPipeline:
    """
    Bir oqimli ishlovchi.

    `notify(event, payload)` — WebSocket orqali UI ni yangilash uchun.
    """

    def __init__(self) -> None:
        self._busy = threading.Lock()
        self._notify: NotifyFn | None = None
        self._asr_fatal_pause: str | None = None
        self._stop = threading.Event()
        self._abandoned: set[int] = set()
        self._current_id: int | None = None
        self._current_path: Path | None = None

    def request_stop(self) -> dict:
        """Navbatdagi fayllarni to‘xtatadi. Joriy bosqich tugashi bilan ish ham to‘xtaydi."""
        from backend.database import cancel_pending_documents

        self._stop.set()
        stopped_ids = cancel_pending_documents("To‘xtatildi")
        for doc_id in stopped_ids:
            fresh = get_document(doc_id)
            if fresh:
                self._emit("document_updated", fresh)
        try:
            from backend.services.lan_browse import pause_lan_sync

            pause_lan_sync()
        except Exception:
            logger.exception("LAN sinxron to‘xtamadi")
        self._emit("queue_status", queue_counts())
        return {
            "stopped_pending": len(stopped_ids),
            "stop_requested": True,
        }

    def abandon(self, doc_id: int) -> None:
        """O‘chirilgan hujjatning joriy ishini keyingi bosqichda to‘xtatadi."""
        self._abandoned.add(int(doc_id))

    def _raise_if_stopped(self) -> None:
        if self._current_id is not None and self._current_id in self._abandoned:
            raise PipelineCancelled("Fayl o‘chirildi")
        if self._current_path is not None and not self._current_path.is_file():
            raise PipelineCancelled("Fayl o‘chirildi")
        if self._stop.is_set():
            raise PipelineCancelled("To‘xtatildi")

    def set_notify(self, callback: NotifyFn | None) -> None:
        """UI ga hodisa yuborish funksiyasini bog'laydi."""
        self._notify = callback

    @staticmethod
    def _is_fatal_asr_error(exc: BaseException) -> bool:
        msg = str(exc).lower()
        needles = (
            "tiktoken",
            "protobuf",
            "sentencepiece",
            "no module named",
            "tokenizer yuklanmadi",
            "seamless tokenizer",
            "could not import module",
        )
        return any(n in msg for n in needles)

    def _fail_pending_media(self, country: str, message: str) -> int:
        """Bir xil fatal ASR xatosida qolgan audio/video pendinglarni darhol error qiladi."""
        from backend.config import AUDIO_EXTENSIONS, VIDEO_EXTENSIONS

        media_ext = AUDIO_EXTENSIONS | VIDEO_EXTENSIONS
        count = 0
        for row in list_pending_documents():
            if country and str(row.get("country") or "") != country:
                continue
            path = Path(str(row.get("filepath") or ""))
            if path.suffix.lower() not in media_ext:
                continue
            update_document(
                int(row["id"]),
                status="error",
                pipeline_stage="error",
                error_message=message[:2000],
            )
            fresh = get_document(int(row["id"]))
            if fresh:
                self._emit("document_updated", fresh)
            count += 1
        if count:
            self._emit("queue_status", queue_counts())
            logger.error(
                "Fatal ASR — %s ta pending media error qilindi [%s]: %s",
                count,
                country or "*",
                message[:200],
            )
        return count

    def process_next(self) -> bool:
        """
        Navbatdagi birinchi pending faylni ishlaydi.

        Returns:
            True — biror fayl olindi (muvaffaqiyat yoki xato).
            False — navbat bo'sh.
        """
        from backend.database import reclaim_stale_processing

        try:
            n = reclaim_stale_processing()
            if n:
                logger.warning("%s ta tiqilib qolgan processing qayta navbatga olindi", n)
        except Exception:
            logger.exception("stale processing reclaim xatosi")

        if self._stop.is_set():
            self._stop.clear()
            return False
        pending = list_pending_documents()
        if not pending:
            return False
        # Hozir ishlayotgan hujjatni qayta olmaslik (stale emas, faqat pending)
        doc = next((d for d in pending if d.get("status") == "pending"), None)
        if doc is None:
            # Faqat stale processing qayta ochilgan
            doc = pending[0]
        self.process_document(int(doc["id"]))
        return True

    def process_document(self, doc_id: int) -> dict | None:
        """
        Bitta hujjatni to'liq qayta ishlaydi (OCR/ASR + LLM).

        Bir vaqtda faqat bitta chaqiriq — GPU xotirasi uchun muhim.
        """
        with self._busy:
            doc = get_document(doc_id)
            if doc is None:
                return None

            settings = get_all_settings()
            fallback = settings.get("llm_model", "gemma-4")
            summary_key = settings.get("llm_summary_model") or fallback
            translate_key = settings.get("llm_translate_model") or "nllb-200"
            country = str(doc.get("country") or "")
            country_ai = resolve_country_ai(
                settings, folder_ai_config_for_country(country), country
            )
            asr_lang = country_ai["transcription_lang"] or settings.get("asr_language") or "auto"
            folder_asr = folder_asr_model_for_country(country)
            asr_model = resolve_asr_model_key(folder_asr or settings.get("asr_model", ""))
            quant = settings.get("quantization", "auto")
            ocr_model = settings.get("ocr_model") or "surya"
            summary_api_model = country_ai["summarization_model"]
            translate_api_model = country_ai["translation_model"]
            ocr_api_model = country_ai["ocr_model"]

            path = Path(str(doc.get("filepath") or ""))
            is_media = path.suffix.lower() in AUDIO_EXTENSIONS | VIDEO_EXTENSIONS
            self._current_id = doc_id
            self._current_path = path

            try:
                self._raise_if_stopped()
                update_document(
                    doc_id,
                    status="processing",
                    pipeline_stage="extract",
                    error_message="",
                )
                self._emit("document_updated", get_document(doc_id))
                self._emit("queue_status", queue_counts())
                self._raise_if_stopped()
                result = self._run(
                    doc,
                    summary_key,
                    translate_key,
                    asr_lang,
                    quant,
                    ocr_model,
                    asr_model,
                    summary_api_model,
                    translate_api_model,
                    ocr_api_model,
                )
                update_document(
                    doc_id,
                    **result,
                    status="done",
                    pipeline_stage="done",
                    error_message="",
                )
                self._asr_fatal_pause = None
                logger.info("Tayyor: %s", doc.get("filename"))
            except PipelineCancelled as exc:
                msg = str(exc).strip() or "To‘xtatildi"
                logger.info("%s: %s", msg, doc.get("filename"))
                if get_document(doc_id) is not None:
                    update_document(
                        doc_id,
                        status="error",
                        pipeline_stage="error",
                        error_message=msg,
                    )
            except Exception as exc:
                logger.exception("Qayta ishlash xatosi (%s): %s", doc.get("filename"), exc)
                err_msg = str(exc)[:2000]
                update_document(
                    doc_id,
                    status="error",
                    pipeline_stage="error",
                    error_message=err_msg,
                )
                if is_media and self._is_fatal_asr_error(exc) and not self._asr_fatal_pause:
                    self._asr_fatal_pause = err_msg
                    self._fail_pending_media(country, err_msg)
                    # Keyingi reprocess / yangi urinish uchun pauzani ochiq qoldirmaymiz
                    self._asr_fatal_pause = None
            finally:
                self._current_id = None
                self._current_path = None
                self._abandoned.discard(doc_id)
                empty_accelerator_cache()

            fresh = get_document(doc_id)
            self._emit("document_updated", fresh)
            self._emit("queue_status", queue_counts())
            return public_document(fresh)

    def _run(
        self,
        doc: dict,
        summary_key: str,
        translate_key: str,
        asr_lang: str,
        quant: str,
        ocr_model: str = "surya",
        asr_model: str = "seamless-m4t-v2",
        summary_api_model: str = "",
        translate_api_model: str = "",
        ocr_api_model: str = "",
    ) -> dict:
        """
        Fayl turiga qarab OCR yoki ASR, so'ng Gemma xulosa + NLLB tarjima.

        Returns:
            Bazaga yoziladigan maydonlar (status siz).
        """
        self._raise_if_stopped()
        path = Path(doc["filepath"])
        if not path.is_file():
            raise FileNotFoundError(f"Fayl yo'qolgan: {path}")

        suffix = path.suffix.lower()
        is_media = suffix in AUDIO_EXTENSIONS or suffix in VIDEO_EXTENSIONS

        original = ""
        transcription = ""
        broken_speech = False
        asr_used = asr_model

        if is_media:
            if is_junk_enqueue_name(path.name):
                raise RuntimeError(
                    "Oraliq audio segment (audio_segment_*) — navbatga olinmaydi."
                )
            from backend.services.ai_client import _audio_duration

            duration = float(_audio_duration(path) or 0.0)
            if duration > 0:
                logger.info(
                    "Audio %.0f daqiqa — Seamless %.0fs bo‘laklarda to‘liq ishlanadi",
                    duration / 60.0,
                    float(AUDIO_CHUNK_SECONDS),
                )
            transcription, asr_used = self._transcribe(
                path,
                language=asr_lang,
                asr_model=asr_model,
                country=str(doc.get("country") or ""),
            )
            transcription = sanitize_transcription(transcription)
            # Lokal Seamless uchun agressiv «hallucination» kesish — tojik/o‘zbek
            # qisqa so‘zlarini yeb qo‘ymasligi kerak. Faqat aniq buzilganda salvage.
            broken_speech = looks_like_broken_transcription(transcription)
            if broken_speech:
                salvaged = salvage_transcription(transcription)
                if usable_transcription(salvaged):
                    transcription = salvaged
                    broken_speech = looks_like_broken_transcription(transcription)
                elif usable_transcription(transcription):
                    # Asl matn hali ham foydali — salvage qilib yo‘qotmaymiz
                    broken_speech = False
            if not broken_speech:
                transcription = rewrite_transcription(
                    transcription,
                    str(doc.get("country") or ""),
                )
            original = transcription
        else:
            original = self._extract_text(
                path,
                ocr_model=ocr_model,
                api_model=ocr_api_model,
                country=str(doc.get("country") or ""),
            )
            # Rasm bo'lsa va matn bo'sh — foydalanuvchiga tushunarli xabar
            if not original.strip() and suffix in IMAGE_EXTENSIONS:
                raise RuntimeError(
                    "Rasmdan matn ajratilmadi. Surya OCR ishlayotganini tekshiring. "
                    "Rasmda aniq matn borligini ham ko‘ring."
                )

        # LLM xato bersa ham asl matn UI da qolsin
        update_document(
            int(doc["id"]),
            original_text=original,
            transcription=transcription,
            asr_language=asr_lang if is_media else "",
            pipeline_stage="summarize" if original.strip() else "extract",
        )
        self._emit("document_updated", get_document(int(doc["id"])))

        if broken_speech:
            # Oldingi urinishdan qolgan xulosa/tarjima ko'rinib turmasin
            update_document(int(doc["id"]), summary="", translation_uz="", model_used="")
            self._emit("document_updated", get_document(int(doc["id"])))
            raise RuntimeError(
                "Transkripsiya API nutqni tanimadi — matn bo‘g‘in parchalariga "
                "bo‘linib ketgan. Xulosa va tarjima qilinmadi. Audio sifatini yoki "
                "Sozlamalardagi Transkripsiya API sini (til/model) tekshiring."
            )

        summary = ""
        translation = ""
        model_used = ""

        if original.strip():
            self._raise_if_stopped()
            summary = self._finalize_summary(
                self._summarize(
                    original,
                    summary_key,
                    quant,
                    api_model=summary_api_model,
                    country=str(doc.get("country") or ""),
                ),
                country=str(doc.get("country") or ""),
                translate_key=translate_key,
                translate_api_model=translate_api_model,
            )
            update_document(
                int(doc["id"]),
                summary=summary,
                pipeline_stage="translate",
            )
            self._emit("document_updated", get_document(int(doc["id"])))
            self._raise_if_stopped()
            translation = self._translate_document(
                original,
                country=str(doc.get("country") or ""),
                doc_id=int(doc["id"]),
                translate_key=translate_key,
                src_lang=src_lang_for_country(
                    str(doc.get("country") or ""),
                    asr_lang if is_media else "",
                ),
                api_model=translate_api_model,
            )
            # Kirill asl matnni xulosalash yil-so'z va voqeani buzadi.
            # Tayyor o'zbek tarjimadan qayta yoziladi.
            if looks_like_cyrillic(original) and (translation or "").strip():
                summary = self._finalize_summary(
                    self._summarize(
                        translation,
                        summary_key,
                        quant,
                        api_model=summary_api_model,
                        country=str(doc.get("country") or ""),
                    ),
                    country=str(doc.get("country") or ""),
                    translate_key=translate_key,
                    translate_api_model=translate_api_model,
                )
                update_document(int(doc["id"]), summary=summary)
                self._emit("document_updated", get_document(int(doc["id"])))
            model_used = (
                f"{asr_used} + {summary_key} + {translate_key}"
                if is_media
                else f"{summary_key} + {translate_key}"
            )
        elif is_media:
            raise RuntimeError("Transkripsiya bo'sh. ASR modelini tekshiring.")

        return {
            "original_text": original,
            "transcription": transcription,
            "summary": summary,
            "translation_uz": translation,
            "model_used": model_used,
            "asr_language": asr_lang if is_media else "",
        }

    def _finalize_summary(
        self,
        summary: str,
        country: str,
        translate_key: str = "nllb-200",
        translate_api_model: str = "",
    ) -> str:
        """Xulosani tozalaydi; inglizcha/kirill chiqsa tanlangan model bilan lotinga o'giradi."""
        text = clean_summary_output(summary)
        if not text:
            return ""
        src = ""
        if looks_like_english(text):
            src = "eng_Latn"
        elif looks_like_cyrillic(text):
            src = src_lang_for_country(country) or "auto"
        if src:
            logger.info("Xulosa %s — %s orqali o'zbek lotiniga o'giriladi", src, translate_key)
            text = clean_summary_output(
                self._translate_full(
                    text,
                    src_lang=src,
                    country=country,
                    translate_key=translate_key,
                    api_model=translate_api_model,
                )
            )
        return text

    def _summarize(
        self,
        text: str,
        summary_key: str,
        quant: str,
        api_model: str = "",
        country: str = "",
    ) -> str:
        """Sozlamadagi Xulosa API; sozlanmagan bo'lsa — aniq ogohlantirish."""
        settings = get_all_settings()
        if is_service_ready(settings, "summarization", country=country):
            try:
                return ai_client.summarize(text, model=api_model, country=country)
            except ServiceNotConfiguredError:
                raise
            except Exception as exc:
                cfg = resolve_service_config(settings, "summarization", country=country)
                if cfg.get("endpoint") and not is_local_endpoint(cfg["endpoint"]):
                    raise
                logger.warning("Xulosa API ishlamadi, mahalliy model: %s", exc)
        else:
            raise ServiceNotConfiguredError(SERVICE_NOT_CONFIGURED)
        _start_text_worker("gemma")
        return llm_rpc.summarize(text, summary_key, quant)

    def _transcribe(
        self,
        path: Path,
        language: str,
        asr_model: str,
        country: str,
    ) -> tuple[str, str]:
        """
        Sozlamadagi tashqi Transkripsiya API asosiy; u yaroqsiz matn qaytarsa
        yoki sozlanmagan bo'lsa — shu kompyuterdagi Seamless.

        Matn va uni bergan manba nomini qaytaradi (hujjatdagi "model" ustuni).
        """
        settings = get_all_settings()
        cfg = resolve_service_config(settings, "transcription", language, country)
        endpoint = cfg.get("endpoint") or ""
        if not endpoint or is_local_endpoint(endpoint):
            return self._transcribe_local(path, language, asr_model, country), asr_model

        api_label = f"transkripsiya API ({_endpoint_host(endpoint)})"
        remote = ""
        try:
            remote = salvage_transcription(
                ai_client.transcribe(path, language=language, country=country)
            )
        except Exception as exc:
            logger.warning("Transkripsiya API ishlamadi (%s), lokal Seamless sinaladi", exc)
        if remote and not looks_like_broken_transcription(remote):
            return remote, api_label
        if remote and usable_transcription(remote):
            logger.info("Transkripsiya API tozalandi (%s belgi) — xulosa uchun yetadi", len(remote))
            return remote, api_label

        reason = "bo'sh javob" if not remote else "nutq tanilmagan matn"
        logger.warning("Transkripsiya API %s berdi — lokal modelga o'tiladi", reason)
        local = ""
        try:
            local = salvage_transcription(
                self._transcribe_local(path, language, asr_model, country)
            )
        except Exception as exc:
            logger.warning("Lokal Seamless ham ishlamadi: %s", exc)
            if remote and usable_transcription(remote):
                return remote, api_label
            if remote:
                return remote, api_label
            raise
        if local and not looks_like_broken_transcription(local):
            logger.info("Lokal Seamless matni ishlatiladi (%s belgi)", len(local))
            return local, asr_model
        picked = pick_better_transcription(local, remote)
        if picked:
            source = asr_model if picked == local else api_label
            return picked, source
        return (remote, api_label) if remote else (local, asr_model)

    def _transcribe_local(
        self,
        path: Path,
        language: str,
        asr_model: str,
        country: str = "",
    ) -> str:
        """
        Shu kompyuterdagi ASR.

        - faster-whisper: VAD Cascade → Resemble-Enhance (cuda:0) → Whisper (cuda:1)
        - boshqa / default: SeamlessM4T v2
        """
        key = (asr_model or "").strip().lower()
        if key in {"faster-whisper", "whisper", "whisper-vad"}:
            from backend.services.audio_asr_pipeline import audio_asr_pipeline

            logger.info(
                "Lokal ASR: Faster-Whisper pipeline (VAD + Resemble) — %s",
                path.name,
            )
            return audio_asr_pipeline.transcribe(path, language=language)

        worker = "seamless"
        if USE_MODEL_SERVERS:
            _stop_gpu_peers(worker)
            if not _start_worker_ready(worker, timeout=180.0):
                logger.warning("Seamless worker 180s ichida tayyor bo‘lmadi")
        try:
            return seamless_rpc.transcribe(path, language=language, country=country)
        finally:
            # Faqat xulosa/tarjima SHU kartani talab qilsa Seamless ni yopamiz
            if USE_MODEL_SERVERS and self._local_text_model_needed(country):
                from backend.config import worker_cuda_visible_devices

                seam_gpu = worker_cuda_visible_devices(worker)
                needs_same = False
                for text_w in _TEXT_WORKERS:
                    if worker_cuda_visible_devices(text_w) == seam_gpu and seam_gpu is not None:
                        needs_same = True
                        break
                if needs_same:
                    _stop_worker_quietly(worker)

    @staticmethod
    def _local_text_model_needed(country: str) -> bool:
        """Tarjima yoki xulosa shu kompyuterda ishlaydimi."""
        settings = get_all_settings()
        for service in ("translation", "summarization"):
            endpoint = resolve_service_config(settings, service, country=country).get("endpoint") or ""
            if endpoint and is_local_endpoint(endpoint):
                return True
        return False

    def _extract_text(self, path: Path, ocr_model: str, api_model: str = "", country: str = "") -> str:
        """
        Rasm/PDF: Sozlamada tashqi OCR API ko'rsatilgan bo'lsa — u orqali,
        aks holda shu kompyuterdagi Surya. Matn/Word — har doim lokal parser.
        """
        suffix = path.suffix.lower()
        is_scan = suffix in IMAGE_EXTENSIONS | {".pdf"}
        engine = "surya" if is_scan else (ocr_model or "surya")
        if is_scan:
            remote = self._remote_ocr(path, api_model, country)
            if remote:
                return remote
            if USE_MODEL_SERVERS:
                # Faqat Surya bilan bir GPU dagi workerlar (odatda Seamless)
                _stop_gpu_peers("surya")
                _start_worker_ready("surya")
        return ocr_parser.extract(path, engine=engine)

    @staticmethod
    def _remote_ocr(path: Path, api_model: str, country: str) -> str:
        """Tashqi OCR API. Sozlanmagan yoki ishlamasa bo'sh satr (lokal Surya ishlatiladi)."""
        cfg = resolve_service_config(get_all_settings(), "ocr", country=country)
        endpoint = cfg.get("endpoint") or ""
        if not endpoint or is_local_endpoint(endpoint):
            return ""
        try:
            text = ai_client.ocr(path, model=api_model, country=country)
        except Exception as exc:
            logger.warning("Tashqi OCR API ishlamadi (%s) — lokal Surya ishlatiladi", exc)
            return ""
        if text.strip():
            return text
        logger.warning("Tashqi OCR API bo'sh matn qaytardi — lokal Surya ishlatiladi")
        return ""

    def _translate_piece(
        self,
        text: str,
        src_lang: str,
        country: str,
        translate_key: str,
        api_model: str = "",
    ) -> str:
        settings = get_all_settings()
        cfg = resolve_service_config(settings, "translation", country=country)
        endpoint = cfg.get("endpoint") or ""
        if endpoint and not is_local_endpoint(endpoint):
            return ai_client.translate(
                text, source_lang=src_lang, country=country, model=api_model
            )
        if is_service_ready(settings, "translation", country=country):
            if (translate_key or "").strip().lower().startswith("translategemma"):
                _start_text_worker("translategemma")
            _start_text_worker("nllb")
            return translate_text(
                text, src_lang=src_lang, country=country, model_key=translate_key
            )
        raise ServiceNotConfiguredError(SERVICE_NOT_CONFIGURED)

    def _translate_full(
        self,
        text: str,
        src_lang: str,
        country: str,
        translate_key: str,
        api_model: str = "",
    ) -> str:
        """Uzun matnni birlik-birlik tarjima qiladi (xulosa uchun)."""
        units = iter_document_units(text, TRANSLATE_CHUNK_CHARS)
        if not units:
            return ""
        done = []
        for chunk, sep in units:
            self._raise_if_stopped()
            done.append(
                (
                    self._translate_unit(
                        chunk,
                        src_lang=src_lang,
                        country=country,
                        translate_key=translate_key,
                        api_model=api_model,
                    )
                    or chunk,
                    sep,
                )
            )
        return join_document_units(done)

    def _translate_unit(
        self,
        chunk: str,
        src_lang: str,
        country: str,
        translate_key: str,
        api_model: str = "",
    ) -> str:
        """
        Bitta bo'lakni tarjima qiladi va natijani tekshiradi.

        Uchta nosozlik ustidan ishlanadi: BOSH HARFLI matnda nomlar buziladi,
        uzun kiritmada oxirgi jumlalar tashlab ketiladi, ba'zan model bir
        iborani aylanib takrorlaydi. Nosoz bo'lsa bo'lak maydalanib qayta
        yuboriladi va sog'lom variant tanlanadi.
        """
        source, was_caps = normalize_caps_for_translation(chunk)
        best = self._translate_checked(
            source,
            names_from=chunk,
            src_lang=src_lang,
            country=country,
            translate_key=translate_key,
            api_model=api_model,
        )
        if not self._needs_retry(source, best):
            return restore_caps(best) if was_caps else best

        for limit in (TRANSLATE_RETRY_CHARS, TRANSLATE_RETRY_MIN_CHARS):
            parts = split_for_translation(source, limit)
            if len(parts) < 2:
                continue
            logger.info(
                "Tarjima nosoz (%s→%s belgi), %s bo'lakka bo'linadi",
                len(source),
                len(best),
                len(parts),
            )
            pieces = [
                self._translate_checked(
                    part,
                    names_from=part,
                    src_lang=src_lang,
                    country=country,
                    translate_key=translate_key,
                    api_model=api_model,
                )
                or part
                for part in parts
            ]
            candidate = collapse_translation_repeats(" ".join(p for p in pieces if p))
            best = pick_translation(source, best, candidate)
            if not self._needs_retry(source, best):
                break
        return restore_caps(best) if was_caps else best

    def _translate_checked(
        self,
        text: str,
        names_from: str,
        src_lang: str,
        country: str,
        translate_key: str,
        api_model: str = "",
    ) -> str:
        """Tarjima + tozalash + atoqli nomlar + takrorlarni qisqartirish."""
        raw = self._translate_piece(
            text,
            src_lang=src_lang,
            country=country,
            translate_key=translate_key,
            api_model=api_model,
        )
        cleaned = fix_proper_nouns(names_from, clean_translation_output(raw))
        return collapse_translation_repeats(cleaned)

    @staticmethod
    def _needs_retry(source: str, output: str) -> bool:
        return looks_truncated(source, output) or looks_degenerate(source, output)

    def _translate_document(
        self,
        original: str,
        country: str,
        doc_id: int,
        translate_key: str = "nllb-200",
        src_lang: str = "auto",
        api_model: str = "",
    ) -> str:
        """
        Asl hujjatni to'liq, paragraf-paragraf o'zbek lotiniga o'giradi.

        Xulosa ishlatilmaydi. Bo'sh qatorlar, ro'yxat va adabiyotlar saqlanadi.
        """
        units = iter_document_units(original, TRANSLATE_CHUNK_CHARS)
        if not units:
            return ""
        done: list[tuple[str, str]] = []
        for idx, (chunk, sep) in enumerate(units, start=1):
            piece = self._translate_unit(
                chunk,
                src_lang=src_lang or "auto",
                country=country,
                translate_key=translate_key,
                api_model=api_model,
            )
            done.append((piece or chunk, sep))
            if idx == 1 or idx % 5 == 0 or idx == len(units):
                update_document(
                    doc_id,
                    translation_uz=join_document_units(done),
                    pipeline_stage="translate",
                )
                self._emit("document_updated", get_document(doc_id))
                logger.info("Tarjima %s/%s", idx, len(units))
        return clean_translation_output(join_document_units(done))

    def _emit(self, event: str, payload: dict | None) -> None:
        """Xavfsiz notify — xato UI ni to'xtatmasin."""
        if self._notify is None or payload is None:
            return
        try:
            if event.startswith("document"):
                payload = public_document(payload) or payload
            self._notify(event, payload)
        except Exception:
            logger.exception("notify xatosi: %s", event)


pipeline = DocumentPipeline()
