"""
FastAPI kirish nuqtasi va API marshrutlari.

Ishga tushirish (loyiha ildizidan):
    uvicorn backend.main:app --host 127.0.0.1 --port 8000

100% offline: config importi HF_HUB_OFFLINE ni o'rnatadi.
Frontend CDN ishlatmaydi — /static orqali lokal CSS/JS beriladi.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

# Loyiha ildizini PYTHONPATH ga qo'shish (to'g'ridan-to'g'ri python backend/main.py)
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from starlette.requests import Request

from backend.config import (
    ASR_LANGUAGES,
    AUDIO_EXTENSIONS,
    COUNTRIES,
    COUNTRY_KEYS,
    DATA_DIR,
    DOCUMENTS_PAGE_SIZE,
    FRONTEND_DIR,
    HOST,
    PORT,
    QUEUE_POLL_INTERVAL,
    SEAMLESS_SERVER_URL,
    SUPPORTED_EXTENSIONS,
    TTS_CACHE_DIR,
    VIDEO_EXTENSIONS,
    WATCHED_DIR,
    browse_directory,
    device_info,
    ensure_runtime_dirs,
    list_available_asr_models,
    list_available_llm_models,
    list_available_ocr_models,
    list_available_translation_models,
    resolve_tts_lang,
)
from backend.database import (
    country_file_stats,
    country_type_stats,
    cleanup_stray_documents,
    cleanup_junk_enqueue_documents,
    delete_document,
    update_folder_ai_config,
    update_folder_asr_model,
    get_all_settings,
    get_document,
    init_db,
    list_documents,
    list_home_by_country,
    document_flow_steps,
    list_pipeline_live,
    mark_reprocess,
    public_document,
    queue_counts,
    set_setting,
)
from backend.pipeline import pipeline
from backend.services.ai_client import ServiceNotConfiguredError, ai_client
from backend.services.ai_settings import (
    AI_SERVICE_IDS,
    SERVICE_NOT_CONFIGURED,
    TRANSCRIPTION_LANGS,
    dumps_ai_services,
    merge_ai_services,
    merge_country_services,
    parse_ai_services,
    parse_country_services,
    public_settings,
    resolve_service_config,
)
from backend.services.llm_rpc import llm_rpc
from backend.services.model_health import collect_worker_health, health_summary
from backend.services.worker_control import (
    REQUIRED_PIPELINE_WORKERS,
    start_required_workers,
    start_worker,
    stop_worker,
    worker_spec,
)
from backend.services.nllb_rpc import nllb_rpc
from backend.services.tts_rpc import tts_rpc
from backend.services import rag_service
from backend.services.watcher_service import watcher_service

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("local_doc_platform")


# ---------------------------------------------------------------------------
# WebSocket xona — real-time kartalar
# ---------------------------------------------------------------------------

class ConnectionHub:
    """Ulangan brauzerlarga JSON hodisalar yuboradi."""

    def __init__(self) -> None:
        self._clients: set[WebSocket] = set()
        self._lock = asyncio.Lock()
        self.loop: asyncio.AbstractEventLoop | None = None

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        async with self._lock:
            self._clients.add(ws)

    async def disconnect(self, ws: WebSocket) -> None:
        async with self._lock:
            self._clients.discard(ws)

    async def broadcast(self, event: str, payload: Any) -> None:
        message = {"type": event, "payload": payload}
        async with self._lock:
            dead: list[WebSocket] = []
            for ws in self._clients:
                try:
                    await ws.send_json(message)
                except Exception:
                    dead.append(ws)
            for ws in dead:
                self._clients.discard(ws)

    def emit_threadsafe(self, event: str, payload: Any) -> None:
        """Watchdog / worker oqimidan chaqirish (thread-safe)."""
        loop = self.loop
        if loop is None or loop.is_closed():
            return
        asyncio.run_coroutine_threadsafe(self.broadcast(event, payload), loop)


hub = ConnectionHub()


# ---------------------------------------------------------------------------
# So'rov sxemalari
# ---------------------------------------------------------------------------

class FolderIn(BaseModel):
    """Davlat uchun fayl yoki papka."""

    path: str = Field(..., min_length=1, description="Lokal fayl yoki katalog yo'li")
    country: str = Field(..., min_length=2, max_length=8)


class LanFolderIn(BaseModel):
    """LAN dagi boshqa qurilma papkasi (SMB)."""

    host: str = Field(..., min_length=1, description="IP yoki host, masalan 192.168.1.50")
    path: str = Field(..., min_length=1, description="ulashuv/papka, masalan Documents/Hisobot")
    country: str = Field(..., min_length=2, max_length=8)
    username: str = ""
    password: str = ""


class FolderPatchIn(BaseModel):
    """Kuzatiladigan papka sozlamasi — AI API modellari."""

    asr_model: str | None = None
    ai_config: dict[str, str] | None = None


class ChatIn(BaseModel):
    """RAG chat savoli — javob shu davlat RAG bazasidan."""

    message: str = Field(..., min_length=1, max_length=8000)
    country: str | None = None
    # Oldingi xabarlar (follow-up: «qanday chora?» uchun qidiruvni kengaytiradi)
    history: list[dict[str, str]] | None = None


class EndpointConfigIn(BaseModel):
    """Bitta AI xizmati (endpoint / kalit / model)."""

    endpoint: str = ""
    api_key: str = ""
    model: str = ""
    context_limit: str | None = None
    source_lang: str | None = None
    target_lang: str | None = None
    vision_params: str | None = None


class AIServicesIn(BaseModel):
    """To'rtta AI xizmati sozlamasi."""

    summarization: EndpointConfigIn | None = None
    transcription: dict[str, EndpointConfigIn] | None = None
    translation: EndpointConfigIn | None = None
    ocr: EndpointConfigIn | None = None


class CountryBundleIn(BaseModel):
    """Bitta davlat uchun 4 ta AI xizmati."""

    summarization: EndpointConfigIn | None = None
    transcription: EndpointConfigIn | None = None
    translation: EndpointConfigIn | None = None
    ocr: EndpointConfigIn | None = None


class SettingsIn(BaseModel):
    """UI sozlamalari."""

    llm_model: str | None = None
    llm_summary_model: str | None = None
    llm_translate_model: str | None = None
    asr_model: str | None = None
    ocr_model: str | None = None
    asr_language: str | None = None
    quantization: str | None = None
    ai_services: AIServicesIn | None = None
    ai_country_services: dict[str, CountryBundleIn] | None = None


class AiTestIn(BaseModel):
    """API ulanishini tekshirish (saqlanmagan qiymatlar ham)."""

    service: str = Field(..., min_length=2, max_length=32)
    language: str = "auto"
    endpoint: str = ""
    api_key: str = ""
    model: str = ""


# ---------------------------------------------------------------------------
# Fon ishchi: navbatni aylanib pipeline ni ishlatadi
# ---------------------------------------------------------------------------

async def _queue_worker() -> None:
    """
    Har QUEUE_POLL_INTERVAL soniyada pending faylni qidiradi.

    Og'ir hisoblash thread pool da — event loop bloklanmaydi.
    """
    logger.info("Navbat ishchisi boshlandi")
    while True:
        try:
            had_work = await asyncio.to_thread(pipeline.process_next)
            if not had_work:
                await asyncio.sleep(QUEUE_POLL_INTERVAL)
        except asyncio.CancelledError:
            logger.info("Navbat ishchisi to'xtatildi")
            raise
        except Exception:
            logger.exception("Navbat ishchisi xatosi")
            await asyncio.sleep(1.5)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Ilova umri: papkalar, DB, watcher, worker."""
    ensure_runtime_dirs()
    init_db()
    try:
        n = cleanup_junk_enqueue_documents()
        if n:
            logger.info("Ishga tushishda %s ta oraliq segment navbatdan o‘chirildi", n)
    except Exception:
        logger.exception("Oraliq segmentlarni tozalash muvaffaqiyatsiz")
    try:
        from backend.services.ai_settings import ensure_priority_country_local_ai

        ensure_priority_country_local_ai(("uz", "tj"))
    except Exception:
        logger.exception("uz/tj lokal AI sozlamalari yozilmadi")
    hub.loop = asyncio.get_running_loop()

    def _notify(event: str, payload: dict) -> None:
        hub.emit_threadsafe(event, payload)

    pipeline.set_notify(_notify)
    watcher_service.set_enqueue_callback(
        lambda doc: hub.emit_threadsafe("document_updated", public_document(doc) or doc)
    )
    try:
        watcher_service.start()
    except Exception:
        logger.exception("Watcher ishga tushmadi — UI baribir ochiladi")

    try:
        from backend.services.lan_browse import ensure_lan_sync_running

        ensure_lan_sync_running()
    except Exception:
        logger.exception("LAN sync ishga tushmadi")

    worker = asyncio.create_task(_queue_worker(), name="queue-worker")
    logger.info("Server tayyor. UI: http://%s:%s  |  Kuzatuv: %s", HOST, PORT, WATCHED_DIR)
    try:
        yield
    finally:
        worker.cancel()
        try:
            await worker
        except asyncio.CancelledError:
            pass
        try:
            from backend.services.lan_browse import stop_lan_sync

            stop_lan_sync()
        except Exception:
            pass
        watcher_service.stop()
        llm_rpc.unload()


app = FastAPI(
    title="Lokal hujjatlar platformasi",
    description="Offline OCR + Gemma xulosa + NLLB tarjima + Seamless transkripsiya",
    version="1.0.0",
    lifespan=lifespan,
    docs_url=None,  # offline, tashqi swagger CDN yo'q
    redoc_url=None,
)

templates = Jinja2Templates(directory=str(FRONTEND_DIR / "templates"))
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR / "static")), name="static")


@app.middleware("http")
async def _no_cache_static(request: Request, call_next):
    """Brauzer eski JS/CSS ni ushlab qolmasin."""
    response = await call_next(request)
    if request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache, must-revalidate"
    return response


# ---------------------------------------------------------------------------
# Sahifa
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    """Asosiy SPA interfeysi."""
    return templates.TemplateResponse(request, "index.html")


@app.get("/gerb.mp4")
async def gerb_video() -> FileResponse:
    """Lokal 3D gerb videosi — tashqi URL yo'q."""
    path = FRONTEND_DIR.parent / "public" / "gerb.mp4"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="gerb.mp4 topilmadi")
    return FileResponse(path, media_type="video/mp4")


@app.get("/askar.mp4")
async def askar_video() -> FileResponse:
    """Lokal askar videosi — tashqi URL yo'q."""
    path = FRONTEND_DIR.parent / "public" / "askar.mp4"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="askar.mp4 topilmadi")
    return FileResponse(path, media_type="video/mp4")


# ---------------------------------------------------------------------------
# Holat / sozlamalar
# ---------------------------------------------------------------------------

@app.get("/api/status")
async def api_status() -> dict:
    """Qurilma, navbat, model holati — yuqori panel uchun."""
    health = health_summary(await collect_worker_health())
    by_id = {w["id"]: w for w in health["workers"]}
    return {
        "device": device_info(),
        "queue": queue_counts(),
        "workers": health["workers"],
        "workers_live": health["live"],
        "workers_total": health["total"],
        "llm": by_id.get("gemma") or {},
        "asr": by_id.get("seamless") or {},
        "translation": by_id.get("nllb") or {},
        "ocr": by_id.get("surya") or {},
        "models": list_available_llm_models(),
        "asr_models": list_available_asr_models(),
        "ocr_models": list_available_ocr_models(),
        "translation_models": list_available_translation_models(),
        "asr_languages": ASR_LANGUAGES,
        "local_stt_url": SEAMLESS_SERVER_URL,
        "settings": public_settings(),
        "offline": True,
        "rag": rag_service.stats(),
        "countries": COUNTRIES,
    }


@app.get("/api/models/health")
async def api_models_health() -> dict:
    """Gemma / Seamless / NLLB ish holati (UI nuqtalari va CLI)."""
    return health_summary(await collect_worker_health())


@app.post("/api/models/start-required")
async def api_start_required_models() -> dict:
    """
    Oʻzbekiston/Tojikiston pipeline uchun asosiy modellarni ishga tushiradi:
    Gemma, NLLB, Surya, Seamless, TTS, Embed.
    """
    try:
        return await asyncio.to_thread(start_required_workers, REQUIRED_PIPELINE_WORKERS)
    except Exception as exc:
        raise HTTPException(500, str(exc)[:400]) from exc


@app.post("/api/models/{worker_id}/start")
async def api_start_model(
    worker_id: str,
    wait: float | None = Query(None, ge=0, le=300),
) -> dict:
    """Tanlangan model mikroserverini ishga tushiradi."""
    try:
        worker_spec(worker_id)
    except KeyError:
        raise HTTPException(404, f"Noma'lum model: {worker_id}") from None
    try:
        return await asyncio.to_thread(start_worker, worker_id, wait)
    except Exception as exc:
        raise HTTPException(500, str(exc)[:400]) from exc


@app.post("/api/models/{worker_id}/stop")
async def api_stop_model(worker_id: str) -> dict:
    """Tanlangan model mikroserverini to'xtatadi."""
    try:
        worker_spec(worker_id)
    except KeyError:
        raise HTTPException(404, f"Noma'lum model: {worker_id}") from None
    try:
        return await asyncio.to_thread(stop_worker, worker_id)
    except Exception as exc:
        raise HTTPException(500, str(exc)[:400]) from exc


@app.get("/api/settings")
async def api_get_settings() -> dict:
    """Saqlangan sozlamalar (AI xizmatlari tuzilgan holda)."""
    return public_settings()


@app.put("/api/settings")
async def api_put_settings(body: SettingsIn) -> dict:
    """
    AI xizmatlari, ASR tili va (ixtiyoriy) eski model kalitlarini saqlaydi.
    """
    llm_keys = {m["key"] for m in list_available_llm_models()}

    def _save_llm(setting_key: str, value: str) -> None:
        if value not in llm_keys:
            raise HTTPException(400, f"Noma'lum model: {value}")
        set_setting(setting_key, value)

    if body.llm_summary_model:
        _save_llm("llm_summary_model", body.llm_summary_model)
        set_setting("llm_model", body.llm_summary_model)
    elif body.llm_model:
        _save_llm("llm_summary_model", body.llm_model)
        set_setting("llm_model", body.llm_model)

    if body.llm_translate_model:
        tr_keys = {m["key"] for m in list_available_translation_models()}
        if body.llm_translate_model in tr_keys:
            set_setting("llm_translate_model", body.llm_translate_model)
        else:
            _save_llm("llm_translate_model", body.llm_translate_model)

    if body.asr_model:
        keys = {m["key"] for m in list_available_asr_models()}
        if body.asr_model not in keys:
            raise HTTPException(400, f"Noma'lum ASR model: {body.asr_model}")
        set_setting("asr_model", body.asr_model)

    if body.ocr_model:
        keys = {m["key"] for m in list_available_ocr_models()}
        if body.ocr_model not in keys:
            raise HTTPException(400, f"Noma'lum OCR model: {body.ocr_model}")
        set_setting("ocr_model", body.ocr_model)

    if body.asr_language:
        if body.asr_language not in ASR_LANGUAGES and body.asr_language not in TRANSCRIPTION_LANGS:
            raise HTTPException(400, f"Noma'lum til: {body.asr_language}")
        set_setting("asr_language", body.asr_language)

    if body.quantization:
        if body.quantization not in {"auto", "none", "8bit", "4bit"}:
            raise HTTPException(400, "quantization: auto | none | 8bit | 4bit")
        set_setting("quantization", body.quantization)
        await asyncio.to_thread(
            llm_rpc.ensure_loaded,
            get_all_settings().get("llm_model", "gemma-4"),
            body.quantization,
        )

    if body.ai_services is not None:
        patch = body.ai_services.model_dump(exclude_none=True)
        if "transcription" in patch and isinstance(patch["transcription"], dict):
            patch["transcription"] = {
                code: cfg
                for code, cfg in patch["transcription"].items()
                if isinstance(cfg, dict)
            }
        current = parse_ai_services(get_all_settings())
        merged = merge_ai_services(current, patch)
        set_setting("ai_services", dumps_ai_services(merged))

    if body.ai_country_services is not None:
        raw_patch = {
            code: bundle.model_dump(exclude_none=True)
            for code, bundle in body.ai_country_services.items()
        }
        current_c = parse_country_services(get_all_settings())
        merged_c = merge_country_services(current_c, raw_patch)
        set_setting("ai_country_services", dumps_ai_services(merged_c))

    return public_settings()


@app.get("/api/ai/test")
async def api_test_ai_connection_get(
    service: str = "transcription",
    language: str = "auto",
    endpoint: str = "",
    api_key: str = "",
    model: str = "",
) -> dict:
    """GET orqali ham tekshirish — brauzerda 404 chiqmasin."""
    return await api_test_ai_connection(
        AiTestIn(
            service=service,
            language=language,
            endpoint=endpoint,
            api_key=api_key,
            model=model,
        )
    )


@app.post("/api/ai/test")
async def api_test_ai_connection(body: AiTestIn) -> dict:
    """Sozlamalar modalidan API ulanishini tekshiradi."""
    sid = body.service.strip().lower()
    if sid not in AI_SERVICE_IDS:
        raise HTTPException(400, f"Noma'lum xizmat: {body.service}")
    result = await asyncio.to_thread(
        ai_client.test_connection,
        sid,
        language=body.language or "auto",
        endpoint=body.endpoint,
        api_key=body.api_key,
        model=body.model,
    )
    return result


# ---------------------------------------------------------------------------
# Papkalar
# ---------------------------------------------------------------------------

@app.get("/api/browse")
async def api_browse(
    path: str | None = Query(None),
    country: str | None = Query(None),
    dirs_only: bool = Query(False),
) -> dict:
    """Shu serverdagi papkalarni ochish."""
    try:
        return await asyncio.to_thread(
            browse_directory,
            path,
            country=country or "",
            dirs_only=dirs_only,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/browse/lan")
async def api_browse_lan(
    host: str = Query(..., min_length=1),
    path: str = Query(""),
    username: str = Query(""),
    password: str = Query(""),
    dirs_only: bool = Query(True),
) -> dict:
    """Boshqa qurilmadagi SMB papkalarni ochish (LAN)."""
    from backend.services.lan_browse import browse_lan

    try:
        return await asyncio.to_thread(
            browse_lan,
            host,
            path,
            username=username,
            password=password,
            dirs_only=dirs_only,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(400, f"LAN ochilmadi: {exc}") from exc


@app.post("/api/folders/lan")
async def api_add_lan_folder(body: LanFolderIn) -> dict:
    """LAN papkasini sinxronlab, davlat kuzatuviga biriktiradi."""
    if body.country not in COUNTRY_KEYS:
        raise HTTPException(400, f"Noma'lum davlat: {body.country}")
    from backend.services.lan_browse import attach_lan_folder

    try:
        attached = await asyncio.to_thread(
            attach_lan_folder,
            country=body.country,
            host=body.host,
            path=body.path,
            username=body.username,
            password=body.password,
        )
        folder = await asyncio.to_thread(
            watcher_service.add_watch_folder,
            attached["local_path"],
            body.country,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    await hub.broadcast("folders", watcher_service.list_watch_folders())
    await hub.broadcast("queue_status", queue_counts())
    return {**folder, "lan": attached}


@app.get("/api/folders")
async def api_list_folders() -> list[dict]:
    """Kuzatilayotgan papkalar."""
    return watcher_service.list_watch_folders()


@app.post("/api/upload")
async def api_upload(
    country: str = Form(...),
    file: UploadFile = File(...),
) -> dict:
    """Davlat uchun faylni yuklab, navbatga qo'yadi."""
    if country not in COUNTRY_KEYS:
        raise HTTPException(400, f"Noma'lum davlat: {country}")
    raw_name = Path(file.filename or "fayl").name
    suffix = Path(raw_name).suffix.lower()
    safe = "".join(ch if ch.isalnum() or ch in "._- ()[]" else "_" for ch in raw_name).strip() or f"fayl{suffix}"
    dest_dir = DATA_DIR / "uploads" / country
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / safe
    if dest.exists():
        dest = dest_dir / f"{dest.stem}_{int(time.time())}{dest.suffix}"
    try:
        payload = await file.read()
        dest.write_bytes(payload)
    except Exception as exc:
        raise HTTPException(500, f"Fayl yozilmadi: {exc}") from exc
    try:
        folder = await asyncio.to_thread(
            watcher_service.add_watch_folder, str(dest), country
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    await hub.broadcast("folders", watcher_service.list_watch_folders())
    await hub.broadcast("queue_status", queue_counts())
    return folder


def _safe_rel_upload_path(raw: str) -> Path | None:
    """Brauzerdan kelgan relative yo‘lni xavfsiz Path ga aylantiradi."""
    text = (raw or "").replace("\\", "/").strip().lstrip("/")
    if not text or text.startswith(".."):
        return None
    parts: list[str] = []
    for part in text.split("/"):
        p = part.strip()
        if not p or p in {".", ".."}:
            continue
        safe = "".join(ch if ch.isalnum() or ch in "._- ()[]'" else "_" for ch in p).strip()
        if safe:
            parts.append(safe)
    if not parts:
        return None
    return Path(*parts)


@app.post("/api/upload/folder")
async def api_upload_folder(
    country: str = Form(...),
    folder_name: str = Form(""),
    files: list[UploadFile] | None = File(None),
) -> dict:
    """
    Brauzer ochiq turgan kompyuterdan tanlangan papkani yuklaydi va kuzatuvga qo‘shadi.

    Har bir faylning filename maydonida webkitRelativePath bo‘lishi mumkin
    (masalan MyFolder/sub/a.pdf). Shu papka qayta yuborilsa, yangi nusxa ochilmaydi.
    """
    if country not in COUNTRY_KEYS:
        raise HTTPException(400, f"Noma'lum davlat: {country}")
    uploads = list(files or [])
    if not uploads and not (folder_name or "").strip():
        raise HTTPException(400, "Papka tanlanmadi")

    root_name = (folder_name or "").strip() or "brauzer_papka"
    if uploads:
        first_rel = (uploads[0].filename or "").replace("\\", "/")
        if not (folder_name or "").strip() and "/" in first_rel:
            root_name = first_rel.split("/", 1)[0].strip() or root_name
    safe_root = "".join(ch if ch.isalnum() or ch in "._- ()[]'" else "_" for ch in root_name).strip()
    safe_root = safe_root or "brauzer_papka"

    dest_root = WATCHED_DIR / "browser" / country / safe_root
    dest_root.mkdir(parents=True, exist_ok=True)

    saved = 0
    skipped = 0
    for up in uploads:
        rel = _safe_rel_upload_path(up.filename or "")
        if rel is None:
            # faqat fayl nomi
            name = Path(up.filename or "fayl").name
            rel = _safe_rel_upload_path(name)
        if rel is None:
            skipped += 1
            continue
        # Agar relative ildiz papka nomini o‘z ichiga olsa — saqlaymiz;
        # aks holda to‘g‘ridan fayl.
        suffix = rel.suffix.lower()
        if suffix and suffix not in SUPPORTED_EXTENSIONS:
            skipped += 1
            continue
        if not suffix:
            skipped += 1
            continue
        target = dest_root / rel
        # webkitRelativePath: Folder/a.pdf → dest_root/Folder/a.pdf yoki
        # agar root allaqachon dest_root nomi bo‘lsa, ichini yozamiz
        if rel.parts and rel.parts[0] == dest_root.name:
            target = dest_root.joinpath(*rel.parts[1:]) if len(rel.parts) > 1 else dest_root / rel.name
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            payload = await up.read()
            target.write_bytes(payload)
            saved += 1
        except Exception as exc:
            logger.warning("Brauzer papka fayli yozilmadi (%s): %s", up.filename, exc)
            skipped += 1

    if uploads and saved <= 0:
        raise HTTPException(
            400,
            "Qo‘llab-quvvatlanadigan fayl topilmadi. PDF, Word, rasm yoki audio tanlang.",
        )

    try:
        folder = await asyncio.to_thread(
            watcher_service.add_watch_folder, str(dest_root), country
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    await hub.broadcast("folders", watcher_service.list_watch_folders())
    await hub.broadcast("queue_status", queue_counts())
    return {
        **folder,
        "uploaded": saved,
        "skipped": skipped,
        "browser_folder": True,
    }


@app.post("/api/folders")
async def api_add_folder(body: FolderIn) -> dict:
    """Davlat uchun fayl/papka belgilash va darhol skanerlash."""
    if body.country not in COUNTRY_KEYS:
        raise HTTPException(400, f"Noma'lum davlat: {body.country}")
    try:
        folder = await asyncio.to_thread(
            watcher_service.add_watch_folder, body.path, body.country
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    await hub.broadcast("folders", watcher_service.list_watch_folders())
    await hub.broadcast("queue_status", queue_counts())
    return folder


@app.patch("/api/folders/{folder_id}")
async def api_patch_folder(folder_id: int, body: FolderPatchIn) -> dict:
    """Papka uchun AI xizmat / transkripsiya tanlovini belgilash."""
    try:
        if body.ai_config is not None:
            folder = await asyncio.to_thread(update_folder_ai_config, folder_id, body.ai_config)
        elif body.asr_model is not None:
            folder = await asyncio.to_thread(update_folder_asr_model, folder_id, body.asr_model)
        else:
            raise HTTPException(400, "ai_config yoki asr_model kerak")
    except HTTPException:
        raise
    except KeyError:
        raise HTTPException(404, "Papka topilmadi") from None
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    await hub.broadcast("folders", watcher_service.list_watch_folders())
    return folder


@app.delete("/api/folders/{folder_id}")
async def api_delete_folder(folder_id: int) -> dict:
    """Papkani kuzatuvdan olib tashlash."""
    ok = await asyncio.to_thread(watcher_service.remove_watch_folder, folder_id)
    if not ok:
        raise HTTPException(404, "Papka topilmadi")
    await hub.broadcast("folders", watcher_service.list_watch_folders())
    return {"ok": True}


@app.post("/api/queue/stop")
async def api_stop_queue() -> dict:
    """Navbat va joriy qayta ishlashni to‘xtatadi."""
    result = await asyncio.to_thread(pipeline.request_stop)
    pending = int(result.get("stopped_pending") or 0)
    message = (
        f"To‘xtatildi. Navbatdagi {pending} ta fayl olinmaydi. "
        "Joriy fayl shu bosqich tugashi bilan to‘xtaydi."
        if pending
        else "To‘xtatildi. Joriy fayl shu bosqich tugashi bilan to‘xtaydi."
    )
    await hub.broadcast("queue_status", queue_counts())
    return {**result, "message": message, "queue": queue_counts()}


@app.post("/api/scan")
async def api_scan() -> dict:
    """Barcha papkalarni qayta skanerlash."""
    count = await asyncio.to_thread(watcher_service.scan_all)
    await hub.broadcast("queue_status", queue_counts())
    return {"enqueued": count, "queue": queue_counts()}


# ---------------------------------------------------------------------------
# Hujjatlar
# ---------------------------------------------------------------------------

@app.get("/api/stats/countries")
async def api_country_stats(
    period: str = Query("month", pattern="^(day|week|month|year)$"),
) -> dict:
    """Davlatlar bo'yicha kelgan fayllar statistikasi."""
    return country_file_stats(period)


@app.get("/api/stats/countries/{code}")
async def api_country_type_stats(
    code: str,
    period: str = Query("month", pattern="^(day|week|month|year)$"),
) -> dict:
    """Tanlangan davlat: fayl turlari + bazaga yozilganlar."""
    key = str(code or "").strip().lower()
    if key not in {"uz", "kz", "tj", "kg", "af", "tm"}:
        raise HTTPException(status_code=404, detail="Davlat topilmadi")
    return country_type_stats(key, period)


@app.get("/api/documents/home")
async def api_home_documents(
    limit: int = Query(20, ge=1, le=50),
    period: str = Query("day", pattern="^(day|week|month|year)$"),
) -> dict:
    """Kirish: tanlangan davr ichida 6 davlat bo'yicha oxirgi xulosalar."""
    groups = list_home_by_country(limit, period)
    return {
        "period": period,
        "countries": [
            {
                "key": g["key"],
                "label": g["label"],
                "total": g["total"],
                "items": [public_document(x) for x in g["items"]],
            }
            for g in groups
        ]
    }


PIPELINE_STAGES = (
    {"id": "queued", "label": "Fayl keldi", "hint": "Navbat"},
    {"id": "extract", "label": "O‘qish", "hint": "OCR / ASR"},
    {"id": "summarize", "label": "Xulosa", "hint": "Gemma"},
    {"id": "translate", "label": "Tarjima", "hint": "NLLB"},
    {"id": "done", "label": "Natija", "hint": "Tayyor"},
)


@app.get("/api/pipeline/live")
async def api_pipeline_live() -> dict:
    """Jarayon oynasi: fayldan natijagacha bosqichlar."""
    raw = list_pipeline_live(60)
    items: list[dict] = []
    columns: dict[str, list] = {s["id"]: [] for s in PIPELINE_STAGES}
    columns["error"] = []
    active = None
    for src in raw:
        pub = public_document(src)
        if not pub:
            continue
        pub["flow_steps"] = document_flow_steps(pub)
        items.append(pub)
        stage = str(pub.get("pipeline_stage") or "queued")
        if stage == "error":
            columns["error"].append(pub)
        else:
            columns.setdefault(stage, []).append(pub)
        if pub.get("status") == "processing" and active is None:
            active = pub
    if active is None:
        for doc in items:
            if doc.get("status") != "pending":
                active = doc
                break
        if active is None and items:
            active = items[0]
    return {
        "stages": list(PIPELINE_STAGES),
        "columns": columns,
        "active": active,
        "items": items,
        "queue": queue_counts(),
    }


@app.get("/api/documents")
async def api_list_documents(
    offset: int = Query(0, ge=0),
    limit: int = Query(DOCUMENTS_PAGE_SIZE, ge=1),
    order: str = Query("asc", pattern="^(asc|desc)$"),
    country: str | None = Query(None),
) -> dict:
    """
    Infinite scroll uchun sahifalangan ro'yxat.

    Tartib: asc — pipeline; desc — kirish oynasi (oxirgi avval).
    """
    if country and country not in COUNTRY_KEYS:
        raise HTTPException(400, f"Noma'lum davlat: {country}")
    limit = min(int(limit), 50)
    items, total = list_documents(offset=offset, limit=limit, order=order, country=country)
    return {
        "items": [public_document(x) for x in items],
        "total": total,
        "offset": offset,
        "limit": limit,
        "has_more": offset + len(items) < total,
    }


@app.post("/api/chat")
async def api_chat(body: ChatIn) -> dict:
    """RAG chat: bazaga yozilgan hujjatlardan javob."""
    text = body.message.strip()
    if not text:
        raise HTTPException(400, "Xabar bo‘sh")
    country = body.country if body.country in COUNTRY_KEYS else None
    try:
        return await asyncio.to_thread(
            _chat_with_rag, text, country, body.history or []
        )
    except ServiceNotConfiguredError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    except Exception as exc:
        logger.exception("RAG chat xatosi")
        raise HTTPException(500, str(exc)[:800]) from exc


@app.post("/api/chat/transcribe")
async def api_chat_transcribe(
    file: UploadFile = File(...),
    language: str = Form("auto"),
    country: str = Form(""),
) -> dict:
    """RAG chat ovozli so‘rov: mikrofon audio → Seamless (eshitilgan tilda) matn."""
    from backend.services.job_progress import job_slot, progress_callback, set_progress
    from backend.services.seamless_rpc import seamless_rpc
    from backend.services.worker_control import prepare_worker_for_job

    raw = await file.read()
    if not raw or len(raw) < 64:
        raise HTTPException(400, "Audio bo‘sh yoki juda qisqa")
    if len(raw) > 25 * 1024 * 1024:
        raise HTTPException(400, "Audio juda katta (max 25 MB)")

    lang = (language or "auto").strip().lower()
    if lang not in ASR_LANGUAGES and lang not in {"auto", "uzn"}:
        lang = "auto"
    ctry = country if country in COUNTRY_KEYS else ""

    suffix = Path(file.filename or "voice.webm").suffix.lower() or ".webm"
    if suffix not in {".webm", ".weba", ".wav", ".ogg", ".oga", ".opus", ".mp3", ".m4a", ".mp4"}:
        suffix = ".webm"

    tmp_dir = DATA_DIR / "chat_voice"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp = tmp_dir / f"mic-{int(time.time() * 1000)}{suffix}"
    try:
        tmp.write_bytes(raw)

        def _run() -> str:
            with job_slot("chat_transcribe", "Boshqa AI ish tugaguncha navbatda…"):
                ready = prepare_worker_for_job(
                    "seamless",
                    on_progress=progress_callback("chat_transcribe"),
                    free_peers=True,
                )
                if not ready.get("ok"):
                    raise RuntimeError(
                        ready.get("error")
                        or "Transkripsiya modeli ishga tushmadi"
                    )
                set_progress(
                    "chat_transcribe",
                    45,
                    "asr",
                    "Ovoz matnga aylanmoqda…",
                    worker="seamless",
                )
                return seamless_rpc.transcribe(tmp, lang, ctry)

        text = await asyncio.to_thread(_run)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Chat ovoz transkripsiyasi xatosi")
        raise HTTPException(503, str(exc)[:500]) from exc
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass

    text = (text or "").strip()
    if not text:
        raise HTTPException(422, "Nutq aniqlanmadi. Qayta urinib ko‘ring.")
    return {"text": text, "language": lang, "country": ctry or None}


def _country_label(key: str) -> str:
    for item in COUNTRIES:
        if item["key"] == key:
            return item["label"]
    return key


def _filled_rag_countries() -> list[str]:
    by = (rag_service.stats() or {}).get("by_country") or {}
    names: list[str] = []
    for key, val in by.items():
        if isinstance(val, dict) and int(val.get("documents") or 0) > 0:
            names.append(_country_label(str(key)))
    return names


def _prior_user_question(history: list[dict] | None) -> str:
    """Follow-up uchun oxirgi foydalanuvchi savolini ajratadi."""
    if not history:
        return ""
    for item in reversed(history):
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "").lower()
        if role in {"user", "human"}:
            text = str(item.get("content") or item.get("text") or "").strip()
            if text:
                return text[:500]
    return ""


def _retrieval_query(question: str, prior: str) -> str:
    """Qisqa follow-upni oldingi savol bilan boyitadi (vektor/FTS uchun)."""
    q = (question or "").strip()
    p = (prior or "").strip()
    if not p:
        return q
    # Meta / yangi mavzu — oldingi savolni aralashtirmang
    if rag_service.is_catalog_question(q) or rag_service.is_identity_question(q):
        return q
    # Qisqa savol (< 8 so'z) — oldingi mavzuni qo'shamiz
    if len(q.split()) <= 8:
        return f"{p}\n{q}"
    return q


def _chat_with_rag(
    question: str,
    country: str | None = None,
    history: list[dict] | None = None,
) -> dict:
    """Qidiruv + Gemma javobi — faqat shu davlat RAG bazasi."""
    stats = rag_service.stats(country=country)
    if stats["documents"] <= 0:
        filled = _filled_rag_countries()
        extra = (
            f" Hozir bazada: {', '.join(filled)}. Chatda shu davlatni tanlang."
            if filled
            else " Pipeline kartasida «Bazaga yozish» tugmasini bosing."
        )
        label = _country_label(country) if country else "Tanlangan davlat"
        return {
            "role": "assistant",
            "reply": f"{label} RAG bazasi bo‘sh.{extra}",
            "sources": [],
        }

    # Meta: qaysi model / kim san — RAG ga umuman bormaydi
    if rag_service.is_identity_question(question):
        settings = get_all_settings()
        model = (
            settings.get("llm_summary_model")
            or settings.get("llm_model")
            or "gemma-4"
        )
        return {
            "role": "assistant",
            "reply": rag_service.build_identity_reply(str(model)),
            "sources": [],
        }

    prior = _prior_user_question(history)
    # Meta-savol: bazada nima bor / qanday mavzular
    if rag_service.is_catalog_question(question):
        reply, sources = rag_service.build_catalog_reply(country=country)
        return {"role": "assistant", "reply": reply, "sources": sources}

    search_q = _retrieval_query(question, prior)
    hits = rag_service.retrieve(search_q, country=country)
    if not hits and search_q != question:
        hits = rag_service.retrieve(question, country=country)
    if not hits:
        return {
            "role": "assistant",
            "reply": rag_service.NO_HIT_REPLY,
            "sources": [],
        }

    # Aniq fakt: eng mos jumla aniq ajralib tursa — LLM chalkashtirmasdan shu
    extractive = rag_service.extractive_answer(hits, question)
    sources = []
    seen: set[int] = set()
    for hit in hits:
        did = int(hit.get("document_id") or 0)
        if did in seen:
            continue
        seen.add(did)
        sources.append({"document_id": did, "filename": hit.get("filename") or ""})
    if extractive:
        from backend.services.tts_service import repair_number_words

        return {
            "role": "assistant",
            "reply": repair_number_words(extractive),
            "sources": sources,
        }

    context = rag_service.build_context(hits, question=question)
    settings = get_all_settings()
    if not ai_client.is_ready("summarization", country=country or ""):
        raise ServiceNotConfiguredError(SERVICE_NOT_CONFIGURED)
    try:
        reply = ai_client.chat(
            question, context, country=country or "", prior_question=prior
        )
    except ServiceNotConfiguredError:
        raise
    except Exception as exc:
        from backend.services.ai_client import is_local_endpoint

        cfg = resolve_service_config(settings, "summarization", country=country or "")
        if cfg.get("endpoint") and not is_local_endpoint(cfg["endpoint"]):
            raise
        logger.warning("Chat API ishlamadi, mahalliy model: %s", exc)
        reply = llm_rpc.answer_with_context(
            question,
            context,
            settings.get("llm_summary_model") or settings.get("llm_model", "gemma-4"),
            settings.get("quantization", "auto"),
            prior_question=prior,
        )
    from backend.services.tts_service import repair_number_words

    return {"role": "assistant", "reply": repair_number_words(reply.strip()), "sources": sources}


@app.post("/api/documents/{doc_id}/index")
async def api_index_document(doc_id: int) -> dict:
    """Foydalanuvchi tasdiqlagan hujjatni RAG bazasiga yozadi."""
    try:
        result = await asyncio.to_thread(rag_service.index_document, doc_id)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    fresh = public_document(get_document(doc_id))
    await hub.broadcast("document_updated", fresh)
    return {**(fresh or {}), **result}


@app.post("/api/rag/embed")
async def api_backfill_vectors(limit: int = Query(256, ge=1, le=512)) -> dict:
    """Embeddingsiz qolgan RAG bo'laklarini to'ldiradi (bir bosqich)."""
    return await asyncio.to_thread(rag_service.backfill_vectors, limit)


@app.get("/api/documents/{doc_id}")
async def api_get_document(doc_id: int) -> dict:
    """Bitta hujjat (to'liq matn)."""
    doc = get_document(doc_id)
    if doc is None:
        raise HTTPException(404, "Hujjat topilmadi")
    return public_document(doc)  # type: ignore[return-value]


@app.get("/api/documents/{doc_id}/speak")
async def api_speak_summary(doc_id: int) -> Response:
    """Hujjat xulosasini Seamless TTS orqali ovozga aylantiradi (WAV)."""
    doc = get_document(doc_id)
    if doc is None:
        raise HTTPException(404, "Hujjat topilmadi")
    from backend.services.translation_text import clean_summary_output

    summary = clean_summary_output(str(doc.get("summary") or "")).strip()
    if not summary:
        raise HTTPException(400, "Bu hujjatda o'qiladigan xulosa yo'q")

    lang = resolve_tts_lang("")
    digest = hashlib.sha256(f"v4-years\x1e{lang}\x1e{summary}".encode("utf-8")).hexdigest()[:32]
    cached = TTS_CACHE_DIR / f"{digest}.wav"
    if cached.is_file():
        return FileResponse(cached, media_type="audio/wav")

    try:
        audio, meta = await asyncio.to_thread(tts_rpc.speak, summary, lang)
    except Exception as exc:
        raise HTTPException(503, str(exc)[:400]) from exc

    TTS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = cached.with_suffix(".part")
    tmp.write_bytes(audio)
    tmp.replace(cached)
    logger.info("Xulosa ovozi tayyor: doc=%s %ss (%s)", doc_id, meta.get("duration"), meta.get("device"))
    return Response(content=audio, media_type="audio/wav")


@app.post("/api/documents/{doc_id}/reprocess")
async def api_reprocess(doc_id: int) -> dict:
    """Hujjatni shu UI jarayonida qayta ishlash (eski pollerlar o‘g‘irmasın)."""
    doc = mark_reprocess(doc_id)
    if doc is None:
        raise HTTPException(404, "Hujjat topilmadi")
    await hub.broadcast("document_updated", public_document(doc))
    await hub.broadcast("queue_status", queue_counts())
    asyncio.create_task(asyncio.to_thread(pipeline.process_document, doc_id))
    return public_document(doc)  # type: ignore[return-value]


def _drop_watched_source(doc: dict) -> None:
    """Kuzatuvdagi asl faylni o‘chiradi, aks holda skaner uni qayta navbatga oladi."""
    raw = str(doc.get("filepath") or "")
    if not raw:
        return
    path = Path(raw)
    watcher_service.ignore_deleted(
        raw,
        size=int(doc.get("file_size") or 0),
        mtime=float(doc.get("mtime") or 0),
    )
    pipeline.abandon(int(doc["id"]))
    try:
        resolved = path.resolve()
        root = WATCHED_DIR.resolve()
        if resolved.is_file() and (resolved == root or root in resolved.parents):
            resolved.unlink()
    except OSError as exc:
        logger.warning("Kuzatuv fayli o‘chirilmadi (%s): %s", path.name, exc)


@app.delete("/api/documents/{doc_id}")
async def api_delete_document(doc_id: int) -> dict:
    """Hujjatni va kuzatuv papkasidagi asl faylni o‘chiradi. Jarayon qayta boshlanmaydi."""
    doc = await asyncio.to_thread(get_document, doc_id)
    if doc is None:
        raise HTTPException(404, "Hujjat topilmadi")
    await asyncio.to_thread(_drop_watched_source, doc)
    ok = await asyncio.to_thread(delete_document, doc_id)
    if not ok:
        raise HTTPException(404, "Hujjat topilmadi")
    await hub.broadcast("document_deleted", {"id": doc_id})
    await hub.broadcast("queue_status", queue_counts())
    return {"ok": True, "id": doc_id}


# ---------------------------------------------------------------------------
# AI Workspace Studio
# ---------------------------------------------------------------------------

class StudioTranslateIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=100_000)
    source: str = "auto"
    target: str = "uzn_Latn"
    country: str = ""


_STUDIO_LANG_ALIAS = {
    "uzb_Latn": "uzn_Latn",
    "uzb_Cyrl": "uzn_Latn",
    "uzn_Cyrl": "uzn_Latn",
    "uz": "uzn_Latn",
    "en": "eng_Latn",
    "ru": "rus_Cyrl",
    "tg": "tgk_Cyrl",
    "tj": "tgk_Cyrl",
    "kk": "kaz_Cyrl",
    "ky": "kir_Cyrl",
    "tk": "tuk_Latn",
}


def _studio_lang(code: str) -> str:
    raw = (code or "auto").strip()
    if raw == "auto":
        return "auto"
    from backend.services.nllb_service import ensure_nllb_lang

    aliased = _STUDIO_LANG_ALIAS.get(raw, raw)
    return ensure_nllb_lang(aliased, default="uzn_Latn")


@app.get("/api/studio/languages")
async def api_studio_languages() -> dict:
    """ASR (ISO) + NLLB (FLORES) tillar ro‘yxati."""
    from backend.services.nllb_service import list_nllb_ui_languages
    from backend.services.studio_languages import ui_language_list

    return {
        "asr": ui_language_list(),
        "languages": list_nllb_ui_languages(),
    }


@app.get("/api/studio/denoise/status")
async def api_studio_denoise_status() -> dict:
    from backend.config import RESEMBLE_ENHANCE_DIR, resemble_enhance_ready
    from backend.services.resemble_enhance_service import resemble_enhancer

    use_resemble = resemble_enhance_ready()
    return {
        "ready": use_resemble,
        "backend": "resemble-enhance" if use_resemble else "none",
        "model_dir": str(RESEMBLE_ENHANCE_DIR),
        "resemble": resemble_enhancer.status(),
        # DeepFilterNet olib tashlangan (pulsatsiya / undosh bostirish)
        "deepfilter": {"ready": False, "disabled": True, "reason": "legacy_spectral_removed"},
    }


@app.get("/api/studio/asr-pipeline/status")
async def api_studio_asr_pipeline_status() -> dict:
    from backend.services.audio_asr_pipeline import audio_asr_pipeline

    return audio_asr_pipeline.status()


@app.post("/api/studio/denoise")
async def api_studio_denoise(
    file: UploadFile = File(...),
    mode: str = "denoise",
) -> dict:
    """
    Shovqin tozalash → VAD (sukut/bo‘sh kesish).

    JSON: har bosqich (original / denoised / vad) + download URL.
    """
    from backend.services.deepfilter_service import guess_audio_suffix
    from backend.services.studio_audio_pipeline import process_studio_audio

    raw = await file.read()
    if not raw:
        raise HTTPException(400, "Bo‘sh fayl")
    if len(raw) > 200 * 1024 * 1024:
        raise HTTPException(400, "Audio juda katta (max 200 MB)")

    allowed = AUDIO_EXTENSIONS | VIDEO_EXTENSIONS | {".wave"}
    suffix = Path(file.filename or "").suffix.lower()
    if suffix == ".wave":
        suffix = ".wav"
    if suffix not in allowed:
        guessed = guess_audio_suffix(raw, file.content_type or "")
        if guessed:
            suffix = guessed
        else:
            label = suffix or (file.content_type or "nomaʼlum")
            raise HTTPException(
                400,
                f"Qo‘llab-quvvatlanmaydigan audio format ({label}). "
                "WAV, MP3, OGG, FLAC, M4A, WebM, MP4 va boshqa odatiy formatlar qabul qilinadi.",
            )

    tmp_dir = DATA_DIR / "studio_denoise"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    src = tmp_dir / f"in_{int(time.time() * 1000)}{suffix}"
    src.write_bytes(raw)

    def _run() -> dict:
        return process_studio_audio(src, mode=(mode or "denoise").strip().lower())

    try:
        meta = await asyncio.to_thread(_run)
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc
    except Exception as exc:
        logger.exception("Denoise+VAD xato")
        raise HTTPException(500, str(exc)[:400]) from exc
    finally:
        try:
            src.unlink(missing_ok=True)
        except OSError:
            pass
    return meta


@app.get("/api/studio/denoise/file/{job_id}/{filename}")
async def api_studio_denoise_file(job_id: str, filename: str) -> FileResponse:
    """Bosqich WAV yuklab olish (01_original / 02_denoised / 03_vad)."""
    safe_job = "".join(ch for ch in job_id if ch.isalnum() or ch in "-_")[:32]
    allowed = {
        "01_original.wav",
        "02_denoised.wav",
        "03_vad.wav",
        "original.wav",
        "denoised.wav",
        "vad.wav",
    }
    name = Path(filename).name
    if name not in allowed:
        raise HTTPException(404, "Fayl topilmadi")
    path = DATA_DIR / "studio_denoise" / safe_job / name
    if not path.is_file():
        raise HTTPException(404, f"Bosqich fayli yo‘q: {name}")
    return FileResponse(
        path,
        media_type="audio/wav",
        filename=name,
        headers={"Cache-Control": "no-store"},
    )


@app.post("/api/studio/translate")
async def api_studio_translate(body: StudioTranslateIn) -> dict:
    """Studio: manba → maqsad til (NLLB FLORES src_lang aniq beriladi)."""
    from backend.services.studio_languages import nllb_code

    src_raw = (body.source or "auto").strip()
    # ISO (tg) yoki FLORES (tgk_Cyrl)
    src = nllb_code(src_raw) or _studio_lang(src_raw)
    tgt = nllb_code(body.target or "uz") or _studio_lang(body.target or "uzn_Latn")
    if tgt in {"auto", None, ""}:
        tgt = "uzn_Latn"
    try:
        # Segmentlar bo‘yicha (qatorlar) — radio ASR → NLLB
        lines = [ln.strip() for ln in (body.text or "").splitlines() if ln.strip()]
        if len(lines) > 1 and src and src != "auto":
            from backend.services.nllb_service import nllb_service

            def _seg() -> str:
                parts = nllb_service.translate_segments(
                    lines, src_lang=src, tgt_lang=tgt, literal=True
                )
                return "\n\n".join(p for p in parts if p)

            text = await asyncio.to_thread(_seg)
        else:
            text = await asyncio.to_thread(
                lambda: nllb_rpc.translate(
                    body.text,
                    src if src != "auto" else "auto",
                    tgt,
                    body.country or "",
                    literal=True,
                )
            )
    except Exception as exc:
        raise HTTPException(503, str(exc)[:400]) from exc
    return {
        "translation": text,
        "source": src,
        "target": tgt,
    }


@app.post("/api/studio/transcribe")
async def api_studio_transcribe(
    file: UploadFile = File(...),
    language: str = Form("auto"),
    country: str = Form(""),
    skip_preprocessing: str = Form("0"),
    allow_seamless: str = Form("0"),
) -> dict:
    """Studio: audio → matn (Faster-Whisper; Seamless faqat allow_seamless=1)."""
    from backend.config import WHISPER_MODEL_DIR, whisper_model_ready
    from backend.services.audio_asr_pipeline import looks_preprocessed
    from backend.services.job_progress import job_slot, progress_callback, set_progress
    from backend.services.studio_languages import nllb_code
    from backend.services.worker_control import prepare_worker_for_job

    raw = await file.read()
    if not raw or len(raw) < 64:
        raise HTTPException(400, "Audio bo‘sh yoki juda qisqa")
    if len(raw) > 500 * 1024 * 1024:
        raise HTTPException(400, "Audio juda katta (max 500 MB)")

    lang = (language or "auto").strip().lower()
    if lang not in ASR_LANGUAGES and lang not in {"auto", "uzn"}:
        lang = "auto"
    ctry = country if country in COUNTRY_KEYS else ""
    skip_flag = str(skip_preprocessing or "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    orig_name = file.filename or "audio.wav"
    if looks_preprocessed(orig_name):
        skip_flag = True

    suffix = Path(orig_name).suffix.lower() or ".wav"
    if suffix not in {
        ".webm",
        ".weba",
        ".wav",
        ".ogg",
        ".oga",
        ".opus",
        ".mp3",
        ".m4a",
        ".mp4",
        ".flac",
        ".mkv",
        ".mov",
    }:
        suffix = ".wav"

    tmp_dir = DATA_DIR / "studio_asr"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    # Original nomni saqlash — looks_preprocessed(tmp.name) ishlashi uchun
    safe_stem = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in Path(orig_name).stem)[
        :80
    ] or "audio"
    tmp = tmp_dir / f"asr-{int(time.time() * 1000)}-{safe_stem}{suffix}"
    try:
        tmp.write_bytes(raw)

        def _run_whisper() -> dict:
            from backend.services.audio_asr_pipeline import audio_asr_pipeline

            logger.info(
                "Studio STT: backend=faster-whisper model=%s lang=%s skip_preprocessing=%s file=%s",
                WHISPER_MODEL_DIR,
                lang,
                skip_flag,
                orig_name,
            )
            with job_slot("studio_transcribe", "Boshqa AI ish tugaguncha navbatda…"):
                set_progress(
                    "studio_transcribe",
                    20,
                    "asr",
                    "Whisper…" if skip_flag else "VAD + denoise + Whisper…",
                    worker="faster-whisper",
                )
                result = audio_asr_pipeline.process_file(
                    tmp,
                    language=lang,
                    skip_preprocessing=skip_flag,
                )
                set_progress(
                    "studio_transcribe",
                    95,
                    "asr",
                    "Tayyor",
                    worker="faster-whisper",
                )
                wr = result.whisper
                mms = result.mms
                detected = (wr.language if wr else None) or lang
                low = bool(wr.low_confidence) if wr else False
                warning = (
                    (result.stats.get("warning") if result.stats else None)
                    or (wr.warning if wr else "")
                    or ""
                )
                backend_used = str(
                    (result.stats or {}).get("backend_used") or "faster-whisper"
                )
                return {
                    "text": result.text or "",
                    "language": detected,
                    "detected_language": detected,
                    "nllb_lang": (wr.nllb_lang if wr else None) or nllb_code(detected),
                    "segments": [s.to_dict() for s in (wr.segments if wr else [])],
                    "language_probs": (wr.language_probs if wr else {}) or {},
                    "backend": backend_used,
                    "backend_used": backend_used,
                    "model_path": (wr.model_dir if wr else None) or str(WHISPER_MODEL_DIR),
                    "skip_preprocessing": bool(result.stats.get("skip_preprocessing")),
                    "low_confidence": low and not bool(result.text),
                    "warning": warning if (low and not result.text) else "",
                    "avg_logprob": wr.avg_logprob if wr else None,
                    "mms": None if mms is None else mms.to_dict(),
                    "ctc_used": bool((result.stats or {}).get("ctc_used")),
                    "gemma_used": bool((result.stats or {}).get("gemma_used")),
                    "stats": result.stats,
                }

        def _run_seamless() -> dict:
            from backend.config import SEAMLESS_DIR
            from backend.services.seamless_rpc import seamless_rpc

            logger.warning(
                "Studio STT FALLBACK: backend=seamless model=%s lang=%s file=%s",
                SEAMLESS_DIR,
                lang,
                orig_name,
            )
            with job_slot("studio_transcribe", "Boshqa AI ish tugaguncha navbatda…"):
                ready = prepare_worker_for_job(
                    "seamless",
                    on_progress=progress_callback("studio_transcribe"),
                    free_peers=True,
                )
                if not ready.get("ok"):
                    raise RuntimeError(
                        ready.get("error") or "Transkripsiya modeli ishga tushmadi"
                    )
                set_progress(
                    "studio_transcribe",
                    45,
                    "asr",
                    "SeamlessM4T…",
                    worker="seamless",
                )
                text = seamless_rpc.transcribe(tmp, lang, ctry)
                # Seamless tgt aniqlangan bo‘lishi mumkin — tilni map qilamiz
                detected = lang if lang not in {"auto", ""} else "tg"
                from backend.config import resolve_seamless_tgt_lang

                tgt = resolve_seamless_tgt_lang(lang if lang != "auto" else "tg", ctry)
                iso = {"tgk": "tg", "uzn": "uz", "rus": "ru", "eng": "en", "kaz": "kk", "kir": "ky"}.get(
                    tgt, detected
                )
                return {
                    "text": (text or "").strip(),
                    "language": iso,
                    "detected_language": iso,
                    "nllb_lang": nllb_code(iso),
                    "segments": [],
                    "backend": "seamless",
                    "backend_used": "seamless",
                    "model_path": str(SEAMLESS_DIR),
                    "seamless_tgt": tgt,
                }

        whisper_ok = whisper_model_ready()
        allow_seam = str(allow_seamless or "0").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        logger.info(
            "Studio STT route: whisper_ready=%s requested_lang=%s skip=%s allow_seamless=%s model=%s",
            whisper_ok,
            lang,
            skip_flag,
            allow_seam,
            WHISPER_MODEL_DIR,
        )
        if not whisper_ok:
            if allow_seam:
                logger.warning(
                    "Whisper model yo‘q (%s) — allow_seamless=1, Seamless ishlatiladi",
                    WHISPER_MODEL_DIR,
                )
                payload = await asyncio.to_thread(_run_seamless)
            else:
                raise HTTPException(
                    503,
                    "Faster-Whisper modeli topilmadi "
                    f"({WHISPER_MODEL_DIR}). "
                    "model.bin joylang yoki offline download qiling. "
                    "Seamless majburiy bo‘lsa: allow_seamless=1 "
                    "(tojik radio uchun tavsiya etilMAYDI).",
                )
        else:
            try:
                payload = await asyncio.to_thread(_run_whisper)
            except Exception as exc:
                logger.exception("Faster-Whisper xato (model=%s)", WHISPER_MODEL_DIR)
                if allow_seam:
                    logger.warning("allow_seamless=1 — Seamless zaxira")
                    payload = await asyncio.to_thread(_run_seamless)
                else:
                    raise HTTPException(
                        503,
                        f"Faster-Whisper ishlamadi: {str(exc)[:300]}. "
                        "Seamless fallback o‘chirilgan (allow_seamless=0).",
                    ) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Studio transkripsiya xatosi")
        raise HTTPException(503, str(exc)[:500]) from exc
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass

    logger.info(
        "Studio STT done: backend_used=%s detected_language=%s segs=%s",
        payload.get("backend_used"),
        payload.get("detected_language"),
        len(payload.get("segments") or []),
    )
    return payload


@app.get("/api/studio/transcribe/progress")
async def api_studio_transcribe_progress() -> dict:
    """Transkripsiya foizi (GPU kutish / bo‘laklar) + umumiy job navbati."""
    from backend.services.job_progress import get_progress
    from backend.services.seamless_rpc import seamless_rpc

    job = await asyncio.to_thread(get_progress)
    seam = await asyncio.to_thread(seamless_rpc.progress)
    # Navbat / model start xabari ustuvor; ASR foizi keyin
    if job.get("busy") and job.get("stage") in {"queue", "gpu_free", "gpu_wait", "start", "loading"}:
        return {
            "pct": job.get("pct") or 0,
            "stage": job.get("stage") or "",
            "detail": job.get("detail") or "",
            "busy": True,
        }
    if seam.get("busy") or (seam.get("pct") or 0) > 0:
        return seam
    if job.get("busy"):
        return {
            "pct": job.get("pct") or 0,
            "stage": job.get("stage") or "",
            "detail": job.get("detail") or "",
            "busy": True,
        }
    return seam


@app.get("/api/studio/job-progress")
async def api_studio_job_progress() -> dict:
    """Umumiy AI ish foizi: navbat, GPU kutish, model start."""
    from backend.services.job_progress import get_progress

    return await asyncio.to_thread(get_progress)


@app.post("/api/studio/ocr")
async def api_studio_ocr(file: UploadFile = File(...)) -> dict:
    """Studio: rasm/PDF → matn (Tesseract; PDF matn qatlami bo‘lsa u)."""
    from backend.services.ocr_parser import ocr_parser

    raw = await file.read()
    if not raw:
        raise HTTPException(400, "Bo‘sh fayl")
    if len(raw) > 40 * 1024 * 1024:
        raise HTTPException(400, "Fayl juda katta (max 40 MB)")

    suffix = Path(file.filename or "doc.png").suffix.lower() or ".png"
    if suffix not in {
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".tif",
        ".tiff",
        ".bmp",
        ".pdf",
        ".gif",
    }:
        raise HTTPException(400, "Faqat rasm yoki PDF")

    tmp_dir = DATA_DIR / "studio_ocr"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp = tmp_dir / f"ocr-{int(time.time() * 1000)}{suffix}"
    try:
        tmp.write_bytes(raw)
        text = await asyncio.to_thread(ocr_parser.extract, tmp, "surya")
        text = (text or "").strip()
    except Exception as exc:
        logger.exception("Studio matn ajratish xatosi")
        raise HTTPException(503, str(exc)[:500]) from exc
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass

    return {
        "text": text,
        "pages": [{"text": text, "boxes": []}],
    }


# ---------------------------------------------------------------------------
# Studio: fayl suhbat (alohida baza — documents.db ga aralashmaydi)
# ---------------------------------------------------------------------------


def _studio_docs_after_upload(file_id: int, needs_extract: bool) -> None:
    """OCR/ASR (kerak bo‘lsa) + Gemma ishga tushirish + xulosa fonda."""
    from backend.services import studio_docs
    from backend.services.job_progress import job_slot, set_progress

    if needs_extract:
        try:
            with job_slot("studio_extract", "Boshqa AI ish tugaguncha navbatda…"):
                set_progress(
                    "studio_extract",
                    20,
                    "extract",
                    "Fayldan matn ajratilmoqda…",
                )
                studio_docs.complete_extract(file_id)
        except Exception:
            logger.exception("Studio docs fonda extract")
    row = studio_docs.get_file(file_id, include_text=True)
    if not row:
        return
    text = (row.get("text_content") or "").strip()
    if not text or (row.get("summary") or "").strip():
        return
    # Avto-xulosa qisqa bo‘lsin — uzun PDF 20+ bo‘lak GPU ni soatlab band qilib,
    # keyingi fayl yuklash / matn ajratishni «osilib» qoldirardi.
    summary_src = text if len(text) <= 10_000 else text[:10_000] + "\n…"
    settings = get_all_settings()
    model = settings.get("llm_summary_model") or settings.get("llm_model", "gemma-4")
    quant = settings.get("quantization", "auto")
    try:
        with job_slot("studio_summary", "Boshqa AI ish tugaguncha navbatda…"):
            set_progress(
                "studio_summary",
                20,
                "prepare",
                "Xulosa modeli tayyorlanmoqda…",
                worker="gemma",
            )
            summary = llm_rpc.summarize(summary_src, model, quant)
            if (summary or "").strip():
                studio_docs.set_summary(file_id, summary)
    except Exception:
        logger.exception("Studio docs avto-xulosa")


class StudioDocChatIn(BaseModel):
    message: str = Field(..., min_length=1, max_length=8000)


@app.post("/api/studio/docs/upload")
async def api_studio_docs_upload(
    file: UploadFile = File(...),
    background_tasks: BackgroundTasks = BackgroundTasks(),
) -> dict:
    """Faylni alohida studio_docs bazasiga darhol yozadi; og‘ir matn fonda."""
    from backend.services import studio_docs

    raw = await file.read()
    try:
        meta = await asyncio.to_thread(
            studio_docs.save_upload, file.filename or "file.bin", raw
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        logger.exception("Studio docs upload")
        raise HTTPException(503, str(exc)[:500]) from exc
    background_tasks.add_task(_studio_docs_after_upload, int(meta["id"]), bool(meta.get("needs_extract")))
    return meta


@app.get("/api/studio/docs")
async def api_studio_docs_list(limit: int = Query(40, ge=1, le=100)) -> dict:
    from backend.services import studio_docs

    items = await asyncio.to_thread(studio_docs.list_files, limit)
    return {"items": items}


@app.get("/api/studio/docs/{file_id}")
async def api_studio_docs_get(file_id: int) -> dict:
    from backend.services import studio_docs

    row = await asyncio.to_thread(lambda: studio_docs.get_file(file_id, include_text=True))
    if not row:
        raise HTTPException(404, "Fayl topilmadi")
    return row


@app.delete("/api/studio/docs/{file_id}")
async def api_studio_docs_delete(file_id: int) -> dict:
    from backend.services import studio_docs

    ok = await asyncio.to_thread(studio_docs.delete_file, file_id)
    if not ok:
        raise HTTPException(404, "Fayl topilmadi")
    return {"ok": True, "id": file_id}


@app.post("/api/studio/docs/{file_id}/summarize")
async def api_studio_docs_summarize(file_id: int) -> dict:
    """Yuklangan faylning qisqa mazmuni (Gemma) — kuzatuv bazasiga yozilmaydi."""
    from backend.services import studio_docs
    from backend.services.job_progress import job_slot, set_progress

    row = await asyncio.to_thread(lambda: studio_docs.get_file(file_id, include_text=True))
    if not row:
        raise HTTPException(404, "Fayl topilmadi")
    text = (row.get("text_content") or "").strip()
    if not text:
        raise HTTPException(400, "Faylda matn yo‘q")

    settings = get_all_settings()
    model = settings.get("llm_summary_model") or settings.get("llm_model", "gemma-4")
    quant = settings.get("quantization", "auto")

    def _run() -> str:
        with job_slot("studio_summary", "Boshqa AI ish tugaguncha navbatda…"):
            set_progress(
                "studio_summary",
                20,
                "prepare",
                "Xulosa modeli tayyorlanmoqda…",
                worker="gemma",
            )
            return llm_rpc.summarize(text, model, quant)

    try:
        summary = await asyncio.to_thread(_run)
    except Exception as exc:
        logger.exception("Studio docs summarize")
        raise HTTPException(503, str(exc)[:500]) from exc
    summary = (summary or "").strip()
    if not summary:
        raise HTTPException(422, "Xulosa yaratilmadi")
    updated = await asyncio.to_thread(studio_docs.set_summary, file_id, summary)
    return updated or {"id": file_id, "summary": summary}


@app.get("/api/studio/docs/{file_id}/messages")
async def api_studio_docs_messages(file_id: int) -> dict:
    from backend.services import studio_docs

    if not await asyncio.to_thread(studio_docs.get_file, file_id):
        raise HTTPException(404, "Fayl topilmadi")
    items = await asyncio.to_thread(studio_docs.list_messages, file_id)
    return {"items": items}


@app.post("/api/studio/docs/{file_id}/chat")
async def api_studio_docs_chat(file_id: int, body: StudioDocChatIn) -> dict:
    """Faqat shu fayl matni asosida savol-javob."""
    from backend.services import studio_docs
    from backend.services.job_progress import job_slot, set_progress

    question = body.message.strip()
    if not question:
        raise HTTPException(400, "Savol bo‘sh")
    try:
        context, meta = await asyncio.to_thread(studio_docs.build_context, file_id)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    await asyncio.to_thread(studio_docs.add_message, file_id, "user", question)

    settings = get_all_settings()
    model = settings.get("llm_summary_model") or settings.get("llm_model", "gemma-4")
    quant = settings.get("quantization", "auto")

    def _run() -> str:
        with job_slot("studio_chat", "Boshqa AI ish tugaguncha navbatda…"):
            set_progress(
                "studio_chat",
                20,
                "prepare",
                "Javob modeli tayyorlanmoqda…",
                worker="gemma",
            )
            return llm_rpc.answer_with_context(question, context, model, quant)

    try:
        reply = await asyncio.to_thread(_run)
    except Exception as exc:
        logger.exception("Studio docs chat")
        raise HTTPException(503, str(exc)[:500]) from exc

    reply = (reply or "").strip() or "Javob olinmadi."
    msg = await asyncio.to_thread(studio_docs.add_message, file_id, "assistant", reply)
    return {
        "role": "assistant",
        "reply": reply,
        "message": msg,
        "file": {"id": meta["id"], "filename": meta["filename"]},
    }


# ---------------------------------------------------------------------------
# WebSocket
# ---------------------------------------------------------------------------

@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    """
    Real-time yangilanishlar:
        document_updated, queue_status, folders
    """
    await hub.connect(ws)
    try:
        await ws.send_json({"type": "hello", "payload": {"queue": queue_counts()}})
        while True:
            # Mijoz ping yuborishi mumkin — shunchaki o'qiymiz
            await ws.receive_text()
    except WebSocketDisconnect:
        await hub.disconnect(ws)
    except Exception:
        await hub.disconnect(ws)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "backend.main:app",
        host=HOST,
        port=PORT,
        reload=False,
        factory=False,
    )
