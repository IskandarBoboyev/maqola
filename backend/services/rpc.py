"""Lokal mikroserverlarga JSON so'rov (stdlib, qo'shimcha paket yo'q)."""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.request
from typing import Any

logger = logging.getLogger(__name__)


def _ensure_worker_for_url(url: str, *, force_restart: bool = False) -> None:
    """Port o'chiq bo'lsa, mos workerni qayta yoqadi va tayyorligini kutadi."""
    try:
        from backend.services.worker_control import prepare_worker_for_job, worker_id_for_url
    except Exception:
        return
    wid = worker_id_for_url(url)
    if not wid:
        return
    try:
        from backend.services.job_progress import get_progress, progress_callback

        op = str((get_progress() or {}).get("op") or wid)
        res = prepare_worker_for_job(
            wid,
            on_progress=progress_callback(op),
            free_peers=True,
            force_restart=force_restart,
        )
        if not res.get("ok"):
            logger.warning("Worker %s tayyor emas: %s", wid, res.get("error"))
    except Exception as exc:
        logger.warning("Worker avto-start (%s): %s", wid, exc)


def rpc_json(
    url: str,
    payload: dict[str, Any] | None = None,
    *,
    method: str = "POST",
    timeout: float = 900,
    retries: int = 8,
    autostart: bool = True,
) -> dict[str, Any]:
    """
    GET/POST JSON. Server o'chiq bo'lsa qayta urinadi va workerni yoqadi.

    Foydalanuvchi kutib turadigan qisqa so'rovlar uchun `retries=1,
    autostart=False` berilsa, chaqiruv darhol uziladi (workerni ko'tarish
    30 soniyagacha cho'zilishi mumkin).
    """
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    last: Exception | None = None
    forced = False
    for attempt in range(max(1, retries)):
        req = urllib.request.Request(
            url,
            data=data,
            method=method,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8")
            if not raw:
                return {}
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {"result": parsed}
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:800]
            # 502/503 — worker yuklanayotgan / qayta start
            if exc.code in {502, 503, 504} and autostart and attempt + 1 < retries:
                last = RuntimeError(f"Model server {exc.code}: {body or exc.reason}")
                if attempt == 0:
                    _ensure_worker_for_url(url, force_restart=False)
                elif attempt >= 2 and not forced:
                    forced = True
                    _ensure_worker_for_url(url, force_restart=True)
                else:
                    time.sleep(1.5 * (attempt + 1))
                continue
            raise RuntimeError(f"Model server {exc.code}: {body or exc.reason}") from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            last = exc
            if not autostart:
                break
            if attempt == 0:
                _ensure_worker_for_url(url, force_restart=False)
                time.sleep(1.0)
            elif attempt >= 2 and not forced:
                forced = True
                _ensure_worker_for_url(url, force_restart=True)
                time.sleep(1.5)
            else:
                time.sleep(1.5 * max(1, attempt))
    raise RuntimeError(
        f"Model serverga ulanilmadi ({url}). "
        "Model avtomatik ishga tushirilmoqda edi — biroz kutib qayta urinib ko‘ring."
    ) from last


def rpc_bytes(
    url: str,
    payload: dict[str, Any] | None = None,
    *,
    timeout: float = 900,
) -> tuple[bytes, dict[str, str]]:
    """JSON yuborib, ikkilik javob (masalan WAV) oladi. Sarlavhalar ham qaytadi."""
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    last: Exception | None = None
    forced = False
    for attempt in range(8):
        req = urllib.request.Request(
            url,
            data=data,
            method="POST",
            headers={"Content-Type": "application/json", "Accept": "*/*"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read(), dict(resp.headers)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:800]
            raise RuntimeError(f"Model server {exc.code}: {body or exc.reason}") from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            last = exc
            if attempt == 0:
                _ensure_worker_for_url(url, force_restart=False)
                time.sleep(1.0)
            elif attempt >= 2 and not forced:
                forced = True
                _ensure_worker_for_url(url, force_restart=True)
                time.sleep(1.5)
            else:
                time.sleep(1.5 * max(1, attempt))
    raise RuntimeError(
        f"Model serverga ulanilmadi ({url}). "
        "Model avtomatik ishga tushirilmoqda edi — biroz kutib qayta urinib ko‘ring."
    ) from last
