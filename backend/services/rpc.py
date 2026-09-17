"""Lokal mikroserverlarga JSON so'rov (stdlib, qo'shimcha paket yo'q)."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any


def _ensure_worker_for_url(url: str) -> None:
    """Port o'chiq bo'lsa, mos workerni qayta yoqadi va tayyorligini kutadi."""
    try:
        from backend.services.worker_control import ensure_worker_ready, worker_id_for_url
    except Exception:
        return
    wid = worker_id_for_url(url)
    if not wid:
        return
    try:
        ensure_worker_ready(wid)
    except Exception:
        return


def rpc_json(
    url: str,
    payload: dict[str, Any] | None = None,
    *,
    method: str = "POST",
    timeout: float = 900,
    retries: int = 5,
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
            raise RuntimeError(f"Model server {exc.code}: {body or exc.reason}") from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            last = exc
            if attempt == 0 and autostart:
                _ensure_worker_for_url(url)
            else:
                time.sleep(1.2 * max(1, attempt))
    raise RuntimeError(
        f"Model serverga ulanilmadi ({url}). "
        "Avval `./scripts/start_workers.sh` ni ishga tushiring."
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
    for attempt in range(5):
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
                _ensure_worker_for_url(url)
            else:
                time.sleep(1.2 * max(1, attempt))
    raise RuntimeError(
        f"Model serverga ulanilmadi ({url}). "
        "Avval `./scripts/start_workers.sh` ni ishga tushiring."
    ) from last
