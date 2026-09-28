"""AI ishlarining foizi / kutish xabari — UI poll qiladi."""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from typing import Any, Generator

_lock = threading.Lock()
_state: dict[str, Any] = {
    "op": "",
    "pct": 0,
    "stage": "idle",
    "detail": "",
    "busy": False,
    "worker": "",
    "updated_at": 0.0,
}

# Bir vaqtda bir og‘ir AI ish (GPU navbati)
_run_lock = threading.Lock()


def get_progress() -> dict[str, Any]:
    with _lock:
        return dict(_state)


def set_progress(
    op: str,
    pct: int,
    stage: str,
    detail: str,
    *,
    worker: str = "",
    busy: bool = True,
) -> None:
    with _lock:
        _state.update(
            {
                "op": op or _state.get("op") or "",
                "pct": max(0, min(100, int(pct))),
                "stage": stage or "",
                "detail": (detail or "")[:300],
                "busy": bool(busy),
                "worker": worker or _state.get("worker") or "",
                "updated_at": time.time(),
            }
        )


def clear_progress() -> None:
    with _lock:
        _state.update(
            {
                "op": "",
                "pct": 0,
                "stage": "idle",
                "detail": "",
                "busy": False,
                "worker": "",
                "updated_at": time.time(),
            }
        )


def progress_callback(op: str):
    """prepare_worker_for_job uchun on_progress."""

    def _cb(info: dict[str, Any]) -> None:
        set_progress(
            op,
            int(info.get("pct") or 0),
            str(info.get("stage") or ""),
            str(info.get("detail") or ""),
            worker=str(info.get("worker") or ""),
            busy=True,
        )

    return _cb


@contextmanager
def job_slot(op: str, detail: str = "Navbatda…") -> Generator[bool, None, None]:
    """Boshqa AI ish tugaguncha kutadi; True = navbatda turdi."""
    waited = False
    if not _run_lock.acquire(blocking=False):
        waited = True
        set_progress(op, 1, "queue", detail or "Boshqa AI ish tugaguncha navbatda…")
        _run_lock.acquire()
    try:
        set_progress(op, 2, "start", "Boshlanmoqda…")
        yield waited
    finally:
        clear_progress()
        _run_lock.release()
