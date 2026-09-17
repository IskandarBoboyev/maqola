"""Videokarta: band bo‘lsa kutish, ikkinchi kartaga o‘tish, cuDNN sozlash."""

from __future__ import annotations

import logging
import os
import subprocess
import time
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)

WaitFn = Callable[[dict[str, Any]], None]


def configure_torch_cudnn() -> None:
    """Host/eski cuDNN aralashmasini kamaytiradi."""
    try:
        import torch

        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = True
        if hasattr(torch.backends.cudnn, "allow_tf32"):
            torch.backends.cudnn.allow_tf32 = True
    except Exception as exc:
        logger.debug("cuDNN sozlanmadi: %s", exc)


def disable_cudnn() -> None:
    """SUBLIBRARY_LOADING_FAILED da convolution cuDNN siz (sekinroq, ishlaydi)."""
    try:
        import torch

        torch.backends.cudnn.enabled = False
        logger.warning("cuDNN o‘chirildi — CUDA conv fallback")
    except Exception:
        pass


def is_cudnn_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return any(
        n in msg
        for n in (
            "cudnn",
            "sublibrary_loading_failed",
            "cudnnfinalize",
            "ptrdesc",
            "tensor_descriptor",
        )
    )


def is_cuda_capacity_error(exc: BaseException) -> bool:
    name = type(exc).__name__.lower()
    if "outofmemory" in name:
        return True
    msg = str(exc).lower()
    return any(
        n in msg
        for n in (
            "out of memory",
            "cuda error: out of memory",
            "cudnn",
            "sublibrary",
            "cublas",
            "device-side assert",
        )
    )


def visible_gpu_indices() -> list[int]:
    """CUDA_VISIBLE_DEVICES dagi jismoniy indekslar (bo‘sh = hammasi)."""
    raw = (os.environ.get("CUDA_VISIBLE_DEVICES") or "").strip()
    if not raw or raw.lower() in {"cpu", "none", "-"}:
        return [row["index"] for row in gpu_rows()]
    out: list[int] = []
    for part in raw.split(","):
        part = part.strip()
        if part.isdigit():
            out.append(int(part))
    return out


def gpu_rows() -> list[dict[str, int]]:
    """nvidia-smi: index, used_mb, total_mb, util_pct, free_mb."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
    except Exception:
        return []
    rows: list[dict[str, int]] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            idx, used, total, util = (int(float(p)) for p in parts[:4])
        except ValueError:
            continue
        rows.append(
            {
                "index": idx,
                "used_mb": used,
                "total_mb": total,
                "util_pct": util,
                "free_mb": max(0, total - used),
            }
        )
    return rows


def pick_roomy_gpus(need_mb: int, want: int = 2) -> list[int]:
    """Eng bo‘sh kartalar (visible)."""
    allow = set(visible_gpu_indices())
    rows = [r for r in gpu_rows() if r["index"] in allow] or gpu_rows()
    rows.sort(key=lambda r: r["free_mb"], reverse=True)
    picked = [r["index"] for r in rows if r["free_mb"] >= need_mb][: max(1, want)]
    if picked:
        return picked
    if rows:
        return [rows[0]["index"]]
    return []


def wait_for_gpus(
    need_mb: int = 2800,
    timeout_s: float = 180.0,
    *,
    on_wait: WaitFn | None = None,
) -> list[int]:
    """Band GPU bo‘shaguncha kutadi. Qaytish: foydalanish mumkin indekslar."""
    deadline = time.monotonic() + max(5.0, timeout_s)
    last: list[int] = []
    while True:
        last = pick_roomy_gpus(need_mb, want=2)
        rows = gpu_rows()
        free_ok = False
        if last:
            by = {r["index"]: r for r in rows}
            free_ok = any(by.get(i, {}).get("free_mb", 0) >= need_mb for i in last)
            # Ikki karta: jami yetarli bo‘lsa ham OK
            if not free_ok and len(last) >= 2:
                total_free = sum(by.get(i, {}).get("free_mb", 0) for i in last)
                free_ok = total_free >= need_mb
        if free_ok:
            return last
        remain = deadline - time.monotonic()
        if remain <= 0:
            logger.warning("GPU %ss ichida bo‘shmadi — mavjud bilan davom", int(timeout_s))
            return last or pick_roomy_gpus(0, want=2)
        snapshot = {
            "stage": "gpu_wait",
            "need_mb": need_mb,
            "gpus": rows,
            "remain_s": int(remain),
        }
        if on_wait:
            on_wait(snapshot)
        else:
            logger.info("GPU band — kutilyapti (%.0fs qoldi)", remain)
        time.sleep(2.0)


def local_cuda_index(physical: int) -> int | None:
    """Jismoniy indeks → jarayondagi cuda:N (CUDA_VISIBLE_DEVICES)."""
    vis = visible_gpu_indices()
    if physical in vis:
        return vis.index(physical)
    return None
