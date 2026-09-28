"""Gemma / Seamless / NLLB mikroserverlarini UI dan yoqish va o‘chirish."""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from backend.config import (
    BIND_HOST,
    PROJECT_ROOT,
    USE_MODEL_SERVERS,
    apply_worker_cuda_env,
    worker_cuda_visible_devices,
)
from backend.services.model_health import WORKER_SPECS, probe_worker

logger = logging.getLogger(__name__)

_SPEC_BY_ID = {s["id"]: s for s in WORKER_SPECS}

# Oʻzbekiston / Tojikiston pipeline uchun asosiy workerlar (TranslateGemma ixtiyoriy)
REQUIRED_PIPELINE_WORKERS: tuple[str, ...] = (
    "gemma",
    "nllb",
    "surya",
    "seamless",
    "tts",
    "embed",
)

WORKER_START_TIMEOUTS: dict[str, float] = {
    "gemma": 180.0,
    "translategemma": 180.0,
    "nllb": 240.0,
    "surya": 120.0,
    "seamless": 180.0,
    "tts": 120.0,
    "embed": 60.0,
}

# Ish uchun taxminiy bo‘sh VRAM (MB) — band bo‘lsa kutish / peer to‘xtatish
WORKER_NEED_MB: dict[str, int] = {
    "gemma": 4200,
    "translategemma": 4200,
    "nllb": 3800,
    "surya": 2200,
    "seamless": 2800,
    "tts": 2400,
    "embed": 0,
}

WORKER_LABELS: dict[str, str] = {
    "gemma": "Xulosa (Gemma)",
    "translategemma": "TranslateGemma",
    "nllb": "Tarjima (NLLB)",
    "surya": "OCR (Surya)",
    "seamless": "Transkripsiya (Seamless)",
    "tts": "Ovoz (TTS)",
    "embed": "Embedding",
}

_ALL_GPU_WORKERS: tuple[str, ...] = (
    "gemma",
    "nllb",
    "surya",
    "translategemma",
    "seamless",
    "tts",
)

ProgressFn = Callable[[dict[str, Any]], None]


def worker_spec(worker_id: str) -> dict[str, Any]:
    spec = _SPEC_BY_ID.get(worker_id)
    if spec is None:
        raise KeyError(worker_id)
    return spec


def worker_id_for_url(url: str) -> str | None:
    """RPC URL dan worker id (masalan …:8001/summarize → gemma)."""
    raw = (url or "").strip()
    if not raw:
        return None
    for spec in WORKER_SPECS:
        base = str(spec.get("url") or "").rstrip("/")
        if base and (raw == base or raw.startswith(base + "/")):
            return str(spec["id"])
    return None


def worker_label(worker_id: str) -> str:
    return WORKER_LABELS.get(worker_id, worker_id)


def _gpu_index_set(raw: str | None) -> set[str]:
    if not raw:
        return set()
    return {p.strip() for p in str(raw).split(",") if p.strip()}


def workers_sharing_gpu(worker_id: str) -> set[str]:
    """Shu worker bilan umumiy GPU indeksi bor boshqa workerlar."""
    mine = _gpu_index_set(worker_cuda_visible_devices(worker_id))
    if not mine:
        return set()
    peers: set[str] = set()
    for wid in _ALL_GPU_WORKERS:
        if wid == worker_id:
            continue
        theirs = _gpu_index_set(worker_cuda_visible_devices(wid))
        if theirs & mine:
            peers.add(wid)
    return peers


def live_gpu_peers(worker_id: str) -> list[str]:
    """Hozir listen/ready bo‘lgan, bir xil GPU dagi peerlar."""
    out: list[str] = []
    for wid in sorted(workers_sharing_gpu(worker_id)):
        try:
            probe = probe_worker(worker_spec(wid))
        except Exception:
            continue
        if probe.get("ready") or probe.get("listening"):
            out.append(wid)
    return out


def stop_gpu_peers(worker_id: str) -> list[str]:
    """Bir xil kartadagi workerlarni to‘xtatadi — VRAM bo‘shatadi."""
    stopped: list[str] = []
    for other in live_gpu_peers(worker_id):
        try:
            res = stop_worker(other)
        except Exception as exc:
            logger.debug("%s peer to‘xtatilmadi: %s", other, exc)
            continue
        if not res.get("already"):
            stopped.append(other)
            logger.info("%s to‘xtatildi — %s uchun VRAM", other, worker_id)
    return stopped


def ensure_worker_ready(
    worker_id: str,
    timeout: float | None = None,
    *,
    require_ready: bool = False,
    on_progress: ProgressFn | None = None,
) -> dict[str, Any]:
    """Kerak bo‘lsa workerni yoqadi va /status ready yoki /health ni kutadi."""
    if not USE_MODEL_SERVERS:
        return {"ok": True, "already": True, "action": "ensure", "mode": "in-process"}
    spec = worker_spec(worker_id)
    label = worker_label(worker_id)
    budget = float(timeout) if timeout is not None else WORKER_START_TIMEOUTS.get(
        worker_id, 90.0
    )
    must_ready = require_ready or worker_id in {"gemma", "translategemma"}

    def _prog(pct: int, stage: str, detail: str) -> None:
        if on_progress:
            on_progress(
                {
                    "pct": pct,
                    "stage": stage,
                    "detail": detail,
                    "worker": worker_id,
                    "busy": True,
                }
            )

    probe = probe_worker(spec)
    if probe.get("ready"):
        return {"ok": True, "already": True, "action": "ensure", "worker": probe}
    if probe.get("listening") and not must_ready:
        return {"ok": True, "already": True, "action": "ensure", "worker": probe}

    _prog(18, "start", f"{label} ishga tushirilmoqda…")
    res = start_worker(worker_id, wait_s=budget)
    if res.get("ok") is False and not res.get("already"):
        return {
            "ok": False,
            "already": False,
            "action": "ensure",
            "error": res.get("error") or f"{worker_id} ishga tushmadi",
            "worker": res.get("worker"),
        }

    deadline = time.time() + budget
    last = res.get("worker") or probe_worker(spec)
    while time.time() < deadline:
        last = probe_worker(spec)
        if last.get("ready"):
            _prog(35, "ready", f"{label} tayyor")
            return {
                "ok": True,
                "already": bool(res.get("already")),
                "action": "ensure",
                "worker": last,
            }
        if last.get("listening") and not must_ready:
            return {
                "ok": True,
                "already": bool(res.get("already")),
                "action": "ensure",
                "worker": last,
                "note": "listening",
            }
        if last.get("listening") and must_ready:
            remain = int(max(0, deadline - time.time()))
            _prog(25, "loading", f"{label} model yuklanmoqda… ({remain}s)")
        time.sleep(1.0)

    err = (
        (last or {}).get("error")
        or f"{worker_id} {int(budget)}s ichida tayyor bo‘lmadi. Log: {spec.get('log_file')}"
    )
    return {
        "ok": False,
        "already": False,
        "action": "ensure",
        "error": err,
        "worker": last,
    }


def prepare_worker_for_job(
    worker_id: str,
    *,
    on_progress: ProgressFn | None = None,
    free_peers: bool = True,
    timeout: float | None = None,
    force_restart: bool = False,
) -> dict[str, Any]:
    """
    Ish uchun modelni tayyorlaydi:
    1) allaqachon ready bo‘lsa — darhol
    2) bir xil GPU dagi boshqa model bo‘lsa — xabar + to‘xtatish + VRAM kutish
    3) kerakli modelni avto-start + ready kutish
    """
    if not USE_MODEL_SERVERS:
        return {"ok": True, "already": True, "action": "prepare", "mode": "in-process"}

    label = worker_label(worker_id)

    def _prog(pct: int, stage: str, detail: str) -> None:
        if on_progress:
            on_progress(
                {
                    "pct": pct,
                    "stage": stage,
                    "detail": detail,
                    "worker": worker_id,
                    "busy": True,
                }
            )

    try:
        spec = worker_spec(worker_id)
    except KeyError:
        return {"ok": False, "action": "prepare", "error": f"Noma'lum model: {worker_id}"}

    if force_restart:
        _prog(3, "restart", f"{label} qayta ishga tushirilmoqda…")
        try:
            stop_worker(worker_id)
        except Exception as exc:
            logger.debug("force restart stop: %s", exc)
        time.sleep(0.6)

    probe = probe_worker(spec)
    if probe.get("ready") and not force_restart:
        _prog(40, "ready", f"{label} tayyor — ish bajarilmoqda…")
        return {"ok": True, "already": True, "action": "prepare", "worker": probe}

    stopped: list[str] = []
    if free_peers:
        peers = live_gpu_peers(worker_id)
        if peers:
            names = ", ".join(worker_label(p) for p in peers)
            _prog(
                5,
                "gpu_free",
                f"Videokarta band ({names}). Bo‘shatilmoqda — keyin {label} ishga tushadi…",
            )
            stopped = stop_gpu_peers(worker_id)
            need = int(WORKER_NEED_MB.get(worker_id, 2800) or 0)
            if need > 0:
                from backend.services.gpu_guard import wait_for_gpus

                def _on_wait(info: dict[str, Any]) -> None:
                    remain = int(info.get("remain_s") or 0)
                    _prog(
                        10,
                        "gpu_wait",
                        f"Videokarta bo‘shashi kutilmoqda… ({remain}s) — keyin {label}",
                    )

                wait_for_gpus(need_mb=need, timeout_s=120.0, on_wait=_on_wait)

    _prog(15, "start", f"{label} ishga tushirilmoqda…")
    res = ensure_worker_ready(
        worker_id,
        timeout=timeout,
        require_ready=True,
        on_progress=on_progress,
    )
    if not res.get("ok"):
        # Bir marta majburiy qayta start
        if not force_restart:
            _prog(12, "restart", f"{label} javob bermadi — qayta urinilmoqda…")
            try:
                stop_worker(worker_id)
            except Exception:
                pass
            time.sleep(0.8)
            res = ensure_worker_ready(
                worker_id,
                timeout=timeout,
                require_ready=True,
                on_progress=on_progress,
            )
        if not res.get("ok"):
            return {**res, "action": "prepare", "stopped_peers": stopped}
    _prog(40, "ready", f"{label} tayyor — ish bajarilmoqda…")
    return {
        **res,
        "action": "prepare",
        "stopped_peers": stopped,
    }


def _pids_on_port(port: int) -> list[int]:
    try:
        out = subprocess.check_output(
            ["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return []
    pids: list[int] = []
    for line in out.splitlines():
        line = line.strip()
        if line.isdigit():
            pids.append(int(line))
    return pids


def _port_busy(port: int) -> bool:
    return bool(_pids_on_port(port))


def _signal_pid(pid: int, sig: int) -> None:
    try:
        os.killpg(os.getpgid(pid), sig)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            os.kill(pid, sig)
        except (ProcessLookupError, PermissionError, OSError):
            pass


def _tail_log(log_path: Path, max_chars: int = 1200) -> str:
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    text = text.strip()
    if len(text) <= max_chars:
        return text
    return text[-max_chars:]


def _process_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError, OSError):
        return False
    # zombie
    try:
        out = subprocess.check_output(
            ["ps", "-o", "stat=", "-p", str(pid)],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return True
    return not out.startswith("Z")


def start_worker(worker_id: str, wait_s: float | None = None) -> dict[str, Any]:
    if not USE_MODEL_SERVERS:
        raise RuntimeError("Modellar asosiy jarayonda — alohida worker yo‘q")
    spec = worker_spec(worker_id)
    if _port_busy(spec["port"]):
        probe = probe_worker(spec)
        # Port ochiq, lekin health/ready yo‘q — jarayon tiqilib/o‘lik
        if probe.get("ready") or probe.get("listening"):
            return {"ok": True, "already": True, "action": "start", "worker": probe}
        logger.warning(
            "%s :%s band, lekin javob bermayapti — qayta ishga tushiriladi",
            worker_id,
            spec["port"],
        )
        try:
            stop_worker(worker_id)
        except Exception as exc:
            logger.debug("Broken worker stop: %s", exc)
        time.sleep(0.8)
        if _port_busy(spec["port"]):
            # Hali ham band — majburan o‘chirish
            for pid in _pids_on_port(spec["port"]):
                _signal_pid(pid, signal.SIGKILL)
            time.sleep(0.5)

    venv_py = PROJECT_ROOT / ".venv" / "bin" / "python"
    py = venv_py if venv_py.is_file() else Path(sys.executable)

    log_path = PROJECT_ROOT / spec["log_file"]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("TRANSFORMERS_OFFLINE", "1")
    env.setdefault("MODEL_CACHE_DIR", str(PROJECT_ROOT / "models" / "OCR"))
    # 8 GB kartada modellar navbatlashib yuklanadi — parchalanishni kamaytiradi
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    apply_worker_cuda_env(env, worker_id)
    with log_path.open("ab") as log:
        log.write(f"\n----- start {time.strftime('%Y-%m-%d %H:%M:%S')} -----\n".encode())
        log.flush()
        proc = subprocess.Popen(
            [
                str(py),
                "-m",
                "uvicorn",
                spec["module"],
                "--host",
                BIND_HOST,
                "--port",
                str(spec["port"]),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            cwd=str(PROJECT_ROOT),
            env=env,
        )
    spec["pid_file"].write_text(str(proc.pid), encoding="utf-8")

    # Og‘ir modellar (Gemma/NLLB) startup da yuklanadi — darhol probe qilmaslik
    budget = float(wait_s) if wait_s is not None else WORKER_START_TIMEOUTS.get(
        worker_id, 90.0
    )
    deadline = time.time() + budget
    last_probe = None
    while time.time() < deadline:
        if proc.poll() is not None or not _process_alive(proc.pid):
            tail = _tail_log(log_path)
            low = tail.lower()
            if "illegal instruction" in low or "core dumped" in low:
                err = (
                    "Model ishga tushmadi: CPU bu llama-cpp yig‘ilmasini qo‘llamaydi "
                    "(Illegal instruction / AVX512). "
                    "AVX2 uchun llama-cpp-python qayta o‘rnatilishi kerak."
                )
            elif "out of memory" in low or "cuda out of memory" in low:
                err = "Model ishga tushmadi: GPU xotirasi yetmadi (OOM)."
            else:
                err = "Model jarayoni yiqildi. Log: " + (tail[-400:] if tail else spec["log_file"])
            return {
                "ok": False,
                "already": False,
                "action": "start",
                "pid": proc.pid,
                "error": err,
                "worker": probe_worker(spec),
            }
        if _port_busy(spec["port"]):
            last_probe = probe_worker(spec)
            # Port ochiq — model hali yuklanayotgan bo‘lishi mumkin
            if last_probe.get("listening") or last_probe.get("ready"):
                return {
                    "ok": True,
                    "already": False,
                    "action": "start",
                    "pid": proc.pid,
                    "worker": last_probe,
                }
            # uvicorn listen qilgunga qadar lifespan tugashi kerak —
            # ba'zi workerlar listen ni modeldan keyin ochadi
        time.sleep(0.8)

    worker = last_probe or probe_worker(spec)
    if worker.get("listening") or worker.get("ready") or _port_busy(spec["port"]):
        return {
            "ok": True,
            "already": False,
            "action": "start",
            "pid": proc.pid,
            "worker": worker,
            "note": "Server ochildi, model hali yuklanayotgan bo‘lishi mumkin",
        }
    return {
        "ok": False,
        "already": False,
        "action": "start",
        "pid": proc.pid,
        "error": (
            f"Model {int(budget)}s ichida ochilmadi. "
            f"Jarayon hali ishlayotgan bo‘lishi mumkin — «Tekshirish» ni bosing. "
            f"Log: {spec['log_file']}"
        ),
        "worker": worker,
    }


def stop_worker(worker_id: str) -> dict[str, Any]:
    if not USE_MODEL_SERVERS:
        raise RuntimeError("Modellar asosiy jarayonda — alohida worker yo‘q")
    spec = worker_spec(worker_id)
    pids = set(_pids_on_port(spec["port"]))
    try:
        stored = int(spec["pid_file"].read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        stored = None
    if stored:
        pids.add(stored)
    if not pids:
        return {"ok": True, "already": True, "action": "stop", "worker": probe_worker(spec)}

    for pid in pids:
        _signal_pid(pid, signal.SIGTERM)

    deadline = time.time() + 8
    while time.time() < deadline and _port_busy(spec["port"]):
        time.sleep(0.2)

    if _port_busy(spec["port"]):
        for pid in set(_pids_on_port(spec["port"])) | pids:
            _signal_pid(pid, signal.SIGKILL)
        time.sleep(0.2)

    try:
        spec["pid_file"].unlink()
    except OSError:
        pass
    return {"ok": True, "already": False, "action": "stop", "worker": probe_worker(spec)}


def start_required_workers(
    worker_ids: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """
    Pipeline uchun kerakli modellarni ketma-ket ishga tushiradi.
    Birinchisi yiqilsa ham qolganlarini urinadi.
    """
    ids = list(worker_ids or REQUIRED_PIPELINE_WORKERS)
    results: list[dict[str, Any]] = []
    ok_count = 0
    for wid in ids:
        try:
            worker_spec(wid)
        except KeyError:
            results.append({"id": wid, "ok": False, "error": f"Noma'lum model: {wid}"})
            continue
        try:
            res = start_worker(wid)
        except Exception as exc:
            results.append({"id": wid, "ok": False, "error": str(exc)[:300]})
            continue
        item = {
            "id": wid,
            "ok": bool(res.get("ok")),
            "already": bool(res.get("already")),
            "error": res.get("error"),
            "worker": res.get("worker"),
        }
        results.append(item)
        if item["ok"]:
            ok_count += 1
    return {
        "ok": ok_count == len(ids),
        "started": ok_count,
        "total": len(ids),
        "results": results,
        "workers": [r.get("worker") for r in results if r.get("worker")],
    }
