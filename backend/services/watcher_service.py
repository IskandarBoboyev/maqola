"""
Papka kuzatuv servisi (watchdog).

Foydalanuvchi UI orqali papka qo'shadi / o'chiradi.
Yangi fayl tushganda (yoki skanerlashda) u SQLite navbatiga yoziladi.
Mavjud fayllar qo'shilganda ham bir marta skanerlandi.

Debounce: bir faylga ketma-ket yozuvlar (nusxa ko'chirish) bitta hodisa deb olinadi.
"""

from __future__ import annotations

import errno
import logging
import os
import threading
from pathlib import Path
from typing import Callable

from backend.config import (
    SKIP_SCAN_DIR_NAMES,
    WATCH_POLL_SECONDS,
    WATCHDOG_DEBOUNCE_SECONDS,
    WATCHED_DIR,
    is_app_internal_path,
    is_junk_enqueue_name,
    resolve_watch_path,
)
from backend.database import (
    add_folder,
    country_for_path,
    delete_folder,
    file_sha256,
    find_registered_document,
    get_connection,
    get_document,
    get_folder_paths,
    list_folders,
    normalize_filepath,
    upsert_pending_document,
)
from backend.services.ocr_parser import classify_file_kind

logger = logging.getLogger(__name__)

try:
    from watchdog.events import FileSystemEvent, FileSystemEventHandler
    from watchdog.observers import Observer

    _WATCHDOG_AVAILABLE = True
except Exception:  # paket o'rnatilmagan bo'lsa ham UI ishlaydi
    FileSystemEvent = object  # type: ignore[misc,assignment]
    FileSystemEventHandler = object  # type: ignore[misc,assignment]
    Observer = None  # type: ignore[misc,assignment]
    _WATCHDOG_AVAILABLE = False

# Vaqtinchalik / tizim fayllarini e'tiborsiz qoldirish
_IGNORE_PREFIXES = (".", "~$", ".~")
_IGNORE_SUFFIXES = (".tmp", ".part", ".crdownload", ".download")

# Rekursiv inotify uchun yuqori chegaralar (katta daraxtlar ENOSPC beradi)
_MAX_RECURSIVE_SUBDIRS = 250
_BROAD_ROOTS = frozenset(
    {
        "/",
        "/tmp",
        "/var",
        "/usr",
        "/home",
        "/opt",
        "/mnt",
        "/media",
        "/root",
        "/dev",
        "/proc",
        "/sys",
        "/run",
    }
)


def _is_broad_watch_path(path: Path) -> bool:
    """Tizim ildizi yoki uy papkasining o'zi — rekursiv kuzatish xavfli."""
    try:
        resolved = path.resolve()
    except OSError:
        return True
    if not resolved.is_dir():
        return False
    text = str(resolved)
    if text in _BROAD_ROOTS:
        return True
    home = Path.home().resolve()
    return resolved == home


def _subdir_count_capped(root: Path, limit: int) -> int:
    """Papka ichidagi kataloglar soni (limitgacha)."""
    count = 0
    try:
        for item in root.rglob("*"):
            if not item.is_dir():
                continue
            if item.name in SKIP_SCAN_DIR_NAMES or item.name.startswith("."):
                continue
            count += 1
            if count >= limit:
                return count
    except OSError:
        return limit
    return count


def _path_inside(path: Path, root: Path) -> bool:
    """path faqat tanlangan papka ichida ekanini tekshiradi."""
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _should_watch_recursive(path: Path) -> bool:
    """Kichik daraxtlarda rekursiv; katta/tizim papkalarda faqat birinchi qavat."""
    if not path.is_dir():
        return False
    if _is_broad_watch_path(path):
        return False
    return _subdir_count_capped(path, _MAX_RECURSIVE_SUBDIRS) < _MAX_RECURSIVE_SUBDIRS


class _DebouncedHandler(FileSystemEventHandler):
    """
    created / moved / modified hodisalarini debounce qiladi.

    Katta fayl nusxa ko'chirilayotganda bir necha modified keladi —
    taymer oxirgi hodisadan keyin ishga tushadi.
    """

    def __init__(self, on_file: Callable[[Path], None], debounce: float) -> None:
        super().__init__()
        self._on_file = on_file
        self._debounce = debounce
        self._timers: dict[str, threading.Timer] = {}
        self._lock = threading.Lock()

    def on_created(self, event: FileSystemEvent) -> None:
        self._schedule(event)

    def on_moved(self, event: FileSystemEvent) -> None:
        self._schedule(event, dest=True)

    def on_modified(self, event: FileSystemEvent) -> None:
        # Katalog modified ni e'tiborsiz
        if event.is_directory:
            return
        self._schedule(event)

    def _schedule(self, event: FileSystemEvent, dest: bool = False) -> None:
        if event.is_directory:
            return
        raw = event.dest_path if dest and hasattr(event, "dest_path") else event.src_path
        path = Path(str(raw))
        if not _is_candidate(path):
            return

        key = str(path.resolve()) if path.exists() else str(path)
        with self._lock:
            old = self._timers.pop(key, None)
            if old is not None:
                old.cancel()
            timer = threading.Timer(self._debounce, self._fire, args=(path,))
            timer.daemon = True
            self._timers[key] = timer
            timer.start()

    def _fire(self, path: Path) -> None:
        key = str(path.resolve()) if path.exists() else str(path)
        with self._lock:
            self._timers.pop(key, None)
        if path.is_file() and _is_candidate(path):
            self._on_file(path)


class WatcherService:
    """
    Bir nechta papkani parallel kuzatadi.

    Observer qayta ishga tushiriladi: papka qo'shilganda / o'chirilganda
    watchdog ro'yxati yangilanadi.
    """

    def __init__(self) -> None:
        self._observer = None
        self._poll_stop = threading.Event()
        self._poll_thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._running = False
        self._on_enqueued: Callable[[dict], None] | None = None
        # path -> (size, mtime) — LAN sync tugaguncha kutish
        self._size_seen: dict[str, tuple[int, float]] = {}
        # Foydalanuvchi o‘chirgan yo‘l qayta navbatga tushmasin
        self._ignored: dict[str, tuple[int, float, float]] = {}

    def set_enqueue_callback(self, callback: Callable[[dict], None] | None) -> None:
        """
        Fayl navbatga qo'yilganda chaqiriladigan callback (WebSocket yangilash).
        """
        self._on_enqueued = callback

    def start(self) -> None:
        """Kuzatuvni ishga tushiradi va mavjud fayllarni skanerlaydi."""
        WATCHED_DIR.mkdir(parents=True, exist_ok=True)
        self._migrate_folder_paths()
        with self._lock:
            self._restart_observer_unlocked()
            self._running = True
        # Mavjud fayllarni birinchi marta navbatga olish
        self.scan_all()
        logger.info("Watcher ishga tushdi. Papkalar: %s", get_folder_paths())

    def _migrate_folder_paths(self) -> None:
        """Eski absolyut yo'llarni nisbiyga o'tkazadi (server ko'chirish uchun)."""
        from backend.config import store_watch_path
        from backend.database import get_connection

        changed = 0
        with get_connection() as conn:
            rows = conn.execute("SELECT id, path FROM watched_folders").fetchall()
            for row in rows:
                raw = str(row["path"] or "")
                if not raw:
                    continue
                try:
                    resolved = resolve_watch_path(raw)
                except ValueError:
                    logger.warning("Kuzatuv yo‘li yaroqsiz: %s", raw)
                    continue
                if not resolved.exists():
                    logger.warning(
                        "Kuzatuv papkasi topilmadi (qayta tanlang): %s",
                        raw,
                    )
                    continue
                stored = store_watch_path(resolved)
                if stored != raw:
                    conn.execute(
                        "UPDATE watched_folders SET path = ? WHERE id = ?",
                        (stored, int(row["id"])),
                    )
                    changed += 1
        if changed:
            logger.info("Kuzatuv yo‘llari yangilandi: %s ta", changed)

    def stop(self) -> None:
        """Observer / polling ni to'xtatadi."""
        with self._lock:
            self._running = False
            self._poll_stop.set()
            self._stop_observer_unlocked()
            poll = self._poll_thread
        if poll is not None:
            poll.join(timeout=5)
        logger.info("Watcher to'xtatildi")

    def refresh(self) -> None:
        """Papkalar ro'yxati o'zgaganda watchdog ni qayta sozlaydi."""
        with self._lock:
            if self._running:
                self._restart_observer_unlocked()

    def add_watch_folder(self, path: str, country: str) -> dict:
        """UI: davlat uchun fayl/papka belgilash va darhol skanerlash."""
        try:
            target = resolve_watch_path(path)
        except ValueError as exc:
            raise ValueError(f"Yo‘l ochilmadi: {path}") from exc
        if target.is_dir() and _is_broad_watch_path(target):
            raise ValueError(
                "Bu papka juda keng (masalan /tmp yoki Uy). "
                "Davlat uchun alohida kichik papka tanlang (masalan Obyekt/…)."
            )
        if not target.exists():
            raise ValueError(f"Yo‘l topilmadi: {target}")
        folder = add_folder(str(target), country)
        try:
            self.refresh()
        except OSError as exc:
            # Papka bazaga yozilgan — kuzatuv pollingga o'tadi, UI yiqilmasin
            logger.warning("Watcher yangilanmadi, polling: %s", exc)
            with self._lock:
                self._fallback_polling_unlocked()
        # Har doim polling zaxirasini yoqib qo'yamiz (inotify ishonchsiz bo'lishi mumkin)
        with self._lock:
            if self._poll_thread is None or not self._poll_thread.is_alive():
                self._start_polling()
        # Og'ir skanerni fonda qilamiz — UI /api/folders javobini kutmasin
        scan_root = Path(folder["path"])
        scan_country = country

        def _bg_scan() -> None:
            try:
                self.scan_path(scan_root, country=scan_country)
            except Exception:
                logger.exception("Fon skaner xatosi: %s", scan_root)

        threading.Thread(target=_bg_scan, name="watch-scan", daemon=True).start()
        logger.info(
            "Papka kuzatuvga qo‘shildi: %s → %s",
            country,
            folder.get("path"),
        )
        return folder

    def remove_watch_folder(self, folder_id: int) -> bool:
        """UI: papkani kuzatuvdan olib tashlash (fayllar o'chirilmaydi)."""
        ok = delete_folder(folder_id)
        if ok:
            self.refresh()
        return ok

    def list_watch_folders(self) -> list[dict]:
        """Joriy papkalar."""
        return list_folders()

    def scan_all(self) -> int:
        """Barcha kuzatiladigan papkalarni rekursiv skanerlaydi. Navbatga olinganlar soni."""
        count = 0
        for folder in list_folders():
            count += self.scan_path(Path(folder["path"]), country=str(folder.get("country") or ""))
        return count

    def scan_path(self, root: Path, country: str = "") -> int:
        """Bitta ildiz papkani yoki bitta faylni aylanadi."""
        if not root.exists():
            logger.warning("Skaner: yo‘l yo‘q %s", root)
            return 0
        if root.is_file():
            return 1 if self.enqueue_file(root, country=country) else 0
        if not root.is_dir():
            return 0
        if _is_broad_watch_path(root):
            logger.warning("Skaner o‘tkazib yuborildi (juda keng papka): %s", root)
            return 0
        count = 0
        try:
            root_dev = root.stat().st_dev
            root_real = root.resolve()
        except OSError as exc:
            logger.warning("Skaner xatosi (%s): %s", root, exc)
            return 0
        try:
            for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
                current = Path(dirpath)
                try:
                    if current.is_symlink() or current.stat().st_dev != root_dev:
                        dirnames[:] = []
                        continue
                    if not _path_inside(current.resolve(), root_real):
                        dirnames[:] = []
                        continue
                except OSError:
                    dirnames[:] = []
                    continue
                kept: list[str] = []
                for dirname in dirnames:
                    if dirname in SKIP_SCAN_DIR_NAMES or dirname.startswith("."):
                        continue
                    child = current / dirname
                    try:
                        # Boshqa disk/ulashuv yoki havola — yonidagi tarmoq papkasi emas
                        if child.is_symlink() or child.stat().st_dev != root_dev:
                            continue
                        if not _path_inside(child.resolve(), root_real):
                            continue
                    except OSError:
                        continue
                    kept.append(dirname)
                dirnames[:] = kept
                for filename in filenames:
                    item = current / filename
                    if not _is_candidate(item):
                        continue
                    try:
                        if item.is_symlink() and not _path_inside(item.resolve(), root_real):
                            continue
                    except OSError:
                        continue
                    if self.enqueue_file(item, country=country):
                        count += 1
        except OSError as exc:
            logger.warning("Skaner xatosi (%s): %s", root, exc)
        return count

    def enqueue_file(self, path: Path, country: str = "") -> bool:
        """
        Faylni pending holatida bazaga yozadi.

        Returns:
            True — yangi yoki qayta ishlashga qo'yildi.
            False — o'tkazib yuborildi (o'zgarishsiz done).
        """
        try:
            path = Path(normalize_filepath(str(path)) or path)
            if not path.is_file() or not _is_candidate(path):
                return False
            stat = path.stat()
            # LAN sync / yozilayotgan fayl — 0 bayt yoki hali o'sayotgan bo'lsa kutamiz
            if int(stat.st_size) <= 0:
                logger.debug("Navbatga olinmadi (bo'sh fayl): %s", path.name)
                return False
            if self._is_ignored(path, stat):
                logger.info("Navbatga olinmadi (o‘chirilgan): %s", path.name)
                return False
            if not self._file_stable(path, stat):
                logger.debug("Navbatga olinmadi (hali yozilmoqda): %s", path.name)
                return False
            # Faqat shu yo'l reyestda bo'lsa o'tkazib yuboramiz.
            # Boshqa papkadagi bir xil tarkib (hash) — alohida hujjat.
            if find_registered_document(str(path)) is not None:
                return False
            try:
                digest = file_sha256(path)
            except OSError:
                digest = ""
            kind = classify_file_kind(path)
            # Eng aniq papka egasini afzal ko'ramiz (ota papka bolani "o'g'irlamasin")
            specific = country_for_path(str(path))
            resolved_country = specific or country
            doc = upsert_pending_document(
                filepath=str(path),
                filename=path.name,
                file_type=kind,
                file_size=int(stat.st_size),
                mtime=float(stat.st_mtime),
                country=resolved_country,
                file_hash=digest,
            )
            if doc.get("status") != "pending":
                return False
            if self._on_enqueued is not None:
                try:
                    self._on_enqueued(doc)
                except Exception:
                    logger.exception("enqueue callback xatosi")
            logger.info("Navbatga olindi: %s [%s]", path.name, kind)
            return True
        except Exception as exc:
            logger.warning("Faylni navbatga olishda xato (%s): %s", path, exc)
            return False

    def _drop_missing_sources(self) -> None:
        """Kuzatuv papkasidan o‘chirilgan faylning navbatini to‘xtatadi."""
        from backend.database import update_document
        from backend.pipeline import pipeline

        roots = [Path(p).resolve() for p in get_folder_paths()]
        if not roots:
            return
        with get_connection() as conn:
            rows = conn.execute(
                """
                SELECT id, filepath, status FROM documents
                WHERE status IN ('pending', 'processing')
                """
            ).fetchall()
        for row in rows:
            raw = str(row["filepath"] or "")
            path = Path(raw)
            try:
                resolved = path.resolve()
            except OSError:
                resolved = path
            if not any(resolved == root or root in resolved.parents for root in roots):
                continue
            if path.is_file():
                continue
            doc_id = int(row["id"])
            pipeline.abandon(doc_id)
            if str(row["status"]) == "pending" and get_document(doc_id) is not None:
                update_document(
                    doc_id,
                    status="error",
                    pipeline_stage="error",
                    error_message="Fayl o‘chirildi",
                )

    def ignore_deleted(self, path: str, size: int = 0, mtime: float = 0.0) -> None:
        """Shu faylni kuzatuv qayta navbatga qo‘ymasın."""
        import time as _time

        key = str(Path(normalize_filepath(path) or path))
        self._ignored[key] = (int(size), float(mtime), _time.monotonic())

    def _is_ignored(self, path: Path, stat) -> bool:
        import time as _time

        rec = self._ignored.get(str(path))
        if rec is None:
            return False
        size, mtime, marked = rec
        age = _time.monotonic() - marked
        same = int(stat.st_size) == size and abs(float(stat.st_mtime) - mtime) < 1.5
        if age < 120 or same:
            return True
        self._ignored.pop(str(path), None)
        return False

    def _file_stable(self, path: Path, stat=None) -> bool:
        """
        Fayl yozuvi tugaganmi.

        1) mtime allaqachon eski (nusxa tugagan) — birinchi ko‘rishda ham OK.
        2) Aks holda ikki poll oralig‘ida size/mtime o‘zgarmasa — barqaror.
        """
        import time as _time

        from backend.config import WATCH_STABLE_AGE_SECONDS

        try:
            info = stat or path.stat()
            size = int(info.st_size)
            mtime = float(info.st_mtime)
            key = str(path)
            if size <= 0:
                return False
            age = _time.time() - mtime
            if age >= float(WATCH_STABLE_AGE_SECONDS):
                self._size_seen[key] = (size, mtime)
                return True
            prev = self._size_seen.get(key)
            self._size_seen[key] = (size, mtime)
            if prev is None:
                return False
            return prev[0] == size and prev[1] == mtime
        except OSError:
            return False

    def _start_polling(self) -> None:
        """Papkalarni muntazam skanerlaydi (watchdog zaxirasi)."""
        self._poll_stop.clear()
        interval = max(2.0, float(WATCH_POLL_SECONDS))

        def _loop() -> None:
            while not self._poll_stop.wait(interval):
                try:
                    self._drop_missing_sources()
                    self.scan_all()
                except Exception:
                    logger.exception("Polling skaner xatosi")

        self._poll_thread = threading.Thread(target=_loop, name="folder-poll", daemon=True)
        self._poll_thread.start()
        logger.info("Watcher polling yoqildi (har %.0f s)", interval)

    def _stop_observer_unlocked(self) -> None:
        """Joriy observer ni to'xtatib inotify watch larni bo'shatadi."""
        if self._observer is None:
            return
        try:
            self._observer.stop()
            self._observer.join(timeout=8)
        except Exception as exc:
            logger.warning("Observer to'xtatish xatosi: %s", exc)
        self._observer = None

    def _fallback_polling_unlocked(self) -> None:
        """inotify ishlamasa pollingga o'tadi."""
        self._stop_observer_unlocked()
        if self._poll_thread is None or not self._poll_thread.is_alive():
            self._start_polling()

    def _restart_observer_unlocked(self) -> None:
        """Eski observer ni to'xtatib, joriy papkalar bilan yangisini ochadi."""
        if not _WATCHDOG_AVAILABLE or Observer is None:
            if self._poll_thread is None or not self._poll_thread.is_alive():
                self._start_polling()
            return

        self._stop_observer_unlocked()

        handler = _DebouncedHandler(self.enqueue_file, WATCHDOG_DEBOUNCE_SECONDS)
        observer = Observer()
        attached = 0
        for folder in get_folder_paths():
            path = Path(folder)
            watch_dir = path if path.is_dir() else path.parent
            recursive = _should_watch_recursive(path) if path.is_dir() else False
            if not watch_dir.is_dir():
                logger.warning("Kuzatib bo'lmaydi (papka yo'q): %s", folder)
                continue
            try:
                observer.schedule(handler, str(watch_dir), recursive=recursive)
                attached += 1
                if path.is_dir() and not recursive:
                    logger.info("Katta papka — non-recursive kuzatuv: %s", watch_dir)
                else:
                    logger.info("Kuzatuv yoqildi%s: %s", " (rekursiv)" if recursive else "", watch_dir)
            except Exception as exc:
                logger.warning("watchdog schedule xatosi (%s): %s", folder, exc)

        if attached == 0:
            # Hech bo'lmaganda default papka
            WATCHED_DIR.mkdir(parents=True, exist_ok=True)
            observer.schedule(handler, str(WATCHED_DIR), recursive=True)
            logger.info("Default kuzatuv: %s", WATCHED_DIR)

        observer.daemon = True
        try:
            observer.start()
        except OSError as exc:
            # ENOSPC: inotify limit — papka tanlash UI si ishlashi uchun polling
            if getattr(exc, "errno", None) in (errno.ENOSPC, errno.EMFILE):
                logger.warning(
                    "inotify limiti (%s) — polling rejimiga o'tiladi",
                    exc,
                )
                try:
                    observer.stop()
                    observer.join(timeout=5)
                except Exception:
                    pass
                self._fallback_polling_unlocked()
                return
            raise
        self._observer = observer
        # Doim polling zaxira: NFS/Samba/Docker/nusxa ko'chirishda inotify
        # hodisasi kelmasligi mumkin — tanlangan har qanday papka baribir skanerlandi.
        if self._poll_thread is None or not self._poll_thread.is_alive():
            self._start_polling()


def _is_candidate(path: Path) -> bool:
    """Tizim/vaqtinchalik fayllarni rad etadi; qolgan fayllar navbatga olinadi."""
    name = path.name
    if not name or name.startswith(_IGNORE_PREFIXES):
        return False
    lower = name.lower()
    if any(lower.startswith(p) for p in _IGNORE_PREFIXES):
        return False
    if any(lower.endswith(s) for s in _IGNORE_SUFFIXES):
        return False
    if is_junk_enqueue_name(name):
        return False
    if is_app_internal_path(path):
        return False
    if any(part in SKIP_SCAN_DIR_NAMES for part in path.parts):
        return False
    # Ma'lum turlar + noma'lum kengaytmalar (other) — hammasini qabul qilamiz
    return True


# Pipeline / main uchun yagona misol
watcher_service = WatcherService()
