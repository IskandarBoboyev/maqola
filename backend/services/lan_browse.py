"""
LAN dagi boshqa qurilma papkalarini SMB orqali ochish va kuzatuvga biriktirish.

Brauzer boshqa kompyuterda ochilsa ham, foydalanuvchi IP/share orqali
Windows/NAS papkasini tanlaydi. Tanlangan papka lokal oynaga (mirror)
sinxronlanadi — mavjud watcher odatdagidek ishlaydi.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Any

from backend.config import (
    COUNTRY_KEYS,
    DATA_DIR,
    SUPPORTED_EXTENSIONS,
    WATCHED_DIR,
    is_junk_enqueue_name,
)

logger = logging.getLogger(__name__)

LAN_MIRROR_ROOT: Path = WATCHED_DIR / "lan"
LAN_CREDS_PATH: Path = DATA_DIR / "lan_smb_creds.json"

_HOST_RE = re.compile(r"^[A-Za-z0-9._:-]+$")
_sync_stop = threading.Event()
_sync_thread: threading.Thread | None = None
_sync_lock = threading.Lock()
# country -> {host, share, remote_path, username, password}
_active_syncs: dict[str, dict[str, str]] = {}


def _safe_host(host: str) -> str:
    text = (host or "").strip().strip("/\\")
    # //192.168.1.10/share → 192.168.1.10
    if text.startswith("//"):
        text = text[2:]
    if "/" in text:
        text = text.split("/", 1)[0]
    if "\\" in text:
        text = text.split("\\", 1)[0]
    if not text or not _HOST_RE.match(text):
        raise ValueError("Qurilma IP yoki host nomi noto‘g‘ri")
    return text


def _parse_unc(path: str) -> tuple[str, str, str]:
    """
    //host/share/path yoki \\\\host\\share\\path → (host, share, subpath)
    """
    raw = (path or "").strip().replace("\\", "/")
    while "//" in raw[2:]:
        raw = raw[:2] + raw[2:].replace("//", "/")
    if raw.startswith("//"):
        raw = raw[2:]
    parts = [p for p in raw.split("/") if p]
    if len(parts) < 2:
        raise ValueError("UNC yo‘l: //IP/ulashuv/papka ko‘rinishida bo‘lsin")
    host, share = parts[0], parts[1]
    sub = "/".join(parts[2:])
    return _safe_host(host), share, sub


def _register_session(host: str, username: str = "", password: str = "") -> None:
    import smbclient  # noqa: WPS433

    user = (username or "").strip() or "guest"
    pwd = password if password is not None else ""
    try:
        smbclient.register_session(host, username=user, password=pwd)
    except Exception as exc:
        msg = str(exc)
        low = msg.lower()
        if "111" in msg or "connection refused" in low or "no route" in low:
            raise ValueError(
                f"{host}:445 (SMB) yopiq. Boshqa qurilmada Windows «Papka ulashuvi» / Samba "
                f"yoqilgan bo‘lishi kerak. Yoki shu serverdagi Obyekt/… papkasini tanlang."
            ) from exc
        if "auth" in low or "logon" in low or "access" in low or "denied" in low:
            raise ValueError(
                f"{host} ga login/parol noto‘g‘ri yoki guest taqiqlangan. "
                "Foydalanuvchi va parolni kiriting."
            ) from exc
        raise ValueError(
            f"{host} ga ulanib bo‘lmadi: {exc}. "
            "Ulashuv ochiq bo‘lsin yoki shu serverdagi Obyekt papkasini tanlang."
        ) from exc


def parse_lan_target(raw: str) -> tuple[str, str]:
    """
    IP, //IP/share/path yoki \\\\IP\\share\\path → (host, path).
    path bo'sh bo'lishi mumkin (faqat host).
    """
    text = (raw or "").strip()
    if not text:
        raise ValueError("IP yoki //IP/ulashuv yo‘lini yozing")
    # http(s)://IP — chalkashlik; hostni ajratib olamiz
    if text.startswith("http://") or text.startswith("https://"):
        text = text.split("://", 1)[1]
        text = text.split("/", 1)[0]
        return _safe_host(text), ""
    if text.startswith("//") or text.startswith("\\\\"):
        host, share, sub = _parse_unc(text)
        path = share if not sub else f"{share}/{sub}"
        return host, path
    # Oddiy IP / host
    if "/" not in text and "\\" not in text:
        return _safe_host(text), ""
    # IP/share/path (slash bilan, // siz)
    parts = [p for p in text.replace("\\", "/").split("/") if p]
    if len(parts) == 1:
        return _safe_host(parts[0]), ""
    host = _safe_host(parts[0])
    return host, "/".join(parts[1:])


def _smb_join(host: str, share: str, *parts: str) -> str:
    bits = [p.strip("/\\") for p in (share, *parts) if p and str(p).strip("/\\")]
    return "\\\\" + host + "\\" + "\\".join(bits)


def _build_dce_rpc_req(call_id: int, packet_type: int, data: bytes) -> bytes:
    return b"".join(
        [
            b"\x05\x00",
            packet_type.to_bytes(1, byteorder="little"),
            b"\x03",
            b"\x10\x00\x00\x00",
            (len(data) + 16).to_bytes(2, byteorder="little"),
            b"\x00\x00",
            call_id.to_bytes(4, byteorder="little"),
            data,
        ]
    )


def _build_dce_rpc_bind(call_id: int) -> bytes:
    # SRVSVC v3.0 bind (jborean93 gist)
    data = (
        b"\xb8\x10\xb8\x10\x00\x00\x00\x00\x02\x00\x00\x00"
        b"\x00\x00\x01\x00\xc8\x4f\x32\x4b\x70\x16\xd3\x01\x12\x78\x5a\x47"
        b"\xbf\x6e\xe1\x88\x03\x00\x00\x00\x04\x5d\x88\x8a\xeb\x1c\xc9\x11"
        b"\x9f\xe8\x08\x00\x2b\x10\x48\x60\x02\x00\x00\x00"
        b"\x01\x00\x01\x00\xc8\x4f\x32\x4b\x70\x16\xd3\x01\x12\x78\x5a\x47"
        b"\xbf\x6e\xe1\x88\x03\x00\x00\x00\x2c\x1c\xb7\x6c\x12\x98\x40\x45"
        b"\x03\x00\x00\x00\x00\x00\x00\x00\x01\x00\x00\x00"
    )
    return _build_dce_rpc_req(call_id, 11, data)


def _build_net_share_enum(call_id: int, server_name: str) -> bytes:
    server_len = len(server_name) + 1
    server_pad = b"\x00\x00" if server_len % 2 else b""
    b_server = (server_name + "\u0000").encode("utf-16-le")
    stub = b"".join(
        [
            b"\x00\x00\x02\x00",
            server_len.to_bytes(4, byteorder="little"),
            b"\x00\x00\x00\x00",
            server_len.to_bytes(4, byteorder="little"),
            b_server,
            server_pad,
            (1).to_bytes(4, byteorder="little"),
            b"\x01\x00\x00\x00\x04\x00\x02\x00\x00\x00\x00\x00\x00\x00\x00\x00",
            b"\xff\xff\xff\xff",
            b"\x08\x00\x02\x00\x00\x00\x00\x00",
        ]
    )
    rpc_body = b"".join(
        [
            b"\x4c\x00\x00\x00",
            b"\x00\x00",
            (15).to_bytes(2, byteorder="little"),
            stub,
        ]
    )
    return _build_dce_rpc_req(call_id, 0, rpc_body)


def _unpack_share_names(data: memoryview) -> list[str]:
    """NetrShareEnum SHARE_INFO_1 javobidan ulashuv nomlarini oladi."""
    if len(data) < 48:
        return []
    result_len = int.from_bytes(data[36:40], byteorder="little")
    if result_len <= 0 or result_len > 4096:
        return []
    array_view = data[48:]
    str_view = array_view[(12 * result_len) :]
    names: list[str] = []
    for _ in range(result_len):
        if len(array_view) < 12:
            break
        array_view = array_view[12:]
        if len(str_view) < 12:
            break
        name_len = int.from_bytes(str_view[8:12], byteorder="little")
        if name_len <= 0:
            break
        name = str_view[12 : 12 + (name_len - 1) * 2].tobytes().decode("utf-16-le", errors="replace")
        pad_len = name_len + (1 if name_len % 2 else 0)
        str_view = str_view[12 + (pad_len * 2) :]
        if len(str_view) >= 12:
            comment_len = int.from_bytes(str_view[8:12], byteorder="little")
            cpad = comment_len + (1 if comment_len % 2 else 0)
            str_view = str_view[12 + (cpad * 2) :]
        names.append(name)
    return names


def _list_smb_shares(host: str) -> list[str]:
    """
    SMB ulashuvlar ro'yxati (NetShareEnum / srvsvc).
    smbclient.list_shares mavjud emas — RPC orqali.
    """
    import smbclient  # noqa: WPS433
    from smbprotocol.ioctl import CtlCode, IOCTLFlags, SMB2IOCTLRequest, SMB2IOCTLResponse

    pipe_path = f"\\\\{host}\\IPC$\\srvsvc"
    with smbclient.open_file(pipe_path, mode="w+b", buffering=0, file_type="pipe") as srvsvc:
        connection = srvsvc.fd.connection
        fid = srvsvc.fd.file_id
        sid = srvsvc.fd.tree_connect.session.session_id
        tid = srvsvc.fd.tree_connect.tree_connect_id

        srvsvc.write(_build_dce_rpc_bind(1))
        _ = srvsvc.read(1024)

        ioctl_req = SMB2IOCTLRequest()
        ioctl_req["ctl_code"] = CtlCode.FSCTL_PIPE_TRANSCEIVE
        ioctl_req["file_id"] = fid
        ioctl_req["flags"] = IOCTLFlags.SMB2_0_IOCTL_IS_FSCTL
        ioctl_req["max_output_response"] = 65536
        ioctl_req["buffer"] = _build_net_share_enum(2, f"\\\\{host}")

        req = connection.send(ioctl_req, sid=sid, tid=tid)
        resp = connection.receive(req)
        ioctl_resp = SMB2IOCTLResponse()
        ioctl_resp.unpack(resp["data"].get_value())
        raw = ioctl_resp["buffer"].get_value()
        return _unpack_share_names(memoryview(raw))


def browse_lan(
    host: str,
    path: str = "",
    *,
    username: str = "",
    password: str = "",
    dirs_only: bool = True,
) -> dict[str, Any]:
    """
    Boshqa qurilmadagi SMB ulashuv/papkalarni ro‘yxatlaydi.

    path bo‘sh → ulashuvlar (shares)
    path = share yoki share/sub → papka ichi
    """
    import smbclient  # noqa: WPS433

    host = _safe_host(host)
    try:
        _register_session(host, username, password)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(str(exc)) from exc

    rel = (path or "").strip().replace("\\", "/").strip("/")
    entries: list[dict[str, Any]] = []
    crumbs: list[dict[str, str]] = [{"name": host, "path": ""}]
    parent: str | None = None

    if not rel:
        # Ulashuvlar
        try:
            shares = _list_smb_shares(host)
        except Exception as exc:
            low = str(exc).lower()
            if "111" in str(exc) or "refused" in low:
                raise ValueError(
                    f"{host}:445 yopiq — SMB ulashuv yoqilmagan. "
                    "Shu serverdagi Obyekt papkasini tanlang yoki qurilmada ulashuvni yoqing."
                ) from exc
            # Ba'zi NAS/Samba da NetShareEnum yo'q — yo'l bilan davom etish mumkin
            logger.warning("Ulashuvlar ro'yxati olinmadi (%s): %s", host, exc)
            return {
                "mode": "lan",
                "host": host,
                "path": "",
                "unc": f"//{host}",
                "parent": None,
                "entries": [],
                "breadcrumbs": crumbs,
                "dirs_only": dirs_only,
                "hint": (
                    f"{host} ulashuvlari avtomatik chiqmadi. "
                    f"Yo‘lga //{host}/UlashuvNomi yozing (masalan //{host}/Users)."
                ),
                "server": False,
            }
        for name in shares:
            if not name or name.endswith("$"):
                continue
            entries.append(
                {
                    "name": name,
                    "path": name,
                    "is_dir": True,
                    "kind": "share",
                }
            )
        entries.sort(key=lambda e: e["name"].lower())
        return {
            "mode": "lan",
            "host": host,
            "path": "",
            "unc": f"//{host}",
            "parent": None,
            "entries": entries,
            "breadcrumbs": crumbs,
            "dirs_only": dirs_only,
            "hint": f"Tarmoq: {host} — ulashuvni oching yoki Tanlash bosing.",
            "server": False,
        }

    parts = [p for p in rel.split("/") if p]
    share = parts[0]
    sub_parts = parts[1:]
    smb_path = _smb_join(host, share, *sub_parts)
    current_label = f"//{host}/{share}" + (("/" + "/".join(sub_parts)) if sub_parts else "")

    # Breadcrumbs
    acc = share
    crumbs.append({"name": share, "path": share})
    for piece in sub_parts:
        acc = f"{acc}/{piece}"
        crumbs.append({"name": piece, "path": acc})

    if len(parts) == 1:
        parent = ""
    else:
        parent = "/".join(parts[:-1])

    try:
        children = list(smbclient.scandir(smb_path))
    except Exception as exc:
        raise ValueError(f"Papka ochilmadi ({current_label}): {exc}") from exc

    for child in children:
        name = child.name
        if not name or name.startswith("."):
            continue
        is_dir = bool(child.is_dir())
        if dirs_only and not is_dir:
            continue
        if not is_dir:
            suffix = Path(name).suffix.lower()
            if suffix not in SUPPORTED_EXTENSIONS:
                continue
            if is_junk_enqueue_name(name):
                continue
        child_rel = f"{share}/{name}" if not sub_parts else f"{share}/{'/'.join(sub_parts + [name])}"
        entries.append(
            {
                "name": name,
                "path": child_rel,
                "is_dir": is_dir,
                "kind": "dir" if is_dir else "file",
            }
        )

    entries.sort(key=lambda e: (0 if e["is_dir"] else 1, e["name"].lower()))
    return {
        "mode": "lan",
        "host": host,
        "path": rel,
        "unc": current_label,
        "parent": parent,
        "entries": entries,
        "breadcrumbs": crumbs,
        "dirs_only": dirs_only,
        "hint": f"Tarmoq: {current_label}. Tanlash — kuzatuvga qo‘shadi.",
        "server": False,
    }


def _mirror_dir(country: str) -> Path:
    folder = LAN_MIRROR_ROOT / country
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _save_cred(country: str, meta: dict[str, str]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {}
    if LAN_CREDS_PATH.is_file():
        try:
            data = json.loads(LAN_CREDS_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = {}
    # Parolni diskga yozamiz — faqat lokal oflayn server uchun
    data[country] = {
        "host": meta["host"],
        "share": meta["share"],
        "remote_path": meta.get("remote_path", ""),
        "username": meta.get("username", ""),
        "password": meta.get("password", ""),
        "unc": meta.get("unc", ""),
    }
    LAN_CREDS_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_creds() -> dict[str, Any]:
    if not LAN_CREDS_PATH.is_file():
        return {}
    try:
        return json.loads(LAN_CREDS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _remote_rel_under_root(smb_root: str, remote_file: str, fallback_name: str) -> str:
    """
    SMB fayl yo‘lidan smb_root ga nisbatan lokal relative yo‘l.
    UNC qolib ketmasligi shart — aks holda Path mkdir //IP ga urinadi.
    """
    root = smb_root.replace("/", "\\").rstrip("\\")
    file_path = remote_file.replace("/", "\\")
    root_l = root.lower()
    file_l = file_path.lower()
    rel = ""
    if file_l.startswith(root_l + "\\"):
        rel = file_path[len(root) + 1 :]
    elif file_l == root_l:
        rel = fallback_name
    else:
        idx = file_l.find(root_l)
        if idx >= 0:
            rel = file_path[idx + len(root) :].lstrip("\\")
        else:
            rel = fallback_name
    parts = [p for p in rel.replace("\\", "/").split("/") if p and p not in (".", "..")]
    if not parts:
        parts = [fallback_name]
    # //IP/... yoki /abs yo‘l qochish
    first = parts[0]
    if first.startswith("/") or _HOST_RE.match(first) or re.match(r"^\d{1,3}(\.\d{1,3}){3}$", first):
        parts = [fallback_name]
    return "/".join(parts)


def sync_remote_folder(
    host: str,
    share: str,
    remote_path: str = "",
    *,
    username: str = "",
    password: str = "",
    dest: Path,
) -> int:
    """Masofaviy papkadagi qo‘llab-quvvatlanadigan fayllarni lokalga nusxalaydi."""
    import smbclient  # noqa: WPS433

    host = _safe_host(host)
    _register_session(host, username, password)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    smb_root = _smb_join(host, share, remote_path) if remote_path else _smb_join(host, share)

    copied = 0
    try:
        walker = smbclient.walk(smb_root)
    except Exception as exc:
        raise ValueError(f"Sinxron ochilmadi: {exc}") from exc

    for dirpath, _dirnames, filenames in walker:
        for name in filenames:
            if is_junk_enqueue_name(name):
                continue
            suffix = Path(name).suffix.lower()
            if suffix not in SUPPORTED_EXTENSIONS:
                continue
            remote_file = f"{dirpath}\\{name}" if not str(dirpath).endswith("\\") else f"{dirpath}{name}"
            rel = _remote_rel_under_root(smb_root, remote_file, name)
            local = dest.joinpath(*rel.split("/"))
            try:
                local.parent.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                logger.warning("Lokal papka yaratilmadi %s: %s", local.parent, exc)
                local = dest / name
                local.parent.mkdir(parents=True, exist_ok=True)
            try:
                st = smbclient.stat(remote_file)
                remote_size = int(getattr(st, "st_size", 0) or 0)
                remote_mtime = float(getattr(st, "st_mtime", 0) or 0)
                if local.is_file() and local.stat().st_size == remote_size:
                    if abs(local.stat().st_mtime - remote_mtime) < 2:
                        continue
                with smbclient.open_file(remote_file, mode="rb") as src, local.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
                try:
                    if remote_mtime:
                        os_utime = __import__("os").utime
                        os_utime(local, (remote_mtime, remote_mtime))
                except OSError:
                    pass
                copied += 1
                # Nusxa tugashi bilan darhol navbatga — polling kutmasin
                try:
                    from backend.services.watcher_service import watcher_service

                    country = ""
                    try:
                        # dest = watched_folders/lan/{country}
                        country = dest.name if dest.parent.name == "lan" else ""
                    except Exception:
                        country = ""
                    watcher_service.enqueue_file(local, country=country)
                except Exception as enq_exc:
                    logger.debug("LAN enqueue: %s", enq_exc)
            except Exception as exc:
                logger.warning("LAN nusxa xato %s: %s", remote_file, exc)
    return copied


def attach_lan_folder(
    *,
    country: str,
    host: str,
    path: str,
    username: str = "",
    password: str = "",
) -> dict[str, Any]:
    """
    LAN papkasini tanlaydi: lokal mirror ga yozadi va kuzatuv yo‘lini qaytaradi.

    Og‘ir sinxron fonda ketadi — UI Tanlash ni kutib qolmasin.
    """
    if country not in COUNTRY_KEYS:
        raise ValueError(f"Noma'lum davlat: {country}")
    host = _safe_host(host)
    rel = (path or "").strip().replace("\\", "/").strip("/")
    if not rel:
        raise ValueError("Avval ulashuv yoki papkani oching, keyin tanlang")
    parts = [p for p in rel.split("/") if p]
    share = parts[0]
    remote_path = "/".join(parts[1:])
    unc = f"//{host}/{rel}"

    # Ulanishni tez tekshirish (to‘liq nusxa emas)
    import smbclient  # noqa: WPS433

    try:
        _register_session(host, username, password)
        smb_root = _smb_join(host, share, remote_path) if remote_path else _smb_join(host, share)
        # Papka ochilishini tekshirish
        list(smbclient.scandir(smb_root))
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Tarmoq papkasi ochilmadi ({unc}): {exc}") from exc

    dest = _mirror_dir(country)
    meta = {
        "host": host,
        "share": share,
        "remote_path": remote_path,
        "username": username or "",
        "password": password or "",
        "unc": unc,
    }
    _save_cred(country, meta)
    with _sync_lock:
        _active_syncs[country] = meta
    ensure_lan_sync_running()

    def _bg_sync() -> None:
        try:
            n = sync_remote_folder(
                host,
                share,
                remote_path,
                username=username,
                password=password,
                dest=dest,
            )
            logger.info("LAN fon sync: %s → %s (%s fayl)", unc, dest, n)
        except Exception as exc:
            logger.warning("LAN fon sync xato (%s): %s", unc, exc)

    threading.Thread(target=_bg_sync, name=f"lan-sync-{country}", daemon=True).start()
    logger.info("LAN papka biriktirildi (sync fonda): %s → %s", unc, dest)
    return {
        "local_path": str(dest),
        "unc": unc,
        "copied": 0,
        "syncing": True,
        "host": host,
        "share": share,
        "remote_path": remote_path,
    }


def ensure_lan_sync_running() -> None:
    """Diskdagi LAN kredensialardan sync ipini ishga tushiradi."""
    global _sync_thread
    creds = _load_creds()
    with _sync_lock:
        for country, meta in creds.items():
            if country in COUNTRY_KEYS and isinstance(meta, dict):
                _active_syncs[country] = {
                    "host": str(meta.get("host") or ""),
                    "share": str(meta.get("share") or ""),
                    "remote_path": str(meta.get("remote_path") or ""),
                    "username": str(meta.get("username") or ""),
                    "password": str(meta.get("password") or ""),
                    "unc": str(meta.get("unc") or ""),
                }
        if not _active_syncs:
            return
        if _sync_thread is not None and _sync_thread.is_alive():
            return
        _sync_stop.clear()
        _sync_thread = threading.Thread(target=_sync_loop, name="lan-smb-sync", daemon=True)
        _sync_thread.start()


def _sync_loop() -> None:
    while not _sync_stop.is_set():
        with _sync_lock:
            items = list(_active_syncs.items())
        for country, meta in items:
            if _sync_stop.is_set():
                break
            host = meta.get("host") or ""
            share = meta.get("share") or ""
            if not host or not share:
                continue
            try:
                sync_remote_folder(
                    host,
                    share,
                    meta.get("remote_path") or "",
                    username=meta.get("username") or "",
                    password=meta.get("password") or "",
                    dest=_mirror_dir(country),
                )
            except Exception as exc:
                logger.warning("LAN sync (%s): %s", country, exc)
        _sync_stop.wait(8.0)


def stop_lan_sync() -> None:
    _sync_stop.set()
