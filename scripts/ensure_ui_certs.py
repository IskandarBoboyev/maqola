#!/usr/bin/env python3
"""UI uchun self-signed TLS sertifikat (LAN mikrofon / getUserMedia)."""

from __future__ import annotations

import argparse
import ipaddress
import os
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CERT_DIR = ROOT / "data" / "certs"
KEY = CERT_DIR / "key.pem"
CERT = CERT_DIR / "cert.pem"


def _extra_ips_from_env() -> list[str]:
    raw = (os.environ.get("DOC_PUBLIC_IPS") or "").strip()
    if not raw:
        # profiles.env dan ham o‘qish
        profiles = ROOT / "data" / "network" / "profiles.env"
        if profiles.is_file():
            for line in profiles.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line.startswith("DOC_PUBLIC_IPS="):
                    raw = line.split("=", 1)[1].strip()
                    break
    out: list[str] = []
    for part in raw.replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            ipaddress.ip_address(part)
            out.append(part)
        except ValueError:
            continue
    return out


def _local_ips() -> list[str]:
    ips = {"127.0.0.1"}
    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    try:
        out = subprocess.check_output(["hostname", "-I"], text=True, stderr=subprocess.DEVNULL)
        for part in out.split():
            try:
                ipaddress.ip_address(part)
                ips.add(part)
            except ValueError:
                continue
    except (OSError, subprocess.CalledProcessError):
        pass
    for ip in _extra_ips_from_env():
        ips.add(ip)
    # Doimiy local/ofis IP — tarmoq hali ulanmagan bo‘lsa ham sertifikatda bo‘lsin
    ips.add("10.0.60.10")
    ips.add("192.168.1.73")
    return sorted(ips)


def ensure_certs(force: bool = False) -> tuple[Path, Path]:
    CERT_DIR.mkdir(parents=True, exist_ok=True)
    if KEY.is_file() and CERT.is_file() and not force:
        return KEY, CERT

    ips = _local_ips()
    dns = ["localhost", "summarizatsiya.local"]
    lines = [
        "[req]",
        "default_bits = 2048",
        "prompt = no",
        "default_md = sha256",
        "distinguished_name = dn",
        "x509_extensions = v3_req",
        "",
        "[dn]",
        "CN = summarizatsiya-local",
        "O = Summarizatsiya",
        "C = UZ",
        "",
        "[v3_req]",
        "basicConstraints = CA:FALSE",
        "keyUsage = digitalSignature, keyEncipherment",
        "extendedKeyUsage = serverAuth",
        "subjectAltName = @alt_names",
        "",
        "[alt_names]",
    ]
    for i, name in enumerate(dns, 1):
        lines.append(f"DNS.{i} = {name}")
    for i, ip in enumerate(ips, 1):
        lines.append(f"IP.{i} = {ip}")
    lines.append("IP.%d = ::1" % (len(ips) + 1))

    cfg = CERT_DIR / "openssl.cnf"
    cfg.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cmd = [
        "openssl",
        "req",
        "-x509",
        "-nodes",
        "-newkey",
        "rsa:2048",
        "-keyout",
        str(KEY),
        "-out",
        str(CERT),
        "-days",
        "3650",
        "-config",
        str(cfg),
    ]
    subprocess.check_call(cmd, cwd=str(CERT_DIR))
    return KEY, CERT


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Sertifikatni qayta yaratish")
    args = parser.parse_args()
    try:
        key, cert = ensure_certs(force=args.force)
    except FileNotFoundError:
        print("openssl topilmadi", file=sys.stderr)
        return 1
    except subprocess.CalledProcessError as exc:
        print(f"Sertifikat yaratilmadi: {exc}", file=sys.stderr)
        return 1
    print(key)
    print(cert)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
