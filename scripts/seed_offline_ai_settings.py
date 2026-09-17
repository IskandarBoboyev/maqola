#!/usr/bin/env python3
"""
Internetsiz Docker / yopiq server uchun AI sozlamalarini lokal workerlarga yozadi.

    DOC_OFFLINE_LOCAL=1 python -u scripts/seed_offline_ai_settings.py
    DOC_OFFLINE_LOCAL=1 python -u scripts/seed_offline_ai_settings.py --force
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("DOC_OFFLINE_LOCAL", "1")
os.environ.setdefault("DOC_FORCE_LOCAL_AI", "1")


def main() -> int:
    parser = argparse.ArgumentParser(description="Lokal AI sozlamalarini yozish")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Mavjud LAN/API sozlamalarini ham lokalga almashtirish",
    )
    args = parser.parse_args()

    from backend.database import get_setting, init_db, set_setting
    from backend.config import COUNTRY_KEYS, ensure_runtime_dirs
    from backend.services.ai_settings import (
        default_ai_services,
        dumps_ai_services,
        empty_country_bundle,
        parse_country_services,
        use_offline_local,
    )

    ensure_runtime_dirs()
    init_db()

    if not use_offline_local():
        print("Lokal default o'chirilgan (DOC_USE_LAN_AI=1?). Seed bekor.", file=sys.stderr)
        return 2

    services = default_ai_services()
    countries = {key: empty_country_bundle(key) for key in sorted(COUNTRY_KEYS)}

    existing = get_setting("ai_country_services") or ""
    if existing and not args.force:
        # Faqat bo'sh / birinchi marta
        parsed = parse_country_services({"ai_country_services": existing})
        sample = (parsed.get("uz") or {}).get("summarization") or {}
        ep = str(sample.get("endpoint") or "")
        if ep and "192.168." not in ep and "11434" not in ep and ("127.0.0.1" in ep or "localhost" in ep):
            print("Sozlamalar allaqachon lokal ko'rinadi — o'tkazib yuborildi (--force bilan majburiy)")
            return 0

    set_setting("ai_services", dumps_ai_services(services))
    set_setting("ai_country_services", dumps_ai_services(countries))
    set_setting("asr_model", "seamless-m4t-v2")
    set_setting("ocr_model", "surya")
    set_setting("llm_translate_model", "nllb-200")
    set_setting("llm_model", "gemma-4")
    set_setting("llm_summary_model", "gemma-4")
    print("OK: barcha davlatlar → lokal Gemma / Seamless / NLLB / Surya")
    for code in ("uz", "tj"):
        print(f"  {code}: {countries[code]['transcription']['endpoint']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
