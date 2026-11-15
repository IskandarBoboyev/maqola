#!/usr/bin/env python3
"""
Internetsiz Docker paketi tayyorligini tekshiradi.

    .venv/bin/python -u scripts/check_offline_ready.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _du(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total


def _fmt(n: int) -> str:
    if n >= 1024**3:
        return f"{n / 1024**3:.2f} GB"
    return f"{n / 1024**2:.1f} MB"


def main() -> int:
    from backend.config import (
        ASR_MODELS,
        DEEPFILTERNET_DIR,
        EMBED_DIR,
        RESEMBLE_ENHANCE_DIR,
        SEAMLESS_DIR,
        SILERO_VAD_DIR,
        WHISPER_MODEL_DIR,
        deepfilternet_ready,
        find_asr_model_dir,
        find_translation_model_dir,
        list_available_llm_models,
        resemble_enhance_ready,
        silero_vad_ready,
        surya_models_ready,
        whisper_model_ready,
        TRANSLATION_MODELS,
    )

    checks: list[tuple[str, bool, str]] = []

    # Gemma
    llms = list_available_llm_models()
    gemma_ok = any(m.get("ready") and "gemma" in str(m.get("key", "")).lower() for m in llms)
    gemma_path = next((m for m in llms if "gemma-4" in str(m.get("key", "")) or "gemma 4" in str(m.get("label", "")).lower()), None)
    checks.append(
        (
            "Gemma 4e (LLM)",
            gemma_ok,
            gemma_path.get("path", "models/LLM modellar/Gemma 4e") if gemma_path else "models/LLM modellar/Gemma 4e",
        )
    )

    # Seamless
    seamless = find_asr_model_dir(ASR_MODELS["seamless-m4t-v2"])
    inc = list(SEAMLESS_DIR.glob("*.incomplete")) if SEAMLESS_DIR.is_dir() else []
    msg = str(seamless or SEAMLESS_DIR)
    if inc:
        msg += f" (yuklanmoqda: {_fmt(_du(SEAMLESS_DIR))})"
    checks.append(("SeamlessM4T v2 (ASR)", seamless is not None, msg))

    # DeepFilterNet3 (ixtiyoriy — eski denoise zaxira)
    dfn_ok = deepfilternet_ready()
    checks.append(
        (
            "DeepFilterNet3 (ixtiyoriy)",
            True,
            f"{DEEPFILTERNET_DIR} ({'bor' if dfn_ok else 'yo‘q — ASR shovqinsiz ishlaydi'})",
        )
    )

    # VAD + Resemble + Faster-Whisper (ixtiyoriy pipeline)
    checks.append(
        (
            "Silero VAD (ixtiyoriy)",
            True,
            f"{SILERO_VAD_DIR} ({'bor' if silero_vad_ready() else 'yo‘q'})",
        )
    )
    checks.append(
        (
            "Resemble-Enhance (ixtiyoriy)",
            True,
            f"{RESEMBLE_ENHANCE_DIR} ({'bor' if resemble_enhance_ready() else 'yo‘q'})",
        )
    )
    checks.append(
        (
            "Faster-Whisper (ixtiyoriy)",
            True,
            f"{WHISPER_MODEL_DIR} ({'bor' if whisper_model_ready() else 'yo‘q'})",
        )
    )

    # NLLB
    nllb_spec = TRANSLATION_MODELS.get("nllb-200")
    nllb = find_translation_model_dir(nllb_spec) if nllb_spec else None
    checks.append(("NLLB-200 (tarjima)", nllb is not None, str(nllb or "models/tarjima_model")))

    # TranslateGemma (ixtiyoriy)
    tg_dir = ROOT / "models" / "tarjima_model" / "TranslateGemma"
    tg_gguf = list(tg_dir.glob("*.gguf")) if tg_dir.is_dir() else []
    tg_ok = any(p.stat().st_size >= 2_000_000_000 for p in tg_gguf)
    checks.append(("TranslateGemma (ixtiyoriy)", tg_ok or True, f"{tg_dir} ({'bor' if tg_ok else 'yo‘q — NLLB yetarli'})"))

    # Surya
    checks.append(("Surya OCR", surya_models_ready(), str(ROOT / "models" / "OCR")))

    # Tessdata
    tess = ROOT / "models" / "tessdata"
    tess_files = list(tess.glob("*.traineddata")) if tess.is_dir() else []
    tess_ok = len(tess_files) >= 3
    checks.append(("Tessdata", tess_ok, f"{len(tess_files)} ta traineddata"))

    # Embedding
    embed_ok = (EMBED_DIR / "config.json").is_file() and _du(EMBED_DIR) >= 900_000_000
    checks.append(("E5 embedding (RAG)", embed_ok, str(EMBED_DIR)))

    # Docker files
    for name in ("Dockerfile", "docker-compose.yml", "docker-compose.offline.yml", "docker/entrypoint.sh"):
        p = ROOT / name
        checks.append((f"Docker: {name}", p.is_file(), str(p)))

    print("=== Offline tayyorlik ===\n")
    failed = 0
    required_fail = 0
    optional_labels = {
        "TranslateGemma (ixtiyoriy)",
        "DeepFilterNet3 (ixtiyoriy)",
        "Silero VAD (ixtiyoriy)",
        "Resemble-Enhance (ixtiyoriy)",
        "Faster-Whisper (ixtiyoriy)",
    }
    for label, ok, detail in checks:
        mark = "OK" if ok else "YO‘Q"
        print(f"  [{mark:3}] {label}")
        print(f"         {detail}")
        if not ok:
            failed += 1
            if label not in optional_labels:
                required_fail += 1

    print()
    models_gb = _du(ROOT / "models") / 1024**3
    print(f"models/ jami: {models_gb:.1f} GB")
    image = ROOT / "offline_bundle" / "summarizatsiya-image.tar.gz"
    if image.is_file():
        print(f"Docker image: {_fmt(image.stat().st_size)} — {image}")
    else:
        print("Docker image: hali yo‘q (scripts/prepare_offline_bundle.sh)")

    if required_fail:
        print(f"\nNatija: {required_fail} ta majburiy komponent yetishmaydi.")
        return 1
    print("\nNatija: majburiy komponentlar tayyor.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
