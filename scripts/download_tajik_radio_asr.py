#!/usr/bin/env python3
"""
Offline weights for Studio Tajik HF/SSB STT ensemble.

Downloads into models/ASR modellar/ (or /mnt/models when set):
  a) Systran/faster-whisper-large-v3  → faster-whisper-large-v3/
  b) facebook/mms-1b-all              → mms-1b-all/  (+ tgk/kaz/kir/tuk/uzn/rus adapters)
  c) optional rifkat/asr-tg           → asr-tg/

Usage:
  .venv/bin/python scripts/download_tajik_radio_asr.py            # all
  .venv/bin/python scripts/download_tajik_radio_asr.py whisper
  .venv/bin/python scripts/download_tajik_radio_asr.py mms
  .venv/bin/python scripts/download_tajik_radio_asr.py asr-tg
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Allow network for this download helper
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["TRANSFORMERS_OFFLINE"] = "0"
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

ROOT = Path(__file__).resolve().parent.parent
ASR = ROOT / "models" / "ASR modellar"

# Prefer /mnt/models on Ubuntu GPU servers when writable
MNT = Path("/mnt/models")
DEST_ROOT = MNT if MNT.is_dir() and os.access(MNT, os.W_OK) else ASR

JOBS = {
    "whisper": {
        "repo": "Systran/faster-whisper-large-v3",
        "dest": DEST_ROOT / "faster-whisper-large-v3",
        "also": ASR / "faster-whisper-large-v3",
        "min_files": ("model.bin", "config.json", "tokenizer.json"),
        "desc": "Faster-Whisper large-v3 (CTranslate2)",
    },
    "mms": {
        "repo": "facebook/mms-1b-all",
        "dest": DEST_ROOT / "mms-1b-all",
        "also": ASR / "mms-1b-all",
        "min_files": ("config.json",),
        "desc": "MMS-1B-all CTC (+ language adapters)",
        "adapters": (
            "tgk",
            "kaz",
            "kir",
            "tuk",
            "uzn-script_latin",
            "uzn-script_cyrillic",
            "rus",
            "eng",
        ),
    },
    "asr-tg": {
        "repo": "rifkat/asr-tg",
        "dest": DEST_ROOT / "asr-tg",
        "also": ASR / "asr-tg",
        "min_files": ("config.json",),
        "desc": "Fine-tuned Tajik Wav2Vec2 (rifkat/asr-tg)",
        "optional": True,
    },
}


def _snapshot(repo: str, dest: Path, *, allow_patterns: list[str] | None = None) -> Path:
    from huggingface_hub import snapshot_download

    dest.mkdir(parents=True, exist_ok=True)
    print(f"↓ {repo} → {dest}")
    kwargs: dict = {
        "repo_id": repo,
        "local_dir": str(dest),
    }
    if allow_patterns:
        kwargs["allow_patterns"] = allow_patterns
    path = snapshot_download(**kwargs)
    return Path(path)


def _ready(dest: Path, min_files: tuple[str, ...]) -> bool:
    if not dest.is_dir():
        return False
    for name in min_files:
        if name == "model.bin":
            if not (any(dest.rglob("model.bin")) or any(dest.glob("*.bin"))):
                return False
        elif not (dest / name).is_file() and not any(dest.rglob(name)):
            return False
    return True


def _mirror(src: Path, dst: Path) -> None:
    """If dest is under /mnt, also ensure workspace ASR copy via symlink/copy note."""
    if src.resolve() == dst.resolve():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        return
    try:
        dst.symlink_to(src, target_is_directory=True)
        print(f"↔ symlink {dst} → {src}")
    except OSError:
        print(f"! symlink yaratilmadi ({dst}); DOC_*_DIR ni {src} ga qo‘ying")


def download_job(key: str) -> int:
    job = JOBS[key]
    dest: Path = job["dest"]
    also: Path = job["also"]
    if _ready(dest, job["min_files"]):
        print(f"✓ {key} allaqachon tayyor: {dest}")
        _mirror(dest, also)
        return 0
    if _ready(also, job["min_files"]) and also != dest:
        print(f"✓ {key} workspace da bor: {also}")
        return 0
    try:
        allow = None
        if key == "mms":
            # 3600+ adapter fayllaridan faqat keraklilari
            adapters = job.get("adapters") or ()
            allow = [
                "*.json",
                "*.txt",
                "*.model",
                "*.safetensors",
                "*.bin",
                "preprocessor_config.json",
                "pytorch_model.bin",
                "model.safetensors",
            ]
            for ad in adapters:
                allow.append(f"*{ad}*")
        path = _snapshot(job["repo"], dest, allow_patterns=allow)
    except Exception as exc:
        if job.get("optional"):
            print(f"⚠ optional {key} yuklanmadi: {exc}")
            return 0
        print(f"✗ {key} xato: {exc}", file=sys.stderr)
        return 1
    if not _ready(path, job["min_files"]):
        # Some hubs put files flat; accept config.json presence for transformers
        if not (path / "config.json").is_file() and not any(path.rglob("config.json")):
            print(f"✗ {key}: config/model topilmadi ({path})", file=sys.stderr)
            return 1
    print(f"✓ {job['desc']}: {path}")
    _mirror(path, also)

    # Warm MMS adapters by touching processor for each lang (caches adapter files)
    if key == "mms" and job.get("adapters"):
        try:
            from transformers import AutoProcessor, Wav2Vec2ForCTC

            print("MMS adapterlarni keshga olish…")
            for adapter in job["adapters"]:
                try:
                    AutoProcessor.from_pretrained(str(path), target_lang=adapter)
                    model = Wav2Vec2ForCTC.from_pretrained(
                        str(path),
                        target_lang=adapter,
                        ignore_mismatched_sizes=True,
                    )
                    model.load_adapter(adapter)
                    print(f"  ✓ adapter {adapter}")
                    del model
                except Exception as exc:
                    print(f"  ⚠ adapter {adapter}: {exc}")
        except Exception as exc:
            print(f"⚠ adapter warm-up o‘tkazib yuborildi: {exc}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "targets",
        nargs="*",
        default=["whisper", "mms", "asr-tg"],
        help="whisper | mms | asr-tg (default: all)",
    )
    args = parser.parse_args()
    aliases = {
        "large-v3": "whisper",
        "faster-whisper": "whisper",
        "whisper-large-v3": "whisper",
        "mms-1b-all": "mms",
        "tg": "asr-tg",
        "tajik": "asr-tg",
        "rifkat": "asr-tg",
        "all": "ALL",
    }
    wanted: list[str] = []
    for raw in args.targets:
        key = aliases.get(raw.lower(), raw.lower())
        if key == "ALL":
            wanted = ["whisper", "mms", "asr-tg"]
            break
        if key not in JOBS:
            print(f"Noma’lum target: {raw}", file=sys.stderr)
            return 2
        wanted.append(key)

    DEST_ROOT.mkdir(parents=True, exist_ok=True)
    ASR.mkdir(parents=True, exist_ok=True)
    print(f"DEST_ROOT={DEST_ROOT}")
    rc = 0
    for key in wanted:
        rc = download_job(key) or rc
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
