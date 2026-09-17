#!/usr/bin/env bash
# Gemma 4e — Apple: MLX 4-bit; Linux/CUDA: GGUF Q4_K_M
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0
exec .venv/bin/python -u scripts/download_models.py gemma
