#!/usr/bin/env bash
set -euo pipefail
PROGRAM_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROGRAM_DIR"
CONFIG_PATH="${1:-configs/ollama.yaml}"
python -m dgx_signbank --config "$CONFIG_PATH" preflight
python -m dgx_signbank --config "$CONFIG_PATH" plan
python -m dgx_signbank --config "$CONFIG_PATH" run-all
python -m dgx_signbank --config "$CONFIG_PATH" evaluate
