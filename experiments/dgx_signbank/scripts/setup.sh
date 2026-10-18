#!/usr/bin/env bash
set -euo pipefail
PROGRAM_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROGRAM_DIR"
python3 -m venv .venv-dgx
.venv-dgx/bin/python -m pip install --upgrade pip
.venv-dgx/bin/python -m pip install -r requirements-dev.txt
.venv-dgx/bin/python -m pytest -q tests
printf '\nActivate with: source .venv-dgx/bin/activate\n'
