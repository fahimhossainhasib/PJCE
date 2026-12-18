#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode="${1:-cpu}"
case "$mode" in
 cpu) index="https://download.pytorch.org/whl/cpu" ;;
 cuda) index="https://download.pytorch.org/whl/cu128" ;;
 *) echo "Usage: bash Environment/setup.sh [cpu|cuda]" >&2; exit 2 ;;
esac
mkdir -p Outputs Logs Temporary
python3.12 -m venv .venv
.venv/bin/python -m pip install --no-cache-dir --upgrade pip
.venv/bin/python -m pip install --no-cache-dir torch==2.9.0 --index-url "$index"
.venv/bin/python -m pip install --no-cache-dir -r requirements.txt
.venv/bin/python Environment/check.py
