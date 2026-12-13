#!/usr/bin/env bash
# Tabla de avance de las corridas (frames, %, ETA, última evaluación, estado).
# Uso: bash scripts/status.sh [results]     |  en bucle: watch -n 60 bash scripts/status.sh
cd "$(dirname "$0")/.."
PY=python; [[ -d .venv ]] && PY=.venv/bin/python
"$PY" tools/run_status.py "${1:-results}"
