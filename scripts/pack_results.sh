#!/usr/bin/env bash
# Empaqueta los resultados para descargarlos del servidor.
#
#   bash scripts/pack_results.sh            # logs, CSV, configs, tablas y last.pt (liviano)
#   bash scripts/pack_results.sh --all      # incluye todos los checkpoints etiquetados
#
# Luego, desde tu computador:
#   scp usuario@servidor:RUTA/proyectoRL/results_AAAAMMDD_HHMM.tar.gz .
set -euo pipefail
cd "$(dirname "$0")/.."
PY=python; [[ -d .venv ]] && PY=.venv/bin/python

"$PY" -m src.compare --results results --out results/comparison.md || echo "(aviso: compare falló)"
"$PY" tools/run_status.py results > results/status.txt || true

NAME="results_$(date +%Y%m%d_%H%M).tar.gz"
if [[ "${1:-}" == "--all" ]]; then
  tar -czf "$NAME" results
else
  tar -czf "$NAME" --exclude='results/*/checkpoints/frame_*.pt' --exclude='results/*/checkpoints/*.tmp' results
fi
echo "Creado $NAME ($(du -h "$NAME" | cut -f1))"
