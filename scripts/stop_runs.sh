#!/usr/bin/env bash
# Detiene todas las corridas guardando checkpoint.
#   1. Termina los "carriles" (los bucles que lanzan la corrida siguiente).
#   2. Envía SIGTERM a cada corrida: src.train lo trata como Ctrl+C y guarda last.pt.
# Para reanudar después: bash scripts/launch_runs.sh (con los mismos argumentos).
set -euo pipefail
cd "$(dirname "$0")/.."
SESSION=${1:-kirby}

pkill -f "results/logs/launcher.log" 2>/dev/null || true   # carriles (bash -c ...)
pids=$(pgrep -f "src.train --config configs/" || true)
if [[ -n "$pids" ]]; then
  kill -TERM $pids 2>/dev/null || true
  echo "SIGTERM enviado a: $(echo $pids). Esperando a que guarden checkpoint..."
  for _ in $(seq 1 90); do
    pgrep -f "src.train --config configs/" >/dev/null || break
    sleep 2
  done
fi
command -v tmux >/dev/null 2>&1 && tmux kill-session -t "$SESSION" 2>/dev/null || true
if pgrep -f "src.train --config configs/" >/dev/null; then
  echo "Aún hay procesos vivos tras 3 min: revisa con  pgrep -af src.train"
else
  echo "Detenidas. Reanudar con: bash scripts/launch_runs.sh"
fi
