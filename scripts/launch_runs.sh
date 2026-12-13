#!/usr/bin/env bash
# Lanza las corridas del experimento principal en segundo plano (tmux o nohup).
#
# Cada "carril" ejecuta su lista de corridas una tras otra con `--resume auto`:
#   - si una corrida ya terminó (existe final_eval.json), se salta;
#   - si quedó a medias (corte de luz, reinicio, kill), sigue desde last.pt.
# Por eso, ante cualquier problema, basta con volver a ejecutar este script.
#
# Uso (desde la raíz del repo):
#   bash scripts/launch_runs.sh                       # 9 corridas, 3 en paralelo
#   bash scripts/launch_runs.sh --parallel 2
#   bash scripts/launch_runs.sh --groups "reverse" --seeds "0"
#   bash scripts/launch_runs.sh --dry-run             # muestra el plan sin lanzar
#
# Seguimiento:
#   bash scripts/status.sh                 # tabla de avance
#   tmux attach -t kirby                   # ver las ventanas (salir: Ctrl+b y luego d)
#   tail -f results/logs/reverse_s0.log
# Detener todo guardando checkpoint:  bash scripts/stop_runs.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PARALLEL=3
GROUPS_LIST="control forward reverse"
SEEDS="0 1 2"
SESSION=kirby
THREADS=""
DEVICE=""
DRY=0
EXTRA=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --parallel) PARALLEL=$2; shift 2 ;;
    --groups) GROUPS_LIST=$2; shift 2 ;;
    --seeds) SEEDS=$2; shift 2 ;;
    --threads) THREADS=$2; shift 2 ;;
    --device) DEVICE=$2; shift 2 ;;
    --session) SESSION=$2; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    --) shift; EXTRA=("$@"); break ;;   # argumentos extra para src.train
    *) echo "Opción desconocida: $1" >&2; exit 2 ;;
  esac
done

NPROC=$(nproc)
[[ -z "$THREADS" ]] && THREADS=$(( NPROC / PARALLEL )) && (( THREADS < 1 )) && THREADS=1
mkdir -p results/logs

# Cola ordenada por semilla: primero las tres corridas de la semilla 0, luego la 1...
# Así, si el tiempo no alcanza, lo que haya terminado es comparable (pareado).
JOBS=()
for s in $SEEDS; do for g in $GROUPS_LIST; do JOBS+=("$g:$s"); done; done

# Reparto en carriles (round-robin).
declare -a LANES
for i in "${!JOBS[@]}"; do
  lane=$(( i % PARALLEL ))
  LANES[$lane]="${LANES[$lane]:-} ${JOBS[$i]}"
done

PY="python"
[[ -d .venv ]] && PY="$(pwd)/.venv/bin/python"
DEV_ARG=""
[[ -n "$DEVICE" ]] && DEV_ARG="--device $DEVICE"

lane_cmd() {
  local jobs="$1" cmd=""
  for job in $jobs; do
    local g=${job%%:*} s=${job##*:}
    cmd+="echo \"[\$(date '+%F %T')] inicio ${g}_s${s}\" | tee -a results/logs/launcher.log; "
    cmd+="$PY -u -m src.train --config configs/${g}.yaml --seed ${s} --resume auto"
    cmd+=" --threads ${THREADS} ${DEV_ARG} ${EXTRA[*]:-} >> results/logs/${g}_s${s}.log 2>&1"
    cmd+=" && echo \"[\$(date '+%F %T')] fin ${g}_s${s}\" | tee -a results/logs/launcher.log"
    cmd+=" || echo \"[\$(date '+%F %T')] ERROR ${g}_s${s} (ver results/logs/${g}_s${s}.log)\" | tee -a results/logs/launcher.log; "
  done
  cmd+="echo \"[\$(date '+%F %T')] carril terminado\" | tee -a results/logs/launcher.log"
  printf '%s' "$cmd"
}

echo "Corridas: ${#JOBS[@]} | en paralelo: $PARALLEL | hilos por corrida: $THREADS | núcleos: $NPROC"
for i in "${!LANES[@]}"; do echo "  carril $i:${LANES[$i]}"; done
(( DRY )) && { echo "(dry-run: no se lanzó nada)"; exit 0; }

if pgrep -f "src.train --config configs/" >/dev/null; then
  echo "ERROR: ya hay corridas en marcha (pgrep -af src.train). Detenlas antes o espera." >&2
  exit 1
fi

git rev-parse HEAD > results/logs/launch_commit.txt 2>/dev/null || true
if command -v tmux >/dev/null 2>&1; then
  tmux has-session -t "$SESSION" 2>/dev/null && tmux kill-session -t "$SESSION"
  for i in "${!LANES[@]}"; do
    cmd=$(lane_cmd "${LANES[$i]}")
    if (( i == 0 )); then
      tmux new-session -d -s "$SESSION" -n "carril$i" "bash -c '$cmd; exec bash'"
    else
      tmux new-window -t "$SESSION" -n "carril$i" "bash -c '$cmd; exec bash'"
    fi
  done
  echo "Lanzado en tmux (sesión '$SESSION'). Puedes cerrar la conexión SSH."
  echo "Ver: tmux attach -t $SESSION   |   Avance: bash scripts/status.sh"
else
  for i in "${!LANES[@]}"; do
    cmd=$(lane_cmd "${LANES[$i]}")
    nohup bash -c "$cmd" > "results/logs/carril$i.nohup" 2>&1 &
  done
  echo "Lanzado con nohup (tmux no está instalado). Puedes cerrar la conexión SSH."
  echo "Avance: bash scripts/status.sh"
fi
