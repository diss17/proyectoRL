#!/usr/bin/env bash
# Lanza las corridas del experimento principal en segundo plano (tmux o nohup).
#
# Cada "carril" ejecuta su lista de corridas una tras otra con `--resume auto`:
#   - si una corrida ya terminó (existe final_eval.json), se salta;
#   - si quedó a medias (corte de luz, reinicio, kill), sigue desde last.pt.
# Por eso, ante cualquier problema, basta con volver a ejecutar este script.
#
# Uso (desde la raíz del repo):
#   bash scripts/launch_runs.sh                       # experimento 2: 9 corridas (prog_* x 3 semillas); paralelo automático
#                                                     # (las 9 a la vez si hay GPU y >= 18 núcleos)
#   bash scripts/launch_runs.sh --groups "fine_control fine_forward fine_reverse"   # experimento 1
#   bash scripts/launch_runs.sh --parallel 2
#   bash scripts/launch_runs.sh --groups "prog_reverse" --seeds "0"
#   bash scripts/launch_runs.sh --dry-run             # muestra el plan sin lanzar
#
# Seguimiento:
#   bash scripts/status.sh                 # tabla de avance
#   tmux attach -t kirby                   # ver las ventanas (salir: Ctrl+b y luego d)
#   tail -f results/logs/prog_reverse_s0.log
# Detener todo guardando checkpoint:  bash scripts/stop_runs.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PARALLEL=auto
GROUPS_LIST="prog_control prog_forward prog_reverse"   # experimento 2 (configs/prog_*.yaml)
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
if [[ "$PARALLEL" == "auto" ]]; then
  # Cada corrida necesita ~2 núcleos (emulador + PyTorch) y ~2 GB de RAM.
  # Con GPU la red va a la tarjeta y el límite es la CPU: núcleos / 2, máximo 9.
  PARALLEL=$(( NPROC / 2 )); (( PARALLEL > 9 )) && PARALLEL=9; (( PARALLEL < 1 )) && PARALLEL=1
fi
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

source scripts/_python.sh   # conda activo, .venv o python3 (ruta absoluta en $PY)

# Cada carril es un pequeño script en results/logs/carrilN.sh (evita problemas
# de comillas al pasar comandos largos a tmux/nohup y deja registro de qué se lanzó).
write_lane() {
  local idx="$1" jobs="$2" file="results/logs/carril$1.sh"
  {
    echo '#!/usr/bin/env bash'
    echo "# Generado por launch_runs.sh el $(date '+%F %T')"
    printf 'cd %q\n' "$(pwd)"
    echo 'stamp() { date "+%F %T"; }'
    for job in $jobs; do
      local g=${job%%:*} s=${job##*:}
      echo "echo \"[\$(stamp)] inicio ${g}_s${s} (carril $idx)\" | tee -a results/logs/launcher.log"
      printf '%q -u -m src.train --config configs/%s.yaml --seed %s --resume auto --threads %s' \
        "$PY" "$g" "$s" "$THREADS"
      [[ -n "$DEVICE" ]] && printf ' --device %q' "$DEVICE"
      for a in "${EXTRA[@]}"; do printf ' %q' "$a"; done
      printf ' >> results/logs/%s_s%s.log 2>&1 \\\n' "$g" "$s"
      echo "  && echo \"[\$(stamp)] fin ${g}_s${s}\" | tee -a results/logs/launcher.log \\"
      echo "  || echo \"[\$(stamp)] ERROR ${g}_s${s} (ver results/logs/${g}_s${s}.log)\" | tee -a results/logs/launcher.log"
    done
    echo "echo \"[\$(stamp)] carril $idx terminado\" | tee -a results/logs/launcher.log"
  } > "$file"
  chmod +x "$file"
  printf '%s' "$file"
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
    lane=$(write_lane "$i" "${LANES[$i]}")
    # `exec bash` deja la ventana abierta al terminar, para poder revisarla.
    if (( i == 0 )); then
      tmux new-session -d -s "$SESSION" -n "carril$i" "bash $lane; exec bash"
    else
      tmux new-window -t "$SESSION" -n "carril$i" "bash $lane; exec bash"
    fi
  done
  echo "Lanzado en tmux (sesión '$SESSION'). Puedes cerrar la conexión SSH."
  echo "Ver: tmux attach -t $SESSION   |   Avance: bash scripts/status.sh"
else
  for i in "${!LANES[@]}"; do
    lane=$(write_lane "$i" "${LANES[$i]}")
    nohup bash "$lane" > "results/logs/carril$i.nohup" 2>&1 &
  done
  echo "Lanzado con nohup (tmux no está instalado). Puedes cerrar la conexión SSH."
  echo "Avance: bash scripts/status.sh"
fi
