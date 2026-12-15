#!/usr/bin/env bash
# Mide los fps de entrenamiento con varias corridas en paralelo
# (1, 2, 3 en máquinas chicas; 1, 3, 6, 9 con 16 núcleos o más).
# Sirve para elegir --parallel en launch_runs.sh: conviene el N que maximiza
# fps_total sin que cada corrida se vuelva demasiado lenta.
#
# Uso: bash scripts/benchmark_parallel.sh [dir_salida] [frames]
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_python.sh

OUT=${1:-results_smoke/bench}
FRAMES=${2:-60000}          # incluye 20k frames sin updates (llenado del buffer)
NPROC=$(nproc)
mkdir -p "$OUT"
LEVELS="1 2 3"; (( NPROC >= 8 )) && LEVELS="1 2 3 4"; (( NPROC >= 16 )) && LEVELS="1 3 6 9"
LEVELS=${BENCH_LEVELS:-$LEVELS}

printf '%-9s %-8s %-14s %-10s\n' "paralelo" "hilos" "fps_por_corrida" "fps_total"
for n in $LEVELS; do
  threads=$(( NPROC / n )); (( threads < 1 )) && threads=1
  pids=()
  for i in $(seq 1 "$n"); do
    python -u -m src.train --config configs/prog_control.yaml --seed "$i" --out-dir "$OUT/n$n" \
      --run-name bench --threads "$threads" --total-frames "$FRAMES" \
      --set train.eval_every_frames=100000000 --set train.final_eval_episodes=0 \
      --set train.log_every_episodes=1 > "$OUT/n${n}_$i.log" 2>&1 &
    pids+=($!)
  done
  wait "${pids[@]}" || true
  # fps medio de cada corrida, solo con los episodios ya entrenando (frame > 20k).
  python - "$n" "$threads" "$OUT"/n"${n}"_*.log <<'PY'
import re, sys
n, threads, logs = sys.argv[1], sys.argv[2], sys.argv[3:]
per_run = []
for log in logs:
    vals = [float(m.group(2)) for m in re.finditer(r"frame (\d+) .*fps\s+(\d+)", open(log).read())
            if int(m.group(1)) > 20000]
    if vals:
        per_run.append(sum(vals) / len(vals))
if per_run:
    mean = sum(per_run) / len(per_run)
    print(f"{n:<9} {threads:<8} {mean:<14.0f} {mean * len(per_run):<10.0f}")
else:
    print(f"{n:<9} {threads:<8} sin datos (revisa {logs[0]})")
PY
done
echo
echo "Horas estimadas para 15 corridas de 4M frames con N en paralelo:"
echo "  horas ≈ 15 × 4.000.000 / fps_total / 3600  (más ~10 % de evaluaciones)"
