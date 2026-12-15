#!/usr/bin/env bash
# Verificación corta antes de las corridas largas (~10-20 min en CPU).
#
#   1. Una corrida mínima de cada grupo (control, forward, reverse) de punta a punta,
#      con evaluaciones y evaluación final.
#   2. Prueba de reanudación: se corta una corrida con SIGTERM y se reanuda con
#      --resume auto; debe terminar y no dejar filas duplicadas.
#   3. Medición de fps con varias corridas en paralelo (para elegir --parallel).
#
# Uso:  bash scripts/smoke_test.sh [--skip-bench]
# Resultados en results_smoke/ (no versionado). Se puede borrar después.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_python.sh

OUT=results_smoke
SKIP_BENCH=0
[[ "${1:-}" == "--skip-bench" ]] && SKIP_BENCH=1
rm -rf "$OUT"; mkdir -p "$OUT/logs"
NPROC=$(nproc)

# Corrida corta: 30k frames (hay updates desde 20k frames = 5000 transiciones).
SMALL=(--total-frames 30000
       --set train.eval_every_frames=15000 --set train.eval_episodes=2
       --set train.final_eval_episodes=2 --set train.checkpoint_every_frames=10000
       --set train.log_every_episodes=5)

fail() { printf '\nSMOKE TEST FALLÓ: %s\n' "$*" >&2; exit 1; }

echo "== 1. Una corrida corta por grupo =="
for g in prog_control prog_forward prog_reverse; do
  echo "-- $g"
  python -u -m src.train --config "configs/$g.yaml" --seed 0 --out-dir "$OUT" \
    --run-name "smoke_$g" --threads "$NPROC" "${SMALL[@]}" > "$OUT/logs/smoke_$g.log" 2>&1 \
    || { tail -20 "$OUT/logs/smoke_$g.log"; fail "la corrida $g terminó con error"; }
  for f in config.yaml run_info.json episodes.csv evals.csv final_eval.json checkpoints/last.pt; do
    [[ -e "$OUT/smoke_${g}_s0/$f" ]] || fail "falta $f en smoke_${g}_s0"
  done
  grep -E "^\[final\]" "$OUT/logs/smoke_$g.log"
done

echo
echo "== 2. Reanudación tras un corte =="
RES=(python -u -m src.train --config configs/prog_reverse.yaml --seed 0 --out-dir "$OUT"
     --run-name smoke_resume --threads "$NPROC" "${SMALL[@]}" --total-frames 60000
     --resume auto)
# Primer intento: se corta con SIGTERM a los 60 s (simula perder la sesión).
timeout -s TERM 60 "${RES[@]}" > "$OUT/logs/smoke_resume_1.log" 2>&1 || true
grep -q "Interrumpido" "$OUT/logs/smoke_resume_1.log" \
  || echo "(aviso: la corrida terminó antes de los 60 s; la máquina es rápida)"
[[ -f "$OUT/smoke_resume_s0/checkpoints/last.pt" ]] || fail "no quedó checkpoint tras el corte"
"${RES[@]}" > "$OUT/logs/smoke_resume_2.log" 2>&1 || fail "la reanudación terminó con error"
[[ -f "$OUT/smoke_resume_s0/final_eval.json" ]] || fail "la corrida reanudada no terminó"
grep -E "Reanudando|ya terminó" "$OUT/logs/smoke_resume_2.log" | head -2
python - "$OUT/smoke_resume_s0/episodes.csv" <<'PY' || fail "episodes.csv quedó con frames desordenados"
import csv, sys
frames = [int(r["frame"]) for r in csv.DictReader(open(sys.argv[1], encoding="utf-8"))]
assert frames == sorted(frames), "frames desordenados: filas duplicadas tras reanudar"
print(f"episodes.csv: {len(frames)} episodios, frames ordenados")
PY
# Una tercera llamada debe detectar que ya terminó y no hacer nada.
"${RES[@]}" 2>&1 | grep -q "ya terminó" || fail "--resume auto no detectó la corrida terminada"
echo "Reanudación OK"

if [[ "$SKIP_BENCH" == "0" ]]; then
  echo
  echo "== 3. fps con varias corridas en paralelo =="
  bash scripts/benchmark_parallel.sh "$OUT/bench"
fi

printf '\nSMOKE TEST OK. Siguiente paso: bash scripts/launch_runs.sh --dry-run (y luego sin --dry-run)\n'
