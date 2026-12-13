#!/usr/bin/env bash
# Prepara el servidor para entrenar: entorno de Python, dependencias y verificaciones.
#
# Entorno de Python:
#   - Si hay un entorno conda ACTIVADO (conda activate kirby), instala ahí.
#   - Si no, crea y usa un entorno virtual .venv en el repo.
#
# Uso (desde la raíz del repo):
#   bash scripts/setup_server.sh            # detecta GPU; sin GPU instala torch para CPU
#   bash scripts/setup_server.sh --cpu      # fuerza torch para CPU (descarga ~200 MB, no ~2 GB)
#   bash scripts/setup_server.sh --gpu      # fuerza torch con CUDA (el de PyPI)
#
# Con GPU NVIDIA se instala el torch de PyPI, que trae CUDA incluido (no hace
# falta instalar el toolkit de CUDA, solo el driver). En Python 3.10 pip elige
# torch 2.14.x, la última versión compatible.
#
# Al terminar debe imprimir "SERVIDOR LISTO". Si algo falla, se detiene y dice qué.
set -euo pipefail
cd "$(dirname "$0")/.."

ROM_MD5="a66e4918edcd042ec171a57fe3ce36c3"
VENV="${VENV:-.venv}"
PYTHON="${PYTHON:-python3}"
TORCH_MODE="auto"
for arg in "$@"; do
  case "$arg" in
    --cpu) TORCH_MODE="cpu" ;;
    --gpu) TORCH_MODE="gpu" ;;
    *) echo "Opción desconocida: $arg" >&2; exit 2 ;;
  esac
done

step() { printf '\n== %s ==\n' "$*"; }
fail() { printf '\nERROR: %s\n' "$*" >&2; exit 1; }

step "Máquina"
echo "host: $(hostname)  núcleos: $(nproc)  RAM: $(free -g 2>/dev/null | awk '/Mem:/{print $2" GB"}')"
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
  nvidia-smi -L
  HAS_GPU=1
else
  echo "Sin GPU NVIDIA visible."
  HAS_GPU=0
fi
command -v tmux >/dev/null 2>&1 && echo "tmux: $(tmux -V)" || echo "tmux: no instalado (launch_runs.sh usará nohup)"
df -h . | tail -1 | awk '{print "disco libre en el repo: "$4}'

step "Python"
"$PYTHON" - <<'PY' || fail "se necesita Python >= 3.10 (exporta PYTHON=/ruta/a/python3.x)"
import sys
print(sys.version)
assert sys.version_info >= (3, 10)
PY

if [[ -n "${CONDA_PREFIX:-}" && "${CONDA_DEFAULT_ENV:-base}" != "base" ]]; then
step "Entorno conda ($CONDA_DEFAULT_ENV)"
echo "Se instalará en el entorno conda activo: $CONDA_PREFIX"
else
step "Entorno virtual ($VENV)"
if [[ ! -d "$VENV" ]]; then
  "$PYTHON" -m venv "$VENV" || fail "no se pudo crear el venv. En Ubuntu falta el paquete python3-venv: pídele a quien administra el servidor 'sudo apt install python3-venv', o usa: pip install --user virtualenv && python3 -m virtualenv .venv"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
fi
python -m pip install --quiet --upgrade pip

step "Dependencias"
if [[ "$TORCH_MODE" == "cpu" || ( "$TORCH_MODE" == "auto" && "$HAS_GPU" == "0" ) ]]; then
  echo "Instalando torch para CPU..."
  pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu
fi
pip install --quiet -r requirements.txt
python - <<'PY'
from importlib import metadata
import torch
for pkg in ("torch", "pyboy", "gymnasium", "numpy"):
    print(f"{pkg:10s} {metadata.version(pkg)}")
print("CUDA disponible:", torch.cuda.is_available(), "| hilos torch:", torch.get_num_threads())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0), "| CUDA de torch:", torch.version.cuda)
    x = torch.randn(256, 256, device="cuda")
    print("Prueba en GPU OK:", float((x @ x).sum()) == float((x @ x).sum()))
PY
if [[ "$HAS_GPU" == "1" ]]; then
  python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" \
    || fail "hay GPU pero torch no la ve (¿driver? prueba: pip install --force-reinstall torch)"
fi

step "ROM"
[[ -f roms/kirby.gb ]] || fail "falta roms/kirby.gb (cópiala con: scp kirby.gb usuario@servidor:$(pwd)/roms/)"
md5=$(md5sum roms/kirby.gb | cut -d' ' -f1)
[[ "$md5" == "$ROM_MD5" ]] || fail "MD5 de la ROM = $md5, se esperaba $ROM_MD5 (otra versión del juego)"
echo "roms/kirby.gb OK ($md5)"

step "Tests (sin emulador)"
python -m pytest -q

step "Save states (con emulador)"
# Las capturas van a /tmp para no modificar archivos versionados (run_info.json
# registra si el repo tiene cambios sin commitear).
out=$(python tools/verify_saves.py --previews "${TMPDIR:-/tmp}/kirby_previews" 2>&1)
echo "$out" | tail -2
echo "$out" | grep -q "RESULTADO: TODO OK" || { echo "$out"; fail "verify_saves.py no dio TODO OK"; }

printf '\nSERVIDOR LISTO. Siguiente paso: bash scripts/smoke_test.sh\n'
