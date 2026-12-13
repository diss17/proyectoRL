# Elige el Python del proyecto (se usa con `source` desde los demás scripts):
#   1. un entorno conda activado (que no sea `base`),
#   2. si no, el entorno virtual .venv del repo,
#   3. si no, python3 del sistema.
# Deja la ruta absoluta en $PY y pone su carpeta al principio del PATH, así
# `python` apunta al mismo intérprete (también dentro de tmux).
if [[ -n "${CONDA_PREFIX:-}" && "${CONDA_DEFAULT_ENV:-base}" != "base" ]]; then
  PY="$CONDA_PREFIX/bin/python"
elif [[ -x .venv/bin/python ]]; then
  PY="$(pwd)/.venv/bin/python"
else
  PY="$(command -v python3 || command -v python)"
fi
export PATH="$(dirname "$PY"):$PATH"
