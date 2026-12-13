"""Tabla de avance de las corridas en `results/`.

Para cada `<grupo>_s<semilla>` muestra frames, porcentaje, fps reciente, ETA,
etapa actual del currículo, última evaluación y estado:

- `terminada`: existe `final_eval.json`.
- `corriendo`: hay un proceso `src.train` vivo para esa corrida.
- `DETENIDA`: tiene avance pero no hay proceso (se detuvo o se cortó; se
  retoma con launch_runs.sh).
- Si no se pueden listar procesos (p. ej. otra máquina), se usa la hora de
  modificación de `episodes.csv` (< 10 min = corriendo).

Uso:
    python tools/run_status.py [results]
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import yaml

STALE_SECONDS = 600


def _live_runs() -> set[str] | None:
    """Nombres `<grupo>_s<semilla>` con un proceso src.train vivo (None si no se sabe)."""
    import re
    import subprocess

    try:
        out = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    live: set[str] = set()
    for line in out.stdout.splitlines():
        if "src.train" not in line:
            continue
        cfg = re.search(r"--config\s+\S*?([A-Za-z0-9_]+)\.yaml", line)
        seed = re.search(r"--seed\s+(\d+)", line)
        name = re.search(r"--run-name\s+(\S+)", line)
        if cfg and seed:
            live.add(f"{name.group(1) if name else cfg.group(1)}_s{seed.group(1)}")
    return live


def _tail_rows(path: Path, n: int = 50) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return rows[-n:]


def _fmt_hours(seconds: float) -> str:
    if seconds != seconds or seconds <= 0:  # nan
        return "-"
    h, m = divmod(int(seconds) // 60, 60)
    return f"{h}h{m:02d}"


def status(run_dir: Path, live: set[str] | None = None) -> dict[str, str]:
    cfg_path = run_dir / "config.yaml"
    total = 0
    if cfg_path.is_file():
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        total = int(cfg.get("train", {}).get("total_frames", 0))

    episodes = _tail_rows(run_dir / "episodes.csv")
    evals = [r for r in _tail_rows(run_dir / "evals.csv", 1000) if r.get("phase") != "final"]
    frame = int(episodes[-1]["frame"]) if episodes else 0

    # fps reciente a partir de la hora de modificación no es fiable; se usa
    # run_info.json (inicio del último arranque) y el frame de inicio.
    fps = float("nan")
    info_path = run_dir / "run_info.json"
    if info_path.is_file() and episodes:
        try:
            info = json.loads(info_path.read_text(encoding="utf-8"))[-1]
            from datetime import datetime

            started = datetime.fromisoformat(info["started_at"]).timestamp()
            mtime = (run_dir / "episodes.csv").stat().st_mtime
            done_frames = frame - int(info.get("start_frames", 0))
            if mtime > started and done_frames > 0:
                fps = done_frames / (mtime - started)
        except (ValueError, KeyError, IndexError, json.JSONDecodeError):
            pass

    if (run_dir / "final_eval.json").is_file():
        final = json.loads((run_dir / "final_eval.json").read_text(encoding="utf-8"))
        state = f"terminada (final {float(final.get('win_rate', 0)):.0%})"
        frame = max(frame, total)
    elif live is not None and run_dir.name in live:
        state = "corriendo"
    elif live is None and episodes and (
        time.time() - (run_dir / "episodes.csv").stat().st_mtime < STALE_SECONDS
    ):
        state = "corriendo"
    elif episodes:
        state = "DETENIDA"
    else:
        state = "sin datos"

    eta = (
        (total - frame) / fps
        if state == "corriendo" and fps == fps and fps > 0 and total > frame
        else float("nan")
    )
    last_eval = (
        f"{float(evals[-1]['win_rate']):.0%} @ {int(evals[-1]['frame']) // 1000}k" if evals else "-"
    )
    stage = episodes[-1].get("curriculum_stage", "") if episodes else ""
    return {
        "corrida": run_dir.name,
        "frames": f"{frame:,}".replace(",", "."),
        "%": f"{100 * frame / total:.0f}%" if total else "-",
        "fps": f"{fps:.0f}" if fps == fps else "-",
        "ETA": _fmt_hours(eta) if "terminada" not in state else "-",
        "etapa": stage or "-",
        "última eval": last_eval,
        "estado": state,
    }


def main() -> None:
    results = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
    runs = sorted(p for p in results.glob("*_s*") if p.is_dir())
    if not runs:
        print(f"No hay corridas en {results}/")
        return
    live = _live_runs()
    rows = [status(p, live) for p in runs]
    cols = list(rows[0])
    widths = {c: max(len(c), *(len(r[c]) for r in rows)) for c in cols}
    print("  ".join(c.ljust(widths[c]) for c in cols))
    print("  ".join("-" * widths[c] for c in cols))
    for r in rows:
        print("  ".join(r[c].ljust(widths[c]) for c in cols))

    log = results / "logs" / "launcher.log"
    if log.is_file():
        lines = log.read_text(encoding="utf-8").splitlines()[-5:]
        print("\nÚltimos eventos del lanzador:")
        for line in lines:
            print("  " + line)


if __name__ == "__main__":
    main()
