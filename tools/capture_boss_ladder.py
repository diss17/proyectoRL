"""Genera save states de la arena con Whispy Woods a menos vida (corrección A).

Idea (Florensa et al., 2017): empezar cerca de la meta. Partiendo de
`saves/phase0_whispy.state` (jefe con 6 de vida), busca con rollouts aleatorios
un estado donde Whispy haya perdido 1 punto sin que Kirby muera, se queda con el
mejor y repite desde ahí: 6 -> 5 -> 4 -> 3 -> 2 -> 1.

Cada estado sale de jugar de verdad (no se escribe la RAM), así que el HUD, los
proyectiles y el patrón de ataque del jefe son coherentes.

Criterio para elegir el candidato de cada nivel, entre los rollouts exitosos:
  1. Kirby sobrevive `--settle` frames sin input después del golpe (no es un
     estado condenado);
  2. mayor vida de Kirby;
  3. menos frames hasta el golpe.

Salida: saves/phase0_whispy_hp{k}.state (k = vida restante del jefe) y una
captura en saves/previews/arena_hp{k}.png. Es determinista dado `--seed`.

Uso:
    python tools/capture_boss_ladder.py
    python tools/capture_boss_ladder.py --levels 4 2 1 --rollouts 300
"""

from __future__ import annotations

import argparse
import io
import pathlib
import random
import sys
import time
from dataclasses import dataclass

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.env.kirby_env import _build_actions  # noqa: E402
from src.utils import load_config  # noqa: E402

HP = 0xD086
LIVES = 0xD089
BOSS_HP = 0xD093
ROOM = 0xD03E
ARENA_ROOM = 4
BOSS_MAX_HP = 6


@dataclass
class Candidate:
    state: bytes
    kirby_hp: int
    frames: int
    rollout: int


def open_pyboy(rom: pathlib.Path):
    from pyboy import PyBoy

    pyboy = PyBoy(str(rom), window="null", sound=False)
    pyboy.set_emulation_speed(0)
    return pyboy


def dump(pyboy) -> bytes:
    buf = io.BytesIO()
    pyboy.save_state(buf)
    return buf.getvalue()


def restore(pyboy, state: bytes) -> None:
    pyboy.load_state(io.BytesIO(state))


def alive(pyboy, lives0: int) -> bool:
    return pyboy.memory[HP] > 0 and pyboy.memory[LIVES] >= lives0


def rollout(
    pyboy,
    start: bytes,
    target: int,
    actions: list[list[str]],
    rng: random.Random,
    frame_skip: int,
    max_steps: int,
) -> int | None:
    """Juega al azar desde `start`. Devuelve los frames hasta que el jefe baja
    a `target` con Kirby vivo, o None si muere / se acaba el tiempo."""
    restore(pyboy, start)
    lives0 = pyboy.memory[LIVES]
    frames = 0
    steps = 0
    while steps < max_steps:
        # Acciones "pegajosas" (1-4 pasos): el azar puro casi no sostiene un salto.
        buttons = actions[rng.randrange(len(actions))]
        for _ in range(rng.randint(1, 4)):
            steps += 1
            for _ in range(frame_skip):
                for b in buttons:
                    pyboy.button_press(b)
                pyboy.tick()
                for b in buttons:
                    pyboy.button_release(b)
                frames += 1
                if not alive(pyboy, lives0) or pyboy.memory[ROOM] != ARENA_ROOM:
                    return None
                boss = pyboy.memory[BOSS_HP]
                if 0 < boss <= target:
                    return frames
                if boss == 0:
                    return None  # victoria accidental: no sirve como escalón
    return None


def survives_idle(pyboy, state: bytes, frames: int) -> bool:
    restore(pyboy, state)
    lives0 = pyboy.memory[LIVES]
    for _ in range(frames):
        pyboy.tick()
        if not alive(pyboy, lives0):
            return False
    return True


def save_level(pyboy, state: bytes, saves: pathlib.Path, previews: pathlib.Path, k: int) -> pathlib.Path:
    from PIL import Image

    path = saves / f"phase0_whispy_hp{k}.state"
    if path.is_file():
        path.replace(path.with_suffix(".state.bak"))
    path.write_bytes(state)

    restore(pyboy, state)
    pyboy.tick()
    previews.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pyboy.screen.ndarray[:, :, :3]).save(previews / f"arena_hp{k}.png")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=pathlib.Path, default=pathlib.Path("configs/base.yaml"))
    parser.add_argument("--levels", type=int, nargs="+", default=[5, 4, 3, 2, 1],
                        help="vidas del jefe a capturar (orden descendente)")
    parser.add_argument("--rollouts", type=int, default=200, help="máximo de rollouts por nivel")
    parser.add_argument("--enough", type=int, default=12,
                        help="detiene la búsqueda de un nivel tras N candidatos válidos")
    parser.add_argument("--max-steps", type=int, default=1500)
    parser.add_argument("--settle", type=int, default=120,
                        help="frames sin input que el candidato debe sobrevivir")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    levels = sorted(set(args.levels), reverse=True)
    if not all(0 < k < BOSS_MAX_HP for k in levels):
        print(f"ERROR: los niveles deben estar en 1..{BOSS_MAX_HP - 1}")
        return 1

    cfg = load_config(args.config)["env"]
    rom = pathlib.Path(cfg["rom_path"])
    saves = pathlib.Path(cfg.get("saves_dir", "saves"))
    previews = saves / "previews"
    actions = [a for a in _build_actions(cfg.get("action_set")) if a]  # sin noop
    frame_skip = int(cfg.get("frame_skip", 4))

    base = saves / "phase0_whispy.state"
    if not rom.is_file() or not base.is_file():
        print(f"ERROR: faltan {rom} o {base}")
        return 1

    pyboy = open_pyboy(rom)
    state = base.read_bytes()
    restore(pyboy, state)
    print(f"Inicio: {base} (jefe={pyboy.memory[BOSS_HP]}, kirby_hp={pyboy.memory[HP]}, "
          f"vidas={pyboy.memory[LIVES]})\n")

    ok = True
    for k in levels:
        t0 = time.time()
        found: list[Candidate] = []
        tried = 0
        for r in range(args.rollouts):
            tried += 1
            rng = random.Random(args.seed * 1_000_003 + k * 10_007 + r)
            frames = rollout(pyboy, state, k, actions, rng, frame_skip, args.max_steps)
            if frames is None:
                continue
            snap = dump(pyboy)
            hp = pyboy.memory[HP]
            if survives_idle(pyboy, snap, args.settle):
                found.append(Candidate(snap, hp, frames, r))
                if len(found) >= args.enough:
                    break

        if not found:
            print(f"jefe={k}: sin candidatos en {tried} rollouts ({time.time() - t0:.0f} s). "
                  "Prueba con más --rollouts.")
            ok = False
            break

        best = max(found, key=lambda c: (c.kirby_hp, -c.frames))
        state = best.state
        path = save_level(pyboy, state, saves, previews, k)
        print(f"jefe={k}: {len(found)} candidatos en {tried} rollouts "
              f"({time.time() - t0:.0f} s) -> rollout {best.rollout}, "
              f"kirby_hp={best.kirby_hp}, {best.frames} frames  => {path}")

    pyboy.stop(save=False)
    print("\nRESULTADO:", "OK" if ok else "INCOMPLETO")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
