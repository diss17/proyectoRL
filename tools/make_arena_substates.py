"""Genera save states de la arena con Whispy Woods a menos vida (corrección A).

Idea (Florensa et al., 2017): empezar más cerca de la meta. En vez de escribir
`boss_hp` en la RAM (el HUD no se redibuja y la pantalla quedaría incoherente),
se *juega* desde `phase0_whispy.state` con una búsqueda aleatoria por tramos:

    1. Desde el estado actual se prueban `--tries` tramos aleatorios cortos.
    2. Se elige un tramo que baje la vida del jefe sin que Kirby pierda vida
       (o, si ninguno lo logra, el que menos vida le cueste).
    3. Se avanza al final de ese tramo y se repite.

Cuando el jefe llega a cada vida objetivo (por defecto 4 y 2) se espera a que
pase el parpadeo del golpe y se guarda el estado:

    saves/phase0_whispy_hp4.state   (Whispy con 4 de 6)
    saves/phase0_whispy_hp2.state   (Whispy con 2 de 6)

Uso:
    python tools/make_arena_substates.py                 # objetivos 4 y 2
    python tools/make_arena_substates.py --targets 4 2 --seed 2
    python tools/make_arena_substates.py --source saves/phase0_whispy_hp2.state --targets 1
    python tools/make_arena_substates.py --source saves/phase3_poppy.state --room 2 \
        --prefix phase3_poppy --targets 2 1        # Poppy Bros. Sr. (3 de vida)

Los archivos versionados se generaron con `--seed 2` (Kirby llega con hp = 6,
vidas = 5, igual que las otras etapas). Con otras semillas Kirby puede llegar
con menos vida: el script avisa.

Después: python tools/verify_saves.py (comprueba también estos archivos).
"""

from __future__ import annotations

import argparse
import io
import pathlib
import random
import sys

from pyboy import PyBoy

HP, LIVES, ROOM, BOSS_HP = 0xD086, 0xD089, 0xD03E, 0xD093
ARENA_ROOM = 4
ACTIONS = [[], ["left"], ["right"], ["up"], ["down"], ["a"], ["b"],
           ["left", "a"], ["right", "a"], ["left", "b"], ["right", "b"]]


def snapshot(pyboy: PyBoy) -> bytes:
    buf = io.BytesIO()
    pyboy.save_state(buf)
    return buf.getvalue()


def restore(pyboy: PyBoy, state: bytes) -> None:
    pyboy.load_state(io.BytesIO(state))


def play(pyboy: PyBoy, plan: list[tuple[int, int]]) -> None:
    """Ejecuta (acción, frames) manteniendo los botones durante esos frames."""
    for action, frames in plan:
        buttons = ACTIONS[action]
        for _ in range(frames):
            for b in buttons:
                pyboy.button_press(b)
            pyboy.tick()
            for b in buttons:
                pyboy.button_release(b)


def random_plan(rng: random.Random, length: int) -> list[tuple[int, int]]:
    # Acciones mantenidas varios frames: inhalar una manzana y escupirla
    # requiere sostener B y luego volver a pulsarlo.
    return [(rng.randrange(len(ACTIONS)), rng.choice((4, 8, 16, 24))) for _ in range(length)]


def alive(now: dict[str, int], before: dict[str, int], room: int = ARENA_ROOM) -> bool:
    """Kirby sigue vivo en la sala del jefe y el jefe no se reinició (señal de muerte)."""
    return (
        now["hp"] > 0
        and now["lives"] == before["lives"]
        and now["room"] == room
        and now["boss"] <= before["boss"]
    )


def read(pyboy: PyBoy) -> dict[str, int]:
    m = pyboy.memory
    return {"hp": m[HP], "lives": m[LIVES], "room": m[ROOM], "boss": m[BOSS_HP]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rom", type=pathlib.Path, default=pathlib.Path("roms/kirby.gb"))
    parser.add_argument("--source", type=pathlib.Path, default=pathlib.Path("saves/phase0_whispy.state"))
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("saves"))
    parser.add_argument("--targets", type=int, nargs="+", default=[4, 2])
    parser.add_argument("--room", type=int, default=ARENA_ROOM,
                        help="sala del jefe (4 = Whispy; 2 = Poppy Bros. Sr.)")
    parser.add_argument("--prefix", default="phase0_whispy",
                        help="nombre base de los archivos: <prefix>_hp<k>.state")
    parser.add_argument("--tries", type=int, default=64, help="tramos probados por iteración")
    parser.add_argument("--length", type=int, default=12, help="acciones por tramo")
    parser.add_argument("--settle", type=int, default=90, help="frames sin input para validar y antes de guardar")
    parser.add_argument("--max-hp-loss", type=int, default=0,
                        help="vida que Kirby puede perder por tramo (0 = llega con la vida inicial)")
    parser.add_argument("--max-iters", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    pyboy = PyBoy(str(args.rom), window="null", sound=False)
    pyboy.set_emulation_speed(0)
    with args.source.open("rb") as fh:
        pyboy.load_state(fh)
    pyboy.tick()

    start = read(pyboy)
    print(f"Inicio: {start}")
    if start["room"] != args.room or start["boss"] == 0:
        print(f"ERROR: el estado de origen no está en la sala {args.room} con el jefe vivo")
        return 1
    targets = sorted({t for t in args.targets if 0 < t < start["boss"]}, reverse=True)

    current = snapshot(pyboy)
    frames_played = 0
    for it in range(args.max_iters):
        if not targets:
            break
        here = read(pyboy)
        candidates: list[tuple[tuple[int, int], list[tuple[int, int]]]] = []
        for _ in range(args.tries):
            plan = random_plan(rng, args.length)
            restore(pyboy, current)
            play(pyboy, plan)
            after = read(pyboy)
            if not alive(after, here, args.room):
                continue
            hits = here["boss"] - after["boss"]
            hp_lost = here["hp"] - after["hp"]
            if hp_lost > args.max_hp_loss:
                continue
            # Golpear sin pasarse del objetivo; a igualdad, perder menos vida.
            overshoot = max(0, targets[0] - after["boss"])
            candidates.append(((hits - 10 * overshoot, -hp_lost), plan))

        # El mejor tramo que, además, no esté en plena animación de muerte:
        # se comprueba con `--settle` frames sin input después del tramo.
        best = None
        for _, plan in sorted(candidates, key=lambda c: c[0], reverse=True)[:8]:
            restore(pyboy, current)
            play(pyboy, plan + [(0, args.settle)])
            check = read(pyboy)
            # También descarta golpes ya "en camino" que llegan durante la espera.
            if alive(check, here, args.room) and here["hp"] - check["hp"] <= args.max_hp_loss:
                best = (None, plan)
                break
        if best is None:
            continue
        restore(pyboy, current)
        play(pyboy, best[1])
        frames_played += sum(f for _, f in best[1])
        current = snapshot(pyboy)
        now = read(pyboy)
        if now["boss"] < here["boss"] or it % 20 == 0:
            print(f"[{it}] jefe {here['boss']} -> {now['boss']} | Kirby hp {now['hp']} | "
                  f"{frames_played} frames jugados")

        while targets and now["boss"] <= targets[0]:
            target = targets.pop(0)
            if now["boss"] < target:
                print(f"  aviso: se pasó del objetivo {target} (jefe en {now['boss']}); se omite")
                continue
            # Dejar pasar el parpadeo del golpe sin input y comprobar que sigue igual.
            play(pyboy, [(0, args.settle)])
            settled = read(pyboy)
            if settled["boss"] != target or not alive(settled, now, args.room):
                print(f"  aviso: tras esperar, el estado cambió ({settled}); se reintenta")
                restore(pyboy, current)
                targets.insert(0, target)
                break
            out = args.out_dir / f"{args.prefix}_hp{target}.state"
            with out.open("wb") as fh:
                pyboy.save_state(fh)
            print(f"  GUARDADO {out}: {settled}")
            if start["hp"] - settled["hp"] > args.max_hp_loss:
                print(f"  AVISO: Kirby llega con hp={settled['hp']} (empezó con {start['hp']}); "
                      "prueba otra --seed para que todas las etapas empiecen con la misma vida")
            current = snapshot(pyboy)
            now = settled

    pyboy.stop(save=False)
    if targets:
        print(f"No se alcanzaron los objetivos {targets}; prueba otra --seed o más --tries")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
