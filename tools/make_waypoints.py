"""Genera save states intermedios dentro de un tramo del nivel (etapas cortas).

Problema (ronda de pruebas, 2026-12-13): `spawn` y `door` nunca se completan.
Desde su save state la meta queda a cientos de pasos y el agente no la
descubre. Solución (Florensa et al., 2017; Ecoffet et al., 2021, Go-Explore):
partir cada tramo en etapas más cortas, con save states generados jugando.

Algoritmo (Go-Explore simplificado, sin red neuronal):

    1. Archivo de "celdas" = (sala, scroll X, scroll Y). Cada celda guarda el
       estado del emulador con el que se llegó a ella.
    2. Se elige una celda (más probable si se visitó poco), se carga su estado
       y se juegan acciones aleatorias. Cada celda nueva entra al archivo.
       Una celda ya conocida se reemplaza si se llega con más vida o en menos
       frames. Kirby no puede perder vidas.
    3. Cuando una celda está en la sala destino, se reconstruye el camino
       (cada celda guarda su celda padre).
    4. El camino se corta en `--parts` partes de igual duración (en frames).
       En cada corte se deja pasar `--settle` frames sin input, se comprueba
       que Kirby sigue vivo y con la vida inicial, y se guarda el estado.

Cada estado guardado imprime su **punto de control**: la coordenada que la
etapa anterior debe alcanzar para ganar (X mínima en salas horizontales, Y
máxima en el árbol, que se sube). Esos valores van en `src/curriculum/stages.py`.

Uso (los archivos versionados se generaron así):
    python tools/make_waypoints.py --source saves/phase3_spawn.state --target-room 2 \\
        --parts 3 --prefix phase3_spawn --seed 1
    python tools/make_waypoints.py --source saves/phase2_mid.state --target-room 3 \\
        --parts 3 --prefix phase2_mid --seed 0
    python tools/make_waypoints.py --source saves/phase1_door.state --target-room 4 \\
        --parts 3 --prefix phase1_door --axis y --seed 0

Con `--entry` además guarda el estado al entrar a la sala destino (se usó para
el inicio del combate contra Poppy Bros. Sr., ver `--wait-boss`).
"""

from __future__ import annotations

import argparse
import io
import pathlib
import random
import sys
import time

from pyboy import PyBoy

HP, LIVES, ROOM, BOSS_HP, POS_X, POS_Y = 0xD086, 0xD089, 0xD03E, 0xD093, 0xD051, 0xD052
ACTIONS = [[], ["left"], ["right"], ["up"], ["down"], ["a"], ["b"],
           ["left", "a"], ["right", "a"], ["up", "a"], ["right", "b"]]


def snapshot(pyboy: PyBoy) -> bytes:
    buf = io.BytesIO()
    pyboy.save_state(buf)
    return buf.getvalue()


def restore(pyboy: PyBoy, state: bytes) -> None:
    pyboy.load_state(io.BytesIO(state))


def read(pyboy: PyBoy) -> dict[str, int]:
    m = pyboy.memory
    return {"hp": m[HP], "lives": m[LIVES], "room": m[ROOM], "boss": m[BOSS_HP],
            "x": m[POS_X], "y": m[POS_Y]}


def hold(pyboy: PyBoy, action: int, frames: int) -> None:
    buttons = ACTIONS[action]
    for _ in range(frames):
        for b in buttons:
            pyboy.button_press(b)
        pyboy.tick()
        for b in buttons:
            pyboy.button_release(b)


def explore(pyboy: PyBoy, start: dict[str, int], target_room: int, iters: int,
            rng: random.Random, log_every: int = 2000) -> list[dict] | None:
    """Go-Explore hasta la sala destino. Devuelve el camino (lista de celdas)."""
    cell0 = (start["room"], start["x"], start["y"])
    archive: dict[tuple, dict] = {
        cell0: {"state": snapshot(pyboy), "visits": 0, "frames": 0, "parent": None, "info": start}
    }
    t0 = time.time()
    for it in range(iters):
        keys = list(archive)
        weights = [1.0 / (1 + archive[k]["visits"]) ** 0.5 for k in keys]
        key = rng.choices(keys, weights)[0]
        node = archive[key]
        node["visits"] += 1
        restore(pyboy, node["state"])
        frames, prev = node["frames"], key
        for _ in range(rng.randint(4, 12)):
            dur = rng.choice((4, 8, 16))
            hold(pyboy, rng.randrange(len(ACTIONS)), dur)
            frames += dur
            info = read(pyboy)
            if info["lives"] != start["lives"] or info["hp"] == 0:
                break
            cell = (info["room"], info["x"], info["y"])
            old = archive.get(cell)
            if old is None or (old["info"]["hp"], -old["frames"]) < (info["hp"], -frames):
                archive[cell] = {"state": snapshot(pyboy), "visits": 0, "frames": frames,
                                 "parent": prev, "info": info}
            prev = cell
            if info["room"] == target_room:
                path, k = [], cell
                while k is not None:
                    path.append({"cell": k, **archive[k]})
                    k = archive[k]["parent"]
                path.reverse()
                print(f"  sala {target_room} alcanzada: iteración {it}, {len(archive)} celdas, "
                      f"{frames} frames de camino, {time.time() - t0:.0f} s")
                return path
        if log_every and it % log_every == 0:
            print(f"  [{it}] {len(archive)} celdas, {time.time() - t0:.0f} s")
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rom", type=pathlib.Path, default=pathlib.Path("roms/kirby.gb"))
    parser.add_argument("--source", type=pathlib.Path, required=True)
    parser.add_argument("--target-room", type=int, required=True)
    parser.add_argument("--parts", type=int, default=3, help="etapas en que se divide el tramo")
    parser.add_argument("--prefix", required=True, help="archivos: <prefix>_<b|c|d...>.state")
    parser.add_argument("--axis", choices=("x", "y"), default="x",
                        help="eje de avance del punto de control (y = subir)")
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("saves"))
    parser.add_argument("--iters", type=int, default=40000)
    parser.add_argument("--settle", type=int, default=30, help="frames sin input antes de guardar")
    parser.add_argument("--entry", type=pathlib.Path, default=None,
                        help="guardar también el estado al entrar a la sala destino")
    parser.add_argument("--wait-boss", type=int, default=0,
                        help="con --entry: esperar a que la vida del jefe llegue a este valor")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    pyboy = PyBoy(str(args.rom), window="null", sound=False)
    pyboy.set_emulation_speed(0)
    with args.source.open("rb") as fh:
        pyboy.load_state(fh)
    pyboy.tick()
    start = read(pyboy)
    print(f"Inicio: {start}")

    path = explore(pyboy, start, args.target_room, args.iters, random.Random(args.seed))
    if path is None:
        print("No se llegó a la sala destino; prueba otra --seed o más --iters")
        return 1
    if any(p["info"]["hp"] < start["hp"] for p in path):
        print("AVISO: el camino pierde vida; prueba otra --seed")

    total = path[-1]["frames"]
    suffixes = "bcdefgh"
    ok = True
    for i in range(1, args.parts):
        want = total * i / args.parts
        # Primer nodo del camino que pasa la fracción; si no queda estable,
        # se prueban los siguientes.
        idx = next(j for j, p in enumerate(path) if p["frames"] >= want)
        saved = False
        for node in path[idx: idx + 20]:
            if node["cell"][0] != start["room"] and node["cell"][0] == args.target_room:
                break
            restore(pyboy, node["state"])
            hold(pyboy, 0, args.settle)
            info = read(pyboy)
            if info["hp"] == start["hp"] and info["lives"] == start["lives"] and info["room"] == node["cell"][0]:
                out = args.out_dir / f"{args.prefix}_{suffixes[i - 1]}.state"
                with out.open("wb") as fh:
                    pyboy.save_state(fh)
                coord = info[args.axis]
                rule = f"x >= {coord}" if args.axis == "x" else f"y <= {coord}"
                print(f"GUARDADO {out}: {info} | frames de camino {node['frames']} de {total} "
                      f"| punto de control: sala {info['room']}, {rule}")
                saved = True
                break
        ok &= saved
        if not saved:
            print(f"No se encontró un corte estable cerca de la parte {i}")

    if args.entry is not None:
        restore(pyboy, path[-1]["state"])
        for _ in range(3000):
            pyboy.tick()
            if read(pyboy)["boss"] >= args.wait_boss:
                break
        hold(pyboy, 0, args.settle)
        info = read(pyboy)
        with args.entry.open("wb") as fh:
            pyboy.save_state(fh)
        print(f"GUARDADO {args.entry}: {info}")

    pyboy.stop(save=False)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
