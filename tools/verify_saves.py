"""Verifica los save states de las etapas (4 del nivel, sub-etapas de la arena y etapas cortas).

Para cada archivo:
  - lo carga dos veces en sesiones distintas y compara el hash de la pantalla,
  - lee las variables de RAM confirmadas (HP, vidas, sala, jefe, scroll),
  - comprueba que la sala (`wCurStageScreen`, 0xD03E) es la esperada,
  - comprueba que en la arena `boss_hp` (0xD093) es distinto de 0,
  - corre 120 frames sin input para comprobar que el punto es estable
    (Kirby no muere; perder algo de hp en la arena es normal),
  - guarda una captura en `saves/previews/`.

Además comprueba la cadena de etapas cortas (`FINE_ORDER`): el inicio de cada
etapa debe cumplir el punto de control que persigue la etapa anterior, y no el
suyo propio (si no, el agente "ganaría" en el paso 1).

Uso:
    python tools/verify_saves.py
"""

from __future__ import annotations

import argparse
import hashlib
import pathlib

from PIL import Image

# (etapa, archivo, sala esperada en wCurStageScreen)
STAGES: list[tuple[str, str, int]] = [
    ("spawn", "phase3_spawn.state", 0),
    ("mid", "phase2_mid.state", 2),
    ("door", "phase1_door.state", 3),
    ("arena", "phase0_whispy.state", 4),
    # Sub-etapas de la arena (corrección A): misma sala, jefe con menos vida.
    ("arena_hp4", "phase0_whispy_hp4.state", 4),
    ("arena_hp2", "phase0_whispy_hp2.state", 4),
    ("arena_hp1", "phase0_whispy_hp1.state", 4),
    # Etapas cortas (tools/make_waypoints.py y make_arena_substates.py).
    ("spawn_b", "phase3_spawn_b.state", 0),
    ("spawn_c", "phase3_spawn_c.state", 0),
    ("poppy", "phase3_poppy.state", 2),
    ("poppy_hp2", "phase3_poppy_hp2.state", 2),
    ("poppy_hp1", "phase3_poppy_hp1.state", 2),
    ("mid_b", "phase2_mid_b.state", 2),
    ("mid_c", "phase2_mid_c.state", 2),
    ("door_b", "phase1_door_b.state", 3),
    ("door_c", "phase1_door_c.state", 3),
]
# Vida esperada del jefe al cargar cada state.
EXPECTED_BOSS = {"spawn": 0, "mid": 0, "door": 0, "arena": 6, "arena_hp4": 4, "arena_hp2": 2,
                 "arena_hp1": 1, "spawn_b": 0, "spawn_c": 0, "poppy": 3, "poppy_hp2": 2,
                 "poppy_hp1": 1, "mid_b": 0, "mid_c": 0, "door_b": 0, "door_c": 0}
# Etapas que deben estar en salas distintas entre sí (las del nivel).
LEVEL_STAGES = ("spawn", "mid", "door", "arena")

HP = 0xD086
LIVES = 0xD089
BOSS_HP = 0xD093
ROOM = 0xD03E
POS_X = 0xD051
POS_Y = 0xD052


def open_pyboy(rom: pathlib.Path):
    from pyboy import PyBoy

    pyboy = PyBoy(str(rom), window="null", sound=False)
    pyboy.set_emulation_speed(0)
    return pyboy


def load(pyboy, path: pathlib.Path) -> None:
    with path.open("rb") as fh:
        pyboy.load_state(fh)


def screen_hash(pyboy) -> str:
    return hashlib.sha1(pyboy.screen.ndarray.tobytes()).hexdigest()[:12]


def snapshot(pyboy) -> dict[str, int]:
    sprite = pyboy.get_sprite(0)
    return {
        "hp": pyboy.memory[HP],
        "vidas": pyboy.memory[LIVES],
        "sala": pyboy.memory[ROOM],
        "jefe": pyboy.memory[BOSS_HP],
        "scroll_x": pyboy.memory[POS_X],
        "scroll_y": pyboy.memory[POS_Y],
        "sprite_x": sprite.x,
        "sprite_y": sprite.y,
    }


def check_fine_chain(pyboy, saves: pathlib.Path) -> bool:
    """El inicio de cada etapa corta cumple la meta de la anterior y no la propia."""
    import sys

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    from src.curriculum.stages import FINE_ORDER, get_stage

    print("\nCadena de etapas cortas (inicio de cada etapa vs. meta de la anterior):")
    ok = True
    starts = {}
    for sid in FINE_ORDER:
        stage = get_stage(sid)
        load(pyboy, saves / stage.save_file)
        pyboy.tick()
        starts[sid] = snapshot(pyboy)
    for prev, nxt in zip(FINE_ORDER, FINE_ORDER[1:]):
        goal = get_stage(prev).goal
        s_prev, s_next = starts[prev], starts[nxt]
        if goal.kind == "reach":
            target = get_stage(goal.target)
            good = (target.reached(s_next["sala"], s_next["scroll_x"], s_next["scroll_y"])
                    and not target.reached(s_prev["sala"], s_prev["scroll_x"], s_prev["scroll_y"]))
        else:
            # Meta de jefe: la etapa siguiente empieza con el jefe ya bajado a la
            # meta (o, tras derrotarlo, en la etapa que sigue al combate).
            good = s_prev["jefe"] > goal.boss_hp_at_most and (
                s_next["jefe"] == goal.boss_hp_at_most or goal.boss_hp_at_most == 0)
        ok &= good
        print(f"  {prev:<12} -> {nxt:<12} meta: {goal.describe():<38} {'OK' if good else 'FALLA'}")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rom", type=pathlib.Path, default=pathlib.Path("roms/kirby.gb"))
    parser.add_argument("--saves", type=pathlib.Path, default=pathlib.Path("saves"))
    parser.add_argument("--previews", type=pathlib.Path, default=pathlib.Path("saves/previews"))
    parser.add_argument("--frames", type=int, default=120)
    args = parser.parse_args()

    if not args.rom.is_file():
        print(f"ERROR: no existe la ROM en {args.rom}")
        return 1

    expected_rooms = [room for stage, _, room in STAGES if stage in LEVEL_STAGES]
    if len(set(expected_rooms)) != len(expected_rooms):
        print("ERROR: las salas esperadas de las etapas se repiten")
        return 1

    args.previews.mkdir(parents=True, exist_ok=True)
    pyboy = open_pyboy(args.rom)
    ok = True
    seen_rooms: dict[int, str] = {}

    print(
        f"{'etapa':<7} {'archivo':<22} {'hp':>3} {'vid':>4} {'sala':>5} "
        f"{'jefe':>5} {'scroll':>7} {'sprX':>5} {'sprY':>5} "
        f"{'determ.':>8} {'estable':>8} {'sala OK':>8}"
    )
    print("-" * 112)

    for stage, filename, expected_room in STAGES:
        path = args.saves / filename
        if not path.is_file():
            print(f"{stage:<7} {filename:<22} FALTA")
            ok = False
            continue

        # 1) primera carga
        load(pyboy, path)
        pyboy.tick()
        first_hash = screen_hash(pyboy)
        data = snapshot(pyboy)
        Image.fromarray(pyboy.screen.ndarray[:, :, :3]).save(
            args.previews / f"{stage}.png"
        )

        # 2) segunda carga: determinismo
        load(pyboy, path)
        pyboy.tick()
        deterministic = screen_hash(pyboy) == first_hash

        # 3) estabilidad sin input
        # Criterio: Kirby no muere sin input. En la arena Whispy ataca desde
        # el primer momento, así que perder algo de hp ahí es normal.
        hp_before, lives_before = pyboy.memory[HP], pyboy.memory[LIVES]
        for _ in range(args.frames):
            pyboy.tick()
        hp_after = pyboy.memory[HP]
        stable = hp_after > 0 and pyboy.memory[LIVES] == lives_before
        hp_lost = hp_before - hp_after

        # 4) la sala leída debe ser la esperada y no repetirse entre etapas
        room_ok = data["sala"] == expected_room
        if stage in LEVEL_STAGES:
            if data["sala"] in seen_rooms:
                room_ok = False
                seen_rooms[data["sala"]] += f"={stage}"
            else:
                seen_rooms[data["sala"]] = stage

        # 5) la arena debe tener al jefe con vida
        boss_ok = data["jefe"] == EXPECTED_BOSS[stage]
        ok = ok and deterministic and stable and room_ok and boss_ok

        print(
            f"{stage:<7} {filename:<22} {data['hp']:>3} {data['vidas']:>4} "
            f"{data['sala']:>5} {data['jefe']:>5} {data['scroll_x']:>7} "
            f"{data['sprite_x']:>5} {data['sprite_y']:>5} "
            f"{'OK' if deterministic else 'FALLA':>8} "
            f"{'OK' if stable else 'CAMBIA':>8} "
            f"{'OK' if room_ok else 'FALLA':>8}"
        )
        if stable and hp_lost > 0:
            print(f"  nota: pierde {hp_lost} hp en {args.frames} frames sin input "
                  "(sin morir)")
        if not boss_ok:
            print(f"  AVISO: boss_hp={data['jefe']} inesperado en {stage}")

    ok = check_fine_chain(pyboy, args.saves) and ok
    pyboy.stop(save=False)

    print(f"\nCapturas en {args.previews}")
    print("Revisa visualmente que cada una corresponda a su etapa.")
    print("RESULTADO:", "TODO OK" if ok else "HAY FALLOS")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
