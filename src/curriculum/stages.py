"""Registro de etapas, metas y secuencias de entrenamiento.

Modelo canónico
---------------
Cada etapa se identifica por un **ID estable** (`spawn`, `mid`, `door`, `arena`),
no por un índice. La posición en la secuencia es lo que define el orden del
currículo, de modo que el mismo conjunto de save states sirve para el currículo
directo (forward) y el inverso (reverse).

    spawn --(meta)--> mid --(meta)--> door --(meta)--> arena --(meta)--> jefe

`forward`  = [spawn, mid, door, arena]
`reverse`  = [arena, door, mid, spawn]
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Goal:
    """Meta de un episodio.

    - ``reach``: llegar a la sala de la etapa `target`. Con ``defeat_boss``,
      además hay que derrotar al jefe que aparece en esa sala (mini-jefe).
    - ``boss``:  derrotar al jefe final. Con ``boss_hp_at_most = k > 0`` la meta
      es bajarle la vida al jefe hasta ``k`` (sub-etapas de la arena). Con
      ``target`` el jefe es el de la sala de esa etapa (p. ej. ``poppy`` para
      Poppy Bros. Sr.); sin ``target`` es Whispy Woods, en la arena.
    """

    kind: str
    target: str | None = None
    defeat_boss: bool = False
    boss_hp_at_most: int = 0

    def __post_init__(self) -> None:
        if self.kind not in ("reach", "boss"):
            raise ValueError(f"Tipo de meta desconocido: {self.kind}")
        if self.kind == "reach" and not self.target:
            raise ValueError("La meta 'reach' requiere una etapa destino")
        if self.boss_hp_at_most < 0 or (self.kind != "boss" and self.boss_hp_at_most):
            raise ValueError("boss_hp_at_most solo aplica a metas 'boss' y debe ser >= 0")

    def describe(self, stage_names: dict[str, str] | None = None) -> str:
        if self.kind == "boss":
            boss = "al jefe" if not self.target else f"al jefe de {(stage_names or {}).get(self.target, self.target)}"
            if self.boss_hp_at_most > 0:
                return f"bajar {boss} a {self.boss_hp_at_most} de vida"
            return f"derrotar {boss}"
        name = (stage_names or {}).get(self.target or "", self.target)
        if self.defeat_boss:
            return f"llegar a {name} y derrotar al mini-jefe"
        return f"llegar a {name}"


BOSS_GOAL = Goal("boss")


@dataclass(frozen=True)
class Stage:
    id: str
    name: str
    save_file: str
    description: str
    room_id: int | None
    goal: Goal
    # Punto de control de una etapa que empieza a mitad de una sala (etapas
    # cortas, ver tools/make_waypoints.py). Llegar a esta etapa exige estar en
    # su sala y además haber pasado esa coordenada de scroll:
    #   ("x", v) -> pos_x >= v (tramos horizontales)
    #   ("y", v) -> pos_y <= v (el árbol se sube: Y disminuye)
    checkpoint: tuple[str, int] | None = None

    def reached(self, room: int | None, pos_x: int | None, pos_y: int | None,
                room_id: int | None = None) -> bool:
        """¿La posición cuenta como haber llegado al inicio de esta etapa?"""
        target_room = self.room_id if room_id is None else room_id
        if room is None or room != target_room:
            return False
        if self.checkpoint is None:
            return True
        axis, value = self.checkpoint
        if axis == "x":
            return pos_x is not None and pos_x >= value
        return pos_y is not None and pos_y <= value

    def path(self, saves_dir: str | Path) -> Path:
        return Path(saves_dir) / self.save_file


# `room_id` es el valor de `wCurStageScreen` (0xD03E) verificado con los save
# states. Puede sobreescribirse desde `env.room_ids` en el YAML.
#
# Green Greens: 0 = tramo 1, 2 = tramo 2 (empieza con Poppy Bros. Sr.),
#               3 = interior del árbol, 4 = arena de Whispy.
STAGES: dict[str, Stage] = {
    "spawn": Stage(
        id="spawn",
        name="Spawn inicial",
        save_file="phase3_spawn.state",
        description="Tramo exterior 1 y combate contra Poppy Bros. Sr.",
        room_id=0,
        # Poppy Bros. Sr. está al inicio de la sala 2 y `phase2_mid.state`
        # empieza después de derrotarlo: sin `defeat_boss`, ninguna etapa
        # entrenaría ese combate (verificado con la ROM).
        goal=Goal("reach", "mid", defeat_boss=True),
    ),
    "mid": Stage(
        id="mid",
        name="Sección media",
        save_file="phase2_mid.state",
        description="Tramo exterior 2, tras derrotar a Poppy Bros. Sr.",
        room_id=2,
        goal=Goal("reach", "door"),
    ),
    "door": Stage(
        id="door",
        name="Interior del árbol",
        save_file="phase1_door.state",
        description="Subida vertical del árbol, desde la entrada (abajo).",
        room_id=3,
        goal=Goal("reach", "arena"),
    ),
    # Corrección A (2026-12-13, ver docs/registro_preparacion.md): la pelea contra
    # Whispy (6 de vida) se divide en tres tramos, igual que el nivel se divide
    # en salas. Cada tramo termina donde empieza el siguiente save state, así
    # que la descomposición sigue siendo "llegar al inicio de la etapa
    # siguiente" y forward/reverse solo difieren en el orden.
    # Los save states hp4/hp2 se generaron jugando (tools/make_arena_substates.py),
    # no escribiendo la RAM, para que el HUD sea coherente.
    "arena": Stage(
        id="arena",
        name="Arena de Whispy",
        save_file="phase0_whispy.state",
        description="Inicio de la pelea: Whispy Woods con 6 de vida.",
        room_id=4,
        goal=Goal("boss", boss_hp_at_most=4),
    ),
    "arena_hp4": Stage(
        id="arena_hp4",
        name="Whispy a 4 de vida",
        save_file="phase0_whispy_hp4.state",
        description="Mitad de la pelea: Whispy Woods con 4 de 6.",
        room_id=4,
        goal=Goal("boss", boss_hp_at_most=2),
    ),
    "arena_hp2": Stage(
        id="arena_hp2",
        name="Whispy a 2 de vida",
        save_file="phase0_whispy_hp2.state",
        description="Final de la pelea: Whispy Woods con 2 de 6.",
        room_id=4,
        goal=BOSS_GOAL,
    ),
}

# Etapas cortas (decidido por Tomás tras la ronda de pruebas, 2026-12-13; ver
# docs/registro_preparacion.md §10). `spawn`, `mid` y `door` se parten en
# tercios con save states generados por tools/make_waypoints.py; el combate
# contra Poppy Bros. Sr. (3 de vida) se parte en un golpe por etapa con
# tools/make_arena_substates.py, y la arena suma `arena_hp1` (idea de la rama
# avance-3). Cada etapa termina donde empieza la siguiente, así que forward y
# reverse siguen difiriendo solo en el orden. Los puntos de control son las
# coordenadas de scroll de cada save state (las imprime make_waypoints.py).
def _short(stage_id: str, name: str, save_file: str, description: str, room_id: int,
           goal: Goal, checkpoint: tuple[str, int] | None = None) -> Stage:
    return Stage(stage_id, name, save_file, description, room_id, goal, checkpoint)


STAGES.update({
    "spawn_s": _short("spawn_s", "Spawn, primer tercio", "phase3_spawn.state",
                      "Inicio del nivel hasta el primer punto de control.", 0,
                      Goal("reach", "spawn_b")),
    "spawn_b": _short("spawn_b", "Spawn, segundo tercio", "phase3_spawn_b.state",
                      "Tramo exterior 1, scroll X = 33.", 0,
                      Goal("reach", "spawn_c"), ("x", 33)),
    "spawn_c": _short("spawn_c", "Spawn, último tercio", "phase3_spawn_c.state",
                      "Tramo exterior 1, scroll X = 67, hasta la sala de Poppy Bros. Sr.", 0,
                      Goal("reach", "poppy"), ("x", 67)),
    "poppy": _short("poppy", "Poppy Bros. Sr.", "phase3_poppy.state",
                    "Inicio del combate contra Poppy Bros. Sr. (3 de vida).", 2,
                    Goal("boss", "poppy", boss_hp_at_most=2)),
    "poppy_hp2": _short("poppy_hp2", "Poppy Bros. Sr. a 2", "phase3_poppy_hp2.state",
                        "Poppy Bros. Sr. con 2 de 3.", 2,
                        Goal("boss", "poppy", boss_hp_at_most=1)),
    "poppy_hp1": _short("poppy_hp1", "Poppy Bros. Sr. a 1", "phase3_poppy_hp1.state",
                        "Poppy Bros. Sr. con 1 de 3.", 2,
                        Goal("boss", "poppy")),
    "mid_s": _short("mid_s", "Sección media, primer tercio", "phase2_mid.state",
                    "Tramo exterior 2, tras derrotar a Poppy Bros. Sr.", 2,
                    Goal("reach", "mid_b")),
    "mid_b": _short("mid_b", "Sección media, segundo tercio", "phase2_mid_b.state",
                    "Tramo exterior 2, scroll X = 34.", 2,
                    Goal("reach", "mid_c"), ("x", 34)),
    "mid_c": _short("mid_c", "Sección media, último tercio", "phase2_mid_c.state",
                    "Tramo exterior 2, scroll X = 54, hasta el árbol.", 2,
                    Goal("reach", "door"), ("x", 54)),
    "door_s": _short("door_s", "Árbol, primer tercio", "phase1_door.state",
                     "Entrada del árbol (abajo).", 3,
                     Goal("reach", "door_b")),
    "door_b": _short("door_b", "Árbol, segundo tercio", "phase1_door_b.state",
                     "Subida del árbol, scroll Y = 22.", 3,
                     Goal("reach", "door_c"), ("y", 22)),
    "door_c": _short("door_c", "Árbol, último tercio", "phase1_door_c.state",
                     "Subida del árbol, scroll Y = 11, hasta la arena.", 3,
                     Goal("reach", "arena"), ("y", 11)),
    "arena_f": _short("arena_f", "Arena de Whispy (6 a 4)", "phase0_whispy.state",
                      "Inicio de la pelea: Whispy Woods con 6 de vida.", 4,
                      Goal("boss", boss_hp_at_most=4)),
    "arena_hp4_f": _short("arena_hp4_f", "Whispy a 4 (4 a 2)", "phase0_whispy_hp4.state",
                          "Whispy Woods con 4 de 6.", 4,
                          Goal("boss", boss_hp_at_most=2)),
    "arena_hp2_f": _short("arena_hp2_f", "Whispy a 2 (2 a 1)", "phase0_whispy_hp2.state",
                          "Whispy Woods con 2 de 6.", 4,
                          Goal("boss", boss_hp_at_most=1)),
    "arena_hp1": _short("arena_hp1", "Whispy a 1", "phase0_whispy_hp1.state",
                        "Whispy Woods con 1 de 6 (Kirby empieza con 4 de vida).", 4,
                        BOSS_GOAL),
})

# Orden natural del nivel, de inicio a meta.
LEVEL_ORDER: tuple[str, ...] = ("spawn", "mid", "door", "arena", "arena_hp4", "arena_hp2")

# Mismo nivel en 16 etapas cortas.
FINE_ORDER: tuple[str, ...] = (
    "spawn_s", "spawn_b", "spawn_c", "poppy", "poppy_hp2", "poppy_hp1",
    "mid_s", "mid_b", "mid_c", "door_s", "door_b", "door_c",
    "arena_f", "arena_hp4_f", "arena_hp2_f", "arena_hp1",
)

SEQUENCES: dict[str, tuple[str, ...]] = {
    "forward": LEVEL_ORDER,
    "reverse": tuple(reversed(LEVEL_ORDER)),
    "forward_fine": FINE_ORDER,
    "reverse_fine": tuple(reversed(FINE_ORDER)),
}


def get_stage(stage_id: str) -> Stage:
    try:
        return STAGES[stage_id]
    except KeyError as exc:
        raise KeyError(
            f"Etapa desconocida: {stage_id!r}. Válidas: {sorted(STAGES)}"
        ) from exc


def build_sequence(
    order: str | None = None,
    sequence: list[str] | tuple[str, ...] | None = None,
) -> list[str]:
    """Devuelve la lista de IDs en orden de entrenamiento."""
    if sequence is not None:
        seq = list(sequence)
        unknown = [s for s in seq if s not in STAGES]
        if unknown:
            raise ValueError(f"Etapas desconocidas en la secuencia: {unknown}")
        if len(set(seq)) != len(seq):
            raise ValueError("La secuencia no puede repetir etapas")
        return seq

    key = (order or "reverse").lower()
    if key not in SEQUENCES:
        raise ValueError(
            f"Orden desconocido: {order!r}. Válidos: {sorted(SEQUENCES)}"
        )
    return list(SEQUENCES[key])


def validate_saves(sequence: list[str], saves_dir: str | Path) -> list[str]:
    """Archivos de save state faltantes para una secuencia."""
    return [str(get_stage(s).path(saves_dir)) for s in sequence if not get_stage(s).path(saves_dir).is_file()]


def describe_sequence(sequence: list[str]) -> str:
    lines = ["Secuencia de entrenamiento:"]
    for position, stage_id in enumerate(sequence, start=1):
        stage = get_stage(stage_id)
        lines.append(
            f"  {position}. {stage.name:<20} <- {stage.save_file:<22} "
            f"meta: {stage.goal.describe()}"
        )
    return "\n".join(lines)


def stage_names() -> dict[str, str]:
    return {sid: stage.name for sid, stage in STAGES.items()}
