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
      es bajarle la vida al jefe hasta ``k`` (sub-etapas de la arena).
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
            if self.boss_hp_at_most > 0:
                return f"bajar al jefe a {self.boss_hp_at_most} de vida"
            return "derrotar al jefe"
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

# Orden natural del nivel, de inicio a meta.
LEVEL_ORDER: tuple[str, ...] = ("spawn", "mid", "door", "arena", "arena_hp4", "arena_hp2")

SEQUENCES: dict[str, tuple[str, ...]] = {
    "forward": LEVEL_ORDER,
    "reverse": tuple(reversed(LEVEL_ORDER)),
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
