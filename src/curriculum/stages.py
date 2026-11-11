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
    - ``boss``:  derrotar al jefe final.
    """

    kind: str
    target: str | None = None
    defeat_boss: bool = False

    def __post_init__(self) -> None:
        if self.kind not in ("reach", "boss"):
            raise ValueError(f"Tipo de meta desconocido: {self.kind}")
        if self.kind == "reach" and not self.target:
            raise ValueError("La meta 'reach' requiere una etapa destino")

    def describe(self, stage_names: dict[str, str] | None = None) -> str:
        if self.kind == "boss":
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
    "arena": Stage(
        id="arena",
        name="Arena de Whispy",
        save_file="phase0_whispy.state",
        description="Combate, absorción y proyectiles contra Whispy Woods.",
        room_id=4,
        goal=BOSS_GOAL,
    ),
}

# Escalera dentro de la arena (corrección A, Florensa et al. 2017): mismo combate
# contra Whispy, pero empezando con el jefe a `k` de vida. Generados con
# `tools/capture_boss_ladder.py` jugando de verdad (HUD coherente), con Kirby a
# vida llena. No forman parte de LEVEL_ORDER: se usan con `curriculum.sequence`.
BOSS_LADDER: tuple[int, ...] = (5, 4, 3, 2, 1)

for _k in BOSS_LADDER:
    STAGES[f"arena_hp{_k}"] = Stage(
        id=f"arena_hp{_k}",
        name=f"Arena (jefe a {_k})",
        save_file=f"phase0_whispy_hp{_k}.state",
        description=f"Combate contra Whispy Woods con el jefe a {_k} de 6 de vida.",
        room_id=4,
        goal=BOSS_GOAL,
    )
del _k

# Orden natural del nivel, de inicio a meta.
LEVEL_ORDER: tuple[str, ...] = ("spawn", "mid", "door", "arena")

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


def arena_block(arena_ladder: list[int] | tuple[int, ...] | None) -> list[str]:
    """Bloque de la arena: escalera de menor a mayor vida del jefe, y la arena.

    El orden interno es siempre de lo fácil a lo difícil (jefe a 1 -> ... -> 6),
    en forward y en reverse: superar la arena completa ya implica los escalones.
    """
    levels = [int(k) for k in (arena_ladder or [])]
    unknown = [k for k in levels if k not in BOSS_LADDER]
    if unknown:
        raise ValueError(
            f"Escalones de arena desconocidos: {unknown}. Válidos: {list(BOSS_LADDER)}"
        )
    if len(set(levels)) != len(levels):
        raise ValueError("La escalera de la arena no puede repetir escalones")
    return [f"arena_hp{k}" for k in sorted(levels)] + ["arena"]


def build_sequence(
    order: str | None = None,
    sequence: list[str] | tuple[str, ...] | None = None,
    arena_ladder: list[int] | tuple[int, ...] | None = None,
) -> list[str]:
    """Devuelve la lista de IDs en orden de entrenamiento.

    Con `arena_ladder` (p. ej. [1, 3]), la etapa `arena` de `forward`/`reverse`
    se reemplaza por el bloque `arena_hp1, arena_hp3, arena`. El bloque es
    idéntico en ambos órdenes: lo único que cambia entre currículos es el orden
    de los bloques (misma descomposición en los dos grupos).
    """
    if sequence is not None:
        if arena_ladder:
            raise ValueError(
                "`arena_ladder` no se combina con una `sequence` explícita: "
                "escribe los escalones directamente en la secuencia"
            )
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
    seq = list(SEQUENCES[key])
    if arena_ladder:
        i = seq.index("arena")
        seq[i : i + 1] = arena_block(arena_ladder)
    return seq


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
