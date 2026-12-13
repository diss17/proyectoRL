"""Función de recompensa.

La recompensa es deliberadamente ESPARSA: el currículo sustituye al reward
shaping invasivo de la línea base. `progress` existe solo para ablaciones y
debe permanecer en 0.0 en los tres grupos experimentales.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RewardConfig:
    win: float = 10.0
    death: float = -5.0
    damage: float = -0.5
    progress: float = 0.0
    timeout: float = 0.0
    # Opción B (no usada en el experimento principal salvo decisión explícita):
    # recompensa por cada punto de vida que pierde el jefe o mini-jefe.
    boss_hit: float = 0.0
    # Exploración: recompensa por cada posición de scroll (sala, X, Y) nueva en
    # el episodio. Sirve también en la subida vertical del árbol (door).
    new_cell: float = 0.0
    # Costo por paso (idea de la rama avance-3, p. ej. -0.01): empuja a
    # terminar rápido en vez de esconderse hasta el timeout.
    step: float = 0.0
    # Recompensa de progreso basada en potencial (Ng et al., 1999): por cada
    # paso se suma `level_progress * (Φ(s') - Φ(s))`, con Φ = avance en el nivel
    # medido en tiles de scroll (ver `level_potential`). Avanzar suma y
    # retroceder resta lo mismo, así que ir y venir no da puntos.
    level_progress: float = 0.0

    @classmethod
    def from_config(cls, raw: dict | None) -> "RewardConfig":
        return cls(**(raw or {}))


def compute_reward(
    cfg: RewardConfig,
    *,
    won: bool = False,
    died: bool = False,
    damaged: bool = False,
    x_progress: float = 0.0,
    truncated: bool = False,
    boss_hits: int = 0,
    new_cells: int = 0,
    potential_delta: float = 0.0,
) -> float:
    """Recompensa escalar de un paso de agente."""
    reward = float(cfg.step)
    if won:
        reward += cfg.win
    if died:
        reward += cfg.death
    if damaged:
        reward += cfg.damage
    if cfg.progress and x_progress:
        reward += cfg.progress * float(x_progress)
    if cfg.boss_hit and boss_hits > 0:
        reward += cfg.boss_hit * int(boss_hits)
    if cfg.new_cell and new_cells > 0:
        reward += cfg.new_cell * int(new_cells)
    if cfg.level_progress and potential_delta:
        reward += cfg.level_progress * float(potential_delta)
    if truncated and not (won or died):
        reward += cfg.timeout
    return float(reward)


def describe(cfg: RewardConfig) -> str:
    return (
        f"win={cfg.win} death={cfg.death} damage={cfg.damage} "
        f"progress={cfg.progress} timeout={cfg.timeout} boss_hit={cfg.boss_hit} "
        f"new_cell={cfg.new_cell} step={cfg.step} level_progress={cfg.level_progress}"
    )


# --------------------------------------------------------------------------- #
# Potencial de avance en Green Greens
# --------------------------------------------------------------------------- #
# Medido con los save states y exploración guionada (2026-12-13):
#   sala 0 (tramo 1):       scroll X de 1 a ~101, luego pasa a la sala 2
#   sala 2 (Poppy y tramo 2): scroll X de 1 a ~71, luego entra al árbol
#   sala 3 (árbol):         se sube: scroll Y de 33 a ~0, luego la arena
#   sala 4 (arena)
# Φ es continuo en los cambios de sala (101 -> 101, 171 -> ~176, ~208 -> 215).
# Otras salas (p. ej. la sala 1, una puerta lateral) no tienen potencial: el
# entorno conserva el último valor conocido.
ROOM0_END = 100
ROOM2_END = 75
TREE_TOP_Y = 34
POTENTIAL_JUMP = 8   # saltos mayores son lecturas de transición, no avance real


def level_potential(room: int | None, pos_x: int | None, pos_y: int | None) -> float | None:
    """Avance en el nivel, en tiles de scroll. None si la sala no tiene potencial."""
    if room is None:
        return None
    if room == 0 and pos_x is not None:
        return float(pos_x)
    if room == 2 and pos_x is not None:
        return float(ROOM0_END + pos_x)
    if room == 3 and pos_y is not None:
        return float(ROOM0_END + ROOM2_END + max(0, TREE_TOP_Y - pos_y))
    if room == 4:
        return float(ROOM0_END + ROOM2_END + TREE_TOP_Y + 6)
    return None
