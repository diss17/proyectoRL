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
    if truncated and not (won or died):
        reward += cfg.timeout
    return float(reward)


def describe(cfg: RewardConfig) -> str:
    return (
        f"win={cfg.win} death={cfg.death} damage={cfg.damage} "
        f"progress={cfg.progress} timeout={cfg.timeout} boss_hit={cfg.boss_hit} "
        f"new_cell={cfg.new_cell} step={cfg.step}"
    )
