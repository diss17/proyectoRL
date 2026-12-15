"""Recompensa de progreso basada en potencial (configs prog_*)."""
import pytest

from src.env.rewards import (
    POTENTIAL_JUMP,
    RewardConfig,
    compute_reward,
    level_potential,
)


def test_potential_increases_along_level():
    points = [
        level_potential(0, 1, 1),     # inicio
        level_potential(0, 66, 1),    # spawn_c
        level_potential(2, 2, 1),     # mid_s
        level_potential(2, 54, 1),    # mid_c
        level_potential(3, 3, 33),    # door_s
        level_potential(3, 6, 10),    # door_c
        level_potential(4, 1, 17),    # arena
    ]
    assert all(a < b for a, b in zip(points, points[1:]))


def test_room_changes_are_continuous():
    # Fin de la sala 0 -> inicio de la sala 2, y fin de la sala 2 -> árbol.
    assert abs(level_potential(2, 1, 1) - level_potential(0, 101, 1)) <= POTENTIAL_JUMP
    assert abs(level_potential(3, 3, 33) - level_potential(2, 71, 1)) <= POTENTIAL_JUMP
    assert abs(level_potential(4, 1, 17) - level_potential(3, 3, 1)) <= POTENTIAL_JUMP


def test_unknown_room_has_no_potential():
    assert level_potential(1, 10, 1) is None
    assert level_potential(None, 10, 1) is None


def test_reward_uses_potential_delta():
    cfg = RewardConfig(level_progress=0.1)
    assert compute_reward(cfg, potential_delta=3) == pytest.approx(0.3)
    assert compute_reward(cfg, potential_delta=-3) == pytest.approx(-0.3)
    # Desactivada por defecto: no cambia los experimentos anteriores.
    assert compute_reward(RewardConfig(), potential_delta=3) == 0.0
