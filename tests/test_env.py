"""Tests del wrapper KirbyEnv con un emulador falso (sin ROM)."""

from __future__ import annotations

import numpy as np
import pytest

from src.env.kirby_env import KirbyEnv

SAVES = {
    "phase0_whispy.state",
    "phase1_door.state",
    "phase2_mid.state",
    "phase3_spawn.state",
}

# Direcciones reales (ver src/env/ram.py); el emulador es falso pero la RAM
# se direcciona igual que en el juego.
HP = 0xD086
BOSS_HP = 0xD093
POS_X = 0xD051
POS_Y = 0xD052
ROOM = 0xD03E
LIVES = 0xD089


class FakeScreen:
    def __init__(self) -> None:
        self.ndarray = np.zeros((144, 160, 4), dtype=np.uint8)


class FakePyBoy:
    def __init__(self) -> None:
        self.memory = [0] * 0x10000
        self.screen = FakeScreen()
        self.frames = 0
        self.held: list[str] = []

    def set_emulation_speed(self, value: int) -> None:
        pass

    def load_state(self, path: str) -> None:
        pass

    def tick(self, *args, **kwargs) -> bool:
        self.frames += 1
        return True

    def button_press(self, button: str) -> None:
        self.held.append(button)

    def button_release(self, button: str) -> None:
        self.held.remove(button)

    def stop(self, save: bool = False) -> None:
        pass


def make_env(tmp_path, **overrides) -> KirbyEnv:
    for name in SAVES:
        (tmp_path / name).write_bytes(b"x")

    cfg = {
        "rom_path": "missing.gb",
        "saves_dir": str(tmp_path),
        "frame_skip": 4,
        "frame_stack": 4,
        "screen_size": [84, 84],
        "grayscale": True,
        "max_steps_per_episode": 5,
        "max_frames_per_episode": 100,
        "action_set": ["noop", "left", "right", "a", "right+a"],
        "strict_goal_check": True,
        "room_ids": {"spawn": 0, "mid": 2, "door": 3, "arena": 4},
        "reward": {"win": 10.0, "death": -5.0, "damage": -0.5},
        "reset_noop_max": 0,
    }
    cfg.update(overrides)

    env = KirbyEnv(cfg)
    env._pyboy = FakePyBoy()
    return env


def test_observation_and_action_spaces(tmp_path) -> None:
    env = make_env(tmp_path)
    assert env.observation_space.shape == (4, 84, 84)
    assert env.action_space.n == 5
    assert env.actions[4] == ["right", "a"]
    env.close()


def test_reach_goal_wins_on_room_change(tmp_path) -> None:
    env = make_env(tmp_path)
    env.pyboy.memory[HP] = 6
    env.pyboy.memory[ROOM] = 0

    obs, info = env.reset(options={"stage": "spawn", "goal": "mid"})
    assert info["stage"] == "spawn"
    assert info["goal"] == "llegar a Sección media"

    env.pyboy.memory[ROOM] = 2
    obs, reward, terminated, truncated, info = env.step(1)

    assert terminated and not truncated
    assert info["won"] is True
    assert reward == pytest.approx(10.0)
    env.close()


def test_boss_goal_wins_when_boss_hp_reaches_zero(tmp_path) -> None:
    env = make_env(tmp_path)
    env.pyboy.memory[HP] = 6
    env.pyboy.memory[BOSS_HP] = 10
    env.pyboy.memory[ROOM] = 4

    env.reset(options={"stage": "arena"})
    env.pyboy.memory[BOSS_HP] = 0
    obs, reward, terminated, truncated, info = env.step(0)

    assert terminated and info["won"] is True
    assert reward == pytest.approx(10.0)
    env.close()


def test_full_level_boss_goal_requires_seeing_the_boss(tmp_path) -> None:
    """En spawn->jefe, boss_hp=0 al inicio no debe contar como victoria."""
    env = make_env(tmp_path)
    env.pyboy.memory[HP] = 6
    env.pyboy.memory[ROOM] = 0
    env.pyboy.memory[BOSS_HP] = 0

    _, info = env.reset(options={"stage": "spawn", "goal": "boss"})
    assert info["won"] is False
    assert env._boss_engaged is False

    # Sigue en el nivel con boss_hp=0: no gana.
    _, _, terminated, _, info = env.step(0)
    assert not terminated
    assert info["won"] is False

    # Llega a la arena y aparece el jefe con vida: todavía no gana.
    env.pyboy.memory[ROOM] = 4
    env.pyboy.memory[BOSS_HP] = 6
    _, _, terminated, _, info = env.step(0)
    assert not terminated
    assert info["won"] is False
    assert env._boss_engaged is True

    # Derrota al jefe: ahora sí.
    env.pyboy.memory[BOSS_HP] = 0
    _, reward, terminated, _, info = env.step(0)
    assert terminated and info["won"] is True
    assert reward == pytest.approx(10.0)
    env.close()


def test_death_ends_episode(tmp_path) -> None:
    env = make_env(tmp_path)
    env.pyboy.memory[HP] = 6
    env.pyboy.memory[ROOM] = 0

    env.reset(options={"stage": "spawn"})
    env.pyboy.memory[HP] = 0
    obs, reward, terminated, truncated, info = env.step(0)

    assert terminated and info["died"] is True
    assert reward == pytest.approx(-5.0)
    env.close()


def test_damage_is_penalised(tmp_path) -> None:
    env = make_env(tmp_path)
    env.pyboy.memory[HP] = 6
    env.pyboy.memory[ROOM] = 0

    env.reset(options={"stage": "spawn"})
    env.pyboy.memory[HP] = 4
    obs, reward, terminated, truncated, info = env.step(0)

    assert not terminated
    assert reward == pytest.approx(-0.5)
    assert info["damaged"] is True
    assert info["hp"] == 4
    env.close()


def test_truncates_at_max_steps(tmp_path) -> None:
    env = make_env(tmp_path, max_steps_per_episode=2)
    env.pyboy.memory[HP] = 6
    env.pyboy.memory[ROOM] = 0
    env.reset(options={"stage": "spawn"})

    _, _, terminated, truncated, _ = env.step(0)
    assert not terminated and not truncated

    _, _, terminated, truncated, _ = env.step(0)
    assert truncated and not terminated
    env.close()


def test_buttons_are_released_after_each_tick(tmp_path) -> None:
    env = make_env(tmp_path)
    env.pyboy.memory[HP] = 6
    env.pyboy.memory[ROOM] = 0
    env.reset(options={"stage": "spawn"})

    env.step(4)  # right + a
    assert env.pyboy.held == []
    env.close()


def test_boss_goal_rejects_zero_boss_hp_at_start(tmp_path) -> None:
    env = make_env(tmp_path)
    env.pyboy.memory[HP] = 6
    env.pyboy.memory[BOSS_HP] = 0
    env.pyboy.memory[ROOM] = 4

    with pytest.raises(ValueError, match="boss_hp"):
        env.reset(options={"stage": "arena"})
    env.close()


def test_reach_goal_rejects_start_inside_target_room(tmp_path) -> None:
    env = make_env(tmp_path)
    env.pyboy.memory[HP] = 6
    env.pyboy.memory[ROOM] = 2  # ya está en la sala destino de spawn

    with pytest.raises(ValueError, match="ya está en el destino"):
        env.reset(options={"stage": "spawn"})
    env.close()


def test_explicit_goal_string_is_accepted(tmp_path) -> None:
    env = make_env(tmp_path)
    env.pyboy.memory[HP] = 6
    env.pyboy.memory[ROOM] = 0

    _, info = env.reset(options={"stage": "spawn", "goal": "door"})
    assert info["goal"] == "llegar a Interior del árbol"

    env.pyboy.memory[ROOM] = 3
    _, reward, terminated, _, _ = env.step(0)
    assert terminated and reward == pytest.approx(10.0)
    env.close()


def test_full_level_does_not_win_on_mid_boss(tmp_path) -> None:
    """Poppy Bros. Sr. (inicio de la sala 2) usa la misma dirección que el jefe."""
    env = make_env(tmp_path)
    env.pyboy.memory[HP] = 6
    env.pyboy.memory[ROOM] = 0
    env.reset(options={"stage": "spawn", "goal": "boss"})

    # Mini-jefe al inicio de la sala 2 (boss_hp=3 en el juego real), luego derrotado.
    env.pyboy.memory[ROOM] = 2
    env.pyboy.memory[BOSS_HP] = 3
    env.step(0)
    assert env._boss_engaged is False

    env.pyboy.memory[BOSS_HP] = 0
    _, reward, terminated, _, info = env.step(0)
    assert not terminated
    assert info["won"] is False
    assert reward == pytest.approx(0.0)
    env.close()


def test_losing_a_life_ends_episode_even_with_hp(tmp_path) -> None:
    """Caer a un pozo descuenta una vida sin poner hp a 0."""
    env = make_env(tmp_path)
    env.pyboy.memory[HP] = 6
    env.pyboy.memory[ROOM] = 0
    env.pyboy.memory[LIVES] = 4
    env.reset(options={"stage": "spawn"})

    env.pyboy.memory[LIVES] = 3
    _, reward, terminated, _, info = env.step(0)
    assert terminated and info["died"] is True
    assert reward == pytest.approx(-5.0)
    env.close()


def test_extra_life_does_not_mask_a_later_death(tmp_path) -> None:
    env = make_env(tmp_path)
    env.pyboy.memory[HP] = 6
    env.pyboy.memory[ROOM] = 0
    env.pyboy.memory[LIVES] = 4
    env.reset(options={"stage": "spawn"})

    env.pyboy.memory[LIVES] = 5  # 1-up
    _, _, terminated, _, _ = env.step(0)
    assert not terminated

    env.pyboy.memory[LIVES] = 4  # pierde la vida ganada
    _, _, terminated, _, info = env.step(0)
    assert terminated and info["died"] is True
    env.close()


def test_reset_noops_are_seeded_and_vary(tmp_path) -> None:
    env = make_env(tmp_path, reset_noop_max=30)
    env.pyboy.memory[HP] = 6
    env.pyboy.memory[ROOM] = 0

    def noops(seed):
        before = env.pyboy.frames
        env.reset(seed=seed, options={"stage": "spawn"})
        return env.pyboy.frames - before

    counts = [noops(s) for s in range(20)]
    assert all(0 <= c <= 30 for c in counts)
    assert len(set(counts)) > 1, "los resets deben variar entre semillas"
    assert noops(7) == noops(7), "misma semilla -> mismos no-ops"
    # Los no-ops no cuentan en el presupuesto del episodio.
    assert env.episode_frames == 0
    env.close()


def test_spawn_goal_requires_defeating_the_mini_boss(tmp_path) -> None:
    env = make_env(tmp_path)
    env.pyboy.memory[HP] = 6
    env.pyboy.memory[ROOM] = 0
    _, info = env.reset(options={"stage": "spawn"})
    assert info["goal"] == "llegar a Sección media y derrotar al mini-jefe"

    # Entra a la sala 2: el mini-jefe aún no aparece -> no gana.
    env.pyboy.memory[ROOM] = 2
    _, _, terminated, _, info = env.step(0)
    assert not terminated and info["won"] is False

    # Aparece con vida y luego cae a 0 -> gana.
    env.pyboy.memory[BOSS_HP] = 3
    _, _, terminated, _, _ = env.step(0)
    assert not terminated
    env.pyboy.memory[BOSS_HP] = 0
    _, reward, terminated, _, info = env.step(0)
    assert terminated and info["won"] is True
    assert reward == pytest.approx(10.0)
    env.close()


# --------------------------------------------------------------------------- #
# Corrección A + C (2026-12-13): sub-etapas de la arena y timeout penalizado
# --------------------------------------------------------------------------- #

def _make_env_with_substates(tmp_path, **overrides) -> KirbyEnv:
    for name in ("phase0_whispy_hp4.state", "phase0_whispy_hp2.state"):
        (tmp_path / name).write_bytes(b"x")
    return make_env(tmp_path, **overrides)


def test_arena_stage_goal_is_lowering_boss_to_four(tmp_path) -> None:
    env = _make_env_with_substates(tmp_path)
    env.pyboy.memory[HP] = 6
    env.pyboy.memory[BOSS_HP] = 6
    env.pyboy.memory[ROOM] = 4
    env.reset(options={"stage": "arena"})

    env.pyboy.memory[BOSS_HP] = 5
    _, _, terminated, _, info = env.step(0)
    assert not terminated and info["won"] is False

    env.pyboy.memory[BOSS_HP] = 4
    _, reward, terminated, _, info = env.step(0)
    assert terminated and info["won"] is True
    assert reward == pytest.approx(10.0)
    env.close()


def test_arena_with_explicit_boss_goal_requires_full_defeat(tmp_path) -> None:
    """La evaluación y la consolidación usan la meta 'boss': derrotarlo del todo."""
    env = _make_env_with_substates(tmp_path)
    env.pyboy.memory[HP] = 6
    env.pyboy.memory[BOSS_HP] = 6
    env.pyboy.memory[ROOM] = 4
    env.reset(options={"stage": "arena", "goal": "boss"})

    env.pyboy.memory[BOSS_HP] = 2
    _, _, terminated, _, info = env.step(0)
    assert not terminated and info["won"] is False

    env.pyboy.memory[BOSS_HP] = 0
    _, _, terminated, _, info = env.step(0)
    assert terminated and info["won"] is True
    env.close()


def test_substage_rejects_boss_already_below_its_goal(tmp_path) -> None:
    env = _make_env_with_substates(tmp_path)
    env.pyboy.memory[HP] = 6
    env.pyboy.memory[ROOM] = 4
    env.pyboy.memory[BOSS_HP] = 2  # arena_hp4 debe empezar con el jefe por encima de 2

    with pytest.raises(ValueError, match="boss_hp"):
        env.reset(options={"stage": "arena_hp4"})
    env.close()


def test_hp2_substage_wins_on_defeat(tmp_path) -> None:
    env = _make_env_with_substates(tmp_path)
    env.pyboy.memory[HP] = 6
    env.pyboy.memory[ROOM] = 4
    env.pyboy.memory[BOSS_HP] = 2
    env.reset(options={"stage": "arena_hp2"})

    env.pyboy.memory[BOSS_HP] = 1
    _, _, terminated, _, _ = env.step(0)
    assert not terminated
    env.pyboy.memory[BOSS_HP] = 0
    _, _, terminated, _, info = env.step(0)
    assert terminated and info["won"] is True
    env.close()


def test_timeout_is_penalised_like_death(tmp_path) -> None:
    env = make_env(
        tmp_path,
        max_steps_per_episode=1,
        reward={"win": 10.0, "death": -5.0, "damage": -0.5, "timeout": -5.0},
    )
    env.pyboy.memory[HP] = 6
    env.pyboy.memory[ROOM] = 0
    env.reset(options={"stage": "spawn"})

    _, reward, terminated, truncated, _ = env.step(0)
    assert truncated and not terminated
    assert reward == pytest.approx(-5.0)
    env.close()


def test_base_config_penalises_timeout_like_death() -> None:
    from src.utils import load_config

    reward = load_config("configs/base.yaml")["env"]["reward"]
    assert reward["timeout"] == reward["death"] == -5.0


def test_boss_hit_reward_is_off_by_default_and_counts_hits(tmp_path) -> None:
    env = _make_env_with_substates(tmp_path)
    env.pyboy.memory[HP] = 6
    env.pyboy.memory[BOSS_HP] = 6
    env.pyboy.memory[ROOM] = 4
    env.reset(options={"stage": "arena", "goal": "boss"})
    env.pyboy.memory[BOSS_HP] = 5
    _, reward, _, _, info = env.step(0)
    assert info["boss_hits"] == 1 and reward == pytest.approx(0.0)

    env = _make_env_with_substates(
        tmp_path, reward={"win": 10.0, "death": -5.0, "damage": -0.5, "boss_hit": 1.0}
    )
    env.pyboy.memory[HP] = 6
    env.pyboy.memory[BOSS_HP] = 6
    env.pyboy.memory[ROOM] = 4
    env.reset(options={"stage": "arena", "goal": "boss"})
    env.pyboy.memory[BOSS_HP] = 4
    _, reward, _, _, _ = env.step(0)
    assert reward == pytest.approx(2.0)


def test_new_cell_reward_counts_each_scroll_position_once(tmp_path) -> None:
    env = make_env(
        tmp_path, reward={"win": 10.0, "death": -5.0, "damage": -0.5, "new_cell": 0.1}
    )
    env.pyboy.memory[HP] = 6
    env.pyboy.memory[ROOM] = 0
    env.reset(options={"stage": "spawn"})
    _, reward, _, _, _ = env.step(0)          # misma posición que al inicio
    assert reward == pytest.approx(0.0)
    env.pyboy.memory[0xD051] = 5              # scroll X nuevo
    _, reward, _, _, _ = env.step(0)
    assert reward == pytest.approx(0.1)
    _, reward, _, _, _ = env.step(0)          # ya visitada
    assert reward == pytest.approx(0.0)


# --------------------------------------------------------------------------- #
# Etapas cortas (puntos de control y combate contra Poppy Bros. Sr.)
# --------------------------------------------------------------------------- #

def _make_env_fine(tmp_path, **overrides) -> KirbyEnv:
    from src.curriculum.stages import FINE_ORDER, get_stage

    for stage_id in FINE_ORDER:
        (tmp_path / get_stage(stage_id).save_file).write_bytes(b"x")
    return make_env(tmp_path, **overrides)


def test_x_checkpoint_wins_only_after_passing_it(tmp_path) -> None:
    env = _make_env_fine(tmp_path)
    env.pyboy.memory[HP] = 6
    env.pyboy.memory[ROOM] = 0
    env.pyboy.memory[POS_X] = 1
    env.reset(options={"stage": "spawn_s"})  # meta: sala 0, X >= 33

    env.pyboy.memory[POS_X] = 32
    _, _, terminated, _, info = env.step(0)
    assert not terminated and info["won"] is False
    env.pyboy.memory[POS_X] = 33
    _, _, terminated, _, info = env.step(0)
    assert terminated and info["won"] is True
    env.close()


def test_y_checkpoint_counts_climbing(tmp_path) -> None:
    env = _make_env_fine(tmp_path)
    env.pyboy.memory[HP] = 6
    env.pyboy.memory[ROOM] = 3
    env.pyboy.memory[POS_Y] = 33
    env.reset(options={"stage": "door_s"})  # meta: sala 3, Y <= 22

    env.pyboy.memory[POS_Y] = 23
    _, _, terminated, _, _ = env.step(0)
    assert not terminated
    env.pyboy.memory[POS_Y] = 22
    _, _, terminated, _, info = env.step(0)
    assert terminated and info["won"] is True
    env.close()


def test_checkpoint_rejects_start_already_past_it(tmp_path) -> None:
    env = _make_env_fine(tmp_path)
    env.pyboy.memory[HP] = 6
    env.pyboy.memory[ROOM] = 0
    env.pyboy.memory[POS_X] = 40
    with pytest.raises(ValueError, match="ya está en el destino"):
        env.reset(options={"stage": "spawn_s"})
    env.close()


def test_poppy_boss_goal_is_armed_in_room_2(tmp_path) -> None:
    env = _make_env_fine(tmp_path)
    env.pyboy.memory[HP] = 6
    env.pyboy.memory[ROOM] = 2
    env.pyboy.memory[BOSS_HP] = 3
    _, info = env.reset(options={"stage": "poppy"})  # meta: Poppy a 2
    assert "Poppy" in info["goal"]

    env.pyboy.memory[BOSS_HP] = 2
    _, _, terminated, _, info = env.step(0)
    assert terminated and info["won"] is True
    env.close()


def test_poppy_hit_does_not_win_whispy_goal(tmp_path) -> None:
    # En un episodio del nivel completo, derrotar a Poppy no es ganar.
    env = _make_env_fine(tmp_path)
    env.pyboy.memory[HP] = 6
    env.pyboy.memory[ROOM] = 2
    env.pyboy.memory[BOSS_HP] = 3
    env.reset(options={"stage": "poppy", "goal": "boss"})
    env.pyboy.memory[BOSS_HP] = 0
    _, _, terminated, _, info = env.step(0)
    assert not info["won"]
    env.close()


def test_stage_max_steps_caps_only_local_goal_episodes(tmp_path) -> None:
    env = _make_env_fine(tmp_path, max_steps_per_episode=10, stage_max_steps=2)
    env.pyboy.memory[HP] = 6
    env.pyboy.memory[ROOM] = 0
    env.pyboy.memory[POS_X] = 1
    env.reset(options={"stage": "spawn_s"})
    env.step(0)
    _, _, _, truncated, _ = env.step(0)
    assert truncated  # etapa corta: tope de 2 pasos

    env.reset(options={"stage": "spawn", "goal": "boss"})
    env.step(0)
    _, _, _, truncated, _ = env.step(0)
    assert not truncated  # nivel completo: tope general
    env.close()


def test_step_cost_is_added_every_step() -> None:
    from src.env.rewards import RewardConfig, compute_reward

    cfg = RewardConfig(step=-0.01)
    assert compute_reward(cfg) == pytest.approx(-0.01)
    assert compute_reward(cfg, won=True) == pytest.approx(9.99)
