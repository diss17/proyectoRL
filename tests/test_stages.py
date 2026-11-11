"""Tests del registro de etapas y sus metas."""

from __future__ import annotations

import pytest

from src.curriculum.stages import (
    BOSS_GOAL,
    LEVEL_ORDER,
    STAGES,
    build_sequence,
    describe_sequence,
    get_stage,
    validate_saves,
)


def test_level_order_is_spawn_to_boss() -> None:
    assert LEVEL_ORDER == ("spawn", "mid", "door", "arena")


def test_reverse_is_the_mirror_of_forward() -> None:
    forward = build_sequence("forward")
    reverse = build_sequence("reverse")
    assert reverse == list(reversed(forward))
    assert reverse[0] == "arena"
    assert reverse[-1] == "spawn"


def test_goal_chain_advances_toward_the_boss() -> None:
    assert get_stage("spawn").goal.kind == "reach"
    assert get_stage("spawn").goal.target == "mid"
    assert get_stage("mid").goal.target == "door"
    assert get_stage("door").goal.target == "arena"
    assert get_stage("arena").goal == BOSS_GOAL


def test_each_stage_has_a_save_file() -> None:
    for stage in STAGES.values():
        assert stage.save_file.endswith(".state")
    assert get_stage("arena").save_file == "phase0_whispy.state"
    assert get_stage("spawn").save_file == "phase3_spawn.state"


def test_unknown_stage_raises() -> None:
    with pytest.raises(KeyError):
        get_stage("castle")


def test_duplicate_sequence_raises() -> None:
    with pytest.raises(ValueError):
        build_sequence(sequence=["spawn", "spawn"])


def test_unknown_order_raises() -> None:
    with pytest.raises(ValueError):
        build_sequence(order="backwards")


def test_validate_saves_reports_missing_files(tmp_path) -> None:
    missing = validate_saves(["spawn", "arena"], tmp_path)
    assert len(missing) == 2

    (tmp_path / "phase3_spawn.state").write_bytes(b"x")
    missing = validate_saves(["spawn", "arena"], tmp_path)
    assert len(missing) == 1
    assert missing[0].endswith("phase0_whispy.state")


def test_describe_sequence_mentions_goals() -> None:
    text = describe_sequence(build_sequence("reverse"))
    assert "Arena de Whispy" in text
    assert "derrotar al jefe" in text


def test_boss_ladder_stages_are_arena_fights_outside_level_order() -> None:
    from src.curriculum.stages import BOSS_LADDER

    for k in BOSS_LADDER:
        stage = get_stage(f"arena_hp{k}")
        assert stage.goal == BOSS_GOAL
        assert stage.room_id == get_stage("arena").room_id
        assert stage.save_file == f"phase0_whispy_hp{k}.state"
        assert stage.id not in LEVEL_ORDER
    # Una secuencia explícita puede usarlos (p. ej. experimento arena_only).
    assert build_sequence(sequence=["arena_hp1", "arena_hp2", "arena"])[0] == "arena_hp1"


def test_arena_ladder_is_the_same_block_in_both_orders() -> None:
    forward = build_sequence("forward", arena_ladder=[3, 1])
    reverse = build_sequence("reverse", arena_ladder=[1, 3])
    block = ["arena_hp1", "arena_hp3", "arena"]

    assert forward == ["spawn", "mid", "door", *block]
    assert reverse == [*block, "door", "mid", "spawn"]
    # Misma descomposición: solo cambia el orden de los bloques.
    assert sorted(forward) == sorted(reverse)


def test_arena_ladder_validation() -> None:
    with pytest.raises(ValueError):
        build_sequence("reverse", arena_ladder=[6])
    with pytest.raises(ValueError):
        build_sequence("reverse", arena_ladder=[1, 1])
    with pytest.raises(ValueError):
        build_sequence(sequence=["arena"], arena_ladder=[1])
    assert build_sequence("reverse", arena_ladder=[]) == build_sequence("reverse")
