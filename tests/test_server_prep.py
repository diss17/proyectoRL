"""Tests de lo agregado para entrenar en el servidor (sin ROM ni emulador).

- Reanudación automática (`--resume auto`) y salto de corridas terminadas.
- Limpieza de los CSV al reanudar (sin filas duplicadas).
- Corte de evaluaciones sin progreso.
- `run_info.json` con los metadatos de la corrida.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import src.train as train_module
from src.evaluate import evaluate_policy
from src.utils import truncate_csv
from tests.test_train_smoke import FakeAgent, FakeEnv, tiny_config  # noqa: F401


def _run_dir(cfg) -> Path:
    return Path(cfg["train"]["out_dir"]) / "smoke_s0"


def test_truncate_csv_drops_rows_after_frame(tmp_path):
    path = tmp_path / "log.csv"
    path.write_text("frame,x\n1,a\n5,b\n9,c\n", encoding="utf-8")
    assert truncate_csv(path, "frame", 5) == 1
    with path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["frame"] for r in rows] == ["1", "5"]
    assert truncate_csv(tmp_path / "missing.csv", "frame", 0) == 0


def test_run_info_is_written(tiny_config, monkeypatch):
    monkeypatch.setattr(train_module, "KirbyEnv", FakeEnv)
    monkeypatch.setattr(train_module, "DDQNAgent", FakeAgent)
    train_module.run(tiny_config)

    info = json.loads((_run_dir(tiny_config) / "run_info.json").read_text(encoding="utf-8"))
    assert isinstance(info, list) and len(info) == 1
    assert {"git_commit", "versions", "host", "rom_md5", "saves_md5"} <= set(info[0])


def test_resume_auto_skips_finished_run(tiny_config, monkeypatch, capsys):
    monkeypatch.setattr(train_module, "KirbyEnv", FakeEnv)
    monkeypatch.setattr(train_module, "DDQNAgent", FakeAgent)
    train_module.run(tiny_config)
    assert (_run_dir(tiny_config) / "final_eval.json").is_file()

    created: list[FakeAgent] = []

    def make_agent(*args, **kwargs):
        agent = FakeAgent(*args, **kwargs)
        created.append(agent)
        return agent

    monkeypatch.setattr(train_module, "DDQNAgent", make_agent)
    train_module.run(tiny_config, resume="auto")
    assert not created, "una corrida terminada no debe volver a entrenar"
    assert "nada que hacer" in capsys.readouterr().out


def test_resume_auto_without_checkpoint_starts_fresh(tiny_config, monkeypatch):
    monkeypatch.setattr(train_module, "KirbyEnv", FakeEnv)
    monkeypatch.setattr(train_module, "DDQNAgent", FakeAgent)
    train_module.run(tiny_config, resume="auto")
    assert (_run_dir(tiny_config) / "final_eval.json").is_file()


def test_resume_auto_continues_and_drops_duplicate_rows(tiny_config, monkeypatch):
    """Simula un corte: checkpoint en el frame 6 y logs que llegan más lejos."""
    run_dir = _run_dir(tiny_config)
    (run_dir / "checkpoints").mkdir(parents=True)
    (run_dir / "checkpoints" / "last.pt").write_text("fake", encoding="utf-8")
    (run_dir / "episodes.csv").write_text(
        "frame,episode,phase\n3,1,curriculum\n6,2,curriculum\n9,3,curriculum\n",
        encoding="utf-8",
    )

    loaded: list[Path] = []

    class ResumingAgent(FakeAgent):
        def load(self, path):
            loaded.append(Path(path))
            return {"total_frames": 6, "episode": 2, "loop": {}}

    monkeypatch.setattr(train_module, "KirbyEnv", FakeEnv)
    monkeypatch.setattr(train_module, "DDQNAgent", ResumingAgent)
    train_module.run(tiny_config, resume="auto")

    assert loaded == [run_dir / "checkpoints" / "last.pt"]
    with (run_dir / "episodes.csv").open(encoding="utf-8") as fh:
        frames = [int(r["frame"]) for r in csv.DictReader(fh)]
    assert frames[:2] == [3, 6]
    assert frames == sorted(frames), "quedaron filas duplicadas del tramo repetido"
    info = json.loads((run_dir / "run_info.json").read_text(encoding="utf-8"))
    assert info[-1]["start_frames"] == 6


def test_tagged_checkpoints_only_at_evals_and_phase_ends(tiny_config, monkeypatch):
    agents: list[FakeAgent] = []

    def make_agent(*args, **kwargs):
        agent = FakeAgent(*args, **kwargs)
        agents.append(agent)
        return agent

    monkeypatch.setattr(train_module, "KirbyEnv", FakeEnv)
    monkeypatch.setattr(train_module, "DDQNAgent", make_agent)
    train_module.run(tiny_config)

    tagged = {p.name for p in agents[0].saved if p.name.startswith("frame_")}
    with (_run_dir(tiny_config) / "evals.csv").open(encoding="utf-8") as fh:
        evals = [r for r in csv.DictReader(fh) if r["phase"] != "final"]
    # Una copia por evaluación periódica + una por fin de fase (pueden coincidir).
    assert len(evals) <= len(tagged) <= len(evals) + 2


# --------------------------------------------------------------------------- #
# Corte de evaluaciones sin progreso
# --------------------------------------------------------------------------- #

class StuckEnv:
    """La política no se mueve nunca: misma sala y scroll, jefe intacto."""

    def __init__(self, move_every: int | None = None, max_steps: int = 1000):
        self.action_space = SimpleNamespace(n=2)
        self.move_every = move_every
        self.max_steps = max_steps
        self.steps = 0

    def _info(self):
        x = self.steps // self.move_every if self.move_every else 0
        return {"room": 0, "pos_x": x, "pos_y": 0, "boss_hp": 0, "won": False}

    def reset(self, *, seed=None, options=None):
        self.steps = 0
        return np.zeros((4, 8, 8), np.uint8), self._info()

    def step(self, action):
        self.steps += 1
        return np.zeros((4, 8, 8), np.uint8), 0.0, False, self.steps >= self.max_steps, self._info()


class GreedyAgent:
    def act(self, obs, epsilon=0.0):
        return 0


def test_eval_cuts_stalled_episodes():
    env = StuckEnv()
    m = evaluate_policy(GreedyAgent(), env, episodes=2, stall_steps=50)
    assert m["stalled"] == 2
    assert m["length_mean"] == 50


def test_eval_does_not_cut_while_progressing():
    env = StuckEnv(move_every=10, max_steps=300)
    m = evaluate_policy(GreedyAgent(), env, episodes=1, stall_steps=50)
    assert m["stalled"] == 0
    assert m["length_mean"] == 300


def test_eval_without_stall_limit_runs_to_timeout():
    env = StuckEnv(max_steps=200)
    m = evaluate_policy(GreedyAgent(), env, episodes=1, stall_steps=None)
    assert m["stalled"] == 0
    assert m["length_mean"] == 200


def test_apply_overrides_parses_yaml_values():
    cfg = {"train": {"eval_episodes": 10}, "env": {}}
    train_module.apply_overrides(
        cfg, ["train.eval_episodes=2", "env.reward.timeout=-5", "train.eval_stage=arena"]
    )
    assert cfg["train"]["eval_episodes"] == 2
    assert cfg["env"]["reward"]["timeout"] == -5
    assert cfg["train"]["eval_stage"] == "arena"
