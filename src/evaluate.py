"""Evaluación greedy del nivel completo y de etapas concretas."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from .agents.ddqn import DDQNAgent
from .env.kirby_env import KirbyEnv
from .utils import load_config, resolve_device, set_seed

SPAWN = "spawn"
BOSS_GOAL = "boss"
# Semilla base de los resets de evaluación: idéntica para todos los grupos y
# semillas de entrenamiento, así las evaluaciones son pareadas.
EVAL_SEED = 1_000_000


def evaluate_policy(
    agent: DDQNAgent,
    env: KirbyEnv,
    *,
    stage: str = SPAWN,
    goal: str | None = BOSS_GOAL,
    episodes: int = 10,
    max_steps: int | None = None,
    seed: int | None = None,
    stall_steps: int | None = None,
    epsilon: float = 0.0,
) -> dict[str, Any]:
    """Corre `episodes` episodios sin exploración y reporta victorias.

    Con `epsilon > 0` la política es ε-greedy (diagnóstico: una política
    greedy determinista puede quedar atascada en un bucle aunque haya
    aprendido algo; con un poco de azar se ve si sabe avanzar).

    Con `seed`, el episodio i usa `reset(seed=seed + i)`: los no-ops iniciales
    varían entre episodios pero son los mismos en cada evaluación y en cada
    grupo, lo que hace la comparación pareada.

    Con `stall_steps`, un episodio se corta (y cuenta como derrota) si pasan
    `stall_steps` pasos sin progreso: sin visitar una posición nueva
    (sala, scroll X, scroll Y) y sin bajar la vida del jefe. Una política greedy
    que se queda quieta o escondida no gana (para ganar hay que avanzar o dañar
    al jefe), así que cortarla antes prácticamente no cambia el win rate, pero
    evita que una evaluación cueste tanto como el entrenamiento.
    """
    wins = 0
    stalled = 0
    returns: list[float] = []
    lengths: list[int] = []

    for i in range(episodes):
        reset_seed = None if seed is None else int(seed) + i
        obs, reset_info = env.reset(seed=reset_seed, options={"stage": stage, "goal": goal})
        done = False
        ep_return = 0.0
        steps = 0
        info: dict[str, Any] = {}
        tracker = _ProgressTracker()
        tracker.update(reset_info)
        was_stalled = False

        while not done:
            action = agent.act(obs, epsilon=epsilon)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_return += reward
            steps += 1
            done = terminated or truncated
            if max_steps is not None and steps >= max_steps:
                done = True
            tracker.update(info)
            if stall_steps and not done and tracker.steps_without_progress >= stall_steps:
                done = was_stalled = True

        wins += int(bool(info.get("won", False)))
        stalled += int(was_stalled)
        returns.append(ep_return)
        lengths.append(steps)

    return {
        "stage": stage,
        "goal": goal or "",
        "episodes": episodes,
        "wins": wins,
        "win_rate": wins / episodes if episodes else float("nan"),
        "return_mean": float(np.mean(returns)) if returns else float("nan"),
        "return_std": float(np.std(returns)) if returns else float("nan"),
        "length_mean": float(np.mean(lengths)) if lengths else float("nan"),
        "stalled": stalled,
        "epsilon": epsilon,
    }


class _ProgressTracker:
    """Cuenta pasos sin progreso: posición nueva (sala, scroll X/Y) o daño al jefe."""

    def __init__(self) -> None:
        self._visited: set[tuple[Any, Any, Any]] = set()
        self._boss_min: dict[Any, int] = {}
        self.steps_without_progress = 0

    def update(self, info: dict[str, Any]) -> bool:
        room = info.get("room")
        progress = False
        cell = (room, info.get("pos_x"), info.get("pos_y"))
        if cell not in self._visited:
            self._visited.add(cell)
            progress = True
        boss_hp = info.get("boss_hp")
        if boss_hp is not None:
            prev = self._boss_min.get(room)
            if prev is None or boss_hp < prev:
                progress = progress or prev is not None
                self._boss_min[room] = boss_hp
        self.steps_without_progress = 0 if progress else self.steps_without_progress + 1
        return progress


def evaluate_full_level(
    agent: DDQNAgent, env: KirbyEnv, episodes: int = 100, seed: int | None = None
) -> dict[str, Any]:
    return evaluate_policy(
        agent, env, stage=SPAWN, goal=BOSS_GOAL, episodes=episodes, seed=seed
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evalúa un checkpoint con epsilon = 0")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--stage", default=SPAWN, help="ID de etapa (spawn|mid|door|arena)")
    parser.add_argument("--goal", default=BOSS_GOAL, help="'boss' o un ID de etapa")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=EVAL_SEED, help="semilla base de los resets")
    parser.add_argument(
        "--stall-steps",
        type=int,
        default=None,
        help="corta un episodio tras N pasos sin progreso (por defecto, el del config)",
    )
    parser.add_argument("--epsilon", type=float, default=0.0,
                        help="ε de la política evaluada (0 = greedy, la métrica oficial)")
    args = parser.parse_args()

    import torch

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = load_config(args.config) if args.config else payload["config"]
    set_seed(int(cfg.get("seed", 0)))

    device = resolve_device(args.device)
    env = KirbyEnv(cfg["env"])
    agent = DDQNAgent(
        env.observation_space.shape,
        env.action_space.n,
        cfg["agent"],
        device=device,
        seed=int(cfg.get("seed", 0)),
    )
    agent.load(args.checkpoint)

    results = evaluate_policy(
        agent,
        env,
        stage=args.stage,
        goal=args.goal,
        episodes=args.episodes,
        seed=args.seed,
        stall_steps=(
            args.stall_steps
            if args.stall_steps is not None
            else cfg.get("train", {}).get("eval_stall_steps")
        ),
        epsilon=args.epsilon,
    )
    env.close()

    print(json.dumps(results, indent=2, ensure_ascii=False))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
