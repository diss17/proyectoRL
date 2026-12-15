# Currículo forward vs. reverse en Kirby's Dream Land

Proyecto semestral de Aprendizaje por Refuerzo: Tomás Cárdenas, Daniel Soto y Franco Ponce.

Este proyecto compara tres formas de entrenar un agente **DDQN** para superar
Green Greens, el primer nivel de *Kirby's Dream Land* (Game Boy, 1992),
emulado con **PyBoy**:

| Grupo | Cómo entrena |
|---|---|
| `control` | Siempre el nivel completo, sin currículo |
| `forward` | 16 etapas cortas, desde el inicio del nivel hacia el jefe, y luego consolidación en el nivel completo |
| `reverse` | Las mismas 16 etapas en orden inverso, del jefe hacia el inicio (Florensa et al., 2017), y luego consolidación |

La propuesta original (hipótesis, diseño inicial y planificación) está en
[`PROYECTO_RL.md`](PROYECTO_RL.md). Cada cambio posterior está registrado con
su motivo en [`docs/registro_preparacion.md`](docs/registro_preparacion.md).

---

## Resultados

Se hicieron dos experimentos, cada uno con 3 grupos × 3 semillas pareadas:

| | Experimento 1 (`configs/fine_*.yaml`) | Experimento 2 (`configs/prog_*.yaml`) |
|---|---|---|
| Frames por corrida | 2M (1,6M currículo + 0,4M consolidación) | 6M (4,8M currículo + 1,2M consolidación) |
| Tope por etapa | 100k frames | 300k frames |
| Recompensa de progreso | no | sí (`level_progress: 0.1`) |
| Nivel completo | 0 % en las 9 corridas | 0 % en las 9 corridas |
| Mejor etapa (promedio de 3 semillas) | Poppy, último golpe: 51 % (forward) | Mid 2/3: 91 % (reverse) |

- En el experimento 1 se aprendieron los combates, pero no la caminata (0–5 %).
- La recompensa de progreso del experimento 2 hizo que la caminata se pudiera aprender.
- Ganar el nivel completo exige encadenar las 16 etapas en un mismo episodio, y ese es el nuevo cuello de botella.
- Las tablas por etapa y semilla están en las secciones 11 y 12 del registro.

---

## Diseño

- **Agente:** Double DQN con la red de Nature-DQN (3 convoluciones + 512), γ = 0,997, lr = 1e-4, replay de 20k, red objetivo cada 1 000 updates y pérdida Huber ([`src/agents/ddqn.py`](src/agents/ddqn.py)).
- **Observación:** 4 cuadros de 84×84 en grises. Hay 11 acciones, frame skip de 4 y entre 0 y 30 no-ops al azar en cada reset ([`src/env/`](src/env/)).
- **Recompensa:** +10 por ganar, −5 por morir, −5 por timeout, −0,5 por daño, +1 por golpe al jefe y +0,1 por posición nueva. En el experimento 2 se suma además 0,1 × (Φ′ − Φ), donde Φ es el avance en el nivel (shaping basado en potencial, Ng et al., 1999; `level_potential` en [`src/env/rewards.py`](src/env/rewards.py)).
- **Etapas:** spawn ×3, Poppy Bros. Sr. ×3 (un golpe por etapa), mid ×3, árbol ×3 y Whispy Woods ×4. Cada etapa empieza en un save state de `saves/` ([`src/curriculum/stages.py`](src/curriculum/stages.py)).
- **Scheduler:** se avanza de etapa con 50 % de victorias en los últimos 50 episodios con ε ≤ 0,1, o al agotar el tope de frames de la etapa. El 20 % de los episodios repasa etapas anteriores ([`src/curriculum/scheduler.py`](src/curriculum/scheduler.py)).
- **Control de la comparación:** dentro de cada experimento, los tres grupos comparten agente, entorno, recompensa, presupuesto y semillas. Los tests lo verifican.

---

## Instalación

Requiere Python 3.10 o superior y una ROM legal de *Kirby's Dream Land* en
`roms/kirby.gb`. La ROM no se versiona.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1      # Linux: source .venv/bin/activate
pip install -r requirements.txt
pytest tests/ -q                  # 112 tests, no requieren la ROM
python tools/verify_saves.py      # verifica los save states (requiere la ROM)
```

Para entrenar en un servidor Linux por SSH, sigue [`docs/servidor.md`](docs/servidor.md).

## Reproducir los experimentos

```bash
# Una corrida
python -m src.train --config configs/prog_reverse.yaml --seed 0

# Experimento completo en un servidor (9 corridas en tmux)
bash scripts/launch_runs.sh                                                  # experimento 2
bash scripts/launch_runs.sh --groups "fine_control fine_forward fine_reverse" # experimento 1
bash scripts/status.sh

# Evaluar un checkpoint en el nivel completo (ε = 0)
python -m src.evaluate --checkpoint results/prog_reverse_s0/checkpoints/last.pt --episodes 50

# Tabla comparativa de los grupos
python -m src.compare --results results --out results/comparison.md
```

---

## Estructura

```
proyectoRL/
├── PROYECTO_RL.md              # propuesta original
├── configs/
│   ├── base.yaml               # valores comunes a todo
│   ├── fine_*.yaml             # experimento 1
│   ├── prog_*.yaml             # experimento 2
│   └── archivo/                # configs de pruebas previas y del diseño de 4 etapas
├── saves/                      # save states de las 16 etapas
├── roms/                       # ROM (no versionada)
├── src/
│   ├── env/                    # entorno Gymnasium, RAM, recompensa, preprocesado
│   ├── agents/                 # DDQN y replay buffer
│   ├── curriculum/             # etapas y scheduler
│   ├── train.py                # bucle de entrenamiento
│   ├── evaluate.py             # evaluación greedy
│   ├── metrics.py, compare.py  # métricas y tabla comparativa
│   └── utils.py
├── tools/                      # generación y verificación de save states, estado de corridas, gráficos
├── scripts/                    # instalación, lanzamiento y empaquetado en el servidor
├── tests/
└── docs/
    ├── registro_preparacion.md # decisiones y resultados, en orden
    ├── servidor.md             # guía para entrenar por SSH
    ├── experimento_arena_only.md
    └── archivo/                # material de presentaciones anteriores
```

---

## Referencias

- Florensa, C. et al. (2017). *Reverse Curriculum Generation for Reinforcement Learning*. CoRL.
- Narvekar, S. et al. (2020). *Curriculum Learning for Reinforcement Learning Domains*. JMLR.
- Ng, A., Harada, D. y Russell, S. (1999). *Policy invariance under reward transformations*. ICML.
- van Hasselt, H. et al. (2016). *Deep Reinforcement Learning with Double Q-learning*. AAAI.
- ModusMorris. *Kirbys_Dreamland_RL* (línea base).
- PyBoy: https://github.com/Baekalfen/PyBoy
