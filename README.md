# Forward vs. Reverse Curriculum — Kirby's Dream Land

Comparación experimental entre **curriculum learning directo (forward)** y
**reverse curriculum generation** sobre DDQN en Kirby's Dream Land (Game Boy,
1992), emulado con **PyBoy**. La tarea objetivo es superar Green Greens completo
y derrotar a Whispy Woods.

> Contexto, hipótesis, diseño experimental y planificación: [`PROYECTO_RL.md`](PROYECTO_RL.md)

---

## Estado del repositorio

| Componente | Estado |
|---|---|
| Diseño experimental (3 grupos × 5 semillas, 4M frames) | ✅ |
| Etapas por ID + secuencias forward/reverse | ✅ |
| Scheduler por secuencia (85 %, ventana 50, ε ≤ 0.1) | ✅ |
| Muestreo mixto anti-olvido (20 %) | ✅ |
| Fases de currículo + consolidación | ✅ |
| Métricas P1 (sample efficiency) y P2 (convergencia) | ✅ |
| Tabla comparativa (`src/compare.py`) | ✅ |
| Wrapper Gymnasium con metas por etapa | 🟡 requiere ROM |
| Mapa de RAM (`room_ids`, HP, coords) | ✅ verificado |
| Save states de las 4 etapas + 2 sub-etapas de la arena | ✅ verificados |
| Corrección de la arena (A + C: sub-etapas y timeout = −5) | ✅ implementada |
| Scripts para entrenar en servidor (SSH, tmux, reanudación) | ✅ ver [`docs/servidor.md`](docs/servidor.md) |
| Las 15 corridas del experimento principal | ⏳ pendientes |

Cambios y decisiones previos al entrenamiento: [`docs/registro_preparacion.md`](docs/registro_preparacion.md).

### Experimentos preliminares

| Experimento | Resultado | Documento |
|---|---|---|
| Solo arena, 250k frames, semilla 0 | 0 % de victorias; la política aprende a esconderse. ~160 fps en CPU | [`docs/experimento_arena_only.md`](docs/experimento_arena_only.md) |
| Validación A + C en la arena | ver §5 del registro | [`docs/registro_preparacion.md`](docs/registro_preparacion.md) |

---

## Instalación

**Servidor Linux (para las corridas largas):** sigue [`docs/servidor.md`](docs/servidor.md)
(`bash scripts/setup_server.sh` y luego `bash scripts/smoke_test.sh`).

**Windows (desarrollo local):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Además:

1. ROM legal de *Kirby's Dream Land* en `roms/kirby.gb`.
2. Los seis save states en `saves/` (ya versionados; ver [`saves/README.md`](saves/README.md)).
   Generación asistida: `python tools/capture_saves.py` (etapas del nivel) y
   `python tools/make_arena_substates.py --seed 2` (sub-etapas de la arena).

---

## Los tres grupos

| Grupo | Secuencia | Presupuesto |
|---|---|---|
| `control` | nivel completo desde `spawn` | 4M frames |
| `forward` | spawn → mid → door → arena → arena_hp4 → arena_hp2 + consolidación | 3M + 1M |
| `reverse` | arena_hp2 → arena_hp4 → arena → door → mid → spawn + consolidación | 3M + 1M |

`arena`, `arena_hp4` y `arena_hp2` son tramos de la pelea contra Whispy Woods
(empieza con 6, 4 y 2 de vida; la meta de cada uno es llegar al inicio del
siguiente). Recompensa: +10 meta, −5 muerte, −5 timeout, −0.5 daño.

Las tres configs comparten agente, recompensa y presupuesto; un test verifica que
`forward.yaml` y `reverse.yaml` solo difieren en el orden.

---

## Inicio rápido

```powershell
# Verificar todo sin ROM ni emulador (91 tests)
pytest tests/ -v

# Entrenar
python -m src.train --config configs/control.yaml --seed 0
python -m src.train --config configs/forward.yaml --seed 0
python -m src.train --config configs/reverse.yaml --seed 0

# Humo con presupuesto reducido
python -m src.train --config configs/reverse.yaml --seed 0 --total-frames 200000

# Evaluar un checkpoint (100 episodios, ε = 0)
python -m src.evaluate --checkpoint results/reverse_s0/checkpoints/last.pt --episodes 100

# Comparar los grupos
python -m src.compare --results results --out results/comparison.md
```

---

## Métricas

- **P1 — Sample efficiency:** primer frame con ≥ 80 % de éxito full-level,
  confirmado en la evaluación siguiente.
- **P2 — Convergencia:** primer frame desde el que la curva suavizada (3 evals) se
  mantiene ≥ 90 % de `S_final`; solo si `S_final ≥ 80 %`.
- **Secundarias:** éxito final (100 eps), AUC de la curva, retención simétrica.

Las corridas que no alcanzan el criterio se reportan como censuradas (`> 4M`),
no se excluyen.

---

## Estructura

```
proyectoRL/
├── PROYECTO_RL.md
├── configs/
│   ├── base.yaml
│   ├── control.yaml
│   ├── forward.yaml
│   ├── reverse.yaml
│   └── ablations/
├── saves/                  # 4 save states
├── roms/                   # ROM (no versionada)
├── src/
│   ├── curriculum/         # stages + scheduler
│   ├── env/                # wrapper, RAM, recompensa, preprocesado
│   ├── agents/             # DDQN + replay buffer
│   ├── train.py
│   ├── evaluate.py
│   ├── metrics.py
│   └── compare.py
├── tests/
└── results/
```

---

## Notas de implementación

- Las direcciones de RAM en `src/env/ram.py` y los `room_ids` en `configs/base.yaml`
  están **verificadas** sobre la ROM USA/Europe y los cuatro save states
  (`python tools/verify_saves.py`).
- El entorno **falla rápido** si la meta no es verificable, para que el agente no
  "gane" por una dirección incorrecta.
- En episodios full-level (`spawn -> jefe`), la meta `boss` solo se cumple
  después de haber visto al jefe con vida: `boss_hp = 0` al inicio del nivel no
  cuenta como victoria.
- Recompensa esparsa: el currículo sustituye al reward shaping invasivo.
- Timeout penalizado igual que la muerte (−5) para que esconderse no sea óptimo;
  sigue guardándose como no terminal en el buffer.
- Las evaluaciones cortan un episodio tras 750 pasos sin progreso
  (`train.eval_stall_steps`) para que no cuesten tanto como el entrenamiento.
- `γ = 0.997` y buffer de 20k: decisiones tomadas para que la recompensa terminal
  sea visible y el buffer quepa en RAM.
- Los checkpoints guardan agente **y** estado del scheduler.

---

## Referencias

- Florensa, C. et al. (2017). *Reverse Curriculum Generation for Reinforcement Learning*. CoRL.
- Narvekar, S. et al. (2020). *Curriculum Learning for Reinforcement Learning Domains*. JMLR.
- ModusMorris. *Kirbys_Dreamland_RL*.
- PyBoy: https://github.com/Baekalfen/PyBoy
