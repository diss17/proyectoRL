# Experimento de validación: escalera en la arena (tercer avance)

> Config: [`configs/arena_ladder.yaml`](../configs/arena_ladder.yaml) ·
> Resultados: `results/arena_ladder_s0/` (no versionado; la corrida 1 está en
> `results/arena_ladder_s0_intento1/`)
>
> **No forma parte del experimento principal.** Valida, antes de las 9 corridas,
> que DDQN puede aprender a ganarle a Whispy Woods con las correcciones del
> segundo avance (`docs/experimento_arena_only.md`).

## 1. Corrección A: escalera de save states

`tools/capture_boss_ladder.py` genera estados de la misma arena con Whispy a
5, 4, 3, 2 y 1 de vida, jugando de verdad (rollouts aleatorios desde la arena,
sin escribir la RAM). Victorias de una política aleatoria (60 episodios):

| Jefe | 1 | 2 | 3 | 4 | 5 | 6 (arena) |
|---|---|---|---|---|---|---|
| Victorias | 22 % | 5 % | 2 % | 0 % | 0 % | 0 % |

En el experimento principal, `arena` se reemplaza en **ambos** currículos por el
bloque `arena_hp1 → arena_hp3 → arena` (`curriculum.arena_ladder: [1, 3]`), con
el mismo orden interno. Para que el currículo de 6 etapas quepa en 1.5M frames
con el filtro `ε ≤ 0.10`, `epsilon_decay_frames` bajó de 500k a 150k.

## 2. Corrida 1 (interrumpida): la escalera da victorias, DDQN aprende a esconderse

Recompensa del segundo avance (timeout = 0, no terminal). La corrida se detuvo a
los ~304k de 500k frames por falta de memoria en la máquina (no por un error del
código); las 190 partidas fueron en `arena_hp1`.

| Frames | Episodios | Victorias | Retorno medio | Duración media | ε medio |
|---|---|---|---|---|---|
| 0–75k | 87 | 31 (36 %) | −1.2 | 214 | 0.76 |
| 75k–150k | 59 | 10 (17 %) | −4.1 | 316 | 0.34 |
| 150k–225k | 20 | 2 (10 %) | −4.3 | 892 | 0.05 |
| 225k–304k | 24 | 2 (8 %) | −4.0 | 870 | 0.05 |

- **La escalera funciona:** con exploración alta el agente gana (sin escalera,
  `arena_only` nunca ganó).
- **Lo que aprende DDQN empeora:** al bajar ε gana menos que una política
  aleatoria (8 % vs 22 %) y los episodios se alargan hacia el timeout. Es el
  mismo óptimo local de `arena_only`: esconderse vale 0, intentar y morir −5.

## 3. Por qué no basta con penalizar el timeout

Valores descontados con γ = 0.997 desde el inicio de `arena_hp1` (duraciones
medianas de la corrida 1):

| Resultado | Valor |
|---|---|
| Timeout −5 a los 1500 pasos | −0.06 |
| Morir (297 pasos) | −2.05 |
| Ganar (116 pasos) | +7.06 |

Una penalización al final de un episodio largo se diluye: para pesar como morir,
el timeout tendría que llegar a los ~300 pasos, y el 10 % de las victorias desde
`arena_hp1` tarda más de 345 (máximo 995).

## 4. Cambios en la recompensa (los tres grupos)

| Parámetro | Antes | Ahora |
|---|---|---|
| `env.timeout_terminal` | — (timeout = truncado) | `true` |
| `reward.timeout` | 0 | −5 (= morir) |
| `reward.step` | — | −0.01 por paso |

Con el costo por paso (aprox.): esconderse 1500 pasos ≈ −3.4, morir a los ~300 ≈
−4.0, ganar a los ~120 ≈ +6.1. Morir sigue siendo peor que esconderse, así que no
hay incentivo a suicidarse (tampoco en etapas de navegación: el costo acumulado
de 4000 pasos es ≈ −3.3 > −5).

**Validez:** el costo por paso es shaping leve, independiente del estado, e
idéntico en los tres grupos (`test_experiment_groups_share_agent_and_reward`).
Matiza el "sin shaping" original y se declara en el informe.

## 5. Pendiente

Repetir la corrida con la recompensa nueva (500k frames, ~1 h en CPU) y
comprobar que la tasa de victorias en `arena_hp1` sube al bajar ε y que el
currículo avanza a `arena_hp3`.
