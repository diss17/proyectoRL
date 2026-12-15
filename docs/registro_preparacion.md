# Registro de cambios y decisiones: preparación del entrenamiento en servidor

> Inicio: 2026-12-13 · Rama: `claude/project-thread-ck608h` · Base: `main` @ `ee8ebae`
>
> Objetivo: dejar todo listo antes de lanzar las 9 corridas del experimento
> principal (control, forward, reverse × semillas 0, 1, 2) en un servidor remoto
> por SSH, que es la parte que más tiempo toma.
>
> Cómo usar lo nuevo: [`docs/servidor.md`](servidor.md).

---

## 1. Punto de partida

- Código completo y 73 tests pasando, pero ninguna de las 9 corridas lanzada.
- El experimento preliminar [`experimento_arena_only.md`](experimento_arena_only.md)
  (250k frames solo en la arena) dio **0 % de victorias**: la política aprendía a
  esconderse hasta el timeout, porque un timeout valía 0 y morir −5.
- Pendientes señalados en ese documento: acotar las evaluaciones, bajar
  `min_buffer_to_learn` a 5000 y elegir una corrección para la arena.
- No había scripts para Linux/SSH, ni reanudación automática, ni registro de
  versiones por corrida.
- Los 4 save states se verificaron de nuevo (`tools/verify_saves.py`): todos
  empiezan con hp = 6 y 5 vidas. La tabla de RAM del README de `saves/` estaba
  desactualizada (mostraba los valores de una captura antigua) y se corrigió.

---

## 2. Decisiones de diseño experimental

### D1. Corrección de la arena: A + C (decidido por Tomás, 2026-12-13)

Opciones evaluadas (de `experimento_arena_only.md` §6):

| Opción | Descripción | Resultado |
|---|---|---|
| **A** | Save states con Whispy a menos vida como etapas extra | **Elegida** |
| B | +1 por cada punto de vida que pierde el jefe | Descartada para el experimento principal (rompe la recompensa esparsa). Queda implementada como opción `reward.boss_hit`, por defecto 0 |
| **C** | Penalizar el timeout igual que la muerte (−5) | **Elegida** |
| D | Más presupuesto | Descartada |

**C** — `env.reward.timeout`: `0.0 → −5.0` en `configs/base.yaml` (idéntico en
los 3 grupos). Quita el incentivo a esconderse. El timeout sigue guardándose
como **no terminal** en el buffer (no corta el bootstrap); solo cambia la
recompensa del último paso.

**A** — La pelea contra Whispy (6 de vida) se divide en tres tramos, igual que
el nivel se divide en salas:

| ID | Save state | Whispy empieza con | Meta local |
|---|---|---|---|
| `arena` | `phase0_whispy.state` | 6 | bajarlo a 4 |
| `arena_hp4` | `phase0_whispy_hp4.state` | 4 | bajarlo a 2 |
| `arena_hp2` | `phase0_whispy_hp2.state` | 2 | derrotarlo |

```
forward = [spawn, mid, door, arena, arena_hp4, arena_hp2]
reverse = [arena_hp2, arena_hp4, arena, door, mid, spawn]
```

Por qué así:

- **Se mantiene el principio del diseño**: cada etapa termina donde empieza el
  save state siguiente, y forward/reverse solo difieren en el orden (el test
  `test_forward_and_reverse_only_differ_in_order` sigue pasando).
- Reverse empieza ahora con la etapa más cercana a la meta (2 golpes), que es
  la idea original de Florensa et al. (2017).
- Forward también usa las sub-etapas, en orden temporal de la pelea. No hacerlo
  habría dado a reverse etapas extra y roto la comparación.
- La evaluación full-level y la consolidación siguen exigiendo **derrotar** al
  jefe desde 6 de vida (meta `boss`).

Cómo se generaron los save states: `tools/make_arena_substates.py` **juega** la
pelea desde `phase0_whispy.state` con una búsqueda aleatoria por tramos (prueba
64 tramos cortos, se queda con uno que golpea al jefe sin que Kirby pierda vida
y sin estar en plena animación de muerte, y repite). No se escribe la RAM,
porque el HUD no se redibuja y la pantalla quedaría incoherente. Con
`--seed 2` Kirby llega a ambos puntos con **hp = 6 y 5 vidas**, igual que las
otras etapas (con las semillas 0, 1 y 3 llegaba con menos vida y se
descartaron). `tools/verify_saves.py` comprueba los 6 archivos: carga,
determinismo, estabilidad, sala 4 y vida del jefe 6/4/2. Se revisó a ojo que la
barra de vida del jefe en el HUD muestra 6, 4 y 2.

Implementación:

- `Goal` acepta `boss_hp_at_most` (meta "bajar al jefe a k de vida");
  `kirby_env.py` gana cuando `boss_hp ≤ k` después de haber visto al jefe.
- La validación de inicio falla si el jefe ya empieza en o bajo la meta.
- `configs/base.yaml`: `room_ids` de las sub-etapas (sala 4).
- `configs/archivo/arena_only.yaml` ya no reproduce el segundo avance (la etapa
  `arena` cambió de meta y el timeout de valor): para reproducirlo, commit `ee8ebae`.

### D2. Validación de la corrección (resultados en §5)

Antes de usar horas de servidor se validó A + C con corridas cortas en la arena
(en la nube, 4 núcleos): ver §5.

### D3. Regla ε ≤ 0,1 para avanzar de etapa (sin cambios, riesgo abierto)

Con 6 etapas la regla tiene un costo fijo mayor:

- Primera etapa: ε baja de 1,0 a 0,05 en 500k frames → ε ≤ 0,1 recién en el
  frame ~474k.
- Cada transición reinicia ε a 0,3 y decae en 150k → ε ≤ 0,1 tras ~120k frames.
- Mínimo antes de llegar a la última etapa: 474k + 5 × 120k ≈ **1,07M frames**
  de los 1,5M del currículo, aun si el agente aprendiera instantáneamente.

No se cambió porque es una decisión de diseño del equipo, pero es probable que
ningún currículo complete sus 6 etapas. Alternativas posibles: bajar
`epsilon_decay_frames` a 250k, o `epsilon_stage_decay_frames` a 75k.

---

### D4. B + más actualizaciones (decidido por Tomás, 2026-12-13)

A partir de §6, en `configs/base.yaml` (idéntico en los 3 grupos):

| Parámetro | Antes | Ahora | Motivo |
|---|---|---|---|
| `env.reward.boss_hit` | 0 | **+1** por punto de vida que pierde el jefe | Sin esto no hubo victorias greedy en ninguna prueba |
| `agent.train_freq` | 4 | **1** | 4× actualizaciones por frame; ~2× tiempo de cómputo |
| `agent.epsilon_end` | 0,05 | **0,10** | Más exploración residual |

Consecuencias que hay que declarar en el informe:

- La recompensa ya no es estrictamente esparsa: hay shaping mínimo por golpe
  al jefe. `boss_hp` (0xD093) también es la vida de Poppy Bros. Sr., así que
  el +1 aplica también al mini-jefe de la sala 2.
- Con `epsilon_end = 0,10` igual a `epsilon_gate = 0,10`, un episodio solo
  cuenta para avanzar cuando ε terminó de decaer: la primera etapa no puede
  pasar antes de 500k frames y cada transición cuesta al menos 150k. Mínimo
  para llegar a la sexta etapa: 500k + 5 × 150k = **1,25M de los 1,5M** del
  currículo (antes 1,07M, ver D3). Se agregó una tolerancia numérica al filtro
  para que ε = 0,10000000000000003 (redondeo) cuente.

### D5. Se mantiene la pelea contra Whispy (decidido por Tomás, 2026-12-13)

Se evaluó quitar la pelea y dejar como meta "llegar a la arena" (3 etapas, sin
shaping). Tomás decidió **mantener la pelea**: las 6 etapas y la meta
full-level "derrotar a Whispy Woods" quedan como están, con B y más
actualizaciones (D4).

### D6. Presupuesto 4M frames × 5 semillas (decidido por Tomás, 2026-12-13)

Con el servidor (§7) entrenar dejó de ser caro, así que se amplió el diseño,
igual para los 3 grupos:

| | Antes | Ahora |
|---|---|---|
| `train.total_frames` | 2M | **4M** |
| Currículo + consolidación (forward/reverse) | 1,5M + 0,5M | **3M + 1M** |
| Semillas | 0, 1, 2 | **0, 1, 2, 3, 4** (15 corridas) |

- El schedule de ε no cambia (500k y 150k): el filtro ε ≤ 0,1 ahora ocupa al
  menos 1,25M de 3M frames de currículo, en vez de 1,25M de 1,5M.
- Evaluaciones cada 250k → 16 puntos por curva. Censura: `> 4M`.
- Costo estimado: 9 corridas a la vez a ~419 fps → ~2,7 h la primera tanda
  (semillas 0–2) y algo menos la segunda (semillas 3–4, 6 corridas más
  rápidas): **~5–6 h en total**. La cola va por semilla, así que si hay que
  cortar antes, las semillas terminadas forman comparaciones completas.

## 3. Cambios de infraestructura (no cambian el diseño experimental)

| # | Cambio | Archivo(s) | Motivo |
|---|---|---|---|
| I1 | `min_buffer_to_learn`: 20000 → 5000 | `configs/base.yaml` | Recomendado por el experimento de la arena; funcionó sin problemas. Ojo: cuenta **transiciones** (pasos de agente), así que son 20k frames |
| I2 | Evaluaciones acotadas: un episodio de evaluación se corta (y cuenta como derrota) tras `train.eval_stall_steps = 750` pasos (50 s de juego) sin progreso: sin posición nueva (sala, scroll X/Y) y sin dañar al jefe. Nueva columna `stalled` en `evals.csv` | `src/evaluate.py`, `src/train.py` | Una política greedy escondida hacía que cada episodio llegara al tope (4000 pasos): la evaluación final podía costar tanto como el entrenamiento. Solo afecta a la evaluación. En la validación, una evaluación de 10 episodios escondidos bajó de ~6 min a 19 s |
| I3 | `train.eval_max_steps` (opcional, null = tope del entorno) | `src/train.py` | Para acotar más si hiciera falta |
| I4 | Checkpoint `last.pt` cada 100k frames (antes 250k) y escritura atómica (archivo temporal + rename) | `configs/base.yaml`, `src/agents/ddqn.py` | Perder menos trabajo ante un corte; un kill a mitad de guardado no corrompe `last.pt` |
| I5 | Copias etiquetadas `frame_*.pt` solo en cada evaluación y en cada fin de fase (antes, en cada checkpoint) | `src/train.py` | ~25 MB por copia; son las políticas útiles para curvas y retención |
| I6 | `--resume auto`: sigue desde `last.pt` si existe y salta la corrida si ya existe `final_eval.json` | `src/train.py` | Relanzar el mismo comando tras cualquier corte |
| I7 | Al reanudar se borran las filas de `episodes.csv`/`evals.csv` posteriores al checkpoint | `src/utils.py` (`truncate_csv`) | Antes quedaban duplicadas |
| I8 | SIGTERM y SIGHUP se tratan como Ctrl+C (guardan checkpoint) | `src/train.py` | `kill`, `tmux kill-session`, cierre de sesión |
| I9 | `--threads` / `train.num_threads` | `src/utils.py`, `src/train.py` | Varias corridas en paralelo en CPU sin competir por los núcleos |
| I10 | `run_info.json`: commit, rama, cambios sin commitear, versiones, host, CPU, hilos, MD5 de ROM y save states; una entrada por arranque/reanudación | `src/utils.py` | Reproducibilidad |
| I11 | `--set clave=valor`, `--run-name`, `--out-dir` | `src/train.py` | Smoke tests y pruebas sin crear configs |
| I12 | fps en cada línea de log; duración y episodios cortados en cada `[eval]` | `src/train.py` | Seguimiento por SSH |
| I13 | `pyboy==2.9.0` fijado; cotas para el resto; `matplotlib` y `pandas` agregados (los usa `tools/plot_run.py`) | `requirements.txt` | Los save states dependen de la versión de PyBoy |
| I14 | Recompensa opcional `reward.boss_hit` (opción B), por defecto 0 (desde D4: +1) | `src/env/rewards.py`, `src/env/kirby_env.py` | Probada en la validación; adoptada en los 3 grupos desde D4 |
| I15 | Scripts compatibles con conda (`scripts/_python.sh` elige: conda activo, `.venv` o `python3`); cada carril de `launch_runs.sh` se escribe en `results/logs/carrilN.sh`; paralelo automático (núcleos/2, máx. 9); `setup_server.sh` comprueba que torch ve la GPU | `scripts/` | Servidor real: RTX 4080, 20 núcleos, Python 3.10, conda |

### Scripts para el servidor (`scripts/`)

| Script | Función |
|---|---|
| `setup_server.sh` | venv, dependencias (torch CPU si no hay GPU), MD5 de la ROM, tests, verificación de save states |
| `smoke_test.sh` | Corrida mínima de cada grupo + corte con SIGTERM y reanudación + medición de fps |
| `benchmark_parallel.sh` | fps con 1–4 corridas en paralelo |
| `launch_runs.sh` | Cola de corridas en N carriles (tmux o nohup), ordenada por semilla, con `--resume auto` |
| `status.sh` (+ `tools/run_status.py`) | Avance, fps, ETA, etapa, última evaluación, estado (corriendo / DETENIDA / terminada) |
| `stop_runs.sh` | Detiene carriles y corridas guardando checkpoint |
| `pack_results.sh` | Tabla comparativa + `.tar.gz` de `results/` sin los checkpoints etiquetados |

---

## 4. Verificación hecha

- Tests: 73 → **91**, todos pasan (`pytest -q`) con Python 3.10 y 3.13. Nuevos: reanudación, limpieza
  de CSV, `run_info.json`, corte de evaluaciones, `--set`, sub-etapas de la
  arena, timeout penalizado, `boss_hit`.
- `scripts/setup_server.sh`: termina con `SERVIDOR LISTO` con Python 3.13
  (torch 2.15) y con Python 3.10 (torch 2.14.1, numpy 2.2.6, PyBoy 2.9.0),
  tanto con `.venv` como simulando un entorno conda activo.
- `scripts/launch_runs.sh` + `status.sh` + `stop_runs.sh`: lanzamiento real en
  tmux, seguimiento y detención con checkpoint guardado.
- `scripts/smoke_test.sh`: las 3 corridas mínimas terminan, el corte con
  SIGTERM deja checkpoint, la reanudación termina sin filas duplicadas y una
  tercera llamada detecta que la corrida ya terminó.
- `tools/verify_saves.py`: los 6 save states OK.

---

## 5. Validación de A + C en la arena (2026-12-13): **no basta**

Corridas cortas en la nube (4 núcleos, ~600 fps con una corrida y ~400 fps
por corrida con dos a la vez), semilla 0. Currículo inverso solo dentro de la
arena (`arena_hp2 → arena_hp4 → arena`), config
[`configs/archivo/arena_ladder.yaml`](../configs/archivo/arena_ladder.yaml): ε decae en 150k,
para avanzar se pide 60 % en 20 episodios con ε ≤ 0,3, tope de 1500 pasos. Se
evalúa la pelea completa (Whispy desde 6) cada 25k frames.

| Corrida | Frames | Victorias en `arena_hp2` (entrenando) | ¿Pasó de etapa? | Eval. pelea completa |
|---|---|---|---|---|
| A + C (`arena_ladder`) | 250k | 5 / 187 (todas con ε ≥ 0,07) | No | 0 % en todas |
| A + C, más largo | 617k (cortada) | 5 / 305; **0 desde el frame 150k** | No | 0 % en todas |
| A + B + C (`arena_ladder_b`, +1 por golpe) | 250k | 8 / 281 (4 después del frame 150k) | No | 0 % en todas |

Lo que muestran los datos (`results/arena_ladder*_s0/episodes.csv`):

1. **Ni con 2 golpes de distancia aprende a ganar.** Las pocas victorias
   ocurren mientras explora (≈ 2–4 % de los episodios, lo mismo que una
   política aleatoria); cuando ε llega a 0,05, desaparecen.
2. **Sigue aprendiendo a alargar los episodios.** Con A + C la duración media
   sube de ~230 pasos (muere rápido) a ~700–1000 pasos desde el frame 150k, y
   varias evaluaciones terminan con los 10 episodios cortados por falta de
   progreso (escondido).
3. **Por qué C no quita el incentivo a esconderse:** con γ = 0,997, una
   penalización a 1500 pasos de distancia pesa 0,997^1500 ≈ 1 % de su valor
   (−5 → −0,06 visto desde el inicio), mientras que morir a los ~250 pasos pesa
   0,997^250 ≈ 47 % (−5 → −2,4, más los −0,5 por golpe recibido). Para la red,
   retrasar la muerte sigue valiendo la pena.
4. **+1 por golpe (B) tampoco lo destrabó en 250k**, aunque la duración no se
   disparó como en A + C.

Efecto secundario positivo: las corridas son deterministas (las curvas de
`arena_ladder_s0` y `arena_ladder_750k_s0` son idénticas hasta 250k) y el corte
de evaluaciones funcionó (19 s por evaluación en vez de minutos).

**Conclusión:** con la configuración de entonces, reverse quedaría atascado en
su primera etapa (`arena_hp2`) y forward en las últimas. Se siguió ajustando
(§6) y se adoptó D4.

---

## 6. Ajustes de la arena (Tomás eligió "seguir ajustando aquí", 2026-12-13)

Objetivo: encontrar una configuración en la que el agente aprenda a ganar al
menos la sub-etapa más fácil (`arena_hp2`) antes de lanzar las 9 corridas.

| Prueba | Cambios respecto de §5 | Frames | Resultado |
|---|---|---|---|
| Tope corto | `max_steps_per_episode` 1500 → 400 | 250k | 3 victorias / 218, todas con ε alto; 0 % en evals |
| Tope corto + B | ídem + `boss_hit = +1` | 250k | 8 / 269, todas antes del frame 100k; 0 % en evals |
| Políticas guionizadas | "inhalar y escupir" en bucle, con y sin salto | 20 ep. | Con Whispy a 2: 0–3 victorias de 20; con Whispy a 6: ninguna. La pelea no se gana con una receta simple |
| **Más aprendizaje por frame** (solo `arena_hp2`) | tope 400, B = +1, `train_freq` 4 → **1** (4× actualizaciones), `epsilon_end` 0,05 → **0,1**, ε decae en 100k | 300k | **Primeras señales**: evals greedy en `arena_hp2` = 0, 20, 0, 20, **40**, 10 %; evaluación final 6,7 % (30 ep.); retorno de entrenamiento sube de −5,7 a −4,3. Ruidoso, ~200 fps |

Lectura: con la configuración original el agente actualiza muy poco por frame
(una actualización cada 4 pasos y la red objetivo cada 4000 pasos); en 250k
frames son ~15 sincronizaciones. Aumentar la cantidad de actualizaciones y
mantener algo más de exploración es lo primero que produjo victorias greedy.
| Más aprendizaje por frame **sin B** (recompensa esparsa) | igual que la anterior, `boss_hit = 0` | 300k | 0 % en todas las evals y en la final (30 ep.); 8 victorias / 346, al nivel del azar |

Lectura: con la configuración original el agente actualiza muy poco por frame
(una actualización cada 4 pasos y la red objetivo cada 4000 pasos); en 250k
frames son ~15 sincronizaciones. **La única combinación que produjo victorias
greedy fue más actualizaciones + ε mínimo 0,1 + B (+1 por golpe al jefe).**
Sin B, la misma configuración se queda en 0 %. Ninguna de las dos cosas basta
por separado (B sin más actualizaciones también dio 0 %, §5).

Pendiente de decisión del equipo: adoptar B rompe el principio de "recompensa
esparsa" del diseño (sería idéntico en los 3 grupos, así que la comparación
forward vs. reverse sigue siendo justa, pero debe declararse en el informe).
`train_freq = 1` duplica aproximadamente el tiempo de cómputo. No se probó
con el tope de 1500/4000 pasos (solo con 400).

---

## 7. Smoke test en el servidor (2026-12-13)

Servidor: Ubuntu, 20 núcleos, 62 GB RAM, RTX 4080, entorno conda `kirby`
(Python 3.11). `setup_server.sh` → `SERVIDOR LISTO`; `smoke_test.sh` → OK
(3 grupos de punta a punta, corte y reanudación sin filas duplicadas).

fps entrenando (`control`, con `train_freq = 1` y GPU):

| Corridas en paralelo | Hilos por corrida | fps por corrida | fps total |
|---|---|---|---|
| 1 | 20 | 740 | 740 |
| 3 | 6 | 807 | 2 422 |
| 6 | 3 | 522 | 3 133 |
| **9** | **2** | **419** | **3 770** |

- Con las 9 a la vez: 2M / 419 fps ≈ **1,3 h por corrida**, todas juntas;
  con evaluaciones, **~1,5–2 h en total** (antes se estimaban ~32 h en CPU).
- Que 1 corrida con 20 hilos vaya más lenta (740) que cada una de 3 con 6 hilos
  (807) es esperable: la red es chica y 20 hilos se estorban entre sí. No
  afecta porque se lanzan 9 con 2 hilos.
- Las 9 corridas usan los 20 núcleos; si otra persona usa el servidor, se puede
  bajar a `--parallel 8` (~5 % más lento en total).
- Con este costo, el presupuesto deja de ser la restricción: si D3/D4 (el
  filtro de ε consume ≥ 1,25M de los 1,5M frames del currículo) resulta un
  problema, aumentar el presupuesto o las semillas es barato.

---

## 8. Lanzamiento (2026-12-13, 09:04 hora de Chile)

Tomás lanzó las 15 corridas en el servidor con `bash scripts/launch_runs.sh`,
en la sesión tmux `kirby`, entorno conda `kirby`, commit `930919b`.

```
Corridas: 15 | en paralelo: 9 | hilos por corrida: 2 | núcleos: 20
  carril 0: control:0 control:3      carril 5: reverse:1 reverse:4
  carril 1: forward:0 forward:3      carril 6: control:2
  carril 2: reverse:0 reverse:3      carril 7: forward:2
  carril 3: control:1 control:4      carril 8: reverse:2
  carril 4: forward:1 forward:4
```

Término estimado: ~14:00–15:00 hora de Chile. Seguimiento:
`bash scripts/status.sh`; resultados: `bash scripts/pack_results.sh`.

### Resultado de la primera tanda y detención (2026-12-13, ~13:30 hora de Chile)

- Las 9 corridas de las semillas 0–2 terminaron los 4M frames con **0 % de
  victorias full-level** en todas las evaluaciones y en la final, en los 3 grupos.
- `reverse_s3` y `reverse_s4` seguían en su primera etapa (`arena_hp2`) a
  ~1,5M frames: reverse no superó ni la sub-etapa más fácil.
- Decisión de Tomás: detener las 6 corridas de las semillas 3–4
  (`stop_runs.sh`, a ~1,5M frames; quedaron con checkpoint y se pueden retomar).
- Corrección: `status.sh` marcaba "corriendo" durante 10 min a las corridas
  detenidas (usaba la hora de modificación del CSV). Ahora busca el proceso
  `src.train` de cada corrida y, si no existe, muestra `DETENIDA`.
- Siguiente paso: diagnóstico por etapa (avances, victorias con ε ≤ 0,1,
  duración de episodios) antes de cambiar la configuración.

---

## 9. Diagnóstico de la primera tanda y ronda de pruebas (2026-12-13)

### Diagnóstico (`results/*/episodes.csv`, `evals.csv`, logs)

| Grupo | Etapa en la que quedó | Victorias en esa etapa | Largo medio | Evals |
|---|---|---|---|---|
| control (s0–s4) | `spawn` (nivel completo) | **0** en 4M frames | ~3 500–3 960 pasos de 4 000 (timeout) | 0 %, 10/10 cortados |
| forward (s0–s4) | `spawn`, nunca avanzó | **0** | ~3 000–3 990 | 0 %, 10/10 cortados |
| reverse (s0–s4) | `arena_hp2`, nunca avanzó | 3,6–7,4 % (≈ 7 % en los últimos 200 ep.) | ~190–220 | 0 %, 10/10 cortados |

- Ningún grupo superó su primera etapa: no hubo comparación de currículos.
- En `spawn` el agente nunca vio la recompensa de meta: no tiene de qué
  aprender. Con episodios de ~16 000 frames solo hubo ~250 episodios en 4M.
- Forward se comportó igual que control (nunca salió de `spawn`).
- Reverse aprende algo en `arena_hp2`, pero lejos del 85 % exigido.

### Ronda de pruebas (decidido por Tomás)

Nueve configuraciones cortas (`configs/probe_*.yaml`, 1M frames, semilla 0,
9 en paralelo en el servidor, ~1 h). Cambios de código, inactivos por defecto:

- `reward.new_cell`: recompensa por cada posición de scroll (sala, X, Y) nueva
  en el episodio. A diferencia de `reward.progress` (solo avance en X), también
  premia la subida vertical de `door`.
- `curriculum.max_frames_per_stage`: en modo adaptativo, si una etapa agota ese
  tope sin llegar al umbral, se avanza igual (queda registrado como "tope").

| Config | Qué prueba |
|---|---|
| `probe_spawn_cells` | `spawn` sola con `new_cell = 0,1` |
| `probe_spawn_x` | `spawn` sola con `progress = 0,1` (avance en X) |
| `probe_spawn_cells_short` | ídem `new_cell` + tope de 1 500 pasos (más episodios) |
| `probe_mid_cells` | `mid` sola con `new_cell` |
| `probe_door_cells` | `door` sola con `new_cell` |
| `probe_control_cells` | control con `new_cell` |
| `probe_forward_cells` | forward con `new_cell`, umbral 50 %, tope 120k/etapa |
| `probe_reverse_cells` | reverse ídem |
| `probe_reverse_nocells` | reverse con umbral 50 % y tope, sin `new_cell` |

En todas, ε decae en 250k (no 500k) para ver aprendizaje dentro de 1M.

### Resultado de la ronda de pruebas (terminó ~15:05 hora de Chile)

| Hallazgo | Evidencia |
|---|---|
| El tope `max_frames_per_stage` funciona | forward y reverse recorrieron todas sus etapas |
| `mid` se puede aprender | `probe_mid_cells`: 18 % de victorias |
| La arena completa se aprende algo desde reverse | etapa `arena` 20 %; sub-etapas `arena_hp4`/`arena_hp2` 5–12 % |
| `spawn` no se aprende | 0 victorias en las tres variantes (`new_cell`, `progress`, tope corto) |
| `door` no se aprende | 0 victorias; retorno medio +3,77 (explora, pero termina por timeout) |
| Las evaluaciones greedy no sirven todavía | 0 % y cortadas por falta de progreso en todas |

Conclusión: el cuello de botella son `spawn` y `door`, que son demasiado largas
para descubrir la meta por azar. Propuesta pendiente de decisión de Tomás:
dividirlas en etapas más cortas con save states intermedios generados
automáticamente (estilo Go-Explore), igual para forward y reverse, y evaluar
también con ε = 0,05.

Ideas de la rama `avance-3` (Daniel), a considerar en la próxima ronda, sin
aplicar aún:

- Timeout terminal con costo de −0,01 por paso.
- Etapa `arena_hp1` (una política aleatoria gana ~22 % ahí).

## 10. Etapas cortas (Tomás eligió "Más etapas cortas", 2026-12-13)

### Qué se encontró al generarlas

- **Una política aleatoria sí recorre `spawn`, `mid` y `door`** si se la deja
  reintentar desde el punto más lejano alcanzado (Go-Explore). Los caminos sin
  recibir daño miden ~1 600 frames (spawn), ~1 650 (mid) y ~1 170 (door), es
  decir 300–400 pasos de agente. El problema del agente no es que el nivel sea
  imposible, sino que la meta queda demasiado lejos para descubrirla por azar.
- **Poppy Bros. Sr. tiene 3 de vida** (no 6) y una política aleatoria **nunca**
  le gana desde el inicio (0/200 intentos). Este combate estaba escondido dentro
  de `spawn` y es otra razón de las 0 victorias. Partido en un golpe por etapa,
  el azar gana 11 %, 16 % y 11 %.
- En la arena, con el azar: 6→4 4 %, 4→2 4 %, 2→0 1 %, 2→1 18 %, 1→0 21 %.
  Por eso se adopta `arena_hp1` (idea de la rama avance-3).

### Diseño

16 etapas, cada una termina donde empieza la siguiente (forward y reverse
siguen siendo el mismo conjunto en orden opuesto):

    spawn_s → spawn_b → spawn_c → poppy → poppy_hp2 → poppy_hp1 →
    mid_s → mid_b → mid_c → door_s → door_b → door_c →
    arena_f → arena_hp4_f → arena_hp2_f → arena_hp1 → (Whispy derrotado)

- Nuevo **punto de control** por etapa (`Stage.checkpoint`): llegar a una etapa
  que empieza a mitad de una sala exige estar en esa sala y haber pasado su
  coordenada de scroll (X mínima; en el árbol, Y máxima porque se sube).
- Metas de jefe con `target`: `Goal("boss", "poppy", k)` se arma en la sala de
  Poppy. Las metas de Whispy no cambian.
- Las secuencias originales (`forward`, `reverse`, 6 etapas) siguen
  disponibles: las nuevas se llaman `forward_fine` y `reverse_fine`. Pasar el
  experimento principal a ellas queda pendiente de los resultados de esta ronda.

### Herramientas

- `tools/make_waypoints.py`: Go-Explore simplificado que busca un camino sin
  daño hasta la sala destino y guarda save states en los cortes.
- `tools/make_arena_substates.py`: ahora acepta `--room` y `--prefix` (sirve
  para Poppy Bros. Sr.).
- `tools/verify_saves.py`: verifica los 16 archivos y la cadena de metas.

### Opciones nuevas (inactivas por defecto en `base.yaml`)

| Opción | Qué hace |
|---|---|
| `env.stage_max_steps` | Tope de pasos de los episodios de una etapa (el nivel completo sigue en 4 000) |
| `env.reward.step` | Costo por paso (avance-3: −0,01) |
| `train.timeout_terminal` | El timeout corta el bootstrap como un estado terminal (avance-3) |
| `train.eval_epsilon` | ε de la evaluación (0 = greedy, la métrica oficial) |

### Ronda de pruebas 2

Cinco configs (`configs/probe2_*.yaml`), 2M frames, +0,1 por posición nueva,
umbral 50 % con tope de 100k frames por etapa, episodios de etapa de 500
pasos, evaluación del nivel completo con ε = 0,05 (diagnóstico):

| Config | Semillas | Qué prueba |
|---|---|---|
| `probe2_forward_fine` | 0, 1 | forward en 16 etapas |
| `probe2_reverse_fine` | 0, 1 | reverse en 16 etapas |
| `probe2_forward_fine_step` | 0, 1 | ídem + costo −0,01 por paso y timeout terminal |
| `probe2_reverse_fine_step` | 0, 1 | ídem |
| `probe2_control` | 0, 1 | nivel completo, mismo presupuesto |

10 corridas en paralelo (~2 h en el servidor).

Prueba corta con la ROM real (40k frames): forward y reverse recorren las 16 etapas; forward gana
episodios en `spawn_c`, las tres de Poppy y `arena_hp2_f`.

## 11. Experimento directo 3×3 a 2M (decidido por Tomás, 2026-12-13, 17:05 hora de Chile)

Tomás no tiene tiempo para la ronda de pruebas 2 (~2,5 h) más el experimento
de 4M × 5 semillas (~7–8 h). Opción preparada (recomendada): saltar las pruebas
y correr directamente el experimento con etapas cortas, `configs/fine_*.yaml`:
3 grupos × 3 semillas × 2M frames, las 9 a la vez (~2,5 h). Mismos ajustes que
`probe2_forward_fine` / `probe2_reverse_fine` (sin costo por paso), evaluación
oficial greedy y 50 episodios en la evaluación final. Un checkpoint se puede
re-evaluar con ε = 0,05 como diagnóstico:
`python -m src.evaluate --checkpoint <ruta> --epsilon 0.05`.

### Resultado (terminó ~19:00 hora de Chile)

**Nivel completo:** 0 victorias en los 9 runs, tanto en entrenamiento
(consolidación/control) como en todas las evaluaciones y en la final (50
episodios). Los retornos de evaluación quedan entre 0 y 2: el agente casi no
avanza desde el inicio del nivel.

**Por etapa** (mejor tasa en 50 episodios seguidos con ε ≤ 0,1; promedio de 3
semillas; "–" = la etapa no recibió episodios con ε ≤ 0,1). Corregido el
14-12: la primera versión de esta tabla usaba otro cálculo; estas cifras usan
exactamente la misma métrica que la tabla de §12:

| Etapa | Forward | Reverse |
|---|---|---|
| spawn_s / spawn_b / spawn_c | 0 % / 1 % / 3 % | – / – / 0 % |
| poppy / poppy_hp2 / poppy_hp1 | 33 % / 47 % / 51 % | 19 % / 14 % / 17 % |
| mid_s / mid_b / mid_c | 0 % / 6 % / 23 % | 5 % / 4 % / 4 % |
| door_s / door_b / door_c | 0 % / 1 % / 1 % | 5 % / 1 % / 1 % |
| arena_f | 4 % | 5 % |
| arena_hp4_f / arena_hp2_f / arena_hp1 | – / – / – | 13 % / 36 % / 13 % |

- Ninguno de los dos currículos completó sus 16 etapas con ε bajo: forward no
  llegó a entrenar las tres últimas de Whispy y reverse las dos primeras de
  spawn. Casi todas las etapas avanzaron por tope de frames, no por umbral:
  según las transiciones guardadas en `last.pt`, solo 1 de 76 avances fue por
  umbral (`fine_forward_s0`, `poppy_hp1`, 60 %).
- Lo que se aprende son los combates (Poppy, final de Whispy) y `mid_c`. La
  navegación (spawn, árbol) queda entre 0 y 5 %.
- En las etapas que ambos entrenaron, forward supera a reverse en las de
  Poppy y en `mid_c`; reverse supera a forward en `mid_s` y `door_s`. Con 3
  semillas y 100k frames por etapa estas diferencias son indicativas, no
  concluyentes.

## 12. Versión mejorada: recompensa de progreso y 300k frames por etapa (decidido por Tomás, 2026-12-13, 20:07 hora de Chile)

**Contexto.** Tomás tiene el servidor hasta el lunes 14 a las 8:00 (no es la
fecha de entrega) y pidió una versión que aplique el trabajo futuro de §11.
Se le ofrecieron tres opciones y eligió "Progreso + 300k por etapa, 6M".

**Por qué.** §11 mostró que se aprenden los combates (el golpe al jefe da +1
al instante) pero no la navegación: en la caminata la única señal es cruzar el
punto de control, y +0,1 por posición nueva es débil. Además, 100k frames por
etapa eran ~60 episodios y casi todas las etapas avanzaron por tope.

**Cambios.**

| Cambio | Dónde | Detalle |
|---|---|---|
| Recompensa de progreso por potencial | `src/env/rewards.py` (`level_potential`, `RewardConfig.level_progress`), `src/env/kirby_env.py` (`step`) | Φ = avance en el nivel en tiles de scroll: sala 0 → X; sala 2 → 100 + X; sala 3 (árbol, se sube) → 175 + (34 − Y); sala 4 → 215. Cada paso suma `0.1 × (Φ' − Φ)`. Avanzar suma y retroceder resta lo mismo, así que ir y venir no da puntos (shaping basado en potencial, Ng et al., 1999). Saltos de más de 8 tiles (lecturas de transición de sala) y muertes no cuentan; salas sin potencial (sala 1) conservan el último valor. Los rangos se midieron con los save states y exploración guionada |
| Tope por etapa 100k → 300k frames | `configs/prog_*.yaml` | ~180 episodios por etapa. Umbral (50 %), ventana, ε y repaso sin cambios |
| Presupuesto 2M → 6M frames | `configs/prog_*.yaml` | Currículo 4,8M (16 × 300k como máximo) + consolidación 1,2M. Evaluación cada 500k y final de 50 episodios |
| Tests | `tests/test_level_progress.py` | Φ crece a lo largo del nivel, es continuo en los cambios de sala y la recompensa usa ΔΦ. 106 tests pasan |

`level_progress` vale 0 en `base.yaml`, así que los configs anteriores
(`fine_*`) siguen dando exactamente lo mismo. La recompensa nueva es idéntica
en los tres grupos: la comparación sigue siendo válida, pero se debe declarar
que ya no es recompensa esparsa estricta.

**Plan.** 3 grupos × 3 semillas (0–2) × 6M frames, las 9 en paralelo. Con el
ritmo de §11 (2M en ~1 h 45 min) se esperan ~5 h 30 min: lanzando cerca de las
21:30 termina hacia las 3:00, con margen para relanzar si algo falla antes de
las 8:00.

**Prueba local.** Corrida corta de `prog_forward` (40k frames, tope 2k por
etapa): recorre las 16 etapas, pasa a consolidación, evalúa y guarda
checkpoint sin errores.

### Resultado parcial (5,1M de 6M frames, 14-12 a las 0:41)

Nivel completo: 0 victorias en entrenamiento en los 9 runs (control: 605–886
episodios, retorno medio de los últimos 200 entre 6,7 y 10,2; forward y
reverse llevan solo 20–33 episodios de consolidación) y 0 % en la evaluación
de los 5M.

Mejor % de victorias por etapa (50 episodios seguidos con ε ≤ 0,1), semillas
0/1/2 → promedio, comparado con `fine_*` (§11):

| Etapa | Forward prog | Reverse prog | Forward fine | Reverse fine |
|---|---|---|---|---|
| spawn_s | 18/20/0 → 13 % | 68/2/12 → 27 % | 0 % | – |
| spawn_b | 24/28/32 → 28 % | 4/2/40 → 15 % | 1 % | – |
| spawn_c | 14/22/16 → 17 % | 50/56/4 → 37 % | 3 % | 0 % |
| poppy | 64/52/58 → 58 % | 14/58/46 → 39 % | 33 % | 19 % |
| poppy_hp2 | 58/56/64 → 59 % | 12/26/44 → 27 % | 47 % | 14 % |
| poppy_hp1 | 72/64/66 → 67 % | 18/24/34 → 25 % | 51 % | 17 % |
| mid_s | 56/52/22 → 43 % | 52/64/84 → 67 % | 0 % | 5 % |
| mid_b | 88/88/62 → 79 % | 86/86/100 → 91 % | 6 % | 4 % |
| mid_c | 22/50/66 → 46 % | 62/62/52 → 59 % | 23 % | 4 % |
| door_s | 0/0/50 → 17 % | 24/22/50 → 32 % | 0 % | 5 % |
| door_b | 18/44/2 → 21 % | 50/40/50 → 47 % | 1 % | 1 % |
| door_c | 24/50/6 → 27 % | 50/14/12 → 25 % | 1 % | 1 % |
| arena_f | 14/24/12 → 17 % | 20/16/10 → 15 % | 4 % | 5 % |
| arena_hp4_f | 10/10/12 → 11 % | 16/12/8 → 12 % | – | 13 % |
| arena_hp2_f | 38/44/46 → 43 % | 56/58/38 → 51 % | – | 36 % |
| arena_hp1 | –/14/28 → 21 % | 34/40/26 → 33 % | – | 13 % |

- La recompensa de progreso resolvió en buena parte la navegación: spawn, mid
  y el árbol pasan de 0–23 % a 13–91 %. 36 de 89 avances de etapa fueron por
  umbral (en `fine_*`, 1 de 76). Los dos currículos entrenaron ahora las
  16 etapas.
- Reverse supera a forward en mid, el árbol y Whispy; forward supera a
  reverse en Poppy y `spawn_b`.
- El nivel completo sigue en 0 %: para ganarlo hay que encadenar 16 etapas, y
  con tasas por etapa de 10–90 % la probabilidad de encadenarlas todas es
  prácticamente nula (el producto de las tasas promedio es < 0,0001 %).

### Resultado final (terminó el 14-12 a la 1:28)

- Evaluación final (50 episodios greedy, nivel completo): 0 % en los 9 runs.
- La tabla por etapa no cambia respecto del resultado parcial: el currículo
  ya había terminado a los 4,8M frames.
- Nivel completo durante el entrenamiento: 0 victorias. Retorno medio de los
  últimos 200 episodios: control 5,8 / 9,5 / 10,1; forward 5,2 / 4,7 / 6,5;
  reverse 6,6 / 6,6 / 3,8. El retorno mezcla progreso (0,1 por tile),
  posiciones nuevas (0,1 c/u), daño y timeout, así que no se traduce
  directamente en distancia; no registramos hasta dónde llega cada episodio.
- Control acumula muchos más episodios de nivel completo (700–1 000 contra
  110–145) porque entrena solo eso; aun así no gana.
- Resultados descargados con `scripts/pack_results.sh`
  (`results_20261214_0130.tar.gz`) y redes finales en `prog_checkpoints.tar.gz`.
