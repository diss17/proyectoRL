# Guía: entrenar en el servidor por SSH

Pasos para lanzar las corridas en un servidor Linux remoto. Por defecto,
`launch_runs.sh` lanza el experimento 2: 9 corridas (`prog_control`,
`prog_forward` y `prog_reverse` × semillas 0 a 2, 6M frames cada una). El
experimento 1 se lanza con `--groups "fine_control fine_forward fine_reverse"`. Los cambios y
decisiones que llevaron a esta guía están en
[`registro_preparacion.md`](registro_preparacion.md).

## Servidor del proyecto

Ubuntu, 20 núcleos, 62 GB de RAM, GPU NVIDIA RTX 4080 (16 GB, driver 580 /
CUDA 13.0), Python 3.10 del sistema (solo existe `python3`, no `python`). Los
scripts detectan esto solos: usan la GPU (`device: auto`) y lanzan 9
corridas a la vez (20 núcleos / 2 por corrida, con tope 9; ~2 GB de RAM y
~0,5 GB de GPU cada una).

## 0. Qué hace cada script

| Script | Para qué | Cuánto tarda |
|---|---|---|
| `scripts/setup_server.sh` | Crea `.venv`, instala dependencias, verifica la ROM (MD5), corre los tests y verifica los save states | 2–10 min |
| `scripts/smoke_test.sh` | Una corrida mínima por grupo, una prueba de corte y reanudación, y medición de fps en paralelo | 10–25 min |
| `scripts/benchmark_parallel.sh` | Solo la medición de fps con 1, 2, 3 (y 4) corridas a la vez | 5–15 min |
| `scripts/launch_runs.sh` | Lanza las corridas en `tmux` (o `nohup`), en N carriles en paralelo | (horas) |
| `scripts/status.sh` | Tabla de avance: frames, %, fps, ETA, etapa, última evaluación, estado | instantáneo |
| `scripts/stop_runs.sh` | Detiene todo guardando checkpoint | < 1 min |
| `scripts/pack_results.sh` | Genera la tabla comparativa y empaqueta `results/` en un `.tar.gz` | < 1 min |

## 1. Llevar el código y la ROM al servidor

La ROM no está en el repositorio (no se puede versionar). Desde tu computador:

```bash
ssh usuario@servidor
git clone https://github.com/diss17/proyectoRL.git
cd proyectoRL
git checkout <rama o commit que se va a usar>
exit

# Copiar la ROM (desde tu computador, en la carpeta donde tengas kirby.gb):
scp roms/kirby.gb usuario@servidor:~/proyectoRL/roms/
```

Los save states (`saves/*.state`) sí están en el repositorio.

## 2. Instalar y verificar

### Opción recomendada: entorno conda

Requiere Miniconda instalado en tu carpeta personal (sin sudo). Una sola vez:

```bash
ssh usuario@servidor
cd ~/proyectoRL
conda create -n kirby python=3.11 -y   # crea el entorno "kirby" con Python 3.11
conda activate kirby                   # lo activa: el prompt empieza con (kirby)
bash scripts/setup_server.sh           # instala todo DENTRO de kirby y verifica
```

Cada vez que vuelvas a conectarte por SSH, antes de usar cualquier script:

```bash
cd ~/proyectoRL
conda activate kirby
```

Los scripts usan el entorno conda activo (si no hay uno activo, usan `.venv`).

### Alternativa: entorno virtual `.venv`

```bash
bash scripts/setup_server.sh   # sin conda activo, crea .venv con python3 del sistema
```

En ambos casos debe terminar con `SERVIDOR LISTO`. Con GPU instala el torch de
PyPI, que trae CUDA incluido (solo hace falta el driver, que ya está), y
comprueba que torch ve la tarjeta.
Si `tmux` no está instalado, los scripts usan `nohup` (funciona igual, pero no
se pueden "mirar" las ventanas).

## 3. Verificación corta (no te la saltes)

```bash
bash scripts/smoke_test.sh
```

Comprueba de punta a punta lo que puede fallar en una corrida larga (carga de
los states, evaluaciones, checkpoints, reanudación) y mide los fps. Al final
muestra una tabla como esta:

```
paralelo  hilos    fps_por_corrida fps_total
1         8        600             600
2         4        420             840
3         2        310             930
```

Elige el `N` con mejor `fps_total` sin que `fps_por_corrida` caiga demasiado.
Con 15 corridas de 4M frames (en el servidor: ~419 fps por corrida con 9 a la vez → 2 tandas, ~5–6 h):

```
horas ≈ 15 × 4.000.000 / fps_total / 3600   (+ ~10 % por evaluaciones)
```

Cada corrida usa ~1,5 GB de RAM (el replay buffer): con N en paralelo se
necesitan ~1,5 × N GB libres.

## 4. Lanzar las 15 corridas

```bash
bash scripts/launch_runs.sh --dry-run   # muestra el plan (en el servidor: 9 a la vez)
bash scripts/launch_runs.sh             # lanza
```

Ya puedes cerrar la sesión SSH: las corridas siguen en `tmux`.

- La cola está ordenada por semilla (control/forward/reverse de la semilla 0
  primero), así lo que termine antes es una comparación pareada completa.
- Cada corrida escribe en `results/<grupo>_s<semilla>/` y su salida de consola
  en `results/logs/<grupo>_s<semilla>.log`.
- Se puede lanzar solo una parte: `--groups "prog_reverse" --seeds "0 1"`.

## 5. Seguimiento

```bash
bash scripts/status.sh                    # tabla de avance
watch -n 60 bash scripts/status.sh        # actualizada cada minuto (Ctrl+C para salir)
tail -f results/logs/reverse_s0.log       # consola de una corrida
tmux attach -t kirby                      # ver los carriles; salir SIN detener: Ctrl+b y luego d
```

Qué mirar en el log: la línea `ep ... fps N` cada 10 episodios, las líneas
`[eval]` (win rate full-level cada 250k frames) y `avance -> <etapa>` cuando el
currículo pasa de etapa. Si una corrida aparece como `DETENIDA` en `status.sh`,
revisa su log.

## 6. Si algo se corta

Corte de SSH: no pasa nada, las corridas siguen en `tmux`.

Reinicio del servidor, `kill` o error: vuelve a lanzar **el mismo comando**:

```bash
bash scripts/launch_runs.sh
```

(con el entorno conda activado). Cada corrida usa `--resume auto`: las terminadas se saltan y las que quedaron a
medias siguen desde su último `checkpoints/last.pt` (se guarda cada 100k
frames; como mucho se pierden unos minutos). Los registros posteriores al
checkpoint se borran para no duplicar filas. El replay buffer no se guarda: se
rellena desde cero al reanudar (≈20k frames).

Para detener todo a propósito (guardando checkpoint):

```bash
bash scripts/stop_runs.sh
```

## 7. Traer los resultados

```bash
bash scripts/pack_results.sh             # logs, CSV, configs, tabla y last.pt
bash scripts/pack_results.sh --all       # además, todos los checkpoints etiquetados
```

Y desde tu computador:

```bash
scp usuario@servidor:~/proyectoRL/results_AAAAMMDD_HHMM.tar.gz .
```

Dentro de cada corrida:

| Archivo | Contenido |
|---|---|
| `config.yaml` | Config completo resuelto (con herencia y fases) |
| `run_info.json` | Commit de git, versiones, máquina, hilos, MD5 de ROM y save states; una entrada por arranque o reanudación |
| `episodes.csv` | Un episodio de entrenamiento por fila (etapa, retorno, victoria, ε, loss) |
| `evals.csv` | Una evaluación por fila (win rate, retorno, episodios cortados, duración) |
| `final_eval.json` | Evaluación final de 100 episodios (`S_final`) |
| `checkpoints/last.pt` | Último checkpoint (para reanudar) |
| `checkpoints/frame_*.pt` | Política de cada evaluación y de cada fin de fase |
| `tb/` | TensorBoard (`tensorboard --logdir results`) |

## 8. Opciones útiles de `src.train`

```bash
python -m src.train --config configs/prog_reverse.yaml --seed 0 \
    --resume auto \                 # o la ruta a un checkpoint
    --threads 4 \                   # hilos de PyTorch
    --device cuda \                 # si el servidor tiene GPU
    --set train.eval_episodes=20    # cualquier clave del config (valor en YAML)
```
