# Ejecutar el estudio en RunPod

Plan: **2 pods RTX 3090** (Community Cloud, 0,22 USD/h; plan v1.3). Los cuatro modelos en `bfloat16`. El pod 1 hace el preflight, el piloto y el conjunto A; el pod 2 hace el conjunto B. En cada pod, los cuatro modelos corren en paralelo. Estimación: ~7–10 h de estudio y ~5–6 USD.

Los scripts están en `scripts/runpod/`. No modifican ningún archivo bloqueado por hash.

## 1. Cuenta (una vez, una sola persona)

1. Crear la cuenta en https://www.runpod.io y añadir saldo (con 25 USD sobra).
2. Crear una clave SSH solo para RunPod, en la máquina de quien opere los pods:
   ```bash
   ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519_runpod -C runpod
   cat ~/.ssh/id_ed25519_runpod.pub
   ```
   Pegar la clave pública en RunPod → *Settings* → *SSH Public Keys*.
3. Token de Hugging Face (lectura) de una cuenta que haya aceptado la licencia de Llama-3.2
   (https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct). Se crea en https://huggingface.co/settings/tokens.
   Guardarlo en RunPod → *Settings* → *Secrets* con el nombre `HF_TOKEN`.

## 2. Crear un pod

*Pods* → *Deploy* →

| Opción | Valor |
|---|---|
| Cloud | Community Cloud, **On-Demand** (no *Spot*: puede interrumpirse) |
| GPU | 1 × RTX 3090 (los dos pods con el mismo tipo) |
| vCPU | ≥ 8 (cada proceso ocupa un núcleo) |
| Plantilla | *Runpod Pytorch 2.4.0* (`runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04`); CUDA del host ≥ 12.6. El entorno se instala aparte |
| Disco de contenedor | 30 GB |
| Volumen (`/workspace`) | 50 GB: pesos, entorno y resultados. Sobrevive a parar el pod, **no** a borrarlo |
| Variables de entorno | `HF_TOKEN = {{ RUNPOD_SECRET_HF_TOKEN }}` |
| Puertos | dejar expuesto el TCP 22 (SSH directo, necesario para `rsync`) |

Al arrancar, *Connect* muestra «SSH over exposed TCP»: `ssh root@<IP> -p <PUERTO> -i ~/.ssh/id_ed25519_runpod`.

**Si el pod no tiene IP pública** (muchos hosts de Community Cloud; *Connect* solo ofrece `ssh <pod>@ssh.runpod.io`): ese SSH es interactivo y no admite `rsync`. Entonces `push_data.sh` y `pull.sh` no sirven: en el pod, `rebuild_generated.sh` (tras el preflight) reconstruye `generated/v2` y lo verifica contra el registro; los resultados se traen con `runpodctl send <carpeta>` en el pod y `runpodctl receive <código>` en tu máquina.

## 3. Secuencia completa

```bash
# --- Pod 1 -------------------------------------------------------------------
# [pod 1]
git clone -b forced-segmentation https://github.com/JuanBernal13/Proyecto-investigacion-nlp.git /workspace/repo
bash /workspace/repo/scripts/runpod/setup_pod.sh          # ~15-20 min; avisa de que falta generated/v2
# [tu máquina] (data/study/generated/v2 no está en git: contiene enunciados de prueba)
bash scripts/runpod/push_data.sh <IP> <PUERTO>        # sin IP pública: rebuild_generated.sh en el pod, tras preflight.sh
# [pod 1]
bash /workspace/repo/scripts/runpod/setup_pod.sh          # ahora verifica v2
cd /workspace/repo
bash scripts/runpod/preflight.sh                          # descarga pesos; los 4 deben decir pass
bash scripts/runpod/launch.sh pilot                       # 674 generaciones, ~1 h
bash scripts/runpod/status.sh                             # repetir hasta que los 4 estén parados y sin pendientes
bash scripts/runpod/collect.sh pilot
# [tu máquina]
bash scripts/runpod/pull.sh <IP> <PUERTO>                 # trae results/preflight/ y experiments/v2/pilot/
# >>> PARAR el pod 1 en la web de RunPod (no borrarlo) <<<

# --- Sin GPU, en tu máquina ----------------------------------------------------
git add results/preflight && git commit -m "GPU preflight (RTX 3090, RunPod)"
python scripts/run_study.py evaluate --prepared v2 --set pilot --model <modelo>   # x4
# auditoría del piloto, cambios si hacen falta (antes de congelar), libro de códigos
python scripts/freeze_protocol.py --check --prepared v2
python scripts/freeze_protocol.py --freeze --prepared v2
git add configs/protocol_lock.json && git commit -m "Freeze protocol v1" && git tag protocol-v1
git push && git push origin protocol-v1

# --- Estudio: pod 1 (A) y pod 2 (B) a la vez ---------------------------------------
# [pod 1, reanudado] (los informes de preflight ya están en git: se borran las copias locales sin seguimiento)
cd /workspace/repo && rm -rf results/preflight && git pull --ff-only && bash scripts/runpod/launch.sh A
# [pod 2, nuevo: mismos pasos de setup que el pod 1, incluido push_data.sh]
cd /workspace/repo && git pull --ff-only && bash scripts/runpod/launch.sh B
# [en cada pod, al terminar]
bash scripts/runpod/collect.sh A        # o B en el pod 2
# [tu máquina]
bash scripts/runpod/pull.sh <IP_pod1> <PUERTO_pod1>
bash scripts/runpod/pull.sh <IP_pod2> <PUERTO_pod2>
# >>> PARAR o BORRAR los pods solo después de comprobar que los datos están en tu máquina <<<
python scripts/run_study.py evaluate --prepared v2 --set A --model <modelo>       # x4, y lo mismo con B
python scripts/run_study.py analyze --prepared v2
```

En el pod 2 no hace falta el preflight: `git pull` trae los informes del pod 1 y la congelación. El pod 2 debe ser también RTX 3090.

## 3b. Variante usada: un solo pod, A y B seguidos (2026-11-30)

No había una segunda RTX 3090 en Community Cloud, así que A y B corren en el pod 1: cada modelo hace A y luego B, los cuatro modelos en paralelo (~9–10 h). Además, con A y B en la misma GPU, las variantes repetidas entre A y B (§6.6 del plan) miden determinismo sin mezclar diferencias de hardware.

```bash
# [pod 1, tras congelar y hacer git pull]
nohup bash scripts/runpod/run_sets.sh A B > /workspace/logs/run_sets.log 2>&1 &
tail -f /workspace/logs/run_sets.log      # termina con «TERMINADO» y deja /workspace/results_A.tgz y results_B.tgz
bash scripts/runpod/status.sh             # detalle por modelo
```

`run_sets.sh` reintenta hasta 3 veces una ejecución que se corte (reanuda), y al final recoge, evalúa y empaqueta. **No para el pod**: la clave que RunPod pone dentro del pod no tiene permiso para ello. Pararlo a mano al terminar.

## 4. Cómo funciona el paralelismo

`run_inference.py` permite una sola ejecución por copia del repositorio (bloqueo en `experiments/.inference.lock`). `launch.sh` crea una copia (git worktree, mismo commit) por ejecución en `/workspace/workers/<conjunto>/<modelo>/`, copia `generated/v2` y lanza cada ejecución en segundo plano con `setsid nohup`. Se puede cerrar la sesión SSH.

`collect.sh` copia los resultados terminados a `/workspace/repo/experiments/v2/<conjunto>/<modelo>/`, la ruta que esperan `run_study.py evaluate` y `analyze`. Las bases solo guardan rutas relativas, así que se pueden mover.

## 5. Problemas frecuentes

| Síntoma | Causa y solución |
|---|---|
| `status.sh` muestra `parado` con pendientes | Ver la última línea de `/workspace/logs/<conjunto>-<modelo>.log`. Volver a lanzar `launch.sh <conjunto>` reanuda |
| `... está en otro commit` | La copia es de antes de `git pull`. Si no tiene resultados: `git -C /workspace/repo worktree remove --force <copia>` y relanzar |
| Error de licencia o 401 con Llama | Falta `HF_TOKEN` o la cuenta no aceptó la licencia |
| Al reanudar un pod parado no hay GPU libre | En Community Cloud la GPU puede estar ocupada. Esperar o crear otro pod (por eso se copian los resultados antes de parar) |
| Preflight `switch_to_bfloat16` | Ya resuelto en v1.3: los cuatro modelos usan `bfloat16`. Si vuelve a salir, no improvisar: cambiar `configs/models.json` invalida el conjunto preparado |
| Una salida del preflight es `!!!!…` hasta el límite | NaN en `float16` (Qwen2.5). El detector lo marca desde v1.3; con `bfloat16` no debería ocurrir |
