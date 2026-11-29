# Ejecutar el estudio en RunPod

Plan: **2 pods RTX 4090** (Community Cloud). El pod 1 hace el preflight, el piloto y el conjunto A; el pod 2 hace el conjunto B. En cada pod, los cuatro modelos corren en paralelo. Estimación: ~6–9 h de estudio y ~5–6 USD.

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
| GPU | 1 × RTX 4090 (los dos pods con el mismo tipo) |
| vCPU | ≥ 8 (cada proceso ocupa un núcleo) |
| Plantilla | *RunPod PyTorch* (cualquier versión con CUDA ≥ 12.4; el entorno se instala aparte) |
| Disco de contenedor | 30 GB |
| Volumen (`/workspace`) | 50 GB: pesos, entorno y resultados. Sobrevive a parar el pod, **no** a borrarlo |
| Variables de entorno | `HF_TOKEN = {{ RUNPOD_SECRET_HF_TOKEN }}` |
| Puertos | dejar expuesto el TCP 22 (SSH directo, necesario para `rsync`) |

Al arrancar, *Connect* muestra «SSH over exposed TCP»: `ssh root@<IP> -p <PUERTO> -i ~/.ssh/id_ed25519_runpod`.

## 3. Secuencia completa

```bash
# --- Pod 1 -------------------------------------------------------------------
# [pod 1]
git clone -b forced-segmentation https://github.com/JuanBernal13/Proyecto-investigacion-nlp.git /workspace/repo
bash /workspace/repo/scripts/runpod/setup_pod.sh          # ~15-20 min; avisa de que falta generated/v1
# [tu máquina] (data/study/generated/v1 no está en git: contiene enunciados de prueba)
bash scripts/runpod/push_data.sh <IP> <PUERTO>
# [pod 1]
bash /workspace/repo/scripts/runpod/setup_pod.sh          # ahora verifica v1
cd /workspace/repo
bash scripts/runpod/preflight.sh                          # descarga pesos; los 4 deben decir pass
bash scripts/runpod/launch.sh pilot                       # 674 generaciones, ~1 h
bash scripts/runpod/status.sh                             # repetir hasta que los 4 estén parados y sin pendientes
bash scripts/runpod/collect.sh pilot
# [tu máquina]
bash scripts/runpod/pull.sh <IP> <PUERTO>                 # trae results/preflight/ y experiments/v1/pilot/
# >>> PARAR el pod 1 en la web de RunPod (no borrarlo) <<<

# --- Sin GPU, en tu máquina ----------------------------------------------------
git add results/preflight && git commit -m "GPU preflight (RTX 4090, RunPod)"
python scripts/run_study.py evaluate --prepared v1 --set pilot --model <modelo>   # x4
# auditoría del piloto, cambios si hacen falta (antes de congelar), libro de códigos
python scripts/freeze_protocol.py --check --prepared v1
python scripts/freeze_protocol.py --freeze --prepared v1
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
python scripts/run_study.py evaluate --prepared v1 --set A --model <modelo>       # x4, y lo mismo con B
python scripts/run_study.py analyze --prepared v1
```

En el pod 2 no hace falta el preflight: `git pull` trae los informes del pod 1 y la congelación. El pod 2 debe ser también RTX 4090.

## 4. Cómo funciona el paralelismo

`run_inference.py` permite una sola ejecución por copia del repositorio (bloqueo en `experiments/.inference.lock`). `launch.sh` crea una copia (git worktree, mismo commit) por ejecución en `/workspace/workers/<conjunto>/<modelo>/`, copia `generated/v1` y lanza cada ejecución en segundo plano con `setsid nohup`. Se puede cerrar la sesión SSH.

`collect.sh` copia los resultados terminados a `/workspace/repo/experiments/v1/<conjunto>/<modelo>/`, la ruta que esperan `run_study.py evaluate` y `analyze`. Las bases solo guardan rutas relativas, así que se pueden mover.

## 5. Problemas frecuentes

| Síntoma | Causa y solución |
|---|---|
| `status.sh` muestra `parado` con pendientes | Ver la última línea de `/workspace/logs/<conjunto>-<modelo>.log`. Volver a lanzar `launch.sh <conjunto>` reanuda |
| `... está en otro commit` | La copia es de antes de `git pull`. Si no tiene resultados: `git -C /workspace/repo worktree remove --force <copia>` y relanzar |
| Error de licencia o 401 con Llama | Falta `HF_TOKEN` o la cuenta no aceptó la licencia |
| Al reanudar un pod parado no hay GPU libre | En Community Cloud la GPU puede estar ocupada. Esperar o crear otro pod (por eso se copian los resultados antes de parar) |
| Preflight `switch_to_bfloat16` | No improvisar: cambiar `configs/models.json` invalida `prepared/v1`. Decidir en equipo (preparar `v2`) |
