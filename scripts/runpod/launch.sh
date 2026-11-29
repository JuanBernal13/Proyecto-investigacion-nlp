#!/usr/bin/env bash
# Lanza en paralelo, en segundo plano, una ejecución por modelo de un conjunto (pilot, A o B).
#
#   bash scripts/runpod/launch.sh pilot              # los cuatro modelos
#   bash scripts/runpod/launch.sh A                  # requiere protocolo congelado
#   bash scripts/runpod/launch.sh B allenai/OLMo-2-0425-1B-Instruct
#
# Por qué una copia por ejecución: run_inference.py toma un bloqueo exclusivo en experiments/.inference.lock
# dentro de su copia del repositorio, así que dos ejecuciones no pueden compartir copia. Cada ejecución
# usa su propio git worktree (mismo commit) en $WORKERS/<conjunto>/<modelo>; collect.sh junta los resultados.
# Las ejecuciones se reanudan solas: volver a lanzar continúa donde se quedó.
#
# Variables opcionales: LIMIT (máximo de generaciones nuevas), EXTRA_ARGS (p. ej. --allow-unfrozen, solo ensayos).
set -euo pipefail
source "$(dirname "$0")/common.sh"
SET=${1:?uso: launch.sh pilot|A|B [modelo ...]}; shift
case "$SET" in pilot|A|B) ;; *) die "conjunto desconocido: $SET" ;; esac
if [ $# -gt 0 ]; then MODELS=("$@"); else MODELS=(); while IFS= read -r m; do MODELS+=("$m"); done < <(all_models); fi
DETACH=$(command -v setsid || true)   # setsid en Linux; en macOS basta nohup
mkdir -p "$LOGS" "$WORKERS/$SET"
HEAD=$(git -C "$REPO" rev-parse HEAD)
[ -d "$REPO/data/study/generated/$PREPARED" ] || [ "$SET" = pilot ] || die "falta $REPO/data/study/generated/$PREPARED"

for model in "${MODELS[@]}"; do
  s=$(slug "$model"); wt="$WORKERS/$SET/$s"; log="$LOGS/$SET-$s.log"
  if pgrep -f -- "--set $SET --model $model" >/dev/null; then say "$model ($SET): ya está en marcha, se salta"; continue; fi
  if [ ! -d "$wt" ]; then
    git -C "$REPO" worktree add --detach "$wt" "$HEAD" >/dev/null
    if [ -d "$REPO/data/study/generated/$PREPARED" ]; then
      mkdir -p "$wt/data/study/generated"; cp -a "$REPO/data/study/generated/$PREPARED" "$wt/data/study/generated/"
    fi
    [ -d "$REPO/fuentes_test" ] && cp -a "$REPO/fuentes_test" "$wt/"
    [ -d "$REPO/results/preflight" ] && mkdir -p "$wt/results" && cp -a "$REPO/results/preflight" "$wt/results/"
  fi
  # La copia debe estar en el mismo commit que la principal (el protocolo congelado se comprueba por hashes).
  [ "$(git -C "$wt" rev-parse HEAD)" = "$HEAD" ] || die "$wt está en otro commit que $REPO; si no tiene resultados, bórrala con: git -C $REPO worktree remove --force $wt"
  say "$model ($SET) → $log"
  ( cd "$wt" && $DETACH nohup "$PY" scripts/run_study.py infer --prepared "$PREPARED" --set "$SET" --model "$model" \
      ${LIMIT:+--limit "$LIMIT"} ${EXTRA_ARGS:-} >>"$log" 2>&1 < /dev/null & )
done
sleep 2
echo
echo "En marcha. Progreso: bash scripts/runpod/status.sh   ·   Registro: tail -f $LOGS/$SET-*.log"
echo "Se puede cerrar la sesión SSH: los procesos siguen."
