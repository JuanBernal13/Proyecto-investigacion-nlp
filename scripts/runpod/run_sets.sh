#!/usr/bin/env bash
# EN EL POD, desatendido: para cada modelo (los cuatro en paralelo) ejecuta los conjuntos indicados uno tras otro,
# reintenta una ejecución que se corte (reanuda donde quedó), y al final recoge, evalúa y empaqueta los resultados.
#
#   nohup bash scripts/runpod/run_sets.sh A B > /workspace/logs/run_sets.log 2>&1 &
#   tail -f /workspace/logs/run_sets.log          # progreso;  bash scripts/runpod/status.sh  # detalle
#
# Termina con la línea «TERMINADO» y deja $W/results_<conjunto>.tgz. NO para el pod: pararlo a mano al terminar
# (la clave de API que RunPod pone dentro del pod no tiene permiso para pararlo).
set -uo pipefail
source "$(dirname "$0")/common.sh"
SETS=("$@"); [ ${#SETS[@]} -gt 0 ] || die "uso: run_sets.sh A [B ...]"
for s in "${SETS[@]}"; do case "$s" in A|B) ;; *) die "conjunto no válido para el estudio: $s" ;; esac; done
cd "$REPO"
"$PY" scripts/freeze_protocol.py --check --prepared "$PREPARED" | grep -q '"frozen": true' || die "el protocolo no está congelado en $REPO"

pending() {  # tareas pendientes de <conjunto> <modelo> en su copia (-1 si aún no hay base)
  "$PY" - "$WORKERS/$1/$(slug "$2")/experiments/$PREPARED/$1/$(slug "$2")/results.sqlite3" <<'EOF'
import pathlib, sqlite3, sys
path = pathlib.Path(sys.argv[1])
if not path.is_file():
    print(-1)
else:
    connection = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)
    print(dict(connection.execute('SELECT status, COUNT(*) FROM tasks GROUP BY status')).get('pending', 0))
EOF
}

worker() {  # un modelo: cada conjunto en orden, hasta 3 intentos por conjunto
  local model=$1 set_name attempt left
  for set_name in "${SETS[@]}"; do
    for attempt in 1 2 3; do
      echo "$(date -u +%H:%M) $model $set_name: intento $attempt"
      bash "$REPO/scripts/runpod/launch.sh" "$set_name" "$model" >/dev/null
      sleep 30
      while running "$set_name" "$model"; do sleep 60; done
      left=$(pending "$set_name" "$model")
      [ "$left" = 0 ] && { echo "$(date -u +%H:%M) $model $set_name: completo"; break; }
      echo "$(date -u +%H:%M) AVISO: $model $set_name terminó con $left pendientes; ver $LOGS/$set_name-$(slug "$model").log"
    done
  done
}

say "Inicio $(date -u) · conjuntos: ${SETS[*]} · commit $(git rev-parse --short HEAD)"
while IFS= read -r model; do
  worker "$model" > "$LOGS/chain-$(slug "$model").log" 2>&1 &
done < <(all_models)
wait
say "Generación terminada $(date -u)"
bash "$REPO/scripts/runpod/status.sh"
for set_name in "${SETS[@]}"; do
  bash "$REPO/scripts/runpod/collect.sh" "$set_name"
  while IFS= read -r model; do
    "$PY" scripts/run_study.py evaluate --prepared "$PREPARED" --set "$set_name" --model "$model" \
      > "$LOGS/eval-$set_name-$(slug "$model").log" 2>&1 || echo "AVISO: evaluación de $model en $set_name falló"
  done < <(all_models)
  tar czf "$W/results_$set_name.tgz" "experiments/$PREPARED/$set_name" "results/study/$PREPARED/eval_$set_name"
  sha256sum "$W/results_$set_name.tgz"
done
say "TERMINADO $(date -u). Parar el pod y traer $W/results_*.tgz con runpodctl send."
