#!/usr/bin/env bash
# Junta en la copia principal ($REPO/experiments/...) los resultados de las ejecuciones terminadas de un conjunto,
# con la misma ruta relativa que usa run_study.py. No toca las que siguen en marcha ni sobrescribe nada.
#
#   bash scripts/runpod/collect.sh pilot|A|B
set -euo pipefail
source "$(dirname "$0")/common.sh"
SET=${1:?uso: collect.sh pilot|A|B}
for wt in "$WORKERS/$SET"/*; do
  [ -d "$wt" ] || continue
  s=$(basename "$wt"); model=${s//__//}
  src="$wt/experiments/$PREPARED/$SET/$s"; dst="$REPO/experiments/$PREPARED/$SET/$s"
  if pgrep -f -- "--set $SET --model $model" >/dev/null; then say "$model: sigue en marcha, no se copia"; continue; fi
  [ -f "$src/results.sqlite3" ] || { say "$model: sin resultados"; continue; }
  if [ -e "$dst" ]; then
    cmp -s "$src/results.sqlite3" "$dst/results.sqlite3" && { say "$model: ya copiado"; continue; }
    die "$dst ya existe y es distinto; revisar a mano"
  fi
  mkdir -p "$(dirname "$dst")"; cp -a "$src" "$dst"
  say "$model: copiado a $dst"
done
