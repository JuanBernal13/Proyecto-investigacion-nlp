#!/usr/bin/env bash
# Comprobación previa en GPU (plan §10.1) de los cuatro modelos, uno tras otro. Descarga los pesos la primera vez.
# Escribe results/preflight/<modelo>.json; los informes que ya existen se saltan (el script nunca sobrescribe).
#
#   bash scripts/runpod/preflight.sh
set -euo pipefail
source "$(dirname "$0")/common.sh"
cd "$REPO"
for model in $(all_models); do
  out="results/preflight/$(slug "$model").json"
  if [ -f "$out" ]; then say "$model: ya existe $out, se salta"; continue; fi
  say "$model"
  # gpu_preflight.py sale con 2 si el veredicto no es pass: se anota y se sigue con el siguiente modelo.
  "$PY" scripts/gpu_preflight.py --model "$model" --allow-download || echo "AVISO: $model terminó con código $? (veredicto distinto de pass o error)"
done
say "Veredictos"
"$PY" - <<'EOF'
import json, pathlib
for p in sorted(pathlib.Path('results/preflight').glob('*.json')):
    r = json.loads(p.read_text())
    print(f"{p.stem:45} {r.get('verdict')!s:22} counts_for_freeze={r.get('counts_for_freeze')} max_peak_cuda_gb={r.get('max_peak_cuda_gb')}")
EOF
echo
echo "Los cuatro deben decir pass. Copiar a tu máquina con: bash scripts/runpod/pull.sh <IP> <PUERTO>"
