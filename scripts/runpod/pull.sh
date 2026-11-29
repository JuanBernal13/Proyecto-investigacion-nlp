#!/usr/bin/env bash
# DESDE TU MÁQUINA: descarga del pod los informes de preflight y los resultados ya recogidos (collect.sh).
# No borra ni sobrescribe nada local que sea distinto (rsync --ignore-existing).
#
#   bash scripts/runpod/pull.sh <IP> <PUERTO> [clave_ssh]
set -euo pipefail
HOST=${1:?uso: pull.sh <IP> <PUERTO> [clave_ssh]}; PORT=${2:?falta el puerto}; KEY=${3:-$HOME/.ssh/id_ed25519_runpod}
cd "$(dirname "$0")/../.."
SSH="ssh -p $PORT -i $KEY -o StrictHostKeyChecking=accept-new"
mkdir -p results/preflight experiments
rsync -av --ignore-existing -e "$SSH" "root@$HOST:/workspace/repo/results/preflight/" results/preflight/
rsync -av --ignore-existing -e "$SSH" "root@$HOST:/workspace/repo/experiments/" experiments/
echo "Hecho. Evaluar aquí: python scripts/run_study.py evaluate --prepared v1 --set <conjunto> --model <modelo>"
