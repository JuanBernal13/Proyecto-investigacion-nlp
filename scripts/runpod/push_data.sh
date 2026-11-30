#!/usr/bin/env bash
# DESDE TU MÁQUINA: sube data/study/generated/<prep>/ al pod (no está en git: contiene enunciados de prueba).
#
#   bash scripts/runpod/push_data.sh <IP> <PUERTO> [clave_ssh]
set -euo pipefail
HOST=${1:?uso: push_data.sh <IP> <PUERTO> [clave_ssh]}; PORT=${2:?falta el puerto}; KEY=${3:-$HOME/.ssh/id_ed25519_runpod}
PREPARED=${PREPARED:-v2}
cd "$(dirname "$0")/../.."
[ -d "data/study/generated/$PREPARED" ] || { echo "No existe data/study/generated/$PREPARED en esta máquina" >&2; exit 1; }
SSH="ssh -p $PORT -i $KEY -o StrictHostKeyChecking=accept-new"
$SSH "root@$HOST" "mkdir -p /workspace/repo/data/study/generated"
rsync -av -e "$SSH" "data/study/generated/$PREPARED" "root@$HOST:/workspace/repo/data/study/generated/"
echo "Subido. En el pod: cd /workspace/repo && /workspace/venv/bin/python scripts/prepare_study.py --verify $PREPARED"
