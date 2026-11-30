#!/usr/bin/env bash
# Prepara un pod de RunPod (Linux + GPU NVIDIA) para el estudio. Se puede repetir sin riesgo.
#
#   git clone -b forced-segmentation https://github.com/JuanBernal13/Proyecto-investigacion-nlp.git /workspace/repo
#   bash /workspace/repo/scripts/runpod/setup_pod.sh
#
# Variables opcionales: HF_TOKEN (necesario para Llama-3.2), REPO_URL, BRANCH, WORKSPACE.
set -euo pipefail
source "$(dirname "$0")/common.sh"
REPO_URL=${REPO_URL:-https://github.com/JuanBernal13/Proyecto-investigacion-nlp.git}
BRANCH=${BRANCH:-forced-segmentation}

say "GPU"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || die "sin GPU NVIDIA visible"

say "uv y Python 3.11"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -x "$PY" ] || uv venv --seed --python 3.11 "$VENV"

say "Repositorio ($BRANCH)"
[ -d "$REPO/.git" ] || git clone --branch "$BRANCH" "$REPO_URL" "$REPO"
git -C "$REPO" pull --ff-only
git -C "$REPO" log --oneline -1

say "Dependencias (requirements.txt, PyTorch 2.6.0+cu126)"
# unsafe-best-match = mismo criterio que pip con --extra-index-url (uv por defecto prioriza el índice extra).
uv pip install --python "$PY" --index-strategy unsafe-best-match -r "$REPO/requirements.txt"
"$PY" -c "import torch; assert torch.cuda.is_available(), 'CUDA no disponible en PyTorch'; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"

cd "$REPO"
say "Conjuntos de prueba (fuentes_test/)"
"$PY" scripts/fetch_sources.py
"$PY" scripts/fetch_sources.py --check

say "Conjuntos preparados ($PREPARED)"
if [ -d "data/study/generated/$PREPARED" ]; then
  "$PY" scripts/prepare_study.py --verify "$PREPARED"
else
  echo "FALTA data/study/generated/$PREPARED. Desde tu máquina: bash scripts/runpod/push_data.sh <IP> <PUERTO>"
fi

say "Hugging Face"
if [ -n "${HF_TOKEN:-}" ]; then echo "HF_TOKEN definido (necesario para Llama-3.2)"; else echo "AVISO: HF_TOKEN no definido; Llama-3.2 no se podrá descargar"; fi

say "Pruebas"
"$PY" -m pytest tests -q 2>&1 | tail -3

say "Listo. Siguiente paso: bash scripts/runpod/preflight.sh"
