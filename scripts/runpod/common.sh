# Variables y funciones comunes de los scripts de RunPod. Se carga con `source`, no se ejecuta.
# Todo vive en $W (/workspace en RunPod: el disco del pod, que sobrevive a parar y reanudar el pod).

W=${WORKSPACE:-/workspace}
REPO=$W/repo                 # copia principal: preflight, recogida de resultados y evaluación
WORKERS=$W/workers           # una copia (git worktree) por ejecución: <conjunto>/<modelo>
LOGS=$W/logs
VENV=$W/venv
PREPARED=${PREPARED:-v2}
export HF_HOME=${HF_HOME:-$W/hf}
export PATH="$HOME/.local/bin:$PATH"
PY="$VENV/bin/python"

say() { printf '\n== %s\n' "$*"; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

# Los cuatro modelos, en el orden de configs/models.json.
all_models() { "$PY" -c "import json;[print(m['id']) for m in json.load(open('$REPO/configs/models.json'))['models']]"; }

slug() { printf '%s' "${1//\//__}"; }

# ¿Hay una inferencia en marcha para <conjunto> <modelo>? Solo cuenta el proceso de run_study.py infer: otros comandos
# cuya línea contenga el mismo texto (p. ej. una evaluación del mismo modelo) no deben parecer una inferencia viva.
running() { pgrep -f -- "[r]un_study.py infer --prepared $PREPARED --set $1 --model $2( |$)" >/dev/null; }
