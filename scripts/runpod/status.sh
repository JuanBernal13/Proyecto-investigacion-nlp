#!/usr/bin/env bash
# Progreso de todas las ejecuciones del pod, uso de la GPU y última línea de cada registro.
#
#   bash scripts/runpod/status.sh            # una vez
#   watch -n 60 bash scripts/runpod/status.sh
set -uo pipefail
source "$(dirname "$0")/common.sh"
nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null
printf '\n%-6s %-40s %-9s %9s %9s %9s\n' SET MODELO ESTADO HECHAS PENDIENT. TOTAL
for wt in "$WORKERS"/*/*; do
  [ -d "$wt" ] || continue
  set_name=$(basename "$(dirname "$wt")"); s=$(basename "$wt"); model=${s//__//}
  db="$wt/experiments/$PREPARED/$set_name/$s/results.sqlite3"
  running=$(pgrep -f -- "--set $set_name --model $model" >/dev/null && echo corriendo || echo parado)
  "$PY" - "$db" "$set_name" "$model" "$running" <<'EOF'
import sqlite3, sys, pathlib
db, set_name, model, running = sys.argv[1:]
counts = {}
if pathlib.Path(db).is_file():
    con = sqlite3.connect(pathlib.Path(db).resolve().as_uri() + '?mode=ro', uri=True)
    counts = dict(con.execute('SELECT status, COUNT(*) FROM tasks GROUP BY status'))
    con.close()
applicable = sum(v for k, v in counts.items() if k != 'not_applicable')
done = counts.get('generated', 0)
other = {k: v for k, v in counts.items() if k not in ('generated', 'pending', 'not_applicable')}
print(f"{set_name:6} {model:40} {running:9} {done:9} {counts.get('pending', 0):9} {applicable:9} {other or ''}")
EOF
done
echo
for log in "$LOGS"/*.log; do [ -f "$log" ] && printf '%s: %s\n' "$(basename "$log")" "$(tail -n 1 "$log" | cut -c1-150)"; done
