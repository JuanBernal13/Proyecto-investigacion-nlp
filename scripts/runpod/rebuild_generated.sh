#!/usr/bin/env bash
# EN EL POD, alternativa a push_data.sh cuando el pod no tiene IP pública (sin SSH directo no hay rsync):
# reconstruye data/study/generated/<prep>/ a partir de las revisiones del repositorio, sin subir archivos.
#
#   bash scripts/runpod/rebuild_generated.sh       # después de preflight.sh (necesita los 4 tokenizadores)
#
# prepare_study.py --name se niega si el registro ya existe, así que se genera en una copia temporal sin el
# registro. El único dato aleatorio de la generación es el UUID de run_id (uuid4); se reutiliza el del registro
# llamando a write() del script sin modificar (está fijado por hash en el registro). Después, --verify en la copia
# principal exige que todo coincida byte a byte con el registro con commit.
set -euo pipefail
source "$(dirname "$0")/common.sh"
TMP="$W/tmp_prepare_$PREPARED"
cd "$REPO"
[ -f "data/study/prepared/$PREPARED.json" ] || die "no existe data/study/prepared/$PREPARED.json en el commit actual"
[ ! -e "data/study/generated/$PREPARED" ] || die "ya existe data/study/generated/$PREPARED; borrarla a mano si hay que rehacerla"
git worktree remove --force "$TMP" 2>/dev/null || rm -rf "$TMP"
git worktree add --detach "$TMP" HEAD >/dev/null
cp -a fuentes_test "$TMP/"
rm "$TMP/data/study/prepared/$PREPARED.json"
say "Generando $PREPARED en una copia temporal"
(cd "$TMP" && "$PY" - "$REPO/data/study/prepared/$PREPARED.json" "$PREPARED" <<'EOF'
import importlib.util, json, sys
from pathlib import Path
record, name = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8')), sys.argv[2]
prefix = f'study-{name}-'
assert record['run_id'].startswith(prefix) and not record['drafts_used'], 'registro inesperado'
spec = importlib.util.spec_from_file_location('prepare_study', 'scripts/prepare_study.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.uuid4 = lambda: record['run_id'][len(prefix):]
result = module.write(Path.cwd(), name, False)
print(json.dumps({'status': result['status'], 'problems': {k: v['problems'] for k, v in result['summary'].items()}}))
EOF
)
mkdir -p data/study/generated
mv "$TMP/data/study/generated/$PREPARED" "data/study/generated/$PREPARED"
git worktree remove --force "$TMP"
say "Verificando contra data/study/prepared/$PREPARED.json"
"$PY" scripts/prepare_study.py --verify "$PREPARED"
