"""Ejecuta el plan de análisis (docs/plan_de_analisis.md) sobre inferencias evaluadas.

  python scripts/analyze_results.py \
      --input experiments/olmo_v1/results.sqlite3 results/olmo_eval_v1/evaluation.sqlite3 \
      --input experiments/llama_v1/results.sqlite3 results/llama_eval_v1/evaluation.sqlite3 \
      ... --output-dir results/analysis_v1

Escribe en un directorio NUEVO: results.json, analysis_table.csv y manifest.json (hashes de entradas,
código, configuración y plan). Mientras el protocolo no esté congelado, el resultado se marca como
no confirmatorio.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from src.analysis import data, plan  # noqa: E402
from src.study.protocol import status as protocol_status  # noqa: E402
from src.transformations.core import require  # noqa: E402
from prepare_pilot_conditions import sha256, write_json  # noqa: E402


def run_confirmatory(inference_db: Path) -> bool:
    """La ejecución se lanzó sobre un conjunto del estudio, con protocolo congelado y revisiones completas."""
    import sqlite3
    connection = sqlite3.connect(inference_db.resolve().as_uri() + '?mode=ro', uri=True)
    try:
        identity = json.loads(dict(connection.execute('SELECT key, value FROM run'))['identity'])
    finally:
        connection.close()
    return identity.get('confirmatory') is True


CODE = ('src/analysis/__init__.py', 'src/analysis/data.py', 'src/analysis/stats.py', 'src/analysis/plan.py',
        'src/analysis/power.py', 'scripts/analyze_results.py', 'configs/analysis.json', 'configs/models.json')


def clean(value: Any) -> Any:
    """JSON estricto: NaN/inf -> None; tipos numpy -> Python."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if hasattr(value, 'item'):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def main() -> int:
    """Ejecuta el plan de análisis sobre pares de bases de inferencia y evaluación y escribe los resultados.

    Lee ``configs/analysis.json`` y ``configs/models.json``, carga la tabla de análisis, ejecuta el plan y
    escribe ``analysis_table.csv``, ``results.json`` y ``manifest.json`` en un directorio nuevo. El resultado
    solo se marca como confirmatorio si el protocolo está congelado y todas las ejecuciones lo son.

    Returns:
        Código de salida del proceso: 0 si se escribió el análisis, 1 si ocurrió un error.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input', nargs=2, action='append', required=True, metavar=('INFERENCE_DB', 'EVALUATION_DB'),
                        type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    try:
        output = ROOT / args.output_dir
        require(not output.exists(), f'{output} ya existe; usar un directorio nuevo')
        config = json.loads((ROOT / 'configs/analysis.json').read_text(encoding='utf-8'))
        registry = json.loads((ROOT / 'configs/models.json').read_text(encoding='utf-8'))['models']
        pairs = [(ROOT / a, ROOT / b) for a, b in args.input]
        before = {str(p): sha256(p) for pair in pairs for p in pair}
        table = data.load(pairs, registry)
        results = plan.run(table, config, [m['id'] for m in registry])
        require(before == {str(p): sha256(p) for pair in pairs for p in pair}, 'Las bases cambiaron durante el análisis')
        output.mkdir(parents=True, exist_ok=False)
        table.to_csv(output / 'analysis_table.csv', index=False)
        lock = protocol_status(ROOT)
        frozen = bool(lock['frozen']) and all(run_confirmatory(a) for a, _ in pairs)
        write_json(output / 'results.json', clean({**results, 'confirmatory': frozen}))
        write_json(output / 'manifest.json', {
            'schema_version': 1, 'timestamp_utc': datetime.now(timezone.utc).isoformat(),
            'confirmatory': frozen,
            'notice': None if frozen else 'No confirmatorio: protocolo sin congelar o ejecuciones de ensayo',
            'protocol_lock': lock,
            'inputs': before, 'code_hashes': {name: sha256(ROOT / name) for name in CODE},
            'plan_sha256': sha256(ROOT / config['plan']),
            'outputs': {name: sha256(output / name) for name in ('results.json', 'analysis_table.csv')}})
        print(json.dumps({'status': 'written', 'output': str(output), 'confirmatory': frozen}, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({'status': 'failed', 'error': f'{type(exc).__name__}: {exc}'}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
