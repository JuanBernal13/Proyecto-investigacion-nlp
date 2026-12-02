"""Orquestador de ejecuciones con rutas fijas; delega en run_inference, evaluate_results y analyze_results.

  python scripts/run_study.py plan     --prepared v1                     # tareas por modelo y conjunto
  python scripts/run_study.py infer    --prepared v1 --model M --set A   # reanuda si ya existe
  python scripts/run_study.py evaluate --prepared v1 --model M --set A
  python scripts/run_study.py status   --prepared v1                     # progreso de todo
  python scripts/run_study.py analyze  --prepared v1                     # una vez todo evaluado
  python scripts/run_study.py tokenization --prepared v1                 # covariables de tokenización

--set pilot usa las condiciones del piloto (configs/inference.json) y no exige protocolo congelado.
Rutas: experiments/<prepared>/<set>/<modelo>/ (inferencia) y results/study/<prepared>/eval_<set>/<modelo>/
(evaluación), ignoradas por git porque contienen salidas sobre problemas de prueba; results/analysis_<prepared>/
(análisis agregado, sin texto).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
SETS = ('pilot', 'A', 'B')


def slug(model: str) -> str:
    """Convierte un identificador de Hugging Face en nombre de carpeta.

    Args:
        model: Identificador ``organización/modelo``.

    Returns:
        El identificador con ``/`` sustituido por ``__``.
    """
    return model.replace('/', '__')


def models() -> list[str]:
    """Lista los identificadores de los modelos de ``configs/models.json``.

    Returns:
        Identificadores de Hugging Face, en el orden del registro.
    """
    return [m['id'] for m in json.loads((ROOT / 'configs/models.json').read_text(encoding='utf-8'))['models']]


def conditions(prepared: str, set_name: str) -> Path | None:
    """Localiza el directorio de condiciones de un conjunto.

    Args:
        prepared: Nombre de la preparación del estudio.
        set_name: Conjunto: ``pilot``, ``A`` o ``B``.

    Returns:
        Ruta del directorio del conjunto, o ``None`` para ``pilot`` (que usa el directorio de la configuración).
    """
    if set_name == 'pilot':
        return None
    study = json.loads((ROOT / 'configs/study.json').read_text(encoding='utf-8'))
    return ROOT / study['generated_dir'] / prepared / f'set_{set_name}'


def paths(prepared: str, set_name: str, model: str) -> tuple[Path, Path]:
    """Calcula las carpetas de inferencia y de evaluación de una combinación preparación, conjunto y modelo.

    Args:
        prepared: Nombre de la preparación del estudio.
        set_name: Conjunto: ``pilot``, ``A`` o ``B``.
        model: Identificador del modelo.

    Returns:
        Tupla ``(carpeta de inferencia, carpeta de evaluación)``.
    """
    return (ROOT / 'experiments' / prepared / set_name / slug(model),
            ROOT / 'results/study' / prepared / f'eval_{set_name}' / slug(model))


def call(script: str, *arguments: str) -> int:
    """Ejecuta un script de ``scripts/`` en un subproceso con el mismo intérprete, desde la raíz del repositorio.

    Args:
        script: Nombre del archivo dentro de ``scripts/``.
        *arguments: Argumentos de línea de comandos para el script.

    Returns:
        Código de salida del subproceso.
    """
    command = [sys.executable, str(ROOT / 'scripts' / script), *arguments]
    print('$ ' + ' '.join(command), file=sys.stderr, flush=True)
    return subprocess.call(command, cwd=ROOT)


def progress(database: Path, table: str) -> dict[str, int] | None:
    """Cuenta el avance almacenado en una base SQLite, abierta en solo lectura.

    Args:
        database: Ruta de la base de datos.
        table: ``tasks`` para contar tareas por estado; cualquier otro valor cuenta filas de ``evaluations``.

    Returns:
        Recuento por estado (``tasks``) o ``{'evaluated': n}``; ``None`` si la base no existe.
    """
    if not database.is_file():
        return None
    connection = sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True)
    try:
        if table == 'tasks':
            return dict(connection.execute('SELECT status, COUNT(*) FROM tasks GROUP BY status'))
        return {'evaluated': connection.execute('SELECT COUNT(*) FROM evaluations').fetchone()[0]}
    finally:
        connection.close()


def plan(prepared: str) -> dict[str, Any]:
    """Cuenta las generaciones aplicables por conjunto y modelo para los conjuntos A y B.

    Args:
        prepared: Nombre de la preparación del estudio.

    Returns:
        Diccionario con las generaciones por conjunto y modelo (``generations``) y su suma (``total_generations``).
    """
    from run_inference import load_config, prepare_plan
    config, registry = load_config(ROOT)
    out: dict[str, Any] = {}
    total = 0
    for set_name in ('A', 'B'):
        for model in registry:
            tasks, _ = prepare_plan(ROOT, config, model, conditions(prepared, set_name))
            applicable = sum(t['applicable'] for t in tasks)
            total += applicable
            out.setdefault(set_name, {})[model['id']] = applicable
    return {'generations': out, 'total_generations': total}


def main() -> int:
    """Punto de entrada de la línea de comandos con los subcomandos ``plan``, ``infer``, ``evaluate``,
    ``status``, ``analyze`` y ``tokenization``.

    Returns:
        0 si termina bien; en ``infer``, ``evaluate``, ``analyze`` y ``tokenization``, el código de salida del script
        delegado; 1 si ``analyze`` no encuentra evaluaciones.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=['plan', 'infer', 'evaluate', 'status', 'analyze', 'tokenization'])
    parser.add_argument('--prepared', required=True)
    parser.add_argument('--model')
    parser.add_argument('--set', choices=SETS)
    parser.add_argument('--limit', type=int, default=100000, help='Máximo de generaciones nuevas en esta invocación')
    parser.add_argument('--allow-download', action='store_true')
    parser.add_argument('--allow-unfrozen', action='store_true', help='Ensayos sin protocolo congelado (no confirmatorio)')
    args = parser.parse_args()
    if args.command == 'plan':
        print(json.dumps(plan(args.prepared), indent=2))
        return 0
    if args.command == 'status':
        report = {s: {m: {'inference': progress(paths(args.prepared, s, m)[0] / 'results.sqlite3', 'tasks'),
                          'evaluation': progress(paths(args.prepared, s, m)[1] / 'evaluation.sqlite3', 'evaluations')}
                      for m in models()} for s in SETS}
        print(json.dumps(report, indent=2))
        return 0
    if args.command == 'tokenization':
        code = 0
        for set_name in ('A', 'B'):
            directory = conditions(args.prepared, set_name)
            code |= call('measure_tokenization.py', '--output-dir', str(directory.parent / f'tokenization_{set_name}'),
                         '--conditions-dir', str(directory.relative_to(ROOT)))
        return code
    if args.command == 'analyze':
        pairs = []
        for model in models():
            for set_name in ('A', 'B'):  # A antes que B: en variantes repetidas se conserva la de A
                inference, evaluation = paths(args.prepared, set_name, model)
                if (evaluation / 'evaluation.sqlite3').is_file():
                    pairs += ['--input', str(inference / 'results.sqlite3'), str(evaluation / 'evaluation.sqlite3')]
        if not pairs:
            print('No hay evaluaciones del estudio', file=sys.stderr)
            return 1
        return call('analyze_results.py', *pairs, '--output-dir', f'results/analysis_{args.prepared}')
    if not (args.model and args.set):
        parser.error('infer y evaluate requieren --model y --set')
    inference, evaluation = paths(args.prepared, args.set, args.model)
    directory = conditions(args.prepared, args.set)
    extra = ['--conditions-dir', str(directory.relative_to(ROOT))] if directory else []
    if args.command == 'infer':
        inference.parent.mkdir(parents=True, exist_ok=True)
        resume = ['--resume'] if (inference / 'results.sqlite3').is_file() else []
        flags = (['--allow-download'] if args.allow_download else []) + (['--allow-unfrozen'] if args.allow_unfrozen else [])
        return call('run_inference.py', '--execute', '--model', args.model, '--output-dir', str(inference.relative_to(ROOT)),
                    '--limit', str(args.limit), *resume, *extra, *flags)
    evaluation.parent.mkdir(parents=True, exist_ok=True)
    resume = ['--resume'] if (evaluation / 'evaluation.sqlite3').is_file() else []
    return call('evaluate_results.py', '--evaluate', '--input-db', str((inference / 'results.sqlite3').relative_to(ROOT)),
                '--output-dir', str(evaluation.relative_to(ROOT)), *resume, *extra)


if __name__ == '__main__':
    raise SystemExit(main())
