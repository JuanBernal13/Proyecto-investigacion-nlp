"""Validación del análisis con datos simulados (plan §10.3): cobertura, error tipo I y potencia.

Escenarios: H1 (S_R2L − O, permutación) y H2 (diferencia de diferencias N − B, bootstrap), con efecto
verdadero 0 y 5 puntos. La cobertura del IC 95 % debe quedar dentro de 0,95 ± 2,5 errores Monte Carlo;
la tasa de rechazo con efecto 0, dentro de 0,05 ± 2,5 errores Monte Carlo.

  python scripts/validate_analysis.py --output-dir results/analysis_validation_v1
  python scripts/validate_analysis.py --output-dir /tmp/x --reps 50 --n-boot 500   # rápido
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from math import sqrt
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from src.analysis.simulate import Scenario, coverage, with_effect  # noqa: E402
from src.transformations.core import require  # noqa: E402
from prepare_pilot_conditions import sha256, write_json  # noqa: E402

CODE = ('src/analysis/stats.py', 'src/analysis/simulate.py', 'scripts/validate_analysis.py')


def scenarios(problems: int) -> list[dict[str, Any]]:
    """Define los escenarios de simulación para validar H1 y H2.

    Args:
        problems: Número de problemas simulados por escenario.

    Returns:
        Lista de diccionarios con ``name``, ``scenario``, ``arms``, ``models``, ``weights``, ``test``
        (``permutation`` o ``bootstrap``) y ``null`` (``True`` si el efecto verdadero del contraste es 0).
    """
    base = Scenario(problems=problems)
    chunked = [m for m, f, _ in base.models if f == 'chunked']
    digit = [m for m, f, _ in base.models if f == 'digit']
    h1 = Scenario(problems=problems, conditions=('O', 'S_R2L'))
    h2 = Scenario(problems=problems, conditions=('B', 'N'))
    did = [0.5, 0.5, -0.5, -0.5]
    return [
        {'name': 'H1_null', 'scenario': h1, 'arms': ('O', 'S_R2L'), 'models': chunked, 'weights': [0.5, 0.5],
         'test': 'permutation', 'null': True},
        {'name': 'H1_5pp', 'scenario': with_effect(h1, 'chunked', ('O', 'S_R2L'), 0.05), 'arms': ('O', 'S_R2L'),
         'models': chunked, 'weights': [0.5, 0.5], 'test': 'permutation', 'null': False},
        # H2 nulo con efecto de formato común (3 puntos en ambas familias): la interacción verdadera es 0.
        {'name': 'H2_null_common_format', 'arms': ('B', 'N'), 'models': chunked + digit, 'weights': did,
         'scenario': with_effect(with_effect(h2, 'chunked', ('B', 'N'), 0.03), 'digit', ('B', 'N'), 0.03),
         'test': 'bootstrap', 'null': True},
        {'name': 'H2_5pp', 'arms': ('B', 'N'), 'models': chunked + digit, 'weights': did,
         'scenario': with_effect(h2, 'chunked', ('B', 'N'), 0.05), 'test': 'bootstrap', 'null': False},
    ]


def main() -> int:
    """Punto de entrada: simula, mide cobertura y error tipo I, y escribe ``validation.json``.

    Falla si el directorio de salida ya existe. Cada escenario se comprueba contra una tolerancia de
    2,5 errores Monte Carlo; los resultados parciales se imprimen por stderr.

    Returns:
        Código de salida: 0 si todas las comprobaciones pasan, 2 si alguna falla, 1 si hubo un error.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--reps', type=int, default=500)
    parser.add_argument('--problems', type=int, default=600)
    parser.add_argument('--n-boot', type=int, default=2000)
    parser.add_argument('--n-perm', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=2026)
    args = parser.parse_args()
    output = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    try:
        require(not output.exists(), f'{output} ya existe; usar un directorio nuevo')
        tolerance = 2.5 * sqrt(0.95 * 0.05 / args.reps)
        alpha_tolerance = 2.5 * sqrt(0.05 * 0.95 / args.reps)
        report = []
        for item in scenarios(args.problems):
            start = time.perf_counter()
            result = coverage(item['scenario'], item['arms'], item['models'], item['weights'], reps=args.reps,
                              n_boot=args.n_boot, n_perm=args.n_perm, seed=args.seed, test=item['test'])
            checks = {'coverage_ok': abs(result['coverage95'] - 0.95) <= tolerance}
            if item['null']:
                checks['type_i_ok'] = abs(result['rejection_rate_005'] - 0.05) <= alpha_tolerance
            report.append({'name': item['name'], **result, 'checks': checks,
                           'seconds': round(time.perf_counter() - start, 1)})
            print(json.dumps(report[-1], ensure_ascii=False), file=sys.stderr, flush=True)
        passed = all(all(r['checks'].values()) for r in report)
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / 'validation.json', {
            'schema_version': 1, 'timestamp_utc': datetime.now(timezone.utc).isoformat(),
            'status': 'passed' if passed else 'failed', 'settings': vars(args) | {'output_dir': str(args.output_dir)},
            'tolerances': {'coverage': tolerance, 'type_i': alpha_tolerance},
            'code_hashes': {name: sha256(ROOT / name) for name in CODE}, 'scenarios': report})
        print(json.dumps({'status': 'passed' if passed else 'failed', 'output': str(output)}, indent=2))
        return 0 if passed else 2
    except Exception as exc:
        print(json.dumps({'status': 'failed', 'error': f'{type(exc).__name__}: {exc}'}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
