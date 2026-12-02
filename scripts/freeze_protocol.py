"""Congela el protocolo (plan §12): comprueba requisitos y escribe configs/protocol_lock.json.

  python scripts/freeze_protocol.py --check                # lista de requisitos y estado
  python scripts/freeze_protocol.py --freeze --prepared v1 # congela si todo se cumple

Requisitos:
  1. Revisiones humanas completas y válidas (review_tool.py validate --require-complete).
  2. Conjunto preparado sin borradores, con set_A y set_B íntegros (prepare_study.py --name v1).
  3. Comprobación previa en GPU (gpu_preflight.py) de los cuatro modelos, en CUDA y con veredicto pass.
  4. bf16_models de configs/analysis.json coincide con los modelos que declaran cuda_dtype=bfloat16.
  5. Validación del análisis superada (results/analysis_validation_v1).
Después: hacer commit del archivo de bloqueo y etiquetar el commit (git tag protocol-v1).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from src.study.protocol import LOCK, locked_files, sha256, status, verify_study_set  # noqa: E402


def load(path: str) -> Any:
    """Lee un archivo JSON del repositorio.

    Args:
        path: Ruta relativa a la raíz del repositorio.

    Returns:
        El contenido decodificado.
    """
    return json.loads((ROOT / path).read_text(encoding='utf-8'))


def requirements(prepared: str | None) -> dict[str, dict[str, Any]]:
    """Evalúa los cinco requisitos para congelar el protocolo.

    Cubre revisiones humanas, conjunto preparado, comprobación previa en GPU de cada modelo, coherencia de
    ``bf16_models`` y validación del análisis. Los errores al evaluar un requisito se informan, no se propagan.

    Args:
        prepared: Nombre del conjunto preparado, o ``None`` si no se indicó (el requisito 2 falla).

    Returns:
        Diccionario requisito -> ``{"ok": bool, "detail": ...}``.
    """
    out: dict[str, dict[str, Any]] = {}
    try:
        import review_tool
        result = review_tool.cmd_validate(review_tool.Context(ROOT), True)
        out['1_reviews_complete'] = {'ok': result['status'] == 'valid', 'detail': {k: result[k] for k in ('completed', 'pending', 'missing_drafts')}
                                     | {'errors': result['errors'][:5]}}
    except Exception as exc:
        out['1_reviews_complete'] = {'ok': False, 'detail': f'{type(exc).__name__}: {exc}'}
    if prepared is None:
        out['2_prepared_set'] = {'ok': False, 'detail': 'indicar --prepared <nombre>'}
    else:
        try:
            record = load(f'data/study/prepared/{prepared}.json')
            study = load('configs/study.json')
            for name in ('A', 'B'):
                verify_study_set(ROOT, ROOT / study['generated_dir'] / prepared / f'set_{name}')
            out['2_prepared_set'] = {'ok': record['confirmatory_ready'] and not record['drafts_used'],
                                     'detail': {k: v['problems'] for k, v in record['summary'].items()}}
        except Exception as exc:
            out['2_prepared_set'] = {'ok': False, 'detail': f'{type(exc).__name__}: {exc}'}
    models = load('configs/models.json')['models']
    reports = {}
    for model in models:
        path = ROOT / 'results/preflight' / f"{model['id'].replace('/', '__')}.json"
        if not path.is_file():
            reports[model['id']] = 'falta'
            continue
        report = json.loads(path.read_text(encoding='utf-8'))
        dtype_ok = report['dtype'] == f"torch.{model.get('cuda_dtype', 'float16')}"
        reports[model['id']] = (report['verdict'] if report['counts_for_freeze'] and dtype_ok
                                else 'no válido (CPU o dtype distinto del configurado)')
    out['3_gpu_preflight'] = {'ok': all(v == 'pass' for v in reports.values()), 'detail': reports}
    bf16 = sorted(m['id'] for m in models if m.get('cuda_dtype') == 'bfloat16')
    out['4_bf16_consistent'] = {'ok': sorted(load('configs/analysis.json')['bf16_models']) == bf16, 'detail': bf16}
    validation = ROOT / 'results/analysis_validation_v1/validation.json'
    out['5_analysis_validated'] = {'ok': validation.is_file() and load(str(validation.relative_to(ROOT)))['status'] == 'passed',
                                   'detail': str(validation.relative_to(ROOT))}
    return out


def main() -> int:
    """Comprueba los requisitos de congelación y, con ``--freeze``, escribe el archivo de bloqueo.

    Returns:
        Código de salida del proceso. Con ``--check``: 0 si todo está listo, 2 si no. Con ``--freeze``: 0 si
        se congeló, 1 si faltan requisitos o el bloqueo ya existe.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--check', action='store_true')
    group.add_argument('--freeze', action='store_true')
    parser.add_argument('--prepared')
    args = parser.parse_args()
    checks = requirements(args.prepared)
    ready = all(c['ok'] for c in checks.values())
    if args.check:
        print(json.dumps({'ready_to_freeze': ready, 'requirements': checks, 'lock': status(ROOT)}, ensure_ascii=False, indent=2))
        return 0 if ready else 2
    if not ready:
        print(json.dumps({'status': 'not_frozen', 'requirements': checks}, ensure_ascii=False, indent=2), file=sys.stderr)
        return 1
    if (ROOT / LOCK).exists():
        print(json.dumps({'status': 'failed', 'error': f'{LOCK} ya existe'}), file=sys.stderr)
        return 1
    head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip() or None
    files = {f: sha256(ROOT / f) for f in locked_files(ROOT, args.prepared)}
    lock = {'schema_version': 1, 'frozen_at': datetime.now(timezone.utc).isoformat(), 'prepared': args.prepared,
            'git_head_before_lock': head, 'plan': 'docs/plan_de_analisis.md', 'files': files}
    (ROOT / LOCK).write_text(json.dumps(lock, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'status': 'frozen', 'files': len(files), 'next': 'git add configs/protocol_lock.json && git commit && git tag protocol-v1'},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
