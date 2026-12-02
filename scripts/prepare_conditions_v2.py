"""Prepara o verifica conditions_v2: conditions_v1 con W emparejada en tokens con B.

O, B, N y D se copian sin cambios de conditions_v1 (verificado antes). W duplica solo tantos espacios
autorizados como tokens añade B al mismo problema, según tokenization_v1 (media de los cuatro modelos);
ver src/transformations/w_matched.py. W no es aplicable donde B no lo es.

  python scripts/prepare_conditions_v2.py --output-dir data/processed/conditions_v2
  python scripts/prepare_conditions_v2.py --verify-dir data/processed/conditions_v2

verify_conditions() verifica un directorio de condiciones de cualquier versión (v1 o v2).
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from src.transformations.w_matched import matched_w  # noqa: E402
from prepare_pilot_conditions import (AUDITS, INPUTS, read_jsonl, require, sha256, verify_artifacts,  # noqa: E402
                                      write_json, write_line)

V1 = 'data/processed/conditions_v1'
TOKENIZATION = 'data/processed/tokenization_v1'
CODE = ('scripts/prepare_conditions_v2.py', 'src/transformations/w_matched.py')
CONDITIONS = ('O', 'B', 'N', 'D', 'W')


def input_paths(root: Path) -> list[Path]:
    """Lista los archivos de entrada que determinan conditions_v2.

    Args:
        root: Raíz del repositorio.

    Returns:
        Rutas del manifiesto, entradas y auditorías de conditions_v1, del manifiesto y archivos de
        tokenization_v1 y del código de esta preparación.
    """
    manifest = json.loads((root / TOKENIZATION / 'manifest.json').read_text(encoding='utf-8'))
    paths = [root / V1 / name for name in ('manifest.json', INPUTS, AUDITS)]
    paths += [root / TOKENIZATION / 'manifest.json'] + [root / TOKENIZATION / e['file'] for e in manifest['models'].values()]
    return paths + [root / name for name in CODE]


def token_deltas(root: Path) -> dict[str, list[int]]:
    """tokens(B) − tokens(O) por problema, un valor por modelo de tokenization_v1."""
    manifest = json.loads((root / TOKENIZATION / 'manifest.json').read_text(encoding='utf-8'))
    deltas: dict[str, list[int]] = {}
    for entry in manifest['models'].values():
        path = root / TOKENIZATION / entry['file']
        require(sha256(path) == entry['file_sha256'], f'tokenization_v1 alterado: {entry["file"]}')
        rows = {r['variant_id']: r for r in read_jsonl(path)}
        for row in rows.values():
            if row['condition'] == 'B' and row['applicable']:
                deltas.setdefault(row['id'], []).append(row['input_tokens'] - rows[f"{row['id']}:O"]['input_tokens'])
    require(all(len(v) == len(manifest['models']) for v in deltas.values()), 'Diferencias B − O incompletas')
    return deltas


def build(root: Path, run_id: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Reconstruye en memoria las entradas y auditorías de conditions_v2.

    Copia O, B, N y D de conditions_v1 y reemplaza W por la variante emparejada en tokens con B.

    Args:
        root: Raíz del repositorio.
        run_id: Identificador de ejecución que se asigna a cada registro.

    Returns:
        Tupla con las entradas, las auditorías y el resumen por conjunto de datos.

    Raises:
        ValueError: Si conditions_v1 o tokenization_v1 están alterados o desalineados.
    """
    base = verify_artifacts(root, root / V1)
    inputs1, audits1 = read_jsonl(root / V1 / INPUTS), read_jsonl(root / V1 / AUDITS)
    deltas = token_deltas(root)
    originals = {r['id']: r['problem'] for r in inputs1 if r['condition'] == 'O'}
    inputs, audits, matched = [], [], []
    for row, audit in zip(inputs1, audits1, strict=True):
        require(row['variant_id'] == audit['variant_id'], 'Entradas y auditoría desalineadas en v1')
        if row['condition'] != 'W':
            inputs.append({**row, 'run_id': run_id})
            audits.append({**audit, 'run_id': run_id})
            continue
        w = matched_w(originals[row['id']], audit['edits'], deltas.get(row['id']))
        inputs.append({**row, 'run_id': run_id, 'problem': w['problem']})
        audits.append({**audit, 'run_id': run_id, 'applicable': w['applicable'],
                       'non_applicable_reason': w['non_applicable_reason'],
                       'changed_from_original': w['changed_from_original'], 'edits': w['edits'],
                       'output_problem_sha256': hashlib.sha256(w['problem'].encode('utf-8')).hexdigest(),
                       'w_rule': 'token_matched_to_B', 'w_target_tokens': w['w_target_tokens'],
                       'w_candidate_spaces': w['w_candidate_spaces'], 'w_doubled_spaces': w['w_doubled_spaces'],
                       'w_shortfall': w['w_shortfall']})
        matched.append(w)
    datasets = {}
    for dataset in ('GSM8K', 'MATH'):
        rows = [a for a in audits if a['dataset'] == dataset]
        datasets[dataset] = {
            'problems': len(rows) // 5,
            'applicable': {c: sum(a['applicable'] for a in rows if a['condition'] == c) for c in CONDITIONS},
            'non_applicable': dict(Counter(a['non_applicable_reason'] for a in rows if not a['applicable']))}
    summary = {'problems': len(originals), 'records': len(inputs), 'datasets': datasets,
               'derived_from_run_id': base['run_id'],
               'w_doubled_spaces': sum(w['w_doubled_spaces'] for w in matched),
               'w_target_tokens': sum(w['w_target_tokens'] or 0 for w in matched),
               'w_problems_with_shortfall': sum(1 for w in matched if w['w_shortfall'] > 0),
               'unchanged_conditions': ['O', 'B', 'N', 'D']}
    return inputs, audits, summary


def hashes(root: Path) -> dict[str, str]:
    """Calcula el SHA-256 de todas las entradas de conditions_v2.

    Args:
        root: Raíz del repositorio.

    Returns:
        Diccionario ruta relativa (con ``/``) -> hash.
    """
    return {str(p.relative_to(root)).replace('\\', '/'): sha256(p) for p in input_paths(root)}


def prepare(root: Path, output: Path) -> dict[str, Any]:
    """Genera conditions_v2 en un directorio nuevo.

    Args:
        root: Raíz del repositorio.
        output: Directorio de salida, que no debe existir.

    Returns:
        El manifiesto escrito en ``manifest.json``.

    Raises:
        ValueError: Si el directorio de salida ya existe o fallan las comprobaciones de ``build``.
    """
    require(not output.exists(), f'{output} ya existe; usar un directorio nuevo')
    run_id = f'conditions-v2-{uuid4()}'
    inputs, audits, summary = build(root, run_id)
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in ((INPUTS, inputs), (AUDITS, audits)):
        with (output / name).open('x', encoding='utf-8', newline='\n') as stream:
            for row in rows:
                write_line(stream, row)
    manifest = {'schema_version': 2, 'run_id': run_id, 'timestamp_utc': datetime.now(timezone.utc).isoformat(),
                'status': 'completed_with_pending_human_audit', 'validation': 'passed',
                'derived_from': {'conditions': V1, 'w_reference': TOKENIZATION},
                'w_rule': 'token_matched_to_B', 'input_hashes': hashes(root),
                'output_hashes': {name: sha256(output / name) for name in (INPUTS, AUDITS)},
                'summary': summary, 'protocol_frozen': False, 'experiment_ready': False, 'model_generations': 0}
    write_json(output / 'manifest.json', manifest)
    return manifest


def verify_v2(root: Path, output: Path) -> dict[str, Any]:
    """Verifica conditions_v2 reconstruyéndolo y comparándolo con los archivos guardados.

    Args:
        root: Raíz del repositorio.
        output: Directorio de conditions_v2.

    Returns:
        Resumen con ``run_id``, estado ``verified`` y el resumen del manifiesto.

    Raises:
        ValueError: Si el manifiesto es incompatible, cambió una entrada o salida, o la reconstrucción difiere.
    """
    require(not (output / 'failure.json').exists(), 'Lote marcado como fallido')
    manifest = json.loads((output / 'manifest.json').read_text(encoding='utf-8'))
    require(manifest['schema_version'] == 2 and manifest['status'] == 'completed_with_pending_human_audit'
            and manifest['validation'] == 'passed' and manifest['protocol_frozen'] is False
            and manifest['model_generations'] == 0, 'Manifiesto v2 incompleto o de alcance incompatible')
    require(manifest['input_hashes'] == hashes(root), 'Cambió conditions_v1, tokenization_v1 o el código de v2')
    require(manifest['output_hashes'] == {name: sha256(output / name) for name in (INPUTS, AUDITS)}, 'Hash de salida alterado')
    inputs, audits, summary = build(root, manifest['run_id'])
    require(read_jsonl(output / INPUTS) == inputs, 'Entradas distintas al reconstruir')
    require(read_jsonl(output / AUDITS) == audits, 'Auditoría distinta al reconstruir')
    require(summary == manifest['summary'], 'Resumen distinto de los archivos reales')
    return {'run_id': manifest['run_id'], 'status': 'verified', 'summary': summary}


def verify_conditions(root: Path, directory: Path) -> dict[str, Any]:
    """Verifica conditions_v1 (schema 1) o conditions_v2 (schema 2)."""
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    return verify_v2(root, directory) if manifest['schema_version'] == 2 else verify_artifacts(root, directory)


def main() -> int:
    """Prepara (``--output-dir``) o verifica (``--verify-dir``) conditions_v2.

    Returns:
        Código de salida del proceso: 0 si termina bien, 1 si ocurre un error.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--output-dir', type=Path)
    group.add_argument('--verify-dir', type=Path)
    args = parser.parse_args()
    try:
        result = verify_v2(ROOT, ROOT / args.verify_dir) if args.verify_dir else prepare(ROOT, ROOT / args.output_dir)
        print(json.dumps({k: result[k] for k in ('run_id', 'summary')} | {'status': result.get('status', 'written')},
                         ensure_ascii=True, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({'status': 'failed', 'error': f'{type(exc).__name__}: {exc}'}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
