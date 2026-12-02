"""Selecciona las muestras A, B y la auditoría de desarrollo, y reparte la revisión entre revisores.

  python scripts/select_samples.py --output-dir data/study/samples_v1
  python scripts/select_samples.py --verify-dir data/study/samples_v1

Escribe solo identificadores, metadatos y hashes (sin enunciados: el repositorio es público):
sample_A.jsonl, sample_B.jsonl, audit_dev.jsonl, assignments.jsonl (revisor R1/R2/R3 por problema)
y manifest.json. Requiere las fuentes de prueba (scripts/fetch_sources.py).
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.study.sampling import select, shards  # noqa: E402
from src.study.sources import load_all, sha256  # noqa: E402
from src.transformations.core import require  # noqa: E402

REVIEWERS = ('R1', 'R2', 'R3')
FILES = ('sample_A.jsonl', 'sample_B.jsonl', 'audit_dev.jsonl', 'assignments.jsonl')
CODE = ('scripts/select_samples.py', 'src/study/sampling.py', 'src/study/sources.py', 'configs/study.json',
        'salida/pilot_40_prompts.jsonl')


def compute(root: Path) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Calcula las muestras A, B y la auditoría de desarrollo, y su reparto entre revisores.

    Args:
        root: Raíz del repositorio; de ahí se leen ``configs/study.json`` y ``salida/pilot_40_prompts.jsonl``.

    Returns:
        Tupla ``(files, description)``. ``files`` asigna a cada nombre de archivo de salida sus filas
        (muestras y asignaciones). ``description`` contiene el resumen, los SHA-256 de las fuentes y los
        hashes del código que determina la selección.
    """
    config = json.loads((root / 'configs/study.json').read_text(encoding='utf-8'))
    pools = load_all(root, config['sources'])
    with (root / 'salida/pilot_40_prompts.jsonl').open(encoding='utf-8') as stream:
        pilot = {json.loads(line)['id'] for line in stream if line.strip()}
    result = select(pools, config, pilot)
    review_ids = sorted({r['id'] for key in ('A', 'B', 'audit_dev') for r in result[key]})
    owner = shards(review_ids, len(REVIEWERS), config['seed'])
    groups: dict[str, set[str]] = {key: {r['id'] for r in result[key]} for key in ('A', 'B', 'audit_dev')}
    membership = {i: [key for key in ('A', 'B', 'audit_dev') if i in groups[key]] for i in review_ids}
    assignments = [{'id': i, 'reviewer': REVIEWERS[owner[i]], 'samples': membership[i]} for i in review_ids]
    files = {'sample_A.jsonl': result['A'], 'sample_B.jsonl': result['B'], 'audit_dev.jsonl': result['audit_dev'],
             'assignments.jsonl': assignments}
    summary = result['summary'] | {'reviewers': dict(Counter(a['reviewer'] for a in assignments))}
    sources = {name: spec['sha256'] for name, spec in config['sources'].items()}
    return files, {'summary': summary, 'source_sha256': sources,
                   'code_hashes': {name: sha256(root / name) for name in CODE}}


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Escribe filas como JSON Lines en un archivo que no debe existir.

    Args:
        path: Ruta del archivo; se abre en modo exclusivo, así que falla si ya existe.
        rows: Filas a serializar, una por línea, en UTF-8 y sin escapar caracteres no ASCII.

    Raises:
        FileExistsError: Si ``path`` ya existe.
    """
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Lee un archivo JSON Lines, ignorando las líneas en blanco.

    Args:
        path: Ruta del archivo.

    Returns:
        Lista con un diccionario por línea no vacía.
    """
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def main() -> int:
    """Punto de entrada: genera las muestras o verifica un directorio ya generado.

    Con ``--output-dir`` escribe muestras, asignaciones y ``manifest.json`` en un directorio nuevo. Con
    ``--verify-dir`` recalcula todo y comprueba que coincide con el manifiesto y con los hashes guardados.
    Cualquier excepción se informa como JSON por stderr.

    Returns:
        Código de salida: 0 si se escribió o verificó correctamente, 1 si hubo un error.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--output-dir', type=Path)
    group.add_argument('--verify-dir', type=Path)
    args = parser.parse_args()
    try:
        files, description = compute(ROOT)
        description = json.loads(json.dumps(description))  # mismas claves que tras guardar (p. ej. niveles como texto)
        if args.verify_dir:
            directory = ROOT / args.verify_dir
            manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
            require({k: manifest[k] for k in description} == description, 'Cambió una fuente, el código o la configuración')
            for name in FILES:
                require(read_jsonl(directory / name) == files[name], f'{name} distinto al recalcular')
                require(sha256(directory / name) == manifest['output_hashes'][name], f'Hash alterado: {name}')
            print(json.dumps({'status': 'verified', 'summary': manifest['summary']}, indent=2))
            return 0
        output = ROOT / args.output_dir
        require(not output.exists(), f'{output} ya existe; usar un directorio nuevo')
        output.mkdir(parents=True)
        for name in FILES:
            write_jsonl(output / name, files[name])
        manifest = {'schema_version': 1, 'timestamp_utc': datetime.now(timezone.utc).isoformat(), **description,
                    'output_hashes': {name: sha256(output / name) for name in FILES}}
        (output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print(json.dumps({'status': 'written', 'summary': description['summary']}, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({'status': 'failed', 'error': f'{type(exc).__name__}: {exc}'}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
