"""Congelación del protocolo (plan §12) y verificación de cualquier versión de condiciones.

La congelación es un archivo de bloqueo, configs/protocol_lock.json, con el SHA-256 de todo lo que fija el
protocolo: plan, configuraciones, código, muestras, revisiones, conjunto preparado, validación del análisis y
comprobaciones de GPU. El protocolo está congelado si el archivo existe y todos los hashes coinciden.
(Los indicadores protocol_frozen de las configuraciones del piloto no se tocan: los scripts del piloto,
fijados por hash, exigen que sigan en false.)
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any

from src.transformations.core import require

LOCK = 'configs/protocol_lock.json'
LOCKED_GLOBS = ('docs/plan_de_analisis.md', 'configs/*.json', 'src/**/*.py', 'scripts/*.py', 'requirements.lock.txt',
                'requirements.txt', 'data/study/samples_v1/*', 'data/study/reviews/*.jsonl',
                'results/analysis_validation_v1/validation.json', 'results/preflight/*.json')


def sha256(path: Path) -> str:
    """Calcula el SHA-256 de un archivo.

    Args:
        path: Ruta del archivo.

    Returns:
        Hash hexadecimal del contenido.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def locked_files(root: Path, prepared: str) -> list[str]:
    """Lista los archivos que fija la congelación del protocolo.

    Args:
        root: Raíz del repositorio.
        prepared: Nombre del conjunto preparado, cuyo registro también se bloquea.

    Returns:
        Rutas relativas (con ``/``) ordenadas que cumplen ``LOCKED_GLOBS``, más el registro preparado y sin
        el propio archivo de bloqueo.
    """
    files = {str(p.relative_to(root)).replace('\\', '/') for pattern in LOCKED_GLOBS for p in root.glob(pattern) if p.is_file()}
    files.discard(LOCK)
    files.add(f'data/study/prepared/{prepared}.json')
    return sorted(files)


def status(root: Path) -> dict[str, Any]:
    """Comprueba si el protocolo está congelado.

    Args:
        root: Raíz del repositorio.

    Returns:
        ``{'frozen': False, ...}`` si no hay archivo de bloqueo. Si lo hay, ``frozen`` es True solo si todos
        los archivos bloqueados existen con el mismo hash y no hay archivos nuevos que deban bloquearse; incluye
        ``prepared``, ``frozen_at``, los primeros 20 ``changed`` y ``new_unlocked_files``, y ``reason``.
    """
    path = root / LOCK
    if not path.is_file():
        return {'frozen': False, 'reason': 'sin archivo de bloqueo'}
    lock = json.loads(path.read_text(encoding='utf-8'))
    mismatched = [f for f, digest in lock['files'].items() if not (root / f).is_file() or sha256(root / f) != digest]
    added = sorted(set(locked_files(root, lock['prepared'])) - set(lock['files']))
    frozen = not mismatched and not added
    return {'frozen': frozen, 'prepared': lock['prepared'], 'frozen_at': lock['frozen_at'],
            'changed': mismatched[:20], 'new_unlocked_files': added[:20],
            'reason': None if frozen else 'archivos cambiados o nuevos desde la congelación'}


def verify_study_set(root: Path, directory: Path) -> dict[str, Any]:
    """Conjunto de prepare_study.py (schema 3): hashes del conjunto, de las referencias y del registro."""
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    require(manifest['schema_version'] == 3 and manifest['model_generations'] == 0, 'Manifiesto de estudio inválido')
    for name, digest in manifest['output_hashes'].items():
        require(sha256(directory / name) == digest, f'Hash alterado: {name}')
    require(sha256(root / manifest['gold_path']) == manifest['gold_sha256'], 'Referencias alteradas')
    record = json.loads((root / manifest['prepared_record']).read_text(encoding='utf-8'))
    require(record['run_id'] == manifest['run_id'], 'El registro preparado no corresponde a este conjunto')
    for rel, digest in record['output_hashes'].items():
        if rel.startswith(str(directory.relative_to(root)).replace('\\', '/')):
            require(sha256(root / rel) == digest, f'Hash distinto del registro: {rel}')
    return {'status': 'verified', 'run_id': manifest['run_id'], 'study_set': manifest['study_set']}


def manifest_of(directory: Path) -> dict[str, Any]:
    """Lee el ``manifest.json`` de un conjunto.

    Args:
        directory: Carpeta del conjunto.

    Returns:
        Contenido del manifiesto.
    """
    return json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))


def verify_conditions(root: Path, directory: Path) -> dict[str, Any]:
    """conditions_v1 (schema 1), conditions_v2 (schema 2) o conjunto del estudio (schema 3)."""
    if manifest_of(directory)['schema_version'] == 3:
        return verify_study_set(root, directory)
    sys.path.insert(0, str(root / 'scripts'))
    try:
        from prepare_conditions_v2 import verify_conditions as verify_pilot
    finally:
        sys.path.remove(str(root / 'scripts'))
    return verify_pilot(root, directory)
