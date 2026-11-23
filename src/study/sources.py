"""Fuentes del estudio: carga verificada por hash e identificadores estables.

Identificadores: DATASET-split-índice (índice = línea del archivo fuente, base 0, cinco cifras), igual que el
piloto (`GSM8K-train-01044`). El enunciado y la referencia siguen las mismas reglas que generar_piloto_40.py:
GSM8K toma la respuesta tras `####`; MATH usa el campo `answer`.
"""
from __future__ import annotations

from collections.abc import Iterator
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from src.transformations.core import require


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def math_level(value: Any) -> int | None:
    match = re.search(r'[1-5]', str(value))
    return int(match.group()) if match else None


def has_asy(text: str) -> bool:
    return '[asy]' in text.lower() or '[/asy]' in text.lower()


def records(root: Path, name: str, spec: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Problemas de una fuente, en orden, con referencia separada."""
    path = root / spec['path']
    require(path.is_file(), f"Falta {spec['path']}; ejecutar scripts/fetch_sources.py")
    require(sha256(path) == spec['sha256'], f"Hash distinto en {spec['path']}")
    with path.open(encoding='utf-8') as stream:
        lines = [json.loads(line) for line in stream if line.strip()]
    require(len(lines) == spec['size'], f'Tamaño inesperado en {name}')
    for index, row in enumerate(lines):
        ident = f"{spec['dataset']}-{spec['split']}-{index:05d}"
        if spec['dataset'] == 'GSM8K':
            problem = row['question']
            parts = row['answer'].rsplit('####', 1)
            require(len(parts) == 2, f'GSM8K sin referencia final: {ident}')
            answer, solution, extra = parts[1].strip(), row['answer'], {}
        else:
            problem, answer, solution = row['problem'], str(row['answer']), row['solution']
            extra = {'original_unique_id': row.get('unique_id'), 'subject': row.get('subject'),
                     'level': math_level(row.get('level'))}
        yield {'id': ident, 'dataset': spec['dataset'], 'split': spec['split'], 'source_index': index,
               'problem': problem, 'answer': answer, 'solution': solution, **extra}


def normalized(text: str) -> str:
    """Forma canónica para detectar solapamientos: minúsculas y espacios colapsados."""
    return re.sub(r'\s+', ' ', text.strip().lower())


def load_all(root: Path, sources: dict[str, dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    return {name: list(records(root, name, spec)) for name, spec in sources.items()}
