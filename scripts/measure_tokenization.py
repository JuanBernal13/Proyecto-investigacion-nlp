"""Mide la tokenización de cada variante con los tokenizadores oficiales; sin pesos ni generaciones.

  --output-dir DIR   crea DIR (no debe existir) con un JSONL por modelo y manifest.json
  --verify-dir DIR   recalcula todo y exige coincidencia exacta con lo guardado

Los tokenizadores se leen solo de la caché local de Hugging Face, en la revisión fijada.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from src.segmentation.metrics import measure_task, summarize, variant_spans  # noqa: E402
from src.transformations.core import require  # noqa: E402
from run_inference import load_config, prepare_plan  # noqa: E402
from prepare_pilot_conditions import read_jsonl, sha256, write_json, write_line  # noqa: E402

CODE = ('scripts/measure_tokenization.py', 'src/segmentation/metrics.py')


def slug(model_id: str) -> str:
    """Convierte un identificador de Hugging Face en nombre de archivo.

    Args:
        model_id: Identificador ``organización/modelo``.

    Returns:
        El identificador con ``/`` sustituido por ``__``.
    """
    return model_id.replace('/', '__')


def load_tokenizer(model: dict[str, str]) -> Any:
    """Carga el tokenizador oficial de un modelo solo desde la caché local.

    Args:
        model: Modelo con ``id`` y ``revision``.

    Returns:
        El tokenizador de Hugging Face en la revisión fijada.

    Raises:
        RuntimeError: Si el tokenizador no está en la caché local.
    """
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained(model['id'], revision=model['revision'],
                                             local_files_only=True, trust_remote_code=False)
    except OSError as exc:
        raise RuntimeError(f"Tokenizador de {model['id']}@{model['revision']} ausente de la caché local; "
                           'descargar solo sus archivos de tokenizador (ver README)') from exc


def measure_model(root: Path, config: dict[str, Any], model: dict[str, str], directory: Path | None = None,
                  ) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, str]]:
    """Mide la tokenización de todas las variantes de un modelo.

    Args:
        root: Raíz del repositorio.
        config: Configuración de inferencia.
        model: Modelo con ``id``, ``revision`` y ``number_segmentation``.
        directory: Directorio de condiciones; por defecto, el de ``config['conditions_dir']``.

    Returns:
        Tupla con las filas de métricas por tarea, la descripción del tokenizador (revisión y hashes del
        tokenizador y de la plantilla de chat) y los hashes de las entradas.
    """
    directory = directory or root / config['conditions_dir']
    tasks, hashes = prepare_plan(root, config, model, directory)
    audit = {a['variant_id']: a for a in read_jsonl(directory / 'transformation_audit.jsonl')}
    originals = {t['id']: t['problem'] for t in tasks if t['condition'] == 'O'}
    tokenizer = load_tokenizer(model)
    rows = []
    for task in tasks:
        spans = variant_spans(task, audit, originals[task['id']]) if task['applicable'] else []
        rows.append(measure_task(tokenizer, config, task, spans))
    template = tokenizer.get_chat_template()
    info = {'revision': model['revision'], 'number_segmentation': model['number_segmentation'],
            'tokenizer_sha256': hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode('utf-8')).hexdigest(),
            'chat_template_sha256': hashlib.sha256(template.encode('utf-8')).hexdigest()}
    return rows, info, hashes


def compute(root: Path, directory: Path | None = None) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Calcula las mediciones de tokenización de todos los modelos configurados.

    Args:
        root: Raíz del repositorio.
        directory: Directorio de condiciones; por defecto, el de la configuración.

    Returns:
        Tupla con las filas por modelo y una descripción con hashes de entradas, ajustes y resumen por modelo.
    """
    config, models = load_config(root)
    results, described, input_hashes = {}, {}, {}
    for model in models:
        rows, info, hashes = measure_model(root, config, model, directory)
        input_hashes.update(hashes)
        results[model['id']] = rows
        described[model['id']] = {**info, 'file': f"{slug(model['id'])}.jsonl", 'rows': len(rows),
                                  'applicable': sum(r['applicable'] for r in rows), 'summary': summarize(rows)}
    input_hashes.update({name: sha256(root / name) for name in CODE})
    settings = {k: config[k] for k in ('prompt', 'chat_template_kwargs', 'max_new_tokens', 'max_context_tokens')}
    return results, {'input_hashes': dict(sorted(input_hashes.items())), 'settings': settings, 'models': described}


def write(root: Path, output: Path, directory: Path | None = None) -> dict[str, Any]:
    """Calcula las mediciones y las escribe en un directorio nuevo con un JSONL por modelo y ``manifest.json``.

    Args:
        root: Raíz del repositorio.
        output: Directorio de salida, que no debe existir.
        directory: Directorio de condiciones; por defecto, el de la configuración.

    Returns:
        Resumen con estado ``written``, la ruta de salida y el resumen por modelo.

    Raises:
        ValueError: Si el directorio de salida ya existe.
    """
    require(not output.exists(), f'{output} ya existe; usar un directorio nuevo')
    results, description = compute(root, directory)
    output.mkdir(parents=True, exist_ok=False)  # nunca reutilizar una salida
    for model_id, rows in results.items():
        with (output / description['models'][model_id]['file']).open('x', encoding='utf-8', newline='\n') as stream:
            for row in rows:
                write_line(stream, row)
    for model_id, entry in description['models'].items():
        entry['file_sha256'] = sha256(output / entry['file'])
    manifest = {'schema_version': 1, 'timestamp_utc': datetime.now(timezone.utc).isoformat(),
                'status': 'completed', 'model_generations': 0, 'protocol_frozen': False,
                'conditions_dir': str(directory.relative_to(root)) if directory else None, **description}
    write_json(output / 'manifest.json', manifest)
    return {'status': 'written', 'output': str(output), 'models': {k: v['summary'] for k, v in description['models'].items()}}


def verify(root: Path, output: Path) -> dict[str, Any]:
    """Recalcula las mediciones y exige que coincidan exactamente con las guardadas.

    Args:
        root: Raíz del repositorio.
        output: Directorio generado por ``write``.

    Returns:
        Resumen con estado ``verified``, la ruta y el número de modelos.

    Raises:
        ValueError: Si el manifiesto es incompatible o cambió alguna entrada, configuración, hash o métrica.
    """
    manifest = json.loads((output / 'manifest.json').read_text(encoding='utf-8'))
    require(manifest['schema_version'] == 1 and manifest['status'] == 'completed', 'Manifiesto incompatible')
    directory = root / manifest['conditions_dir'] if manifest.get('conditions_dir') else None
    results, description = compute(root, directory)
    require(manifest['input_hashes'] == description['input_hashes'], 'Cambió una entrada, configuración o implementación')
    require(manifest['settings'] == description['settings'], 'Cambió la configuración de prompt o contexto')
    require(set(manifest['models']) == set(description['models']), 'Modelos distintos')
    for model_id, entry in manifest['models'].items():
        path = output / entry['file']
        require(sha256(path) == entry['file_sha256'], f'Hash alterado: {entry["file"]}')
        require(read_jsonl(path) == results[model_id], f'Métricas distintas al recalcular: {model_id}')
        fresh = description['models'][model_id]
        require({k: entry[k] for k in fresh} == fresh, f'Descripción distinta: {model_id}')
    return {'status': 'verified', 'output': str(output), 'models': len(manifest['models'])}


def main() -> int:
    """Escribe (``--output-dir``) o verifica (``--verify-dir``) las mediciones de tokenización.

    Returns:
        Código de salida del proceso: 0 si termina bien, 1 si ocurre un error.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--output-dir', type=Path)
    group.add_argument('--verify-dir', type=Path)
    parser.add_argument('--conditions-dir', type=Path, help='Conjunto a medir (por defecto, el del piloto)')
    args = parser.parse_args()
    try:
        directory = ROOT / args.conditions_dir if args.conditions_dir else None
        result = verify(ROOT, ROOT / args.verify_dir) if args.verify_dir else write(ROOT, ROOT / args.output_dir, directory)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({'status': 'failed', 'error': f'{type(exc).__name__}: {exc}'}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
