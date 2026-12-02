"""Comprueba el motor o ejecuta UN modelo; sin descargas salvo opción explícita."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
from pathlib import Path
import re
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.inference import TransformersBackend, execute, exclusive_lock, resolve_device  # noqa: E402
from src.segmentation import ARMS, approved_spans, changes_segmentation  # noqa: E402
from src.transformations.core import require  # noqa: E402
from prepare_pilot_conditions import read_jsonl, sha256, write_json  # noqa: E402
from src.study.protocol import manifest_of, status as protocol_status, verify_conditions  # noqa: E402

SEGMENTATIONS = {'single_digit', 'left_to_right_chunks_of_3'}
# Solo estos vocabularios tienen bloques de 1 a 3 dígitos para forzar otra segmentación.
FORCEABLE = {'left_to_right_chunks_of_3'}


def load_config(root: Path) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """Carga y valida la configuración de inferencia y el registro de modelos del piloto.

    Args:
        root: Raíz del repositorio.

    Returns:
        Tupla con la configuración de inferencia y la lista de modelos.

    Raises:
        ValueError: Si alguna configuración o modelo es incompatible con el protocolo.
    """
    config = json.loads((root / 'configs/inference.json').read_text(encoding='utf-8'))
    registry = json.loads((root / 'configs/models.json').read_text(encoding='utf-8'))
    require(registry['schema_version'] == 1 and registry['protocol_frozen'] is False,
            'Registro de modelos incompatible')
    require(config['schema_version'] == 1 and config['protocol_frozen'] is False,
            'Configuración incompatible; este motor corresponde al piloto sin congelar')
    require(config['do_sample'] is False and config['batch_size'] == 1
            and config['quantization'] is None and config['attention_implementation'] == 'eager'
            and config['cuda_dtype'] == 'float16' and config['cpu_dtype'] == 'float32',
            'Backend incompatible con los parámetros solicitados')
    require(type(config['max_new_tokens']) is int and type(config['max_context_tokens']) is int
            and 0 < config['max_new_tokens'] < config['max_context_tokens']
            and type(config['seed']) is int and 0 <= config['seed'] < 2**32
            and isinstance(config['prompt'], str) and '<final>' in config['prompt']
            and '</final>' in config['prompt'], 'Límites, semilla o prompt inválidos')
    # La plantilla de Llama 3.2 inserta la fecha de hoy si no se fija: entradas distintas cada día.
    kwargs = config['chat_template_kwargs']
    require(isinstance(kwargs, dict) and kwargs.get('date_string')
            and all(isinstance(k, str) and isinstance(v, str) for k, v in kwargs.items()),
            'chat_template_kwargs debe fijar date_string y solo contener texto')
    models = registry['models']
    require(isinstance(models, list) and models
            and len({m['id'] for m in models}) == len(models)
            and all(re.fullmatch('[0-9a-f]{40}', m['revision']) for m in models),
            'Modelos sin revisiones exactas válidas')
    # Sin variación en la segmentación numérica entre modelos, la pregunta no es identificable.
    require(all(m.get('number_segmentation') in SEGMENTATIONS for m in models)
            and len({m['number_segmentation'] for m in models}) >= 2,
            'Los modelos deben declarar segmentaciones numéricas conocidas y distintas')
    # Plan §10.1: un modelo puede pasar a bfloat16 si float16 produce salidas degeneradas.
    require(all(m.get('cuda_dtype', 'float16') in {'float16', 'bfloat16'} for m in models),
            'cuda_dtype por modelo debe ser float16 o bfloat16')
    resolve_device(config['device'])
    return config, models


def model_ids(root: Path) -> list[str]:
    """Lista los identificadores de los modelos registrados.

    Args:
        root: Raíz del repositorio.

    Returns:
        Identificadores de Hugging Face de ``configs/models.json``.
    """
    registry = json.loads((root / 'configs/models.json').read_text(encoding='utf-8'))
    return [m['id'] for m in registry['models']]


def forced_segmentation_tasks(inputs: list[dict[str, Any]], audit: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Brazos S_*: texto O idéntico, enteros aprobados en B segmentados con otro esquema."""
    tasks = []
    for row in (r for r in inputs if r['condition'] == 'O'):
        spans = approved_spans(audit[f"{row['id']}:B"], row['problem'])
        for condition, scheme in ARMS.items():
            applicable = changes_segmentation(row['problem'], spans, scheme)
            tasks.append({'variant_id': f"{row['id']}:{condition}", 'id': row['id'], 'dataset': row['dataset'],
                          'condition': condition, 'problem': row['problem'], 'applicable': applicable,
                          'baseline': 'O', 'non_applicable_reason': None if applicable else 'segmentation_unchanged',
                          'forced_segmentation': {'scheme': scheme, 'spans': [list(s) for s in spans]}})
    return tasks


def prepare_plan(root: Path, config: dict[str, Any], model: dict[str, str] | None = None,
                 directory: Path | None = None) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Variantes textuales del directorio de condiciones (por defecto, el del piloto en la configuración).

    Con un modelo de bloques se añaden los brazos S_*. Un conjunto del estudio (schema 3) restringe las
    condiciones a `run_conditions` y añade los brazos solo si `forced_arms`.
    """
    directory = directory or root / config['conditions_dir']
    verify_conditions(root, directory)
    manifest = manifest_of(directory)
    run_conditions = set(manifest.get('run_conditions', ['O', 'B', 'N', 'D', 'W']))
    inputs = read_jsonl(directory / 'condition_inputs.jsonl')
    audit = {a['variant_id']: a for a in read_jsonl(directory / 'transformation_audit.jsonl')}
    tasks = [{key: row[key] for key in ('variant_id', 'id', 'dataset', 'condition', 'problem')} |
             {'applicable': audit[row['variant_id']]['applicable'],
              'baseline': audit[row['variant_id']]['baseline'],
              'non_applicable_reason': audit[row['variant_id']]['non_applicable_reason']}
             for row in inputs if row['condition'] in run_conditions]
    if model is not None and model['number_segmentation'] in FORCEABLE and manifest.get('forced_arms', True):
        tasks += forced_segmentation_tasks(inputs, audit)
    paths = [directory / name for name in ('manifest.json', 'condition_inputs.jsonl', 'transformation_audit.jsonl')]
    paths += [root / name for name in (
        'configs/inference.json', 'configs/environment.json', 'configs/models.json', 'scripts/run_inference.py',
        'requirements.txt', 'requirements.lock.txt',
        'src/inference/__init__.py', 'src/inference/engine.py', 'src/inference/runtime.py',
        'src/segmentation/__init__.py', 'src/segmentation/core.py', 'src/study/protocol.py')]
    return tasks, {str(p.relative_to(root)).replace('\\', '/'): sha256(p) for p in paths}


def environment_info(device: str) -> dict[str, Any]:
    """Recoge información del entorno de ejecución para registrarla junto a los resultados.

    Args:
        device: Dispositivo solicitado en la configuración.

    Returns:
        Versiones de Python, plataforma, dispositivo resuelto, datos de CUDA y GPU, compilación de torch y
        dependencias instaladas.
    """
    import torch
    return {'python': platform.python_version(), 'platform': platform.platform(),
            'device': resolve_device(device), 'cuda_available': torch.cuda.is_available(),
            'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            'cuda_runtime': torch.version.cuda,
            'cudnn': torch.backends.cudnn.version(), 'torch_build': torch.__config__.show(),
            'dependencies': dict(sorted((d.metadata['Name'].lower(), d.version)
                                        for d in importlib.metadata.distributions() if d.metadata['Name']))}


def cached_model(model: dict[str, str]) -> dict[str, Any]:
    """Comprueba si los pesos de un modelo están completos en la caché local de Hugging Face, sin descargar.

    Args:
        model: Entrada del registro con ``id`` y ``revision``.

    Returns:
        La entrada del modelo ampliada con ``snapshot_cached`` y ``safetensors_complete``.
    """
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    try:
        snapshot = Path(snapshot_download(model['id'], revision=model['revision'], local_files_only=True))
    except LocalEntryNotFoundError:
        return {**model, 'snapshot_cached': False, 'safetensors_complete': False}
    index = snapshot / 'model.safetensors.index.json'
    weights = [snapshot / 'model.safetensors']
    if index.is_file():
        weights = [snapshot / name for name in set(json.loads(index.read_text())['weight_map'].values())]
    return {**model, 'snapshot_cached': True, 'safetensors_complete': bool(weights) and all(p.is_file() for p in weights)}


def log(event: dict[str, Any]) -> None:
    """Imprime un evento como una línea JSON en stderr.

    Args:
        event: Evento serializable a JSON.
    """
    print(json.dumps(event, ensure_ascii=True, allow_nan=False), file=sys.stderr, flush=True)


def main() -> int:
    """Punto de entrada de la línea de comandos: inspecciona (``--check``) o ejecuta inferencia (``--execute``).

    Returns:
        0 si el estado es ``checked`` o ``completed``; 2 si la ejecución termina en otro estado; 130 si se
        interrumpe con Ctrl+C; 1 ante cualquier otro error.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--check', action='store_true', help='Solo inspección; sin red ni generaciones')
    action.add_argument('--execute', action='store_true', help='Ejecutar inferencia cuando el protocolo esté aprobado')
    parser.add_argument('--model', choices=model_ids(ROOT))
    parser.add_argument('--output-dir', type=Path, help='Directorio nuevo o, con --resume, ejecución existente')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--limit', type=int, default=1, help='Máximo de tareas nuevas en esta invocación; por defecto 1')
    parser.add_argument('--allow-download', action='store_true', help='Permite descargar pesos de varios GB; por defecto offline')
    parser.add_argument('--report', type=Path, help='Guardar inspección en un archivo NUEVO')
    parser.add_argument('--conditions-dir', type=Path, help='Conjunto de condiciones (por defecto, el del piloto)')
    parser.add_argument('--allow-unfrozen', action='store_true',
                        help='Permite ejecutar un conjunto del estudio sin protocolo congelado (ensayos; no confirmatorio)')
    args = parser.parse_args()
    try:
        require(sys.version_info[:2] == (3, 11), 'Usar el entorno Python 3.11 del proyecto')
        config, models = load_config(ROOT)
        directory = ROOT / args.conditions_dir if args.conditions_dir else None
        tasks, hashes = prepare_plan(ROOT, config, directory=directory)
        environment = environment_info(config['device'])
        if args.check:
            require(not (args.model or args.output_dir or args.resume or args.allow_download),
                    '--check no acepta opciones de ejecución')
            result = {'status': 'checked', 'environment': environment,
                      'variants': len(tasks), 'applicable': sum(t['applicable'] for t in tasks),
                      'models': [cached_model(m) | {'tasks': len(plan), 'applicable': sum(t['applicable'] for t in plan)}
                                 for m in models for plan in [prepare_plan(ROOT, config, m, directory)[0]]],
                      'input_hashes': hashes,
                      'study_model_generations': 0, 'study_models_validated': False,
                      'protocol_frozen': False, 'experiment_ready': False}
            if args.report:
                write_json(ROOT / args.report, result)
        else:
            require(args.model is not None and args.output_dir is not None and args.report is None,
                    '--execute requiere --model y --output-dir; no acepta --report')
            require(args.limit > 0, '--limit debe ser positivo')
            model = next(m for m in models if m['id'] == args.model)
            tasks, hashes = prepare_plan(ROOT, config, model, directory)
            confirmatory = None
            if directory is not None and manifest_of(directory)['schema_version'] == 3:
                lock = protocol_status(ROOT)
                confirmatory = lock['frozen'] and not manifest_of(directory)['drafts_used']
                require(confirmatory or args.allow_unfrozen,
                        f"Conjunto del estudio sin protocolo congelado ({lock['reason'] or 'borradores'}); "
                        'congelar (scripts/freeze_protocol.py) o usar --allow-unfrozen para ensayos')
            identity = {'model': model, 'config': config, 'input_hashes': hashes, 'environment': environment,
                        'confirmatory': confirmatory}
            # Bloqueo compartido por todas las ejecuciones de este proyecto: un modelo a la vez.
            with exclusive_lock(ROOT / 'experiments/.inference.lock'):
                if args.allow_download:
                    log({'event': 'download_enabled', 'model': model['id'],
                         'notice': 'Se permite descargar pesos de varios gigabytes'})
                result = execute(ROOT / args.output_dir, identity, tasks,
                                 lambda: TransformersBackend(model, config, allow_download=args.allow_download),
                                 resume=args.resume, limit=args.limit, emit=log)
        print(json.dumps(result, ensure_ascii=True, indent=2, allow_nan=False))
        return 0 if result['status'] in {'checked', 'completed'} else 2
    except KeyboardInterrupt:
        log({'status': 'interrupted', 'notice': 'Resultados confirmados conservados; no repetir intentos started'})
        return 130
    except Exception as exc:
        log({'status': 'failed', 'error': f'{type(exc).__name__}: {exc}'})
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
