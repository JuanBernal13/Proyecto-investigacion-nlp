"""Comprobación previa en GPU (plan §10.1-10.2), un modelo por ejecución, sobre tareas del piloto.

  python scripts/gpu_preflight.py --model allenai/OLMo-2-0425-1B-Instruct [--tasks 8] [--allow-download]

Genera cada tarea DOS veces y comprueba:
  - determinismo: mismos tokens de salida en ambas generaciones;
  - salida degenerada (vacía, >50 % de un solo carácter o >50 % de 4-gramas repetidos), típica de float16 inestable;
  - formato: presencia de <final>…</final>;
  - coste: tokens/s, segundos por tarea y memoria GPU máxima.
En modelos de bloques incluye dos tareas S_R2L para probar la segmentación forzada en GPU.
Escribe results/preflight/<modelo>.json (nunca sobrescribe). Veredicto: pass | switch_to_bfloat16 | investigate.
En bfloat16 (v1.4) solo bloquean los fallos numéricos (salida vacía o de un carácter); los bucles se informan.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from src.analysis.stats import rng_for  # noqa: E402
from src.transformations.core import require  # noqa: E402


def degeneracy(text: str) -> str | None:
    """'empty' | 'single_char' (fallo numérico: NaN -> id 0, '!!!!…') | 'repetition' (bucle de texto) | None."""
    words = text.split()
    if not words:
        return 'empty'
    # Un solo carácter dominante sin espacios ('!!!!…', id 0 tras NaN en float16) es una única «palabra»
    # y escapa a los 4-gramas: se detecta por caracteres (plan v1.3).
    chars = ''.join(words)
    if len(chars) >= 40 and Counter(chars).most_common(1)[0][1] / len(chars) > 0.5:
        return 'single_char'
    grams = [tuple(words[i:i + 4]) for i in range(len(words) - 3)]
    return 'repetition' if len(grams) >= 40 and 1 - len(set(grams)) / len(grams) > 0.5 else None


def degenerate(text: str) -> bool:
    """Indica si un texto generado es degenerado.

    Args:
        text: Texto generado por el modelo.

    Returns:
        ``True`` si ``degeneracy`` detecta salida vacía, de un solo carácter o repetitiva.
    """
    return degeneracy(text) is not None


def choose(tasks: list[dict[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
    """Elige las tareas de la comprobación previa.

    Args:
        tasks: Tareas del plan del modelo.
        n: Número de tareas de condición O aplicables a muestrear.
        seed: Semilla del muestreo.

    Returns:
        Las ``n`` tareas O elegidas al azar de forma reproducible más hasta dos tareas S_R2L aplicables.
    """
    originals = sorted((t for t in tasks if t['condition'] == 'O' and t['applicable']), key=lambda t: t['variant_id'])
    forced = sorted((t for t in tasks if t['condition'] == 'S_R2L' and t['applicable']), key=lambda t: t['variant_id'])
    rng = rng_for(seed, 'preflight')
    picked = [originals[i] for i in sorted(rng.choice(len(originals), size=min(n, len(originals)), replace=False))]
    return picked + forced[:2]


def preflight(tasks: list[dict[str, Any]], backend: Any) -> dict[str, Any]:
    """Genera cada tarea dos veces y evalúa determinismo, degeneración, formato y coste.

    Args:
        tasks: Tareas a generar.
        backend: Motor de generación con ``generate(task)`` y ``metadata``.

    Returns:
        Veredicto (``pass``, ``switch_to_bfloat16`` o ``investigate``), agregados y una fila por tarea.

    Raises:
        ValueError: Si alguna generación no termina con estado ``generated``.
    """
    rows = []
    for task in tasks:
        first, second = backend.generate(task), backend.generate(task)
        require(first['status'] == second['status'] == 'generated', f"Sin generación: {task['variant_id']}")
        rows.append({'variant_id': task['variant_id'], 'identical': first['output_token_ids'] == second['output_token_ids'],
                     'degenerate': degenerate(first['text']), 'degeneracy': degeneracy(first['text']), 'has_final': '<final>' in first['text'] and '</final>' in first['text'],
                     'output_tokens': first['output_tokens'], 'reached_token_limit': first['reached_token_limit'],
                     'seconds': first['generation_seconds'], 'tokens_per_second': first['tokens_per_second'],
                     'peak_cuda_allocated_bytes': first['peak_cuda_allocated_bytes'], 'text_head': first['text'][:300]})
    degenerate_n = sum(r['degenerate'] for r in rows)
    numeric_n = sum(r['degeneracy'] in ('empty', 'single_char') for r in rows)
    loops_n = sum(r['degeneracy'] == 'repetition' for r in rows)
    # v1.4: en float16 cualquier salida degenerada pide bfloat16 (como antes). En bfloat16 (rango de float32, sin
    # desbordamiento) solo los síntomas de fallo numérico bloquean; los bucles de razonamiento son conducta del
    # modelo: se cuentan aquí y en el estudio quedan indeterminate (truncated_without_final).
    if backend.metadata.get('dtype') == 'torch.float16':
        verdict = 'switch_to_bfloat16' if degenerate_n else 'pass'
    else:
        verdict = 'investigate' if numeric_n else 'pass'
    peaks = [r['peak_cuda_allocated_bytes'] for r in rows if r['peak_cuda_allocated_bytes']]
    return {'verdict': verdict, 'tasks': len(rows), 'deterministic': sum(r['identical'] for r in rows),
            'degenerate': degenerate_n, 'numeric_failures': numeric_n, 'repetition_loops': loops_n, 'final_tag_rate': sum(r['has_final'] for r in rows) / len(rows),
            'token_limit_hits': sum(r['reached_token_limit'] for r in rows),
            'mean_seconds_per_task': statistics.mean(r['seconds'] for r in rows),
            'mean_tokens_per_second': statistics.mean(r['tokens_per_second'] or 0 for r in rows),
            'max_peak_cuda_gb': max(peaks) / 1e9 if peaks else None, 'rows': rows}


def main() -> int:
    """Ejecuta la comprobación previa en GPU de un modelo y escribe ``results/preflight/<modelo>.json``.

    Returns:
        Código de salida del proceso: 0 si el veredicto es ``pass``, 2 si es otro y 1 si ocurre un error.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', required=True)
    parser.add_argument('--tasks', type=int, default=8)
    parser.add_argument('--allow-download', action='store_true')
    parser.add_argument('--allow-cpu', action='store_true', help='Solo para probar el script; el informe no cuenta para congelar')
    args = parser.parse_args()
    try:
        from run_inference import load_config, prepare_plan
        from src.inference import TransformersBackend, resolve_device
        config, models = load_config(ROOT)
        model = next((m for m in models if m['id'] == args.model), None)
        require(model is not None, f'Modelo desconocido: {args.model}')
        device = resolve_device(config['device'])
        require(device == 'cuda' or args.allow_cpu, 'Se requiere CUDA (o --allow-cpu solo para probar el script)')
        output = ROOT / 'results/preflight' / f"{model['id'].replace('/', '__')}.json"
        require(not output.exists(), f'{output} ya existe; borrarlo a mano para repetir la comprobación')
        tasks = choose(prepare_plan(ROOT, config, model)[0], args.tasks, config['seed'])
        backend = TransformersBackend(model, config, allow_download=args.allow_download)
        try:
            report = preflight(tasks, backend)
            metadata = {k: backend.metadata[k] for k in ('device', 'dtype', 'gpu', 'gpu_total_memory', 'torch', 'cuda_runtime')}
        finally:
            backend.close()
        output.parent.mkdir(parents=True, exist_ok=True)
        record = {'schema_version': 1, 'timestamp_utc': datetime.now(timezone.utc).isoformat(), 'model': model,
                  'counts_for_freeze': device == 'cuda', **metadata, **report}
        output.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print(json.dumps({k: v for k, v in record.items() if k != 'rows'}, ensure_ascii=False, indent=2))
        return 0 if report['verdict'] == 'pass' else 2
    except Exception as exc:
        print(json.dumps({'status': 'failed', 'error': f'{type(exc).__name__}: {exc}'}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
