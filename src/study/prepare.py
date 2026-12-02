"""Conjuntos de condiciones del estudio a partir de revisiones humanas completas (plan §4).

Conjunto A: condiciones O, B, N, D y W (W emparejada en tokens con B, como conditions_v2) para la muestra A.
Conjunto B: O, B y N de la muestra B en los cuatro modelos, más los brazos forzados S_R2L/S_1D en los
modelos de bloques. B y N amplían H2 (plan §4.2): en la muestra A, N es aplicable en muy pocos problemas.
Un problema de B sin entero aprobado donde S_R2L cambie la segmentación queda excluido.

Formato de cada conjunto: igual que conditions_v1/v2 (condition_inputs.jsonl, transformation_audit.jsonl)
más un manifest.json con schema_version 3, run_conditions, forced_arms y gold_path.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
import hashlib
from typing import Any

from src.segmentation.core import approved_spans, changes_segmentation
from src.transformations.core import build_conditions, require
from src.transformations.w_matched import matched_w

SETS = {'A': {'run_conditions': ['O', 'B', 'N', 'D', 'W'], 'forced_arms': False, 'keep': ('O', 'B', 'N', 'D', 'W')},
        'B': {'run_conditions': ['O', 'B', 'N'], 'forced_arms': True, 'keep': ('O', 'B', 'N')}}


def reference_ok(problem: dict[str, Any], evaluation_config: dict[str, Any]) -> bool:
    """Plan §4.3: la referencia debe ser verificable por el propio evaluador (ida y vuelta)."""
    from src.evaluation.core import evaluate
    result = evaluate(problem['dataset'], f"<final>{problem['answer']}</final>",
                      {'answer': problem['answer'], 'solution': problem['solution']}, evaluation_config)
    return result['classification'] == 'correct'


def references(problems: Sequence[dict[str, Any]], evaluation_config: dict[str, Any], workers: int = 8) -> dict[str, bool]:
    """Comprueba en paralelo que la referencia de cada problema es verificable por el evaluador.

    Args:
        problems: Problemas con ``id``, ``dataset``, ``answer`` y ``solution``.
        evaluation_config: Configuración del evaluador.
        workers: Número de hilos.

    Returns:
        Diccionario ``id`` -> resultado de ``reference_ok``.
    """
    with ThreadPoolExecutor(max_workers=workers) as pool:  # MATH lanza un proceso verificador por respuesta
        return dict(zip((p['id'] for p in problems), pool.map(lambda p: reference_ok(p, evaluation_config), problems)))


def problem_records(problem: dict[str, Any], review: dict[str, Any], run_id: str,
                    deltas: Callable[[str, str], list[int]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Las cinco condiciones validadas por el código bloqueado; W emparejada con B."""
    built = {r['condition']: r for r in build_conditions(problem['problem'], review)}
    w = matched_w(problem['problem'], built['W']['edits'],
                  deltas(problem['problem'], built['B']['problem']) if built['B']['applicable'] else None)
    built['W'] = {**built['W'], 'problem': w['problem'], 'applicable': w['applicable'],
                  'non_applicable_reason': w['non_applicable_reason'], 'changed_from_original': w['changed_from_original'],
                  'edits': w['edits'], 'w_rule': 'token_matched_to_B', 'w_target_tokens': w['w_target_tokens'],
                  'w_candidate_spaces': w['w_candidate_spaces'], 'w_doubled_spaces': w['w_doubled_spaces'],
                  'w_shortfall': w['w_shortfall']}
    inputs, audits = [], []
    for condition in ('O', 'B', 'N', 'D', 'W'):
        row = built[condition]
        identity = {'run_id': run_id, 'variant_id': f"{problem['id']}:{condition}", 'id': problem['id'],
                    'dataset': problem['dataset'], 'condition': condition}
        inputs.append({**identity, 'problem': row['problem']})
        audits.append({**identity, **{k: v for k, v in row.items() if k not in {'problem', 'condition'}},
                       'source_problem_sha256': review['problem_sha256'],
                       'output_problem_sha256': hashlib.sha256(row['problem'].encode('utf-8')).hexdigest(),
                       'source_issue': review['source_issue'], 'human_review_status': review['human_review_status'],
                       'reviewer': review['reviewer']})
    return inputs, audits


def build_sets(problems: dict[str, dict[str, Any]], reviews: dict[str, dict[str, Any]], samples: dict[str, list[str]],
               reference_valid: dict[str, bool], deltas: Callable[[str, str], list[int]], run_id: str,
               allow_drafts: bool) -> tuple[dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]], dict[str, Any]]:
    """Construye los conjuntos de condiciones A y B a partir de las muestras y las revisiones.

    Excluye problemas rechazados por la revisión, con referencia no verificable o, en el conjunto B, sin
    entero aprobado cuya segmentación cambie con S_R2L. Los problemas se transforman una sola vez aunque
    estén en ambas muestras.

    Args:
        problems: Problemas por ``id``.
        reviews: Revisiones humanas (o borradores) por ``id``.
        samples: Ids de cada muestra, por nombre de conjunto (``A``, ``B``).
        reference_valid: Resultado de ``references`` por ``id``.
        deltas: Función ``(original, texto de B)`` -> lista de diferencias de tokens, usada para emparejar W con B.
        run_id: Identificador de la ejecución.
        allow_drafts: Si es True, admite revisiones no completadas (solo para ensayos).

    Returns:
        Tupla ``(sets, summary)``: por conjunto, sus filas de entrada y de auditoría; y un resumen con
        problemas, aplicabilidad por condición, exclusiones y borradores usados.

    Raises:
        ValueError: Si falta la revisión de un problema, o está pendiente y ``allow_drafts`` es False.
    """
    excluded: dict[str, dict[str, str]] = {'A': {}, 'B': {}}
    sets: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {}
    cache: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {}
    for name, ids in samples.items():
        inputs, audits = [], []
        for ident in ids:
            review = reviews.get(ident)
            require(review is not None, f'Sin revisión: {ident}')
            if review['human_review_status'] != 'completed':
                require(allow_drafts, f'Revisión pendiente: {ident} (usar --allow-drafts solo para ensayos)')
            if review['source_issue'] == 'reject_problem':
                excluded[name][ident] = 'rejected_by_reviewer'
                continue
            if not reference_valid[ident]:
                excluded[name][ident] = 'unverifiable_reference'
                continue
            if ident not in cache:
                cache[ident] = problem_records(problems[ident], review, run_id, deltas)
            rows, rows_audit = cache[ident]
            if name == 'B':
                b_audit = next(a for a in rows_audit if a['condition'] == 'B')
                spans = approved_spans(b_audit, problems[ident]['problem'])
                if not changes_segmentation(problems[ident]['problem'], spans, 'R2L'):
                    excluded[name][ident] = 'not_r2l_eligible_after_review'
                    continue
            keep = SETS[name]['keep']
            inputs += [r for r in rows if r['condition'] in keep]
            audits += [a for a in rows_audit if a['condition'] in keep]
        sets[name] = (inputs, audits)
    summary = {}
    for name, (inputs, audits) in sets.items():
        summary[name] = {
            'problems': len({r['id'] for r in inputs}),
            'by_dataset_split': dict(Counter('-'.join(r['id'].split('-')[:2]) for r in inputs if r['condition'] == 'O')),
            'applicable': {c: sum(a['applicable'] for a in audits if a['condition'] == c) for c in SETS[name]['keep']},
            'excluded': dict(Counter(excluded[name].values())), 'excluded_ids': dict(sorted(excluded[name].items())),
            'drafts_used': sum(1 for i in {r['id'] for r in inputs} if reviews[i]['human_review_status'] != 'completed'),
        }
    return sets, summary
