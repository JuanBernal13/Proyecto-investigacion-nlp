"""Validación de revisiones humanas del estudio y edición por comandos (usada por scripts/review_tool.py)."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from typing import Any

from src.study.drafting import finalize
from src.transformations.core import build_conditions, require

REQUIRED = {'schema_version', 'review_id', 'id', 'dataset', 'problem_sha256', 'review_kind', 'draft_origin',
            'human_review_status', 'reviewer', 'reviewed_at', 'source_issue', 'reference_check',
            'numeric_decisions', 'w_protected_spans', 'w_candidate_space_offsets', 'contrast_candidates', 'notes'}

HELP = """Comandos:
  [Enter]                 aceptar tal como se muestra y pasar al siguiente
  y N                     aprobar el número N
  p N MOTIVO              proteger el número N (motivos: {reasons})
  i none|ambiguous        marcar el enunciado como correcto o ambiguo
  x NOTA                  rechazar el problema (se excluye del estudio)
  r correct|incorrect|ambiguous   comprobación de la respuesta de referencia (solo auditoría)
  n NOTA                  escribir una nota
  s                       saltar (queda pendiente)
  q                       guardar y salir
  ?                       ayuda"""


def dehydrate(review: dict[str, Any]) -> dict[str, Any]:
    """Para guardar en el repositorio público: las protecciones W sin el texto (solo offsets y motivo)."""
    return {**review, 'w_protected_spans': [{k: v for k, v in s.items() if k != 'text'} for s in review['w_protected_spans']]}


def hydrate(review: dict[str, Any], text: str) -> dict[str, Any]:
    """Reconstruye el texto de cada protección W desde el enunciado local."""
    return {**review, 'w_protected_spans': [{'start': s['start'], 'end': s['end'], 'text': text[s['start']:s['end']],
                                             'reason': s['reason']} for s in review['w_protected_spans']]}


def validate(review: dict[str, Any], text: str, policy: dict[str, Any], audit: bool) -> None:
    """Exige una revisión humana completa y construible; lanza ValueError con el motivo."""
    ident = review.get('id')
    require(set(review) == REQUIRED, f'Campos inesperados: {ident}')
    require(review['schema_version'] == 1 and review['review_id'] == policy['review_id']
            and review['review_kind'] == 'human_review', f'Versión o tipo de revisión inválidos: {ident}')
    require(review['problem_sha256'] == hashlib.sha256(text.encode('utf-8')).hexdigest(), f'El enunciado cambió: {ident}')
    require(review['human_review_status'] == 'completed' and review['reviewer'] in policy['reviewers']
            and bool(review['reviewed_at']), f'Revisión no completada: {ident}')
    require(review['source_issue'] in policy['source_issues'], f'Estado del enunciado desconocido: {ident}')
    if audit:
        require(review['reference_check'] in policy['reference_checks'], f'Falta la comprobación de referencia: {ident}')
    else:
        require(review['reference_check'] is None, f'reference_check solo en la auditoría: {ident}')
    if review['source_issue'] in {'reject_problem', 'ambiguous_wording'} or review['reference_check'] in {'incorrect', 'ambiguous'}:
        require(bool(review['notes'].strip()), f'Falta la nota que justifica la decisión: {ident}')
    for d in review['numeric_decisions']:
        if d['decision'] == 'approve':
            require(set(d) == {'start', 'end', 'text', 'decision', 'reason', 'value'}
                    and d['reason'] == 'unambiguous_whole_quantity' and d['value'] == str(int(d['text']))
                    and not (len(d['text']) > 1 and d['text'].startswith('0')), f'Aprobación inválida: {ident}')
        else:
            require(d['decision'] == 'protect' and set(d) == {'start', 'end', 'text', 'decision', 'reason'}
                    and d['reason'] in policy['allowed_exclusion_reasons'], f'Protección inválida: {ident}')
    for span in review['w_protected_spans']:
        require(span['reason'] in policy['allowed_protection_reasons'], f'Protección W con motivo desconocido: {ident}')
    require(finalize(dict(review), text) == review, f'Campos derivados desactualizados: {ident}')
    if review['source_issue'] != 'reject_problem':
        build_conditions(text, review)  # misma validación que usará la preparación de condiciones


def apply(review: dict[str, Any], command: str, text: str, policy: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Aplica un comando de edición. Devuelve (revisión, acción): 'accept', 'skip', 'quit', 'edit' o 'help'."""
    command = command.strip()
    word, _, rest = command.partition(' ')
    review = {**review, 'numeric_decisions': [dict(d) for d in review['numeric_decisions']]}
    if command in {'', 'a'}:
        done = finalize({**review, 'human_review_status': 'completed',
                         'reviewed_at': datetime.now(timezone.utc).isoformat()}, text)
        return done, 'accept'
    if word in {'s', 'q', '?'}:
        return review, {'s': 'skip', 'q': 'quit', '?': 'help'}[word]
    if word in {'y', 'p'}:
        number, _, reason = rest.partition(' ')
        require(number.isdigit() and 1 <= int(number) <= len(review['numeric_decisions']), 'Número fuera de rango')
        d = review['numeric_decisions'][int(number) - 1]
        if word == 'y':
            require(not (len(d['text']) > 1 and d['text'].startswith('0')), 'Ceros iniciales: no se puede aprobar')
            d.update(decision='approve', reason='unambiguous_whole_quantity', value=str(int(d['text'])))
        else:
            require(reason.strip() in policy['allowed_exclusion_reasons'], f"Motivo desconocido: {reason.strip()!r}")
            d.update(decision='protect', reason=reason.strip())
            d.pop('value', None)
        return finalize(review, text), 'edit'
    if word == 'i':
        require(rest in {'none', 'ambiguous'}, 'Usar: i none | i ambiguous')
        return {**review, 'source_issue': 'none_identified' if rest == 'none' else 'ambiguous_wording'}, 'edit'
    if word == 'x':
        require(bool(rest.strip()), 'El rechazo exige una nota')
        return {**review, 'source_issue': 'reject_problem', 'notes': rest.strip()}, 'edit'
    if word == 'r':
        require(rest in policy['reference_checks'], 'Usar: r correct | r incorrect | r ambiguous')
        return {**review, 'reference_check': rest}, 'edit'
    if word == 'n':
        return {**review, 'notes': rest.strip()}, 'edit'
    raise ValueError(f'Comando desconocido: {command!r} (usar ? para ayuda)')


def render(review: dict[str, Any], text: str) -> str:
    """Enunciado con cada número marcado [N:dígitos] y la lista de decisiones."""
    pieces, cursor = [], 0
    for n, d in enumerate(review['numeric_decisions'], 1):
        pieces += [text[cursor:d['start']], f"[{n}:{d['text']}]"]
        cursor = d['end']
    pieces.append(text[cursor:])
    lines = [''.join(pieces), '']
    for n, d in enumerate(review['numeric_decisions'], 1):
        label = 'APROBAR ' if d['decision'] == 'approve' else 'proteger'
        lines.append(f"  {n:>3}  {d['text']:>12}  {label}  {'' if d['decision'] == 'approve' else d['reason']}")
    lines.append(f"\n  enunciado: {review['source_issue']}   origen del borrador: {review['draft_origin']}"
                 + (f"   referencia: {review['reference_check']}" if review['reference_check'] is not None else '')
                 + (f"\n  nota: {review['notes']}" if review['notes'] else ''))
    return '\n'.join(lines)
