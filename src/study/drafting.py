"""Borradores de revisión con reglas explícitas, para que una persona los confirme o corrija.

El borrador sigue el esquema de data/processed/pilot_40_review_v1.jsonl y la política del piloto:
aprueba solo enteros aislados que denotan cantidades enteras; protege decimales, fracciones, separadores de
miles, exponentes, fechas probables, listas numéricas, identificadores, signos/operadores adyacentes y LaTeX
compuesto. Las protecciones de W cubren números, grupos cantidad-unidad y notación, con los mismos patrones
que src/transformations/core.py. Ningún borrador es una decisión: `human_review_status` = 'pending'.
"""
from __future__ import annotations

import hashlib
import re
from typing import Any

from src.transformations.core import _notation  # mismos patrones de notación que el validador

MONTHS = r'(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)'
YEAR_CUE = re.compile(r'(?:\b(?:in|since|by|until|till|year|of|from|to|born|during|before|after)\s+)$', re.IGNORECASE)
LEFT_BARRIER = re.compile(r'[0-9][.,/-]$|(?:[/+^-]|\^\s*\{)\s*$')  # idéntico a core._validate_binding
RIGHT_BARRIER = re.compile(r'\s*(?:[.,/-][0-9]|[/^])')


def _covered(start: int, end: int, spans: list[tuple[int, int]]) -> bool:
    """Indica si el intervalo ``[start, end)`` está contenido en alguno de los intervalos dados.

    Args:
        start: Inicio del intervalo.
        end: Fin del intervalo (exclusivo).
        spans: Intervalos ``(inicio, fin)`` de protección.

    Returns:
        True si algún intervalo de ``spans`` lo contiene por completo.
    """
    return any(s <= start and end <= e for s, e in spans)


def classify(text: str, dataset: str, start: int, end: int, notation: list[tuple[int, int, str]]) -> str | None:
    """Motivo de protección, o None si el borrador aprueba el entero."""
    digits, left, right = text[start:end], text[:start], text[end:]
    inside = [n for n in notation if n[0] <= start and end <= n[1]]
    if inside:
        literal = inside[0][2]
        if '\\begin{tabular}' in literal:
            return 'table'
        if not (literal.startswith('$') and literal.strip('$').strip() == digits):
            return 'compound_latex'
    if len(digits) > 1 and digits.startswith('0'):
        return 'digit_identity_or_rule'
    if re.search(r'[0-9]\.$', left) or re.match(r'\.[0-9]', right):
        return 'decimal'
    # "3 1/2": la parte entera (seguida de " 1/2") y el numerador (precedido de "3 ") son una fracción mixta.
    if re.match(r' [0-9]+/[0-9]', right) or (re.search(r'[0-9] $', left) and re.match(r'/[0-9]', right)):
        return 'mixed_fraction'
    if re.search(r'/\s*$', left) or re.match(r'\s*/', right):
        return 'fraction'
    if re.search(r'[0-9],$', left) or re.match(r',[0-9]{3}(?![0-9])', right):
        return 'existing_thousands_separator'
    if re.search(r'\^\s*\{?\s*$', left) or re.match(r'\s*\^', right):
        return 'exponent'
    if (re.search(MONTHS + r'\.?\s*$', left, re.IGNORECASE) or re.match(r'\s*' + MONTHS + r'\b', right, re.IGNORECASE)
            or (len(digits) == 4 and 1800 <= int(digits) <= 2099 and YEAR_CUE.search(left) and not left.endswith('$'))):
        return 'date'
    window = text[max(0, start - 12):end + 12]
    if re.search(r'[0-9]+\s*,\s*[0-9]+\s*,\s*[0-9]+', window):
        return 'numeric_list'
    if (left and (left[-1].isalnum() or left[-1] in '_\\')) or (right and (right[0].isalnum() or right[0] == '_')):
        return 'digit_identity_or_rule'
    if LEFT_BARRIER.search(left) or RIGHT_BARRIER.match(right):
        return 'sign_or_operator'
    return None


def protected_spans(text: str, dataset: str) -> list[dict[str, Any]]:
    """Calcula los intervalos del texto que W no debe tocar.

    Cubre notación y tablas, fracciones mixtas, todo literal numérico y los grupos número-unidad.

    Args:
        text: Enunciado del problema.
        dataset: ``GSM8K`` o ``MATH``; en MATH también se protege la notación ``$...$``.

    Returns:
        Diccionarios ``start``, ``end``, ``text`` y ``reason`` sin duplicados, ordenados por ``(start, end)``.
    """
    spans: list[dict[str, Any]] = []

    def add(start: int, end: int, reason: str) -> None:
        """Añade un intervalo protegido si no existe ya uno con los mismos límites.

        Args:
            start: Inicio del intervalo.
            end: Fin del intervalo (exclusivo).
            reason: Motivo de la protección.
        """
        if not any(s['start'] == start and s['end'] == end for s in spans):
            spans.append({'start': start, 'end': end, 'text': text[start:end], 'reason': reason})

    for start, end, literal in _notation(text, dataset):
        add(start, end, 'table' if '\\begin{tabular}' in literal else 'math_notation')
    for m in re.finditer(r'[0-9]+ [0-9]+/[0-9]+', text):
        add(m.start(), m.end(), 'mixed_fraction')
    for m in re.finditer(r'[0-9]+', text):
        add(m.start(), m.end(), 'numeric_literal')
        unit = re.match(r' [A-Za-z]+', text[m.end():])
        if unit:
            add(m.start(), m.end() + unit.end(), 'quantity_unit')
    return sorted(spans, key=lambda s: (s['start'], s['end']))


def draft(problem: dict[str, Any], reviewer: str, base: dict[str, Any] | None = None) -> dict[str, Any]:
    """Borrador pendiente; si `base` es una revisión previa (piloto), se parte de sus decisiones."""
    text, dataset = problem['problem'], problem['dataset']
    notation = _notation(text, dataset)
    if base is not None:
        decisions = [dict(d) for d in base['numeric_decisions']]
        spans = [dict(s) for s in base['w_protected_spans']]
        origin, notes = 'pilot_ai_review', base['notes']
    else:
        decisions = []
        for m in re.finditer(r'[0-9]+', text):
            reason = classify(text, dataset, m.start(), m.end(), notation)
            decision = {'start': m.start(), 'end': m.end(), 'text': m.group(), 'decision': 'protect' if reason else 'approve',
                        'reason': reason or 'unambiguous_whole_quantity'}
            if not reason:
                decision['value'] = str(int(m.group()))
            decisions.append(decision)
        spans, origin, notes = protected_spans(text, dataset), 'heuristic_draft', ''
    return finalize({'schema_version': 1, 'review_id': 'study-review-v1', 'id': problem['id'], 'dataset': dataset,
                     'problem_sha256': hashlib.sha256(text.encode('utf-8')).hexdigest(),
                     'review_kind': 'human_review', 'draft_origin': origin, 'human_review_status': 'pending',
                     'reviewer': reviewer, 'reviewed_at': None, 'source_issue': 'none_identified',
                     'reference_check': None, 'numeric_decisions': decisions, 'w_protected_spans': spans,
                     'notes': notes}, text)


def finalize(review: dict[str, Any], text: str) -> dict[str, Any]:
    """Recalcula los campos derivados (espacios W y contrastes) a partir de decisiones y protecciones."""
    spans = [(s['start'], s['end']) for s in review['w_protected_spans']]
    spaces = [m.start() for m in re.finditer(r'(?<=\S) (?=\S)', text) if not _covered(m.start(), m.end(), spans)]
    approved = [d for d in review['numeric_decisions'] if d['decision'] == 'approve']
    return review | {'w_candidate_space_offsets': spaces,
                     'contrast_candidates': {'B_vs_O': bool(approved), 'N_vs_B': any(len(d['text']) >= 4 for d in approved),
                                             'D_vs_B': any(len(d['text']) >= 2 for d in approved), 'W_vs_O': bool(spaces)}}
