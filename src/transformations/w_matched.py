"""W emparejada con B: tantos espacios dobles como tokens añade B al mismo problema.

W en conditions_v1 duplicaba todos los espacios de prosa autorizados (~35 tokens por problema, unas 3 veces
lo que añade B). En conditions_v2, W duplica solo k_i espacios, donde k_i es la media, sobre los cuatro
tokenizadores, de tokens(B_i) − tokens(O_i). Cada espacio doble añade 1 token en Qwen2.5, OLMo-2 y Llama-3.2
y 0,79–1 en SmolLM2 (medido en tokenization_v1).

Los espacios elegidos son un subconjunto, repartido uniformemente, de las ediciones de W de v1, que ya
excluían expresiones protegidas (números, unidades, notación matemática, tablas).
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from src.transformations.core import require


def evenly_spaced(n: int, k: int) -> list[int]:
    """k índices distintos de range(n), repartidos uniformemente (centro de cada tramo)."""
    require(0 <= k <= n, 'k debe estar entre 0 y n')
    return [int((j + 0.5) * n / k) for j in range(k)]


def apply_space_edits(original: str, edits: Sequence[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    """Aplica ediciones de v1 (un espacio -> dos) y recalcula sus offsets de salida."""
    pieces, cursor, shift, placed = [], 0, 0, []
    for edit in sorted(edits, key=lambda e: e['source_start']):
        start, end = edit['source_start'], edit['source_end']
        require(start >= cursor and original[start:end] == edit['source_text'] == ' '
                and edit['output_text'] == '  ', 'Edición de W inesperada')
        pieces += [original[cursor:start], edit['output_text']]
        placed.append({**edit, 'output_start': start + shift, 'output_end': start + shift + 2})
        shift += 1
        cursor = end
    pieces.append(original[cursor:])
    return ''.join(pieces), placed


def target_tokens(b_minus_o: Sequence[int]) -> int:
    """Media redondeada (mitad hacia arriba) de tokens(B) − tokens(O) sobre los tokenizadores."""
    require(len(b_minus_o) > 0 and all(d >= 0 for d in b_minus_o), 'Diferencias de tokens inválidas')
    return int(sum(b_minus_o) / len(b_minus_o) + 0.5)


def matched_w(original: str, v1_edits: Sequence[dict[str, Any]], b_minus_o: Sequence[int] | None,
              ) -> dict[str, Any]:
    """Texto y auditoría de W v2. `b_minus_o` es None si B no es aplicable (W tampoco lo es)."""
    candidates = sorted(v1_edits, key=lambda e: e['source_start'])
    if b_minus_o is None:
        return {'problem': original, 'applicable': False, 'non_applicable_reason': 'no_B_token_reference',
                'edits': [], 'changed_from_original': False, 'w_target_tokens': None,
                'w_candidate_spaces': len(candidates), 'w_doubled_spaces': 0, 'w_shortfall': 0}
    target = target_tokens(b_minus_o)
    k = min(target, len(candidates))
    chosen = [candidates[i] for i in evenly_spaced(len(candidates), k)]
    text, placed = apply_space_edits(original, chosen)
    restored = list(text)
    for edit in reversed(placed):  # borrar exactamente el espacio insertado en cada posición registrada
        require(text[edit['output_start']:edit['output_end']] == '  ', 'Offset de salida incorrecto')
        del restored[edit['output_start']]
    require(''.join(restored) == original, 'W no se reduce exactamente al original')
    return {'problem': text, 'applicable': k > 0, 'non_applicable_reason': None if k else 'no_permitted_space',
            'edits': placed, 'changed_from_original': k > 0, 'w_target_tokens': target,
            'w_candidate_spaces': len(candidates), 'w_doubled_spaces': k, 'w_shortfall': target - k}
