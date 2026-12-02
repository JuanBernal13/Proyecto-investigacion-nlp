"""Segmentación forzada: mismo texto, distinta secuencia de tokens para los enteros aprobados.

Solo para tokenizadores que agrupan dígitos en bloques de hasta 3 de izquierda a derecha
(OLMo-2, Llama-3.2). Los enteros forzados son exactamente los aprobados y verificados en la
condición B (idéntica en conditions_v1 y conditions_v2); el resto del texto conserva su tokenización canónica.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from src.transformations.core import require

# Condición -> esquema. La segmentación canónica (L2R) es la de la condición O.
ARMS = {'S_R2L': 'R2L', 'S_1D': '1D'}
SCHEMES = ('L2R', 'R2L', '1D')


def chunks(digits: str, scheme: str) -> list[str]:
    """Bloques de un entero ASCII según el esquema."""
    require(digits.isascii() and digits.isdigit(), 'Solo enteros con dígitos ASCII')
    if scheme == '1D':
        return list(digits)
    if scheme == 'L2R':
        return [digits[i:i + 3] for i in range(0, len(digits), 3)]
    if scheme == 'R2L':
        head = len(digits) % 3
        return ([digits[:head]] if head else []) + [digits[i:i + 3] for i in range(head, len(digits), 3)]
    raise ValueError(f'Esquema desconocido: {scheme}')


def approved_spans(b_audit: dict[str, Any], problem: str) -> list[tuple[int, int]]:
    """Intervalos [inicio, fin) del texto O, tomados de las ediciones verificadas de B."""
    require(b_audit['condition'] == 'B', 'Los intervalos salen de la auditoría de B')
    if not b_audit['applicable']:
        return []
    require(b_audit['value_and_context_checks'] == 'passed', 'Auditoría de B no superada')
    spans = []
    for edit in b_audit['edits']:
        start, end = edit['source_start'], edit['source_end']
        require(problem[start:end] == edit['source_text'] == edit['value_before'] == edit['value_after'],
                'Intervalo desalineado con el texto original')
        chunks(edit['source_text'], 'L2R')  # valida que sea un entero ASCII
        spans.append((start, end))
    require(spans == sorted(spans) and all(a[1] <= b[0] for a, b in zip(spans, spans[1:])),
            'Intervalos desordenados o solapados')
    return spans


def changes_segmentation(problem: str, spans: Sequence[tuple[int, int]], scheme: str) -> bool:
    """Indica si un esquema altera la segmentación canónica de algún entero.

    Args:
        problem: Texto original del problema.
        spans: Intervalos ``(inicio, fin)`` de los enteros en ``problem``.
        scheme: Esquema de bloques (``L2R``, ``R2L`` o ``1D``).

    Returns:
        True si en algún intervalo los bloques del esquema difieren de los de L2R.

    Raises:
        ValueError: Si algún intervalo no es un entero ASCII o el esquema es desconocido.
    """
    return any(chunks(problem[s:e], scheme) != chunks(problem[s:e], 'L2R') for s, e in spans)


def force(
    ids: Sequence[int], offsets: Sequence[tuple[int, int]], text: str, region_start: int,
    spans: Sequence[tuple[int, int]], scheme: str, token_id: Callable[[str], int],
) -> tuple[list[int], list[dict[str, Any]]]:
    """Sustituye los tokens que cubren cada intervalo por los bloques del esquema.

    `ids`/`offsets` son la codificación canónica de `text` (prompt completo ya renderizado);
    los intervalos son relativos al problema, que empieza en `region_start`.
    Exige que la segmentación canónica de cada entero sea L2R y que sus tokens lo cubran exactamente.
    """
    require(len(ids) == len(offsets), 'Offsets incompletos')
    forced: list[int] = []
    changes = []
    cursor = 0
    for span_start, span_end in spans:
        s, e = region_start + span_start, region_start + span_end
        digits = text[s:e]
        inside = [i for i in range(cursor, len(ids)) if offsets[i][0] < e and offsets[i][1] > s]
        require(inside and inside == list(range(inside[0], inside[-1] + 1)), f'Sin tokens para {digits!r}')
        first, last = inside[0], inside[-1]
        require(offsets[first][0] == s and offsets[last][1] == e
                and all(offsets[i][1] == offsets[i + 1][0] for i in range(first, last)),
                f'Los tokens canónicos no delimitan exactamente {digits!r}')
        canonical = [text[offsets[i][0]:offsets[i][1]] for i in inside]
        require(canonical == chunks(digits, 'L2R'), f'Segmentación canónica no L2R para {digits!r}: {canonical}')
        replacement = [token_id(c) for c in chunks(digits, scheme)]
        forced.extend(ids[cursor:first])
        forced.extend(replacement)
        changes.append({'start': span_start, 'end': span_end, 'digits': digits,
                        'canonical': canonical, 'forced': chunks(digits, scheme)})
        cursor = last + 1
    forced.extend(ids[cursor:])
    return forced, changes


def force_prompt(tokenizer: Any, config: dict[str, Any], message: str, spec: dict[str, Any],
                 canonical_ids: list[int]) -> tuple[list[int], dict[str, Any]]:
    """Mismo texto, otros tokens: solo cambian los enteros aprobados del problema."""
    def chunk_id(chunk: str) -> int:
        """Obtiene el identificador del token que representa exactamente un bloque.

        Args:
            chunk: Texto del bloque de dígitos.

        Returns:
            Identificador del token en el vocabulario.

        Raises:
            ValueError: Si el vocabulario no tiene un token que decodifique exactamente a ``chunk``.
        """
        token_id = tokenizer.convert_tokens_to_ids(chunk)
        require(isinstance(token_id, int) and token_id != tokenizer.unk_token_id
                and tokenizer.decode([token_id]) == chunk, f'El vocabulario no tiene un token exacto para {chunk!r}')
        return token_id

    rendered = tokenizer.apply_chat_template(
        [{'role': 'user', 'content': message}], tokenize=False, add_generation_prompt=True,
        **config['chat_template_kwargs'])
    encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    require(encoded['input_ids'] == canonical_ids, 'Renderizar y codificar no reproduce los tokens de la plantilla')
    require(rendered.count(message) == 1, 'El mensaje no aparece una única vez en la plantilla')
    region_start = rendered.index(message) + len(config['prompt'])
    ids, changes = force(canonical_ids, encoded['offset_mapping'], rendered, region_start,
                         [tuple(s) for s in spec['spans']], spec['scheme'], chunk_id)
    require(ids != canonical_ids, 'La segmentación forzada no cambia ningún token')
    require(tokenizer.decode(ids) == tokenizer.decode(canonical_ids), 'La segmentación forzada altera el texto')
    return ids, {'segmentation_scheme': spec['scheme'], 'forced_spans': changes}
