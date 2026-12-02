"""Métricas de tokenización por variante y modelo; solo tokenizador, sin generar texto.

Unidad de análisis: cada entero aprobado en B, localizado en el texto de cada variante.
Métrica clave: tokens que cruzan una frontera de miles ("straddling"): en `123│45` el token
`123` mezcla dígitos de los miles y de las unidades; en `12│345` ninguno lo hace.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from src.segmentation.core import ARMS, approved_spans, force_prompt
from src.transformations.core import require

TEXT_TAGGED = ('B', 'N', 'D')


def place_value_profile(pieces: Sequence[str]) -> dict[str, Any]:
    """Perfil de los tokens que cubren un entero (incluye comas o espacios como separadores)."""
    counts = [sum(c.isdigit() for c in piece) for piece in pieces]
    n_digits = sum(counts)
    groups, straddling, position = [], 0, 0
    for count in counts:
        if not count:
            continue
        groups.append(count)
        # Grupo de miles del primer y último dígito del token, contando desde la derecha.
        straddling += (n_digits - 1 - position) // 3 != (n_digits - position - count) // 3
        position += count
    return {'n_digits': n_digits, 'n_tokens': len(pieces), 'n_digit_tokens': len(groups),
            'n_separator_tokens': counts.count(0),
            'mixed_tokens': sum(1 for p, c in zip(pieces, counts) if c and c != len(p)),
            'digit_groups': groups, 'straddling_tokens': straddling}


def shift_spans(spans: Sequence[tuple[int, int]], edits: Sequence[dict[str, Any]]) -> list[tuple[int, int]]:
    """Traslada intervalos del texto O al texto W según las ediciones de espacios."""
    shifted = []
    for start, end in spans:
        delta = 0
        for edit in edits:
            if edit['source_end'] <= start:
                delta += len(edit['output_text']) - (edit['source_end'] - edit['source_start'])
            else:
                require(edit['source_start'] >= end, 'Una edición de W toca un entero aprobado')
        shifted.append((start + delta, end + delta))
    return shifted


def variant_spans(task: dict[str, Any], audit: dict[str, dict[str, Any]], original: str) -> list[tuple[int, int]]:
    """Intervalos del entero (sin etiquetas) en el texto de la variante; mismo orden que en O."""
    base = approved_spans(audit[f"{task['id']}:B"], original)
    condition = task['condition']
    if condition == 'O' or condition in ARMS:
        spans = base
    elif condition in TEXT_TAGGED:
        spans = [(e['payload_start'], e['payload_end']) for e in audit[task['variant_id']]['edits']]
    elif condition == 'W':
        spans = shift_spans(base, audit[task['variant_id']]['edits'])
    else:
        raise ValueError(f'Condición desconocida: {condition}')
    digits = lambda text: ''.join(c for c in text if c.isdigit())  # noqa: E731
    require(len(spans) == len(base) and all(
        digits(task['problem'][s:e]) == original[bs:be] for (s, e), (bs, be) in zip(spans, base)),
        f"Enteros no recuperados en {task['variant_id']}")
    return spans


def _token_range(offsets: Sequence[tuple[int, int]], start: int, end: int) -> list[int]:
    """Índices contiguos que cubren [start, end), incluidos tokens con offset vacío intermedios."""
    hits = [i for i, (a, b) in enumerate(offsets) if a < end and b > start]
    require(bool(hits), 'Intervalo sin tokens')
    return list(range(hits[0], hits[-1] + 1))


def measure_task(tokenizer: Any, config: dict[str, Any], task: dict[str, Any],
                 spans: Sequence[tuple[int, int]]) -> dict[str, Any]:
    """Mide la tokenización de los enteros aprobados de una variante, sin generar texto.

    Renderiza el prompt con la plantilla de chat, localiza los tokens de cada intervalo y, si la tarea trae
    ``forced_segmentation``, mide los bloques forzados en lugar de los canónicos.

    Args:
        tokenizer: Tokenizador de Hugging Face con offsets de caracteres.
        config: Configuración con ``prompt``, ``chat_template_kwargs``, ``max_new_tokens`` y ``max_context_tokens``.
        task: Variante con ``variant_id``, ``id``, ``dataset``, ``condition``, ``applicable``, ``problem`` y,
            opcionalmente, ``forced_segmentation``.
        spans: Intervalos ``(inicio, fin)`` de los enteros en el texto de la variante.

    Returns:
        Solo la identidad de la variante si no es aplicable; si lo es, añade tokens de entrada y del problema,
        ``fits_context``, el perfil de cada número (``numbers``) y totales agregados (``totals``).

    Raises:
        ValueError: Si renderizar y codificar no reproduce los tokens de la plantilla, si el mensaje no aparece
            una sola vez en la plantilla o si los tokens no reproducen algún entero.
    """
    identity = {k: task[k] for k in ('variant_id', 'id', 'dataset', 'condition', 'applicable')}
    if not task['applicable']:
        return identity
    message = config['prompt'] + task['problem']
    chat = [{'role': 'user', 'content': message}]
    kwargs = config['chat_template_kwargs']
    rendered = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, **kwargs)
    encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = encoded['input_ids'], encoded['offset_mapping']
    require(ids == tokenizer.apply_chat_template(chat, tokenize=True, add_generation_prompt=True, **kwargs),
            'Renderizar y codificar no reproduce los tokens de la plantilla')
    require(rendered.count(message) == 1, 'El mensaje no aparece una única vez en la plantilla')
    region = rendered.index(message) + len(config['prompt'])
    problem_range = _token_range(offsets, region, region + len(task['problem']))

    forced_ids, forced_pieces = None, {}
    if task.get('forced_segmentation') is not None:
        forced_ids, info = force_prompt(tokenizer, config, message, task['forced_segmentation'], ids)
        forced_pieces = {(c['start'], c['end']): c['forced'] for c in info['forced_spans']}

    numbers, covered = [], set()
    for start, end in spans:
        absolute = (region + start, region + end)
        token_range = _token_range(offsets, *absolute)
        covered.update(token_range)
        pieces = forced_pieces.get((start, end)) or [tokenizer.decode([ids[i]]) for i in token_range]
        profile = place_value_profile(pieces)
        value = ''.join(c for c in task['problem'][start:end] if c.isdigit())
        require(''.join(c for p in pieces for c in p if c.isdigit()) == value,
                f"Los tokens no reproducen el entero {value!r} en {task['variant_id']}")
        numbers.append({'start': start, 'end': end, 'value': value, 'tokens': list(pieces), **profile,
                        'token_crosses_span': offsets[token_range[0]][0] < absolute[0]
                        or offsets[token_range[-1]][1] > absolute[1]})

    other_digit_tokens = sum(1 for i in problem_range if i not in covered
                             and any(c.isdigit() for c in tokenizer.decode([ids[i]])))
    input_tokens = len(forced_ids) if forced_ids is not None else len(ids)
    digits = sum(n['n_digits'] for n in numbers)
    digit_tokens = sum(n['n_digit_tokens'] for n in numbers)
    return {**identity,
            'segmentation_scheme': task['forced_segmentation']['scheme'] if forced_ids is not None else None,
            'input_tokens': input_tokens,
            'problem_tokens': len(problem_range) + input_tokens - len(ids),
            'fits_context': input_tokens + config['max_new_tokens'] <= config['max_context_tokens'],
            'numbers': numbers,
            'totals': {'numbers': len(numbers), 'digits': digits, 'digit_tokens': digit_tokens,
                       'separator_tokens': sum(n['n_separator_tokens'] for n in numbers),
                       'straddling_tokens': sum(n['straddling_tokens'] for n in numbers),
                       'numbers_straddling': sum(1 for n in numbers if n['straddling_tokens']),
                       'digits_per_digit_token': round(digits / digit_tokens, 6) if digit_tokens else None,
                       'other_digit_tokens': other_digit_tokens}}


def summarize(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Resumen descriptivo por condición sobre variantes aplicables."""
    summary: dict[str, dict[str, Any]] = {}
    for condition in dict.fromkeys(r['condition'] for r in rows):
        measured = [r for r in rows if r['condition'] == condition and r['applicable']]
        if not measured:
            continue
        numbers = [n for r in measured for n in r['numbers']]
        long = [n for n in numbers if n['n_digits'] >= 4]
        digit_tokens = sum(n['n_digit_tokens'] for n in numbers)
        summary[condition] = {
            'variants': len(measured), 'numbers': len(numbers), 'numbers_4plus_digits': len(long),
            'mean_input_tokens': round(sum(r['input_tokens'] for r in measured) / len(measured), 3),
            'max_input_tokens': max(r['input_tokens'] for r in measured),
            'all_fit_context': all(r['fits_context'] for r in measured),
            'digits_per_digit_token': round(sum(n['n_digits'] for n in numbers) / digit_tokens, 6) if digit_tokens else None,
            'separator_tokens': sum(n['n_separator_tokens'] for n in numbers),
            'straddling_tokens': sum(n['straddling_tokens'] for n in numbers),
            'share_4plus_straddling': round(sum(1 for n in long if n['straddling_tokens']) / len(long), 6) if long else None,
        }
    return summary
