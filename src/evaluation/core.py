"""Reglas conservadoras: un fallo del verificador nunca demuestra una respuesta incorrecta."""
from __future__ import annotations

from fractions import Fraction
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any


class ExtractionError(ValueError):
    """No existe una respuesta final inequívoca bajo las reglas configuradas."""


def boxed_blocks(text: str) -> list[tuple[int, int, str]]:
    """Bloques exteriores completos; las llaves escapadas no cambian profundidad."""
    answers: list[tuple[int, int, str]] = []
    consumed = 0
    for match in re.finditer(r'\\boxed\s*\{', text):
        if match.start() < consumed:
            continue
        depth, start, cursor = 1, match.end(), match.end()
        while cursor < len(text) and depth:
            if text[cursor] == '\\':
                cursor += 2
                continue
            if text[cursor] == '{':
                depth += 1
            elif text[cursor] == '}':
                depth -= 1
            cursor += 1
        if depth == 0:
            answers.append((match.start(), cursor, text[start:cursor-1].strip()))
            consumed = cursor
    return answers


def extract_boxed(text: str) -> str:
    """Último bloque exterior completo con llaves anidadas."""
    answers = boxed_blocks(text)
    if not answers or not answers[-1][2]:
        raise ExtractionError('no_complete_boxed')
    return answers[-1][2]


# Extracciones añadidas en el plan v1.4 (más tolerantes con el formato); el análisis las cuenta como fallo en la
# sensibilidad 6 para reproducir las reglas estrictas de v1.3.
LENIENT_EXTRACTIONS = frozenset({'last_final_tag', 'last_number_fallback', 'tag_last_number'})
NUMBER = re.compile(r'-?\d[\d,]*(?:\.\d+)?')
NUM_TAG = re.compile(r'<num>\s*(\d[\d ,]*?)\s*</num>')


def normalize_num_tags(text: str) -> str:
    """v1.4: <num>…</num> copiado del enunciado se lee como define el prompt (un entero; los espacios entre
    dígitos son formato): '<num>12 0 0 0</num>' -> '12000', '<num>12,000</num>' -> '12,000'."""
    return NUM_TAG.sub(lambda m: re.sub(r'(?<=\d) +(?=\d)', '', m[1]), text)


def extract_prediction(text: str, dataset: str, truncated: bool = False) -> tuple[str, str]:
    """MATH toma la última etiqueta completa o el último \\boxed (propuesta 5.6).

    GSM8K (v1.4): una etiqueta completa -> esa; varias -> la última completa; ninguna -> línea «Final answer» o,
    si la respuesta terminó sola (no cortada por el límite de tokens), el último número del texto.
    """
    text = normalize_num_tags(text)
    tags = [m[1].strip() for m in re.finditer(r'<final>((?:(?!<final>|</final>).)*)</final>', text, re.DOTALL)]
    if dataset == 'MATH':
        if tags and tags[-1]:
            return tags[-1], 'final_tag'
        return extract_boxed(text), 'boxed_fallback'
    if len(tags) == 1 and tags[0] and text.count('<final>') == 1 and text.count('</final>') == 1:
        return tags[0], 'final_tag'
    complete = [t for t in tags if t]
    if complete:
        return complete[-1], 'last_final_tag'
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    match = re.fullmatch(r'Final answer\s*(?:is\s*:?\s*|:\s*)(.+)', lines[-1], re.IGNORECASE) if lines else None
    if match is not None:
        return match[1].strip(), 'final_line_fallback'
    if truncated:
        # Una respuesta cortada (p. ej. un bucle) no tiene respuesta final: su último número sería casual.
        raise ExtractionError('truncated_without_final')
    numbers = NUMBER.findall(text)
    if not numbers:
        raise ExtractionError('no_final_answer')
    return numbers[-1].rstrip(','), 'last_number_fallback'


def unwrap_math(text: str) -> str:
    """Quita delimitadores matemáticos y un \\boxed que abarque toda la respuesta.

    Args:
        text: Respuesta o referencia en texto.

    Returns:
        El contenido sin ``$$``, ``$``, ``\\(...\\)`` ni ``\\[...\\]`` exteriores, con el signo menos Unicode
        sustituido por ``-``, y sin el ``\\boxed{}`` si lo ocupa por completo.

    Raises:
        ExtractionError: Si el bloque ``\\boxed`` no abarca la respuesta entera.
    """
    value = text.strip().replace('\N{MINUS SIGN}', '-')
    for left, right in (('$$', '$$'), ('$', '$'), (r'\(', r'\)'), (r'\[', r'\]')):
        if value.startswith(left) and value.endswith(right) and len(value) > len(left)+len(right):
            value = value[len(left):-len(right)].strip()
            break
    if re.match(r'\\boxed\s*\{', value):
        # El bloque debe abarcar la respuesta entera, sin texto residual.
        blocks = boxed_blocks(value)
        if len(blocks) != 1 or blocks[0][:2] != (0, len(value)):
            raise ExtractionError('boxed_has_extra_content')
        value = blocks[0][2]
    return value


def strip_currency(prediction: str) -> str:
    """v1.4: quita un signo de dólar inicial ($60,000 o \\$60,000) y un punto final («60000.») de la PREDICCIÓN.

    Solo se aplica a la respuesta del modelo, nunca a la referencia: así la validez de las referencias (y los
    conjuntos preparados, que la usan) no cambia. Un par $...$ es notación matemática y lo resuelve unwrap_math.
    """
    value = prediction.strip()
    pattern = r'^([+-]?)\\\$\s*' if value.endswith('$') else r'^([+-]?)\\?\$\s*'
    value = re.sub(pattern, r'\1', value)
    if value.endswith('.') and not value.endswith('..'):
        value = value[:-1].rstrip()
    return value


def numeric_value(text: str) -> Fraction:
    """Decimal/entero/racional exacto; comas solo en grupos de miles válidos."""
    value = unwrap_math(text)
    atom = r'[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)'
    if not re.fullmatch(rf'{atom}(?:\s*/\s*{atom})?', value, flags=re.ASCII):
        raise ExtractionError('unsupported_numeric_answer')
    parts = [Fraction(part.strip().replace(',', '')) for part in value.split('/')]
    try:
        return parts[0] if len(parts) == 1 else parts[0] / parts[1]
    except ZeroDivisionError as exc:
        raise ExtractionError('zero_denominator') from exc


def indeterminate(reason: str, **details: Any) -> dict[str, Any]:
    """Construye el resultado de una evaluación que no se puede decidir.

    Args:
        reason: Motivo por el que es indeterminada.
        **details: Campos adicionales que se incluyen en el resultado.

    Returns:
        Diccionario con ``classification`` igual a ``indeterminate``, ``reason`` y ``details``.
    """
    return {'classification': 'indeterminate', 'reason': reason, **details}


def symbolic_compare(gold: str, prediction: str, timeout: float) -> dict[str, Any]:
    """El plazo incluye importación, parsing y simplificación; run mata y espera al hijo."""
    try:
        completed = subprocess.run(
            [sys.executable, '-m', 'src.evaluation.worker'],
            input=json.dumps({'gold': gold, 'prediction': prediction}),
            capture_output=True, text=True, encoding='utf-8', timeout=timeout,
            cwd=Path(__file__).resolve().parents[2], check=False,
        )
        if completed.returncode:
            return indeterminate('worker_failure', worker_returncode=completed.returncode)
        result = json.loads(completed.stdout)
        if result.get('classification') not in {'correct', 'incorrect', 'indeterminate'}:
            return indeterminate('invalid_worker_result')
        return result
    except subprocess.TimeoutExpired:
        return indeterminate('verification_timeout')
    except (OSError, ValueError) as exc:
        return indeterminate('verifier_error', error=f'{type(exc).__name__}: {exc}')


def evaluate(dataset: str, response: str, reference: dict[str, Any], config: dict[str, Any],
             truncated: bool = False) -> dict[str, Any]:
    """Evalúa una salida; las referencias se reciben únicamente en este módulo.

    truncated: la generación llegó al límite de tokens (v1.4: sin respaldo del último número en GSM8K).
    """
    if dataset not in {'GSM8K', 'MATH'}:
        raise ValueError('Dataset no admitido')
    if not isinstance(response, str) or len(response) > config['max_response_chars']:
        return indeterminate('response_size_or_type')
    try:
        prediction, extraction = extract_prediction(response, dataset, truncated)
    except ExtractionError as exc:
        return indeterminate(str(exc), extraction=None)
    raw_prediction, prediction = prediction, strip_currency(prediction)
    details = {'prediction': raw_prediction, 'extraction': extraction,
               'final_open_count': response.count('<final>'),
               'fallback_used': extraction != 'final_tag'}
    if len(prediction) > config['max_answer_chars']:
        return indeterminate('answer_too_long', **details)
    try:
        if dataset == 'GSM8K':
            solution = reference['solution']
            if solution.count('####') != 1:
                return indeterminate('invalid_reference_marker', **details)
            gold = numeric_value(solution.split('####')[1].strip())
            if gold != numeric_value(reference['answer']):
                return indeterminate('reference_disagreement', **details)
            try:
                predicted = numeric_value(prediction)
            except (ExtractionError, ValueError, ZeroDivisionError) as exc:
                # v1.4: la respuesta trae texto o cuentas ('14000 steps', '8000 + 6000 = 14000'): último número.
                numbers = NUMBER.findall(prediction)
                try:
                    predicted = numeric_value(numbers[-1].rstrip(',')) if numbers else None
                except (ExtractionError, ValueError, ZeroDivisionError):
                    predicted = None
                if predicted is None:
                    return indeterminate('prediction_numeric_parse', error=str(exc), **details)
                details = {**details, 'extraction': 'tag_last_number', 'fallback_used': True}
            return {'classification': 'correct' if gold == predicted else 'incorrect',
                    'reason': 'exact_rational', 'reference_normalized': str(gold),
                    'prediction_normalized': str(predicted), **details}
        gold = reference['answer']
        if not isinstance(gold, str) or not gold.strip() or len(gold) > config['max_answer_chars']:
            return indeterminate('invalid_reference_answer', **details)
        result = symbolic_compare(gold, prediction, config['timeout_seconds'])
        return {**result, **details}
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        return indeterminate('reference_error', error=f'{type(exc).__name__}: {exc}', **details)
