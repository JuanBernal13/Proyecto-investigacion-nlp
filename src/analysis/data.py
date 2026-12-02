"""Tabla de análisis a partir de pares (inferencia, evaluación) en SQLite, en solo lectura.

Una fila por (modelo, variante). Codificaciones del resultado (plan §5, §9):
  y_strict: 1 correct; 0 incorrect o indeterminate sobre texto generado; NaN si no aplicable o sin generación.
  y_excl:   como y_strict, pero indeterminate = NaN (sensibilidad 1).
  y_v13:    como y_strict, pero las extracciones tolerantes de v1.4 (última etiqueta, último número) = 0
            (sensibilidad 6: reglas de formato estrictas de v1.3).
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
import json
from pathlib import Path
import sqlite3
from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.core import LENIENT_EXTRACTIONS
from src.transformations.core import require

FAMILIES = {'left_to_right_chunks_of_3': 'chunked', 'single_digit': 'digit'}
COLUMNS = ['model', 'family', 'problem', 'dataset', 'origin', 'condition', 'applicable',
           'source_status', 'classification', 'missing', 'reached_token_limit', 'y_strict', 'y_excl', 'y_v13']


def _read_run(path: Path, table: str) -> tuple[dict[str, Any], list[tuple[str, str]]]:
    """Lee en solo lectura una base SQLite de ejecución y devuelve su metadato y sus filas.

    Args:
        path: Ruta de la base SQLite.
        table: ``evaluations`` (se lee la columna ``result``) o ``tasks`` (se lee la columna ``payload``).

    Returns:
        Tupla con el diccionario de la tabla ``run`` (valores decodificados de JSON) y la lista de pares
        ``(variant_id, contenido JSON sin decodificar)`` en orden de inserción.

    Raises:
        ValueError: Si ``path`` no es un archivo existente.
    """
    require(path.is_file(), f'No existe {path}')
    connection = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)
    try:
        run = {k: json.loads(v) for k, v in connection.execute('SELECT key, value FROM run')}
        column = 'result' if table == 'evaluations' else 'payload'
        rows = connection.execute(f'SELECT variant_id, {column} FROM {table} ORDER BY rowid').fetchall()
    finally:
        connection.close()
    return run, rows


def origin_of(problem: str) -> str:
    """Los identificadores siguen DATASET-split-número (p. ej. GSM8K-train-01044, MATH-test-00012)."""
    parts = problem.split('-')
    require(len(parts) >= 3 and parts[1] in {'train', 'test'}, f'Identificador sin split reconocible: {problem}')
    return parts[1]


def records(evaluations: Iterable[dict[str, Any]], model: str, family: str) -> list[dict[str, Any]]:
    """Convierte evaluaciones de un modelo en filas de la tabla de análisis, con las codificaciones del resultado.

    Args:
        evaluations: Resultados de evaluación ya decodificados (``id``, ``dataset``, ``condition``, ``applicable``,
            ``source_status``, ``classification`` y opcionalmente ``extraction`` y ``reached_token_limit``).
        model: Identificador del modelo evaluado.
        family: Familia de tokenizador del modelo (``chunked`` o ``digit``).

    Returns:
        Una fila por evaluación con las columnas de ``COLUMNS``. ``y_strict``, ``y_excl`` e ``y_v13`` son NaN si
        la variante no es aplicable o no tiene generación.

    Raises:
        ValueError: Si una clasificación no es ``correct``, ``incorrect`` ni ``indeterminate``, o si el
            identificador del problema no tiene un split reconocible.
    """
    out = []
    for row in evaluations:
        applicable = bool(row['applicable'])
        status, classification = row['source_status'], row['classification']
        missing = applicable and status != 'generated'
        if not applicable or missing:
            strict = excl = v13 = np.nan
        else:
            require(classification in {'correct', 'incorrect', 'indeterminate'}, f'Clasificación desconocida: {classification}')
            strict = 1.0 if classification == 'correct' else 0.0
            excl = np.nan if classification == 'indeterminate' else strict
            v13 = 0.0 if row.get('extraction') in LENIENT_EXTRACTIONS else strict
        out.append({'model': model, 'family': family, 'problem': row['id'], 'dataset': row['dataset'],
                    'origin': origin_of(row['id']), 'condition': row['condition'], 'applicable': applicable,
                    'source_status': status, 'classification': classification, 'missing': missing,
                    'reached_token_limit': row.get('reached_token_limit'), 'y_strict': strict, 'y_excl': excl,
                    'y_v13': v13})
    return out


def load(pairs: Sequence[tuple[Path, Path]], registry: Sequence[dict[str, str]]) -> pd.DataFrame:
    """Une las evaluaciones; verifica que cada evaluación procede de su inferencia.

    Un modelo puede tener varias ejecuciones (conjuntos A y B del estudio). Si una variante (modelo, problema,
    condición) aparece en más de una, se conserva la de la primera ejecución listada y se informa en
    table.attrs['duplicates'] cuántas coinciden en clasificación (determinismo entre ejecuciones).
    """
    families = {m['id']: FAMILIES[m['number_segmentation']] for m in registry}
    frames, seen = [], set()
    for inference_db, evaluation_db in pairs:
        inference_run, _ = _read_run(inference_db, 'tasks')
        evaluation_run, rows = _read_run(evaluation_db, 'evaluations')
        identity = evaluation_run['identity']
        identity = json.loads(identity) if isinstance(identity, str) else identity
        require(identity['source_run_id'] == inference_run['run_id'],
                f'{evaluation_db} no evalúa la inferencia {inference_db}')
        model = inference_run['identity']['model']['id']
        require(model in families, f'Modelo desconocido: {model}')
        require(inference_run['run_id'] not in seen, f'Ejecución repetida: {inference_db}')
        seen.add(inference_run['run_id'])
        frames.append(pd.DataFrame(records((json.loads(r) for _, r in rows), model, families[model]), columns=COLUMNS))
    table = pd.concat(frames, ignore_index=True)
    key = ['model', 'problem', 'condition']
    repeated = table[table.duplicated(key, keep=False) & table['applicable'] & ~table['missing']]
    agree = repeated.groupby(key)['classification'].nunique().eq(1)
    table = table.drop_duplicates(key, keep='first').reset_index(drop=True)
    table.attrs['duplicates'] = {'variants': int(len(agree)), 'same_classification': int(agree.sum()),
                                 'agreement': float(agree.mean()) if len(agree) else None}
    return table
