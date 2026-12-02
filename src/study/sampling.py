"""Selección de muestras (plan §4): A (condiciones textuales), B (censo S_R2L) y auditoría de desarrollo.

Reglas, en orden:
1. Marco: se excluyen los problemas MATH con figuras [asy] (los modelos solo reciben texto).
2. Solapamientos: textos normalizados idénticos entre fuentes. Un problema de entrenamiento idéntico a uno de
   prueba se excluye (se conserva el de prueba); duplicados dentro de una fuente conservan el primero.
3. Piloto: sus 40 problemas no entran en A ni en B.
4. Auditoría de desarrollo: los 40 del piloto + `extra_train` de entrenamiento al azar, excluidos de B.
5. A: muestreo aleatorio simple en GSM8K test y estratificado por nivel (asignación proporcional, restos
   mayores) en MATH-500, con probabilidad de inclusión n_h/N_h.
6. B: todos los problemas restantes de las cuatro fuentes con un entero aislado de ≥4 dígitos cuya
   longitud no es múltiplo de 3. Es un filtro de candidatos: la revisión humana decide la elegibilidad.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
import hashlib
import re
from typing import Any

import numpy as np

from src.analysis.stats import rng_for
from src.study.sources import has_asy, normalized

INTEGER = re.compile(r'(?<![\d.,])\d+(?![\d]|[.,]\d)')


def r2l_candidate(text: str) -> bool:
    """Indica si un texto tiene un entero aislado donde S_R2L cambiaría la segmentación.

    Args:
        text: Enunciado del problema.

    Returns:
        True si algún entero aislado tiene al menos 4 dígitos y una longitud que no es múltiplo de 3.
    """
    return any(len(n) >= 4 and len(n) % 3 for n in INTEGER.findall(text))


def overlaps(pools: dict[str, list[dict[str, Any]]]) -> tuple[set[str], dict[str, Any]]:
    """Ids excluidos por duplicado y un informe de solapamientos."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rows in pools.values():
        for row in rows:
            groups[normalized(row['problem'])].append(row)
    excluded, kinds = set(), Counter()
    for members in groups.values():
        if len(members) < 2:
            continue
        keep = next((m for m in members if m['split'] == 'test'), members[0])
        for member in members:
            if member is not keep:
                excluded.add(member['id'])
                kinds[f"{member['dataset']}-{member['split']}_dup_of_{keep['dataset']}-{keep['split']}"] += 1
    near = near_duplicates(pools, excluded)
    excluded |= near
    return excluded, {'duplicate_groups': sum(1 for m in groups.values() if len(m) > 1),
                      'excluded_exact': len(excluded) - len(near), 'by_kind': dict(sorted(kinds.items())),
                      'excluded_13gram': len(near), 'excluded': len(excluded)}


def ngrams(text: str, n: int = 13) -> set[tuple[str, ...]]:
    """Calcula los n-gramas de palabras de un texto.

    Args:
        text: Texto de entrada; se pasa a minúsculas y se tokeniza con ``\w+``.
        n: Longitud del n-grama en palabras.

    Returns:
        Conjunto de tuplas de ``n`` palabras consecutivas (vacío si hay menos de ``n`` palabras).
    """
    words = re.findall(r'\w+', text.lower())
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def near_duplicates(pools: dict[str, list[dict[str, Any]]], already: set[str], n: int = 13) -> set[str]:
    """Problemas de entrenamiento que comparten una secuencia de n palabras con uno de prueba del mismo dataset."""
    flagged = set()
    for dataset in ('GSM8K', 'MATH'):
        test_grams = set().union(*(ngrams(r['problem'], n) for rows in pools.values() for r in rows
                                   if r['dataset'] == dataset and r['split'] == 'test'))
        flagged |= {r['id'] for rows in pools.values() for r in rows
                    if r['dataset'] == dataset and r['split'] == 'train' and r['id'] not in already
                    and ngrams(r['problem'], n) & test_grams}
    return flagged


def proportional(sizes: dict[Any, int], total: int) -> dict[Any, int]:
    """Asignación proporcional con restos mayores (empates por clave)."""
    population = sum(sizes.values())
    quotas = {k: total * n / population for k, n in sizes.items()}
    alloc = {k: int(q) for k, q in quotas.items()}
    for k in sorted(sizes, key=lambda k: (-(quotas[k] - alloc[k]), str(k)))[:total - sum(alloc.values())]:
        alloc[k] += 1
    return alloc


def draw(rows: Sequence[dict[str, Any]], n: int, seed: int, label: str) -> list[dict[str, Any]]:
    """Extrae una muestra aleatoria simple sin reemplazo, reproducible.

    Args:
        rows: Filas candidatas, con ``id``.
        n: Tamaño de la muestra.
        seed: Semilla base.
        label: Etiqueta que deriva un generador independiente de la semilla.

    Returns:
        ``n`` filas, ordenadas por ``id``.
    """
    order = sorted(rows, key=lambda r: r['id'])
    picked = rng_for(seed, label).choice(len(order), size=n, replace=False)
    return [order[i] for i in sorted(picked)]


def entry(row: dict[str, Any], **extra: Any) -> dict[str, Any]:
    """Registro sin texto (el repositorio es público): id, metadatos y hash del enunciado."""
    keep = {k: row[k] for k in ('id', 'dataset', 'split', 'source_index') if k in row}
    keep.update({k: row[k] for k in ('level', 'subject') if row.get(k) is not None})
    keep['problem_sha256'] = hashlib.sha256(row['problem'].encode('utf-8')).hexdigest()
    return keep | extra


def select(pools: dict[str, list[dict[str, Any]]], config: dict[str, Any], pilot_ids: set[str]) -> dict[str, Any]:
    """Selecciona las muestras A y B y la auditoría de desarrollo según las reglas del módulo.

    Args:
        pools: Problemas por fuente (por ejemplo ``GSM8K_test``, ``MATH_train``).
        config: Configuración con ``seed``, ``sample_A``, ``sample_B`` y ``audit_dev``.
        pilot_ids: Ids de los problemas del piloto, excluidos de A y B.

    Returns:
        Diccionario con las listas ``A``, ``B`` y ``audit_dev`` (registros sin texto) y un ``summary`` con
        tamaños del marco, exclusiones, solapamientos y asignación por nivel de MATH.
    """
    seed = config['seed']
    duplicates, overlap_report = overlaps(pools)
    frame = {name: [r for r in rows if r['id'] not in duplicates and r['id'] not in pilot_ids
                    and not (r['dataset'] == 'MATH' and has_asy(r['problem']))]
             for name, rows in pools.items()}
    asy = {name: sum(1 for r in rows if r['dataset'] == 'MATH' and has_asy(r['problem'])) for name, rows in pools.items()}

    a_spec = config['sample_A']
    gsm = draw(frame['GSM8K_test'], a_spec['GSM8K'], seed, 'A:GSM8K')
    sample_a = [entry(r, sample='A', stratum='GSM8K', inclusion_probability=a_spec['GSM8K'] / len(frame['GSM8K_test']))
                for r in gsm]
    by_level: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in frame['MATH_test']:
        by_level[row['level']].append(row)
    allocation = proportional({k: len(v) for k, v in by_level.items()}, a_spec['MATH'])
    for level in sorted(by_level):
        for row in draw(by_level[level], allocation[level], seed, f'A:MATH:{level}'):
            sample_a.append(entry(row, sample='A', stratum=f'MATH-L{level}',
                                  inclusion_probability=allocation[level] / len(by_level[level])))

    train = [r for name in ('GSM8K_train', 'MATH_train') for r in frame[name]]
    extra = draw([r for r in train if not r2l_candidate(r['problem'])], config['audit_dev']['extra_train'], seed, 'audit')
    audit_ids = pilot_ids | {r['id'] for r in extra}
    sample_b = [entry(r, sample='B') for name in config['sample_B']['pools'] for r in frame[name]
                if r['id'] not in audit_ids and r2l_candidate(r['problem'])]
    a_ids = {r['id'] for r in sample_a}
    for row in sample_b:
        row['also_in_A'] = row['id'] in a_ids
    audit = [entry(r, sample='audit_dev', origin='pilot') for name in ('GSM8K_train', 'MATH_train')
             for r in pools[name] if r['id'] in pilot_ids] + [entry(r, sample='audit_dev', origin='extra_train') for r in extra]
    summary = {
        'frame': {name: len(rows) for name, rows in frame.items()}, 'asy_excluded': asy, 'overlaps': overlap_report,
        'sample_A': dict(Counter(r['stratum'] for r in sample_a)), 'math_level_allocation': allocation,
        'sample_B': dict(Counter(f"{r['dataset']}-{r['split']}" for r in sample_b)),
        'sample_B_also_in_A': sum(r['also_in_A'] for r in sample_b), 'audit_dev': len(audit),
        'review_set': len(a_ids | {r['id'] for r in sample_b} | {r['id'] for r in audit}),
    }
    return {'A': sample_a, 'B': sample_b, 'audit_dev': audit, 'summary': summary}


def shards(ids: Sequence[str], people: int, seed: int) -> dict[str, int]:
    """Reparto equilibrado y reproducible de problemas entre revisores (0..people-1)."""
    order = sorted(ids)
    permutation = rng_for(seed, 'shards').permutation(len(order))
    return {order[i]: int(rank % people) for rank, i in enumerate(np.asarray(permutation))}
