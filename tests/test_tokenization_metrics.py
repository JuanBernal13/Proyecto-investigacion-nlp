"""Métricas de tokenización: perfil de miles, localización de enteros e invariantes con tokenizadores reales."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

from src.segmentation.metrics import place_value_profile, shift_spans, variant_spans

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = 'data/processed/tokenization_v4'
sys.path.insert(0, str(ROOT / 'scripts'))
try:
    SPEC = importlib.util.spec_from_file_location('measure_tokenization', ROOT / 'scripts/measure_tokenization.py')
    assert SPEC is not None and SPEC.loader is not None
    tool = importlib.util.module_from_spec(SPEC)
    SPEC.loader.exec_module(tool)
finally:
    sys.path.remove(str(ROOT / 'scripts'))

CONFIG, MODELS = tool.load_config(ROOT)


@pytest.mark.parametrize('pieces, groups, straddling, separators', [
    (['123', '45'], [3, 2], 1, 0),            # L2R: '123' mezcla miles y unidades
    (['12', '345'], [2, 3], 0, 0),            # R2L: alineado
    (['1', '2', '3', '4', '5'], [1] * 5, 0, 0),
    (['12', ',', '345'], [2, 3], 0, 1),       # N en OLMo-2/Llama-3.2
    (['400', '0'], [3, 1], 1, 0),
    (['123', '456'], [3, 3], 0, 0),           # 6 dígitos: L2R ya alineado
    (['123', '456', '7'], [3, 3, 1], 2, 0),
    (['4', ' ', '0', ' ', '0', ' ', '0'], [1] * 4, 0, 3),
    (['42'], [2], 0, 0), (['7'], [1], 0, 0),
])
def test_place_value_profile(pieces: list[str], groups: list[int], straddling: int, separators: int) -> None:
    profile = place_value_profile(pieces)
    assert profile['digit_groups'] == groups and profile['straddling_tokens'] == straddling
    assert profile['n_separator_tokens'] == separators and profile['n_digits'] == sum(groups)


def test_profile_counts_mixed_tokens() -> None:
    assert place_value_profile(['$4', '000'])['mixed_tokens'] == 1


def test_shift_spans_follows_space_edits() -> None:
    edits = [{'source_start': 3, 'source_end': 4, 'output_text': '  '},
             {'source_start': 12, 'source_end': 13, 'output_text': '  '}]
    assert shift_spans([(5, 9), (14, 16)], edits) == [(6, 10), (16, 18)]
    with pytest.raises(ValueError, match='toca'):
        shift_spans([(2, 5)], edits)


def test_every_applicable_variant_locates_its_integers() -> None:
    model = next(m for m in MODELS if m['number_segmentation'] == 'left_to_right_chunks_of_3')
    tasks, _ = tool.prepare_plan(ROOT, CONFIG, model)
    audit = {a['variant_id']: a for a in tool.read_jsonl(ROOT / CONFIG['conditions_dir'] / 'transformation_audit.jsonl')}
    originals = {t['id']: t['problem'] for t in tasks if t['condition'] == 'O'}
    located = {c: 0 for c in ('O', 'B', 'N', 'D', 'W', 'S_R2L', 'S_1D')}
    for task in (t for t in tasks if t['applicable']):
        located[task['condition']] += len(variant_spans(task, audit, originals[task['id']]))
    assert located == {'O': 94, 'B': 94, 'N': 33, 'D': 93, 'W': 94, 'S_R2L': 33, 'S_1D': 93}


@pytest.fixture(scope='module')
def measured() -> dict[str, list[dict[str, Any]]]:
    try:
        for model in MODELS:
            tool.load_tokenizer(model)
    except RuntimeError as exc:
        pytest.skip(str(exc))
    return tool.compute(ROOT)[0]


def by_variant(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {r['variant_id']: r for r in rows}


def test_all_prompts_fit_context(measured: dict[str, list[dict[str, Any]]]) -> None:
    assert all(r['fits_context'] for rows in measured.values() for r in rows if r['applicable'])


def test_digit_models_never_group_digits(measured: dict[str, list[dict[str, Any]]]) -> None:
    for model in (m for m in MODELS if m['number_segmentation'] == 'single_digit'):
        numbers = [n for r in measured[model['id']] if r['applicable'] for n in r['numbers']]
        assert numbers and all(set(n['digit_groups']) == {1} and n['straddling_tokens'] == 0 for n in numbers)


@pytest.mark.parametrize('model', [m for m in MODELS if m['number_segmentation'] == 'left_to_right_chunks_of_3'],
                         ids=lambda m: m['id'])
def test_chunked_model_invariants(measured: dict[str, list[dict[str, Any]]], model: dict[str, str]) -> None:
    rows = by_variant(measured[model['id']])
    for row in (r for r in rows.values() if r['applicable']):
        original = rows[f"{row['id']}:O"]
        if row['condition'] == 'O':
            # L2R cruza una frontera de miles en todo entero de ≥4 dígitos cuya longitud no es múltiplo de 3.
            for n in row['numbers']:
                assert bool(n['straddling_tokens']) == (n['n_digits'] >= 4 and n['n_digits'] % 3 != 0)
        if row['condition'] in {'N', 'S_R2L', 'S_1D', 'D'}:
            assert row['totals']['straddling_tokens'] == 0
        if row['condition'] == 'S_R2L':
            assert row['input_tokens'] == original['input_tokens']
            assert row['problem_tokens'] == original['problem_tokens']
        if row['condition'] == 'S_1D':
            assert row['input_tokens'] > original['input_tokens']
            assert all(set(n['digit_groups']) == {1} for n in row['numbers'])
        if row['condition'] == 'D':
            assert all(n['n_separator_tokens'] == n['n_digits'] - 1 for n in row['numbers'])


def test_committed_artifact_verifies(measured: dict[str, list[dict[str, Any]]]) -> None:
    result = subprocess.run([sys.executable, str(ROOT / 'scripts/measure_tokenization.py'), '--verify-dir', ARTIFACT],
                            capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr


def test_refuses_existing_output_without_touching_it() -> None:
    before = {p.name: p.read_bytes() for p in (ROOT / ARTIFACT).iterdir()}
    result = subprocess.run([sys.executable, str(ROOT / 'scripts/measure_tokenization.py'), '--output-dir', ARTIFACT],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 1 and 'ya existe' in result.stderr
    assert {p.name: p.read_bytes() for p in (ROOT / ARTIFACT).iterdir()} == before
