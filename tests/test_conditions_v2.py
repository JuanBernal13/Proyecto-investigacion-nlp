"""conditions_v2: W emparejada en tokens con B; O, B, N y D idénticas a conditions_v1."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import statistics
import sys
from typing import Any

import pytest

from src.transformations.w_matched import apply_space_edits, evenly_spaced, matched_w, target_tokens

ROOT = Path(__file__).resolve().parents[1]
V1, V2 = ROOT / 'data/processed/conditions_v1', ROOT / 'data/processed/conditions_v2'
sys.path.insert(0, str(ROOT / 'scripts'))
try:
    SPEC = importlib.util.spec_from_file_location('conditions_v2_tool', ROOT / 'scripts/prepare_conditions_v2.py')
    assert SPEC is not None and SPEC.loader is not None
    tool = importlib.util.module_from_spec(SPEC)
    SPEC.loader.exec_module(tool)
finally:
    sys.path.remove(str(ROOT / 'scripts'))


def rows(directory: Path, name: str) -> dict[str, dict[str, Any]]:
    return {r['variant_id']: r for r in tool.read_jsonl(directory / name)}


def space_edits(text: str) -> list[dict[str, Any]]:
    return [{'source_start': i, 'source_end': i + 1, 'source_text': ' ', 'output_text': '  '}
            for i, c in enumerate(text) if c == ' ']


@pytest.mark.parametrize('n, k', [(10, 0), (10, 1), (10, 3), (10, 10), (104, 46), (3, 3)])
def test_evenly_spaced(n: int, k: int) -> None:
    picked = evenly_spaced(n, k)
    assert len(picked) == len(set(picked)) == k and picked == sorted(picked) and all(0 <= i < n for i in picked)


def test_target_rounds_half_up() -> None:
    assert target_tokens([15, 15, 16, 16]) == 16 and target_tokens([14, 15, 15, 15]) == 15
    with pytest.raises(ValueError):
        target_tokens([])


def test_matched_w_doubles_exactly_k_and_is_reversible() -> None:
    original = 'Tom has 12 apples and buys 30 more at the  market today.'
    w = matched_w(original, space_edits(original)[:8], [4, 4, 5, 4])
    assert w['w_target_tokens'] == 4 and w['w_doubled_spaces'] == 4 and w['w_shortfall'] == 0
    assert len(w['problem']) == len(original) + 4
    restored = list(w['problem'])
    for edit in reversed(w['edits']):
        del restored[edit['output_start']]
    assert ''.join(restored) == original  # el doble espacio previo del original se conserva


def test_matched_w_shortfall_and_not_applicable() -> None:
    original = 'a b c'
    short = matched_w(original, space_edits(original), [9, 9, 9, 9])
    assert short['w_doubled_spaces'] == 2 and short['w_shortfall'] == 7 and short['applicable']
    none = matched_w(original, space_edits(original), None)
    assert not none['applicable'] and none['problem'] == original and none['non_applicable_reason'] == 'no_B_token_reference'


def test_apply_rejects_non_space_edit() -> None:
    with pytest.raises(ValueError):
        apply_space_edits('ab', [{'source_start': 0, 'source_end': 1, 'source_text': 'a', 'output_text': '  '}])


def test_committed_v2_verifies_and_dispatch_handles_both_versions() -> None:
    assert tool.verify_conditions(ROOT, V2)['status'] == 'verified'
    assert tool.verify_conditions(ROOT, V1)['status'] == 'verified'


def test_v2_changes_only_w() -> None:
    inputs1, inputs2 = rows(V1, tool.INPUTS), rows(V2, tool.INPUTS)
    audits1, audits2 = rows(V1, tool.AUDITS), rows(V2, tool.AUDITS)
    assert list(inputs1) == list(inputs2)
    for variant, row in inputs2.items():
        if row['condition'] != 'W':
            assert {**row, 'run_id': None} == {**inputs1[variant], 'run_id': None}
            assert {**audits2[variant], 'run_id': None} == {**audits1[variant], 'run_id': None}
            continue
        audit, original = audits2[variant], inputs1[f"{row['id']}:O"]['problem']
        v1_edits = {(e['source_start'], e['source_end']) for e in audits1[variant]['edits']}
        assert {(e['source_start'], e['source_end']) for e in audit['edits']} <= v1_edits
        if audit['applicable']:
            assert audit['w_doubled_spaces'] == audit['w_target_tokens'] == len(audit['edits'])
            assert row['problem'].replace('  ', ' ') == original.replace('  ', ' ')
        else:
            assert row['problem'] == original and inputs1[f"{row['id']}:B"]['problem'] and not audits1[f"{row['id']}:B"]['applicable']


def test_w_matches_b_token_cost() -> None:
    """Con tokenization_v2: W − O ≈ B − O. ±1 token en tokenizadores de 1 token por espacio doble; SmolLM2 fusiona algunos."""
    manifest = json.loads((ROOT / 'data/processed/tokenization_v2/manifest.json').read_text(encoding='utf-8'))
    for model, entry in manifest['models'].items():
        data = rows(ROOT / 'data/processed/tokenization_v2', entry['file'])
        gaps = [(r['input_tokens'] - data[f"{r['id']}:O"]['input_tokens'])
                - (data[f"{r['id']}:B"]['input_tokens'] - data[f"{r['id']}:O"]['input_tokens'])
                for r in data.values() if r['condition'] == 'W' and r['applicable']]
        assert len(gaps) == 32
        if model.startswith('HuggingFaceTB/'):
            assert -2 <= statistics.mean(gaps) <= 0.5
        else:
            assert max(map(abs, gaps)) <= 1


def test_prepare_refuses_existing_output() -> None:
    with pytest.raises(ValueError, match='ya existe'):
        tool.prepare(ROOT, V2)
