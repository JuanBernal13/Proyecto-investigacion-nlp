"""Brazos de segmentación forzada: mismo texto, distinta secuencia de tokens."""
from __future__ import annotations

from collections import Counter
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import pytest

from src.segmentation import ARMS, approved_spans, changes_segmentation, chunks, force

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
try:
    SPEC = importlib.util.spec_from_file_location('inference_cli_seg', ROOT / 'scripts/run_inference.py')
    assert SPEC is not None and SPEC.loader is not None
    cli = importlib.util.module_from_spec(SPEC)
    SPEC.loader.exec_module(cli)
finally:
    sys.path.remove(str(ROOT / 'scripts'))

CONFIG, MODELS = cli.load_config(ROOT)
CHUNKED = [m for m in MODELS if m['number_segmentation'] == 'left_to_right_chunks_of_3']
DIGIT = [m for m in MODELS if m['number_segmentation'] == 'single_digit']


@pytest.mark.parametrize('digits, l2r, r2l', [
    ('7', ['7'], ['7']), ('42', ['42'], ['42']), ('123', ['123'], ['123']),
    ('4000', ['400', '0'], ['4', '000']), ('12345', ['123', '45'], ['12', '345']),
    ('123456', ['123', '456'], ['123', '456']), ('1234567', ['123', '456', '7'], ['1', '234', '567']),
    ('100045', ['100', '045'], ['100', '045']),
])
def test_chunk_schemes(digits: str, l2r: list[str], r2l: list[str]) -> None:
    assert chunks(digits, 'L2R') == l2r and chunks(digits, 'R2L') == r2l
    assert chunks(digits, '1D') == list(digits)
    assert ''.join(l2r) == ''.join(r2l) == digits


@pytest.mark.parametrize('bad', ['12.5', '1,234', '١٢٣', '', '-5'])
def test_chunks_reject_non_integers(bad: str) -> None:
    with pytest.raises(ValueError):
        chunks(bad, 'L2R')


def test_force_replaces_only_the_span() -> None:
    text = 'pay $12345 now'
    pieces = ['pay', ' $', '123', '45', ' now']
    offsets, pos = [], 0
    for piece in pieces:
        offsets.append((pos, pos + len(piece)))
        pos += len(piece)
    vocab = {p: i for i, p in enumerate(pieces + ['12', '345', '1', '2', '3', '4', '5'])}
    ids = [vocab[p] for p in pieces]
    forced, changes = force(ids, offsets, text, 0, [(5, 10)], 'R2L', vocab.__getitem__)
    assert forced == [vocab[p] for p in ['pay', ' $', '12', '345', ' now']]
    assert changes == [{'start': 5, 'end': 10, 'digits': '12345', 'canonical': ['123', '45'], 'forced': ['12', '345']}]
    assert force(ids, offsets, text, 0, [(5, 10)], 'L2R', vocab.__getitem__)[0] == ids
    with pytest.raises(ValueError, match='delimitan'):
        force(ids, offsets, text, 0, [(6, 10)], 'R2L', vocab.__getitem__)


def test_pilot_plan_adds_arms_only_for_chunked_models() -> None:
    base, _ = cli.prepare_plan(ROOT, CONFIG)
    for model in DIGIT:
        assert cli.prepare_plan(ROOT, CONFIG, model)[0] == base
    for model in CHUNKED:
        tasks, hashes = cli.prepare_plan(ROOT, CONFIG, model)
        assert tasks[:200] == base and len(tasks) == 280 and 'src/segmentation/core.py' in hashes
        arms = tasks[200:]
        assert Counter((t['condition'], t['applicable']) for t in arms) == {
            ('S_R2L', True): 12, ('S_R2L', False): 28, ('S_1D', True): 31, ('S_1D', False): 9}
        originals = {t['id']: t['problem'] for t in base if t['condition'] == 'O'}
        for task in arms:
            assert task['problem'] == originals[task['id']] and task['baseline'] == 'O'
            assert task['forced_segmentation']['scheme'] == ARMS[task['condition']]
            assert task['applicable'] == changes_segmentation(
                task['problem'], [tuple(s) for s in task['forced_segmentation']['spans']], ARMS[task['condition']])


def test_spans_come_from_verified_b_edits() -> None:
    directory = ROOT / CONFIG['conditions_dir']
    audit = {a['variant_id']: a for a in cli.read_jsonl(directory / 'transformation_audit.jsonl')}
    inputs = [r for r in cli.read_jsonl(directory / 'condition_inputs.jsonl') if r['condition'] == 'O']
    total = 0
    for row in inputs:
        spans = approved_spans(audit[f"{row['id']}:B"], row['problem'])
        assert all(row['problem'][s:e].isdigit() for s, e in spans)
        total += len(spans)
    assert total == 94  # los 94 valores aprobados y recuperados en B/N/D


def _tokenizer(model: dict[str, str]) -> Any:
    transformers = pytest.importorskip('transformers')
    try:
        return transformers.AutoTokenizer.from_pretrained(model['id'], revision=model['revision'], local_files_only=True)
    except OSError:
        pytest.skip(f"Tokenizer de {model['id']} no está en la caché local")


def _canonical(tokenizer: Any, message: str) -> list[int]:
    return tokenizer.apply_chat_template([{'role': 'user', 'content': message}], tokenize=True,
                                         add_generation_prompt=True, **CONFIG['chat_template_kwargs'])


@pytest.mark.parametrize('model', CHUNKED, ids=lambda m: m['id'])
def test_real_tokenizer_forces_every_pilot_arm_without_changing_text(model: dict[str, str]) -> None:
    from src.inference.runtime import force_prompt
    tokenizer = _tokenizer(model)
    tasks = [t for t in cli.prepare_plan(ROOT, CONFIG, model)[0] if t.get('forced_segmentation') and t['applicable']]
    assert len(tasks) == 43
    for task in tasks:
        message = CONFIG['prompt'] + task['problem']
        canonical = _canonical(tokenizer, message)
        forced, info = force_prompt(tokenizer, CONFIG, message, task['forced_segmentation'], canonical)
        assert tokenizer.decode(forced) == tokenizer.decode(canonical)
        for change in info['forced_spans']:
            assert change['canonical'] == chunks(change['digits'], 'L2R')
            assert change['forced'] == chunks(change['digits'], ARMS[task['condition']])
        if task['condition'] == 'S_R2L':
            assert len(forced) == len(canonical)  # misma longitud: solo cambia la alineación
        else:
            assert len(forced) > len(canonical)


@pytest.mark.parametrize('model', CHUNKED, ids=lambda m: m['id'])
def test_vocabulary_has_every_chunk(model: dict[str, str]) -> None:
    tokenizer = _tokenizer(model)
    for n in (1, 2, 3):
        for i in range(10 ** n):
            chunk = str(i).zfill(n)
            token_id = tokenizer.convert_tokens_to_ids(chunk)
            assert token_id != tokenizer.unk_token_id and tokenizer.decode([token_id]) == chunk


@pytest.mark.parametrize('model', DIGIT, ids=lambda m: m['id'])
def test_digit_models_cannot_be_forced(model: dict[str, str]) -> None:
    """Documenta por qué Qwen2.5/SmolLM2 no tienen brazos S_*: no existen bloques de varios dígitos."""
    tokenizer = _tokenizer(model)
    assert tokenizer.convert_tokens_to_ids('12') in {None, tokenizer.unk_token_id}


def test_runtime_generates_from_forced_ids(tmp_path: Path) -> None:
    torch = pytest.importorskip('torch')
    from transformers import GPT2Config, GPT2LMHeadModel
    from src.inference.runtime import TransformersBackend
    model = CHUNKED[0]
    tokenizer = _tokenizer(model)
    tokenizer.save_pretrained(tmp_path)
    torch.manual_seed(7)
    GPT2LMHeadModel(GPT2Config(vocab_size=len(tokenizer), n_positions=512, n_embd=8, n_layer=1, n_head=2,
                               eos_token_id=tokenizer.eos_token_id, bos_token_id=tokenizer.eos_token_id,
                               pad_token_id=tokenizer.pad_token_id)).save_pretrained(tmp_path, safe_serialization=True)
    config = {**CONFIG, 'device': 'cpu', 'max_context_tokens': 512, 'max_new_tokens': 2}
    backend = TransformersBackend({'id': str(tmp_path), 'revision': 'local-random-fixture-only'}, config)
    problem = 'It costs $12345 in total.'
    start = problem.index('12345')
    try:
        result = backend.generate({'problem': problem, 'forced_segmentation': {'scheme': 'R2L', 'spans': [[start, start + 5]]}})
        canonical = _canonical(tokenizer, CONFIG['prompt'] + problem)
        assert result['status'] == 'generated' and result['segmentation_scheme'] == 'R2L'
        assert result['canonical_input_token_ids'] == canonical and result['input_token_ids'] != canonical
        assert tokenizer.decode(result['input_token_ids']) == tokenizer.decode(canonical)
        assert result['forced_spans'][0]['forced'] == ['12', '345']
        plain = backend.generate({'problem': problem})
        assert plain['input_token_ids'] == canonical and 'segmentation_scheme' not in plain
    finally:
        backend.close()
