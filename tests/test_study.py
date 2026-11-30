"""Estudio final: muestreo, borradores, revisión humana, preparación de conjuntos, congelación y orquestación."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
from typing import Any

import pytest

from src.study import drafting, prepare, protocol, reviews, sampling
from src.transformations.core import build_conditions

ROOT = Path(__file__).resolve().parents[1]
POLICY = json.loads((ROOT / 'configs/study_review_policy.json').read_text(encoding='utf-8'))
STUDY = json.loads((ROOT / 'configs/study.json').read_text(encoding='utf-8'))
TEST_SOURCES = all((ROOT / s['path']).is_file() for s in STUDY['sources'].values())
DRYRUN = ROOT / STUDY['generated_dir'] / 'dryrun'
needs_sources = pytest.mark.skipif(not TEST_SOURCES, reason='Fuentes de prueba no descargadas (scripts/fetch_sources.py)')
needs_dryrun = pytest.mark.skipif(not DRYRUN.is_dir(), reason='Sin ensayo preparado (prepare_study.py --name dryrun --allow-drafts)')


def module(name: str, path: str) -> Any:
    sys.path.insert(0, str(ROOT / 'scripts'))
    try:
        spec = importlib.util.spec_from_file_location(name, ROOT / path)
        assert spec is not None and spec.loader is not None
        loaded = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(loaded)
        return loaded
    finally:
        sys.path.remove(str(ROOT / 'scripts'))


def problem(text: str, ident: str = 'GSM8K-test-00001', dataset: str = 'GSM8K', **extra: Any) -> dict[str, Any]:
    return {'id': ident, 'dataset': dataset, 'split': ident.split('-')[1], 'problem': text, 'answer': '1', 'solution': '#### 1', **extra}


# --- muestreo ----------------------------------------------------------------------------------
def test_proportional_allocation_sums_and_is_proportional() -> None:
    alloc = sampling.proportional({1: 43, 2: 90, 3: 105, 4: 128, 5: 134}, 200)
    assert sum(alloc.values()) == 200 and all(abs(alloc[k] - 200 * n / 500) < 1 for k, n in {1: 43, 5: 134}.items())


def test_r2l_candidate_filter() -> None:
    assert sampling.r2l_candidate('It cost $12345.') and sampling.r2l_candidate('Year 2019 sale')
    assert not sampling.r2l_candidate('It cost $123456 or 1,234 or 12.345 or 999.')


def test_near_duplicates_and_shards() -> None:
    shared = 'a farmer has many cows and sells them at the market every single week of the year'
    pools = {'t': [problem(shared + ' how many', 'GSM8K-test-00001')],
             'r': [problem('Unrelated ' + shared + ' today', 'GSM8K-train-00001'), problem('short one', 'GSM8K-train-00002')]}
    assert sampling.near_duplicates(pools, set()) == {'GSM8K-train-00001'}
    owners = sampling.shards([f'id{i}' for i in range(100)], 3, 2026)
    counts = [list(owners.values()).count(k) for k in range(3)]
    assert sorted(counts) == [33, 33, 34] and owners == sampling.shards([f'id{i}' for i in range(100)], 3, 2026)


@needs_sources
def test_committed_samples_verify() -> None:
    tool = module('select_samples_t', 'scripts/select_samples.py')
    files, description = tool.compute(ROOT)
    manifest = json.loads((ROOT / STUDY['samples_dir'] / 'manifest.json').read_text(encoding='utf-8'))
    assert json.loads(json.dumps(description)) == {k: manifest[k] for k in description}
    summary = manifest['summary']
    assert summary['sample_A'] == {'GSM8K': 400, 'MATH-L1': 18, 'MATH-L2': 36, 'MATH-L3': 43, 'MATH-L4': 51, 'MATH-L5': 52}
    assert summary['review_set'] == 2035 and sorted(summary['reviewers'].values()) == [678, 678, 679]
    rows = [json.loads(line) for line in (ROOT / STUDY['samples_dir'] / 'sample_A.jsonl').open()]
    assert all('problem' not in r and len(r['problem_sha256']) == 64 for r in rows)  # sin texto: repositorio público


# --- borradores y revisión -----------------------------------------------------------------------
@pytest.mark.parametrize('text, expected', [
    ('He ate 3 1/2 pies and 12 cakes.', ['mixed_fraction', 'mixed_fraction', 'fraction', None]),
    ('Paid $4000 in 2019 and 2000 dollars on May 5.', [None, 'date', None, 'date']),
    ('Values 1, 2, 3 and x - 5 = 10.', ['numeric_list'] * 3 + ['sign_or_operator', None]),
    ('Sold 1,250 items, 3.5 kg, code A12, 007 agents.', ['existing_thousands_separator'] * 2 + ['decimal'] * 2
     + ['digit_identity_or_rule'] * 2),
])
def test_draft_rules(text: str, expected: list[str | None]) -> None:
    review = drafting.draft(problem(text), 'R1')
    got = [None if d['decision'] == 'approve' else d['reason'] for d in review['numeric_decisions']]
    assert got == expected
    build_conditions(text, review)  # todo borrador debe pasar el validador bloqueado


def test_math_latex_rules() -> None:
    text = 'Compute $2^{10}$ plus $7$ apples.'
    review = drafting.draft(problem(text, 'MATH-test-00001', 'MATH'), 'R1')
    assert [d['decision'] for d in review['numeric_decisions']] == ['protect', 'protect', 'approve']
    build_conditions(text, review)


def complete(review: dict[str, Any], text: str, audit: bool = False) -> dict[str, Any]:
    if audit:
        review, _ = reviews.apply(review, 'r correct', text, POLICY)
    done, action = reviews.apply(review, '', text, POLICY)
    assert action == 'accept'
    return done


def test_review_commands_and_validation() -> None:
    text = 'Tom paid $12345 for 3 bikes.'
    review = drafting.draft(problem(text), 'R2')
    edited, _ = reviews.apply(review, 'p 2 digit_identity_or_rule', text, POLICY)
    assert edited['numeric_decisions'][1]['decision'] == 'protect' and edited['contrast_candidates']['B_vs_O']
    edited, _ = reviews.apply(edited, 'y 2', text, POLICY)
    for bad in ('p 9 date', 'p 1 because', 'x', 'r maybe', 'zz'):
        with pytest.raises(ValueError):
            reviews.apply(edited, bad, text, POLICY)
    done = complete(edited, text)
    reviews.validate(done, text, POLICY, audit=False)
    with pytest.raises(ValueError, match='referencia'):
        reviews.validate(done, text, POLICY, audit=True)
    reviews.validate(complete(edited, text, audit=True), text, POLICY, audit=True)
    with pytest.raises(ValueError, match='no completada'):
        reviews.validate(review, text, POLICY, audit=False)


def test_rejection_requires_note_and_skips_build() -> None:
    text = 'A train leaves at 12345 o clock.'
    review, _ = reviews.apply(drafting.draft(problem(text), 'R3'), 'x hora imposible', text, POLICY)
    reviews.validate(complete(review, text), text, POLICY, audit=False)


def test_dehydrate_removes_problem_text() -> None:
    text = 'Compute $2^{10}$ plus 7 apples.'
    review = drafting.draft(problem(text, 'MATH-test-00002', 'MATH'), 'R1')
    stored = reviews.dehydrate(review)
    assert all('text' not in s for s in stored['w_protected_spans'])
    assert reviews.hydrate(stored, text) == review


@needs_sources
def test_review_tool_session_on_copy(tmp_path: Path) -> None:
    tool = module('review_tool_t', 'scripts/review_tool.py')
    ctx = tool.Context(ROOT)
    shutil.copy(ctx.path('R1'), tmp_path / 'R1.jsonl')
    ctx.reviews_dir = tmp_path
    # El archivo commiteado ya está completo; la sesión interactiva se prueba sobre una copia pendiente.
    rows = tool.read_jsonl(tmp_path / 'R1.jsonl')
    for row in rows:
        row['human_review_status'], row['reviewed_at'] = 'pending', None
    with (tmp_path / 'R1.jsonl').open('w', encoding='utf-8', newline='\n') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    inputs, out = iter(['zz', 'p 99 date', '', 'x enunciado incompleto', '', 'q']), []
    result = tool.cmd_review(ctx, 'R1', read=lambda _: next(inputs), write=out.append)
    assert result['completed_now'] == 2 and sum(line.startswith('  !') for line in out) == 2
    stored = tool.read_jsonl(tmp_path / 'R1.jsonl')
    assert sum(r['human_review_status'] == 'completed' for r in stored) == 2
    assert all('text' not in s for r in stored for s in r['w_protected_spans'])


@needs_sources
def test_committed_drafts_are_valid_and_complete() -> None:
    tool = module('review_tool_v', 'scripts/review_tool.py')
    result = tool.cmd_validate(tool.Context(ROOT), False)
    assert result['status'] == 'valid' and result['missing_drafts'] == 0


# --- preparación de conjuntos ----------------------------------------------------------------------
def test_build_sets_routes_and_excludes() -> None:
    texts = {'GSM8K-test-00001': 'Tom paid $12345 for 3 bikes.',     # A y B
             'GSM8K-test-00002': 'Ann has 4 cats and 12 dogs.',      # solo A
             'GSM8K-test-00003': 'Bob paid $45678 for a car.',       # rechazado
             'GSM8K-train-00004': 'It weighs 123456 grams.',         # B: 6 dígitos, R2L no cambia
             'GSM8K-train-00005': 'They earned 98765 coins.'}        # referencia no verificable
    problems = {i: problem(t, i) for i, t in texts.items()}
    done = {i: complete(drafting.draft(p, 'R1'), p['problem']) for i, p in problems.items()}
    done['GSM8K-test-00003'] = complete(reviews.apply(drafting.draft(problems['GSM8K-test-00003'], 'R1'),
                                                      'x mal planteado', texts['GSM8K-test-00003'], POLICY)[0],
                                        texts['GSM8K-test-00003'])
    samples = {'A': ['GSM8K-test-00001', 'GSM8K-test-00002', 'GSM8K-test-00003'],
               'B': ['GSM8K-test-00001', 'GSM8K-train-00004', 'GSM8K-train-00005']}
    valid = {i: i != 'GSM8K-train-00005' for i in texts}
    sets, summary = prepare.build_sets(problems, done, samples, valid, lambda o, b: [5, 5, 5, 5], 'run', False)
    assert summary['A']['excluded'] == {'rejected_by_reviewer': 1}
    assert summary['B']['excluded'] == {'not_r2l_eligible_after_review': 1, 'unverifiable_reference': 1}
    assert {r['condition'] for r in sets['B'][0]} == {'O', 'B', 'N'} and summary['B']['problems'] == 1
    assert {r['condition'] for r in sets['A'][0]} == {'O', 'B', 'N', 'D', 'W'} and summary['A']['problems'] == 2
    w = next(a for a in sets['A'][1] if a['variant_id'] == 'GSM8K-test-00001:W')
    # Solo 3 espacios de prosa autorizados: se duplican todos y el déficit queda registrado.
    assert (w['w_target_tokens'], w['w_doubled_spaces'], w['w_shortfall']) == (5, 3, 2) and w['w_rule'] == 'token_matched_to_B'
    with pytest.raises(ValueError, match='pendiente'):
        drafts = {i: drafting.draft(p, 'R1') for i, p in problems.items()}
        prepare.build_sets(problems, drafts, samples, valid, lambda o, b: [5, 5, 5, 5], 'run', False)


@needs_dryrun
def test_study_set_plans_and_freeze_guard() -> None:
    inference = module('ri_study', 'scripts/run_inference.py')
    config, models = inference.load_config(ROOT)
    for model in models:
        tasks, hashes = inference.prepare_plan(ROOT, config, model, DRYRUN / 'set_B')
        expected = {'O', 'B', 'N'} | ({'S_R2L', 'S_1D'} if model['number_segmentation'] == 'left_to_right_chunks_of_3' else set())
        assert {t['condition'] for t in tasks} == expected and 'src/study/protocol.py' in hashes
        a_tasks, _ = inference.prepare_plan(ROOT, config, model, DRYRUN / 'set_A')
        assert {t['condition'] for t in a_tasks} == {'O', 'B', 'N', 'D', 'W'}
    assert protocol.verify_conditions(ROOT, DRYRUN / 'set_A')['status'] == 'verified'


def test_protocol_status_and_tamper_detection(tmp_path: Path) -> None:
    assert protocol.status(tmp_path) == {'frozen': False, 'reason': 'sin archivo de bloqueo'}
    files = protocol.locked_files(ROOT, 'v1')
    assert 'docs/plan_de_analisis.md' in files and 'data/study/prepared/v1.json' in files
    assert 'configs/protocol_lock.json' not in files and any(f.startswith('src/analysis/') for f in files)
    directory = tmp_path / 'data/set_A'
    directory.mkdir(parents=True)
    (directory / 'condition_inputs.jsonl').write_bytes(b'{}\n')
    (tmp_path / 'gold.jsonl').write_bytes(b'{}\n')
    (tmp_path / 'record.json').write_text(json.dumps({'run_id': 'r', 'output_hashes': {}}))
    digest = hashlib.sha256(b'{}\n').hexdigest()
    (directory / 'manifest.json').write_text(json.dumps({
        'schema_version': 3, 'model_generations': 0, 'output_hashes': {'condition_inputs.jsonl': digest},
        'gold_path': 'gold.jsonl', 'gold_sha256': digest, 'prepared_record': 'record.json', 'run_id': 'r', 'study_set': 'A'}))
    assert protocol.verify_study_set(tmp_path, directory)['status'] == 'verified'
    (directory / 'condition_inputs.jsonl').write_bytes(b'{"x": 1}\n')
    with pytest.raises(ValueError, match='alterado'):
        protocol.verify_study_set(tmp_path, directory)


# --- comprobación previa de GPU -------------------------------------------------------------------
class Backend:
    def __init__(self, texts: list[str], vary: bool = False, dtype: str = 'torch.float16') -> None:
        self.texts, self.vary, self.calls, self.metadata = texts, vary, 0, {'dtype': dtype}

    def generate(self, task: dict[str, Any]) -> dict[str, Any]:
        self.calls += 1
        text = self.texts[(self.calls - 1) // 2 % len(self.texts)]
        ids = [self.calls] if self.vary else [len(text)]
        return {'status': 'generated', 'text': text, 'output_token_ids': ids, 'output_tokens': 10,
                'reached_token_limit': False, 'generation_seconds': 1.0, 'tokens_per_second': 10.0,
                'peak_cuda_allocated_bytes': 3e9}


def test_preflight_verdicts() -> None:
    gpu = module('gpu_preflight_t', 'scripts/gpu_preflight.py')
    tasks = [{'variant_id': f'v{i}'} for i in range(4)]
    good = gpu.preflight(tasks, Backend(['Reasoning. <final>4</final>']))
    assert good['verdict'] == 'pass' and good['deterministic'] == 4 and good['final_tag_rate'] == 1
    loop = ' '.join(['the same words again'] * 30)
    assert gpu.preflight(tasks, Backend([loop]))['verdict'] == 'switch_to_bfloat16'
    # Qwen2.5 en float16 (RTX 3090, 2026-11-29): 1.024 tokens de '!' sin espacios.
    assert gpu.preflight(tasks, Backend(['!' * 1024]))['verdict'] == 'switch_to_bfloat16'
    assert not gpu.degenerate('Total: 1000000 + 2000000 = 3000000. <final>3000000</final>')
    # v1.4: en bfloat16 un bucle de razonamiento se informa pero no bloquea; un fallo numérico sí.
    looped = gpu.preflight(tasks, Backend([loop], dtype='torch.bfloat16'))
    assert looped['verdict'] == 'pass' and looped['repetition_loops'] == 4 and looped['numeric_failures'] == 0
    assert gpu.preflight(tasks, Backend(['!' * 1024], dtype='torch.bfloat16'))['verdict'] == 'investigate'
    assert gpu.preflight(tasks, Backend([''], dtype='torch.bfloat16'))['verdict'] == 'investigate'
    assert gpu.preflight(tasks, Backend(['<final>1</final>'], vary=True))['deterministic'] == 0


def test_freeze_check_reports_missing_requirements() -> None:
    freeze = module('freeze_t', 'scripts/freeze_protocol.py')
    checks = freeze.requirements(None)
    assert not checks['2_prepared_set']['ok'] and checks['5_analysis_validated']['ok']
    assert checks['4_bf16_consistent']['ok']


# --- análisis con varias ejecuciones por modelo -----------------------------------------------------
def test_load_deduplicates_repeated_variants(tmp_path: Path) -> None:
    from src.analysis import data
    from src.inference.engine import execute
    evaluation = module('er_dup', 'scripts/evaluate_results.py')
    registry = json.loads((ROOT / 'configs/models.json').read_text(encoding='utf-8'))['models']
    model = registry[2]
    gold = {'GSM8K-test-00001': {'id': 'GSM8K-test-00001', 'answer': '7', 'solution': 'x\n#### 7'}}
    task = {'variant_id': 'GSM8K-test-00001:O', 'id': 'GSM8K-test-00001', 'dataset': 'GSM8K', 'condition': 'O',
            'problem': 'p', 'applicable': True, 'baseline': 'O', 'non_applicable_reason': None}

    class Stub:
        metadata = {'stub': True}

        def __init__(self, answer: str) -> None:
            self.answer = answer

        def generate(self, _: dict[str, Any]) -> dict[str, Any]:
            return {'status': 'generated', 'text': f'<final>{self.answer}</final>', 'reached_token_limit': False}

        def close(self) -> None:
            pass

    pairs = []
    for name, answer in (('a', '7'), ('b', '8')):
        execute(tmp_path / name, {'model': model, 'run': name}, [task], lambda a=answer: Stub(a), limit=1)
        config = evaluation.load_config(ROOT)
        evaluation.evaluate_run(tmp_path / name / 'results.sqlite3', tmp_path / name / 'eval', gold, config,
                                evaluation.identity(ROOT, config))
        pairs.append((tmp_path / name / 'results.sqlite3', tmp_path / name / 'eval' / 'evaluation.sqlite3'))
    table = data.load(pairs, registry)
    assert len(table) == 1 and table.loc[0, 'classification'] == 'correct'  # se conserva la primera ejecución
    assert table.attrs['duplicates'] == {'variants': 1, 'same_classification': 0, 'agreement': 0.0}
