"""Código de análisis: contrastes, codificación de resultados, plan completo e integración con inferencia y evaluación."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.analysis import data, plan
from src.analysis.simulate import Scenario, calibrate, coverage, simulate, true_contrast, with_effect
from src.analysis.stats import bootstrap_p, contrast, estimate, paired, rng_for

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / 'configs/analysis.json').read_text(encoding='utf-8'))
FAST = {**CONFIG, 'n_bootstrap': 400, 'n_permutations': 400}
REGISTRY = json.loads((ROOT / 'configs/models.json').read_text(encoding='utf-8'))['models']
ORDER = [m['id'] for m in REGISTRY]
OLMO, QWEN = 'allenai/OLMo-2-0425-1B-Instruct', 'Qwen/Qwen2.5-1.5B-Instruct'


def frame(rows: list[tuple[str, str, str, float]]) -> pd.DataFrame:
    """(modelo, problema, condición, y) -> tabla mínima con el esquema de análisis."""
    family = {m['id']: data.FAMILIES[m['number_segmentation']] for m in REGISTRY}
    return pd.DataFrame([{'model': m, 'family': family[m], 'problem': p, 'dataset': 'GSM8K', 'origin': 'test',
                          'condition': c, 'applicable': True, 'source_status': 'generated',
                          'classification': 'correct' if y == 1 else 'incorrect', 'missing': False,
                          'reached_token_limit': False, 'y_strict': y, 'y_excl': y} for m, p, c, y in rows],
                        columns=data.COLUMNS)


# --- contrastes ---------------------------------------------------------------------------------
def test_paired_estimate_and_mcnemar_details() -> None:
    rows = [(OLMO, f'GSM8K-test-{i}', c, y) for i, (a, b) in enumerate([(0, 1), (0, 1), (0, 1), (1, 0), (1, 1), (0, 0)])
            for c, y in (('O', a), ('S_R2L', b))]
    pairs = paired(frame(rows), 'O', 'S_R2L', [OLMO])
    assert estimate(pairs, np.array([1.0])) == pytest.approx(2 / 6)
    result = contrast(pairs, [1.0], seed=1, label='t', n_boot=500, n_perm=500, margin=0.05, test='permutation')
    detail = result['detail'][0]
    assert (detail['pairs'], detail['b_only_correct'], detail['a_only_correct']) == (6, 3, 1)
    assert detail['mcnemar_exact_p'] == pytest.approx(0.625)
    assert result['ci95'][0] <= result['estimate'] <= result['ci95'][1]


def test_incomplete_pairs_are_excluded() -> None:
    rows = [(OLMO, 'GSM8K-test-1', 'O', 0), (OLMO, 'GSM8K-test-1', 'S_R2L', 1),
            (OLMO, 'GSM8K-test-2', 'O', 1), (OLMO, 'GSM8K-test-2', 'S_R2L', np.nan)]
    pairs = paired(frame(rows), 'O', 'S_R2L', [OLMO])
    assert pairs.complete().sum() == 1 and estimate(pairs, np.array([1.0])) == 1.0


def test_pooled_weights_give_equal_weight_per_model() -> None:
    llama = 'meta-llama/Llama-3.2-1B-Instruct'
    rows = [(OLMO, f'GSM8K-test-{i}', c, y) for i in range(4) for c, y in (('O', 0), ('S_R2L', 1))]
    rows += [(llama, f'GSM8K-test-{i}', c, 0) for i in range(2) for c in ('O', 'S_R2L')]
    pairs = paired(frame(rows), 'O', 'S_R2L', [OLMO, llama])
    assert estimate(pairs, np.array([0.5, 0.5])) == pytest.approx(0.5)  # (1 + 0)/2, no (4/6)


def test_bootstrap_p_is_two_sided() -> None:
    assert bootstrap_p(np.full(99, 0.1)) == pytest.approx(0.02)
    assert bootstrap_p(np.concatenate([np.full(50, -1.0), np.full(50, 1.0)])) == 1.0


def test_rng_is_reproducible_per_label() -> None:
    assert rng_for(2026, 'H1').random() == rng_for(2026, 'H1').random() != rng_for(2026, 'H2').random()


# --- codificación de resultados -----------------------------------------------------------------
def test_outcome_coding() -> None:
    base = {'id': 'GSM8K-test-00001', 'dataset': 'GSM8K', 'condition': 'O', 'applicable': True,
            'source_status': 'generated', 'reached_token_limit': False}
    rows = data.records([{**base, 'classification': 'correct'}, {**base, 'classification': 'incorrect'},
                         {**base, 'classification': 'indeterminate'},
                         {**base, 'source_status': 'failed', 'classification': 'indeterminate'},
                         {**base, 'applicable': False, 'source_status': 'not_applicable', 'classification': None}],
                        OLMO, 'chunked')
    strict = [r['y_strict'] for r in rows]
    excl = [r['y_excl'] for r in rows]
    assert strict[:3] == [1.0, 0.0, 0.0] and np.isnan(strict[3:]).all()
    assert excl[:2] == [1.0, 0.0] and np.isnan(excl[2:]).all()
    assert [r['missing'] for r in rows] == [False, False, False, True, False]


def test_origin_requires_split_in_identifier() -> None:
    assert data.origin_of('MATH-test-00012') == 'test'
    with pytest.raises(ValueError):
        data.origin_of('GSM8K-01044')


# --- simulación y plan ----------------------------------------------------------------------------
def test_calibration_hits_target() -> None:
    s = Scenario(conditions=('O', 'S_R2L'))
    s = with_effect(s, 'chunked', ('O', 'S_R2L'), 0.05)
    chunked = {m: 0.5 for m, f, _ in s.models if f == 'chunked'}
    assert true_contrast(s, ('O', 'S_R2L'), chunked) == pytest.approx(0.05, abs=1e-6)
    assert calibrate(s, 'digit', ('O', 'S_R2L'), 0.0) == pytest.approx(0.0, abs=1e-6)


def test_small_coverage_run_is_sane() -> None:
    s = Scenario(problems=300, conditions=('O', 'S_R2L'))
    chunked = [m for m, f, _ in s.models if f == 'chunked']
    result = coverage(s, ('O', 'S_R2L'), chunked, [0.5, 0.5], reps=40, n_boot=300, n_perm=300, seed=7,
                      test='permutation')
    assert result['truth'] == 0 and result['coverage95'] >= 0.85 and abs(result['bias']) < 0.01


@pytest.fixture(scope='module')
def simulated() -> tuple[pd.DataFrame, dict[str, Any]]:
    s = Scenario(problems=400, conditions=('O', 'S_R2L', 'S_1D', 'B', 'N', 'D', 'W'),
                 indeterminate_rate=0.03, missing_rate=0.03)
    s = with_effect(s, 'chunked', ('O', 'S_R2L'), 0.10)
    table = simulate(s, rng_for(11, 'plan'))
    return table, plan.run(table, {**FAST, 'bf16_models': [QWEN]}, ORDER)


def test_plan_structure_and_multiplicity(simulated: tuple[pd.DataFrame, dict[str, Any]]) -> None:
    _, result = simulated
    assert set(result['primary']) == {'H1', 'H2'} and set(result['secondary']) == {'H3', 'H4', 'H5', 'H6'}
    assert result['primary']['H1']['test'] == 'permutation' and result['primary']['H2']['test'] == 'bootstrap'
    assert result['primary']['H1']['reject'] and result['primary']['H1']['estimate'] > 0.05
    assert all('p_adjusted' in result['primary'][h] for h in ('H1', 'H2'))
    assert result['multiplicity']['primary']['method'] == 'holm'
    assert result['multiplicity']['secondary']['method'] == 'fdr_bh'
    assert result['primary']['H1']['conditional_logit']['terms']['arm']['odds_ratio'] > 1
    assert set(result['descriptive']['B_vs_O']) == set(ORDER)


def test_plan_sensitivity_and_quality(simulated: tuple[pd.DataFrame, dict[str, Any]]) -> None:
    _, result = simulated
    sens = result['sensitivity']
    assert sens['S1_excluding_indeterminate']['H1']['status'] == 'estimated'
    assert sens['S2_test_only']['status'] == 'estimated'
    assert sens['S3_arm_by_origin']['status'] == 'estimated'
    # 3 % de fallos > umbral del 2 %: se calculan las cotas.
    assert result['quality']['failure_bounds_required']
    bounds = sens['S4_failure_bounds']
    assert bounds['H1:worst']['estimate'] < result['primary']['H1']['estimate'] < bounds['H1:best']['estimate']
    assert sens['S5_without_bf16']['excluded'] == [QWEN]
    # v1.4: sin extracciones tolerantes en los datos simulados, la sensibilidad 6 coincide con el primario.
    assert sens['S6_strict_format']['H1']['estimate'] == result['primary']['H1']['estimate']
    assert result['power']['H1_per_model'][OLMO]['pairs'] > 0


def test_v13_outcome_zeroes_only_lenient_extractions() -> None:
    base = {'applicable': 1, 'source_status': 'generated', 'dataset': 'GSM8K', 'condition': 'O'}
    rows = [{**base, 'id': 'GSM8K-test-00001', 'classification': 'correct', 'extraction': 'final_tag'},
            {**base, 'id': 'GSM8K-test-00002', 'classification': 'correct', 'extraction': 'last_number_fallback'},
            {**base, 'id': 'GSM8K-test-00003', 'classification': 'correct', 'extraction': 'last_final_tag'},
            {**base, 'id': 'GSM8K-test-00004', 'classification': 'incorrect', 'extraction': 'last_number_fallback'},
            {**base, 'id': 'GSM8K-test-00005', 'classification': 'indeterminate', 'extraction': None}]
    out = data.records(rows, QWEN, 'digit')
    assert [r['y_strict'] for r in out] == [1.0, 1.0, 1.0, 0.0, 0.0]
    assert [r['y_v13'] for r in out] == [1.0, 0.0, 0.0, 0.0, 0.0]


def test_s5_not_applicable_when_every_model_uses_bf16() -> None:
    # v1.3: los cuatro modelos en bfloat16 -> la sensibilidad 5 no deja modelos que comparar.
    s = Scenario(problems=120, conditions=('O', 'S_R2L', 'S_1D', 'B', 'N', 'D', 'W'))
    table = simulate(s, rng_for(13, 'bf16'))
    fast = {**CONFIG, 'n_bootstrap': 60, 'n_permutations': 60, 'bf16_models': ORDER}
    sens = plan.run(table, fast, ORDER)['sensitivity']['S5_without_bf16']
    assert sens['status'] == 'not_applicable' and sens['excluded'] == ORDER


def test_h2_detects_interaction_but_not_common_format_effect() -> None:
    s = Scenario(problems=800, conditions=('B', 'N', 'O', 'S_R2L'))
    common = with_effect(with_effect(s, 'chunked', ('B', 'N'), 0.06), 'digit', ('B', 'N'), 0.06)
    specific = with_effect(s, 'chunked', ('B', 'N'), 0.12)
    r_common = plan.run(simulate(common, rng_for(3, 'c')), FAST, ORDER)['primary']['H2']
    r_specific = plan.run(simulate(specific, rng_for(3, 's')), FAST, ORDER)['primary']['H2']
    assert r_common['ci95'][0] < 0 < r_common['ci95'][1]
    assert r_specific['ci95'][0] > 0


# --- integración: motor de inferencia -> evaluador -> análisis ----------------------------------
def _module(name: str, path: str) -> Any:
    sys.path.insert(0, str(ROOT / 'scripts'))
    try:
        spec = importlib.util.spec_from_file_location(name, ROOT / path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(ROOT / 'scripts'))


class StubBackend:
    """Responde con la referencia en ~60 % de las variantes (determinista) y con un valor erróneo en el resto."""

    def __init__(self, model: str, gold: dict[str, dict[str, Any]]) -> None:
        self.metadata = {'stub': model}
        self.gold, self.model = gold, model

    def generate(self, task: dict[str, Any]) -> dict[str, Any]:
        digest = int(hashlib.sha256((self.model + task['variant_id']).encode()).hexdigest(), 16)
        answer = self.gold[task['id']]['answer'] if digest % 10 < 6 else '-987654321'
        return {'status': 'generated', 'text': f'Reasoning.\n<final>{answer}</final>', 'reached_token_limit': False}

    def close(self) -> None:
        pass


@pytest.fixture(scope='module')
def evaluated_runs(tmp_path_factory: Any) -> list[tuple[Path, Path]]:
    inference = _module('ri_analysis', 'scripts/run_inference.py')
    evaluation = _module('er_analysis', 'scripts/evaluate_results.py')
    from src.inference.engine import execute
    config, models = inference.load_config(ROOT)
    eval_config = evaluation.load_config(ROOT)
    gold = evaluation.references(ROOT, eval_config)
    base = tmp_path_factory.mktemp('runs')
    pairs = []
    for model in models:
        tasks, hashes = inference.prepare_plan(ROOT, config, model)
        run_dir = base / model['id'].replace('/', '__')
        result = execute(run_dir, {'model': model, 'input_hashes': hashes}, tasks,
                         lambda m=model['id']: StubBackend(m, gold), limit=len(tasks))
        assert result['status'] == 'completed'
        evaluation.evaluate_run(run_dir / 'results.sqlite3', run_dir / 'eval', gold, eval_config,
                                evaluation.identity(ROOT, eval_config))
        pairs.append((run_dir / 'results.sqlite3', run_dir / 'eval' / 'evaluation.sqlite3'))
    return pairs


def test_load_real_databases(evaluated_runs: list[tuple[Path, Path]]) -> None:
    table = data.load(evaluated_runs, REGISTRY)
    assert set(table['model']) == set(ORDER)
    assert len(table) == 200 * 2 + 280 * 2
    applicable = table[table['applicable']]
    assert applicable['y_strict'].notna().all() and 0.4 < applicable['y_strict'].mean() < 0.8
    assert (table.loc[~table['applicable'], 'y_strict'].isna()).all()
    assert set(table['origin']) == {'train'}


def test_load_rejects_mismatched_pairs(evaluated_runs: list[tuple[Path, Path]]) -> None:
    (inference_a, _), (_, evaluation_b) = evaluated_runs[:2]
    with pytest.raises(ValueError, match='no evalúa'):
        data.load([(inference_a, evaluation_b)], REGISTRY)


def test_cli_end_to_end(evaluated_runs: list[tuple[Path, Path]], tmp_path: Path) -> None:
    output = tmp_path / 'analysis'
    command = [sys.executable, str(ROOT / 'scripts/analyze_results.py'), '--output-dir', str(output)]
    for inference_db, evaluation_db in evaluated_runs:
        command += ['--input', str(inference_db), str(evaluation_db)]
    first = subprocess.run(command, capture_output=True, text=True, timeout=600)
    assert first.returncode == 0, first.stderr
    result = json.loads((output / 'results.json').read_text(encoding='utf-8'))
    manifest = json.loads((output / 'manifest.json').read_text(encoding='utf-8'))
    assert result['confirmatory'] is False and manifest['notice']
    assert result['primary']['H1']['status'] == 'estimated'
    assert set(manifest['inputs']) == {str(p) for pair in evaluated_runs for p in pair}
    before = (output / 'results.json').read_bytes()
    second = subprocess.run(command, capture_output=True, text=True, timeout=600)
    assert second.returncode == 1 and 'ya existe' in second.stderr
    assert (output / 'results.json').read_bytes() == before
