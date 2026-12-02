"""Análisis complementarios y exploratorios del estudio v2. NO confirmatorios.

Complementa results/analysis_v2/ (salida del código congelado, que no se toca). Vive fuera de scripts/ y src/
a propósito: el bloqueo del protocolo (src/study/protocol.py) fija scripts/*.py y src/**/*.py, y cualquier
archivo nuevo ahí invalidaría el estado «congelado».

Secciones (todas reutilizan las funciones congeladas de src/analysis/stats.py; nada se reimplementa):
  per_model       IC 95 %/90 % y TOST por modelo de H1, H3, N−B, N−O y D−B (plan §6.1 «por modelo»; el código congelado
                  solo emite la diferencia y McNemar por modelo, sin intervalo).
  extraction      Composición de la extracción por modelo × condición: explica la sensibilidad 6.
  origin          Exactitud en O por origen dentro de GSM8K y H1 por origen dentro de GSM8K (S3 sin el
                  desequilibrio de datasets entre train y test).
  fidelity        ¿El modelo reproduce los enteros forzados? Eco literal, eco con comas y «casi aciertos»
                  (distancia de edición 1) en O, S_R2L y S_1D.
  straddling      Dentro de O, asociación entre straddling_tokens y acierto (plan §3, exploratorio), con
                  prueba placebo en los modelos de un dígito.

  python exploratory/analisis_v2.py            # escribe results/exploratory_v2/ (directorio nuevo)

Solo escribe agregados e identificadores de modelo; ningún enunciado ni salida de texto (repositorio público).
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import re
import sqlite3
import sys
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.analysis.stats import contrast, paired  # noqa: E402

PREPARED = 'v2'
OUT = ROOT / 'results/exploratory_v2'
CHUNKED = ['allenai/OLMo-2-0425-1B-Instruct', 'meta-llama/Llama-3.2-1B-Instruct']
DIGIT = ['Qwen/Qwen2.5-1.5B-Instruct', 'HuggingFaceTB/SmolLM2-1.7B-Instruct']
MODELS = CHUNKED + DIGIT
LENIENT = {'last_final_tag', 'last_number_fallback', 'tag_last_number'}
CONFIG = json.loads((ROOT / 'configs/analysis.json').read_text(encoding='utf-8'))


def slug(model: str) -> str:
    """Convierte un identificador de Hugging Face en nombre de carpeta.

    Args:
        model: Identificador ``organización/modelo``.

    Returns:
        El identificador con ``/`` sustituido por ``__``.
    """
    return model.replace('/', '__')


def ro(path: Path) -> sqlite3.Connection:
    """Abre una base SQLite en modo solo lectura.

    Args:
        path: Ruta de la base de datos.

    Returns:
        Conexión de solo lectura a ``path``.
    """
    return sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)


def run_contrast(label: str, frame: pd.DataFrame, a: str, b: str, models: list[str],
                 outcome: str = 'y_strict') -> dict[str, Any]:
    """Estima un contraste pareado entre dos condiciones con la función congelada ``contrast``.

    Usa pesos iguales entre modelos, bootstrap y los parámetros de ``configs/analysis.json``.

    Args:
        label: Etiqueta del contraste (también fija la semilla del remuestreo).
        frame: Tabla de análisis con una fila por modelo, problema y condición.
        a: Condición de referencia.
        b: Condición comparada.
        models: Modelos incluidos en el contraste.
        outcome: Columna de resultado binario.

    Returns:
        Diccionario con ``label``, ``estimate``, ``ci95``, ``ci90``, ``p``, ``equivalent_within_margin`` y
        ``detail``; las claves ausentes valen ``None``.
    """
    pairs = paired(frame, a, b, models, outcome)
    out = contrast(pairs, [1 / len(models)] * len(models), seed=CONFIG['seed'], label=label,
                   n_boot=CONFIG['n_bootstrap'], n_perm=CONFIG['n_permutations'],
                   margin=CONFIG['equivalence_margin'], test='bootstrap')
    return {k: out.get(k) for k in ('label', 'estimate', 'ci95', 'ci90', 'p', 'equivalent_within_margin', 'detail')}


# --- datos -----------------------------------------------------------------------------------------
def evaluations() -> pd.DataFrame:
    """Una fila por (modelo, problema, condición) aplicable; A antes que B, como el análisis congelado."""
    rows, seen = [], set()
    for model in MODELS:
        for set_name in ('A', 'B'):
            db = ROOT / f'results/study/{PREPARED}/eval_{set_name}/{slug(model)}/evaluation.sqlite3'
            for (raw,) in ro(db).execute('SELECT result FROM evaluations ORDER BY rowid'):
                r = json.loads(raw)
                key = (model, r['id'], r['condition'])
                if not r['applicable'] or key in seen:
                    continue
                seen.add(key)
                rows.append({'model': model, 'problem': r['id'], 'condition': r['condition'], 'set': set_name,
                             'classification': r['classification'], 'extraction': r['extraction'] or 'none',
                             'reached_token_limit': bool(r.get('reached_token_limit'))})
    return pd.DataFrame(rows)


def outputs(model: str, set_name: str, conditions: set[str]) -> dict[tuple[str, str], str]:
    """Carga los textos generados por un modelo en el conjunto indicado, para ciertas condiciones.

    Args:
        model: Identificador del modelo.
        set_name: Conjunto de muestra (``A`` o ``B``).
        conditions: Condiciones a conservar.

    Returns:
        Diccionario ``(problema, condición) -> texto generado`` (cadena vacía si no hay texto).
    """
    db = ROOT / f'experiments/{PREPARED}/{set_name}/{slug(model)}/results.sqlite3'
    out = {}
    for vid, raw in ro(db).execute('SELECT variant_id, result FROM tasks WHERE result IS NOT NULL'):
        problem, condition = vid.rsplit(':', 1)
        if condition in conditions:
            out[(problem, condition)] = json.loads(raw).get('text') or ''
    return out


def tokenization(set_name: str, model: str) -> dict[tuple[str, str], dict[str, Any]]:
    """Carga los registros de tokenización de un modelo en un conjunto.

    Args:
        set_name: Conjunto de muestra (``A`` o ``B``).
        model: Identificador del modelo.

    Returns:
        Diccionario ``(id del problema, condición) -> registro de tokenización``.
    """
    path = ROOT / f'data/study/generated/{PREPARED}/tokenization_{set_name}/{slug(model)}.jsonl'
    return {(r['id'], r['condition']): r for r in map(json.loads, path.read_text(encoding='utf-8').splitlines())}


# --- secciones -------------------------------------------------------------------------------------
def per_model(table: pd.DataFrame) -> dict[str, Any]:
    """Calcula los contrastes de H1, H3, N-B, N-O y D-B por separado para cada modelo.

    Args:
        table: Tabla de análisis filtrada a filas aplicables y no ausentes.

    Returns:
        Diccionario ``contraste -> modelo -> resultado``, incluida la variante de H1 con formato estricto
        (``H1_strict_format``).
    """
    out: dict[str, Any] = {}
    for name, (a, b), models in (('H1_O_vs_S_R2L', ('O', 'S_R2L'), CHUNKED), ('H3_O_vs_S_1D', ('O', 'S_1D'), CHUNKED),
                                 ('N_vs_B', ('B', 'N'), MODELS), ('N_vs_O', ('O', 'N'), MODELS),
                                 ('D_vs_B', ('B', 'D'), MODELS)):
        out[name] = {m: run_contrast(f'X:{name}:{m}', table, a, b, [m]) for m in models}
    out['H1_strict_format'] = {m: run_contrast(f'X:H1v13:{m}', table, 'O', 'S_R2L', [m], 'y_v13') for m in CHUNKED}
    return out


def extraction(ev: pd.DataFrame) -> dict[str, Any]:
    """Resume la composición de la extracción de respuestas por modelo y condición.

    Args:
        ev: Evaluaciones, con una fila por modelo, problema y condición aplicable.

    Returns:
        Diccionario ``modelo -> condición -> métricas`` (``n``, exactitud total y con formato estricto,
        proporciones de extracción por etiqueta final o laxa, indeterminados y límite de tokens).
    """
    out: dict[str, Any] = {}
    for (model, condition), g in ev.groupby(['model', 'condition']):
        correct = g['classification'] == 'correct'
        out.setdefault(model, {})[condition] = {
            'n': int(len(g)),
            'accuracy': float(correct.mean()),
            'accuracy_strict_format': float((correct & ~g['extraction'].isin(LENIENT)).mean()),
            'share_correct_via_lenient': float((correct & g['extraction'].isin(LENIENT)).sum() / max(correct.sum(), 1)),
            'share_final_tag': float((g['extraction'] == 'final_tag').mean()),
            'share_lenient_extraction': float(g['extraction'].isin(LENIENT).mean()),
            'indeterminate': float((g['classification'] == 'indeterminate').mean()),
            'token_limit': float(g['reached_token_limit'].mean())}
    return out


def origin(table: pd.DataFrame, b_problems: set[str]) -> dict[str, Any]:
    """Analiza GSM8K del conjunto B por origen (entrenamiento o prueba).

    Calcula la exactitud en O por modelo y origen, H1 dentro de cada origen y la diferencia de cada
    brazo perturbado (B, N, S_R2L) frente a O, como firma de memorización.

    Args:
        table: Tabla de análisis filtrada a filas aplicables y no ausentes.
        b_problems: Identificadores de los problemas del conjunto B.

    Returns:
        Diccionario con ``O_accuracy_GSM8K_B``, ``H1_GSM8K_by_origin`` y
        ``perturbation_minus_O_GSM8K_by_origin``.
    """
    gsm = table[(table['dataset'] == 'GSM8K') & table['problem'].isin(b_problems)]
    acc = (gsm[gsm['condition'] == 'O'].groupby(['model', 'origin'])['y_strict'].agg(['mean', 'count']))
    out: dict[str, Any] = {'O_accuracy_GSM8K_B': {m: {o: {'accuracy': float(acc.loc[(m, o), 'mean']),
                                                           'n': int(acc.loc[(m, o), 'count'])}
                                                       for o in ('train', 'test')} for m in MODELS}}
    out['H1_GSM8K_by_origin'] = {o: run_contrast(f'X:H1:GSM8K:{o}', gsm[gsm['origin'] == o], 'O', 'S_R2L', CHUNKED)
                                 for o in ('train', 'test')}
    # Firma de memorización: si cualquier cambio de la secuencia de tokens (B, N, S_R2L) perjudica más en
    # entrenamiento que en prueba, el efecto no es específico de la segmentación.
    perturbation = {}
    for arm, models in (('B', MODELS), ('N', MODELS), ('S_R2L', CHUNKED)):
        for m in models:
            perturbation.setdefault(arm, {})[m] = {
                o: run_contrast(f'X:{arm}-O:GSM8K:{o}:{m}', gsm[gsm['origin'] == o], 'O', arm, [m])
                for o in ('train', 'test')}
    out['perturbation_minus_O_GSM8K_by_origin'] = perturbation
    return out


NUM = re.compile(r'\d+')


def _numbers(text: str) -> list[str]:
    """Enteros del texto con separadores de miles (coma o espacio fino) eliminados."""
    text = re.sub(r'(?<=\d)[,  ](?=\d{3}\b)', '', text)
    return NUM.findall(text)


def _edit1(a: str, b: str) -> bool:
    """Indica si dos cadenas están a distancia de edición exactamente 1.

    Args:
        a: Primera cadena.
        b: Segunda cadena.

    Returns:
        ``True`` si difieren en una sustitución, inserción o eliminación; ``False`` si son iguales o están
        más lejos.
    """
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    short, long_ = sorted((a, b), key=len)
    return any(long_[:i] + long_[i + 1:] == short for i in range(len(long_)))


def fidelity(table: pd.DataFrame) -> dict[str, Any]:
    """Para cada entero cuya segmentación cambia entre O y S_R2L (conjunto B): ¿aparece en la salida?"""
    out: dict[str, Any] = {}
    for model in CHUNKED:
        tok = tokenization('B', model)
        texts = outputs(model, 'B', {'O', 'S_R2L', 'S_1D'})
        forced: dict[str, list[str]] = {}
        for (problem, condition), rec in tok.items():
            if condition != 'S_R2L' or not rec['applicable']:
                continue
            base = {(n['start'], n['value']): n['digit_groups'] for n in tok[(problem, 'O')]['numbers']}
            forced[problem] = [n['value'] for n in rec['numbers']
                               if base.get((n['start'], n['value'])) not in (None, n['digit_groups'])]
        rows = []
        for problem, values in forced.items():
            for condition in ('O', 'S_R2L', 'S_1D'):
                text = texts.get((problem, condition))
                if text is None or not values:
                    continue
                found = _numbers(text)
                for v in values:
                    echoed = v in found
                    comma = f'{int(v):,}' in text
                    near = not echoed and any(_edit1(v, f) for f in found if len(f) >= len(v) - 1)
                    rows.append({'problem': problem, 'condition': condition, 'value': v,
                                 'echoed': echoed, 'echoed_with_commas': comma, 'near_miss_only': near})
        df = pd.DataFrame(rows)
        y = table[(table['model'] == model) & table['condition'].isin(['O', 'S_R2L', 'S_1D'])]
        y = y.set_index(['problem', 'condition'])['y_strict']
        per_output = df.groupby(['problem', 'condition']).agg(near=('near_miss_only', 'any'), echoed=('echoed', 'all'))
        per_output['correct'] = y.reindex(per_output.index).to_numpy()
        summary = {}
        for condition, g in df.groupby('condition'):
            po = per_output.xs(condition, level='condition')
            summary[condition] = {
                'forced_integers': int(len(g)), 'problems': int(g['problem'].nunique()),
                'echoed': float(g['echoed'].mean()), 'echoed_with_commas': float(g['echoed_with_commas'].mean()),
                'near_miss_only': float(g['near_miss_only'].mean()),
                'outputs_with_near_miss': float(po['near'].mean()),
                'accuracy_outputs_with_near_miss': float(po.loc[po['near'], 'correct'].mean()) if po['near'].any() else None,
                'accuracy_outputs_without_near_miss': float(po.loc[~po['near'], 'correct'].mean())}
        out[model] = summary
    return out


def straddling(table: pd.DataFrame) -> dict[str, Any]:
    """Logística en O: acierto ~ straddling + dígitos + enteros + tokens + estrato (GSM8K / MATH nivel) + origen.

    Placebo: en los modelos de un dígito el straddling real es 0; se usa el de OLMo-2 (mismos enteros, misma
    regla de bloques). Si también «predice» error ahí, la asociación es de los números, no de la tokenización.
    """
    prompts = {r['id']: r for r in map(json.loads, (ROOT / f'data/study/generated/{PREPARED}/prompts.jsonl')
                                         .read_text(encoding='utf-8').splitlines())}
    cov: dict[str, dict[str, Any]] = {}
    for set_name in ('A', 'B'):
        for (problem, condition), rec in tokenization(set_name, CHUNKED[0]).items():
            if condition == 'O' and problem not in cov:
                t = rec['totals']
                level = prompts[problem].get('level')
                cov[problem] = {'straddling': t['straddling_tokens'], 'digits': t['digits'], 'numbers': t['numbers'],
                                'problem_tokens': rec['problem_tokens'],
                                'stratum': 'GSM8K' if prompts[problem]['dataset'] == 'GSM8K' else f'MATH-{level}'}
    covariates = pd.DataFrame.from_dict(cov, orient='index')
    out = {}
    for model in MODELS:
        o = table[(table['model'] == model) & (table['condition'] == 'O')].set_index('problem')
        df = covariates.join(o[['y_strict', 'origin']], how='inner').dropna(subset=['y_strict'])
        if df['y_strict'].nunique() < 2:
            continue
        x = pd.get_dummies(df[['straddling', 'digits', 'numbers', 'problem_tokens', 'stratum', 'origin']],
                           columns=['stratum', 'origin'], drop_first=True, dtype=float)
        fit = sm.GLM(df['y_strict'], sm.add_constant(x), family=sm.families.Binomial()).fit(cov_type='HC1')
        ci = fit.conf_int().loc['straddling']
        out[model] = {'role': 'chunked' if model in CHUNKED else 'placebo_digit', 'n': int(len(df)),
                      'or_per_straddling_token': float(np.exp(fit.params['straddling'])),
                      'or_ci95': [float(np.exp(ci[0])), float(np.exp(ci[1]))], 'p': float(fit.pvalues['straddling'])}
    return out


def main() -> int:
    """Punto de entrada: ejecuta todas las secciones y escribe ``exploratory.json``.

    Returns:
        Código de salida: 0 si se escribió correctamente.

    Raises:
        SystemExit: Si el directorio de salida ya existe.
    """
    if OUT.exists():
        raise SystemExit(f'{OUT} ya existe; usar un directorio nuevo')
    table = pd.read_csv(ROOT / 'results/analysis_v2/analysis_table.csv')
    table = table[table['applicable'] & ~table['missing']]
    b_problems = set(json.loads(l)['id'] for l in (ROOT / 'data/study/samples_v1/sample_B.jsonl')
                     .read_text(encoding='utf-8').splitlines())
    ev = evaluations()
    results = {'notice': 'Exploratorio / complementario; no confirmatorio. Ver docs/resultados_v2.md.',
               'inputs': 'results/analysis_v2/analysis_table.csv + bases de evaluación e inferencia v2',
               'per_model': per_model(table), 'extraction': extraction(ev), 'origin': origin(table, b_problems),
               'fidelity': fidelity(table), 'straddling': straddling(table)}
    OUT.mkdir(parents=True)
    (OUT / 'exploratory.json').write_text(json.dumps(results, indent=1, ensure_ascii=False, default=float), encoding='utf-8')
    print(json.dumps({'status': 'written', 'output': str(OUT)}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
