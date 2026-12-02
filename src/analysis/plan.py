"""Ejecuta docs/plan_de_analisis.md v1.0 (§5-§9) sobre la tabla de src/analysis/data.py.

Las secciones del resultado siguen el plan: primary (H1, H2), secondary (H3-H6), descriptive,
sensitivity, quality (fallos, indeterminate, límite de tokens) y power (MDE alcanzado).
"""
from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from src.analysis.power import minimum_detectable
from src.analysis.stats import Paired, conditional_logit, contrast, paired
from src.transformations.core import require


def _models(frame: pd.DataFrame, order: Sequence[str], family: str) -> list[str]:
    """Lista los modelos presentes de una familia respetando el orden dado.

    Args:
        frame: Tabla de análisis.
        order: Orden deseado de los modelos.
        family: Familia de tokenizador (``chunked`` o ``digit``).

    Returns:
        Los modelos de ``order`` que aparecen en ``frame`` con esa familia.
    """
    present = set(frame.loc[frame['family'] == family, 'model'])
    return [m for m in order if m in present]


def _equal(columns: Sequence[tuple[str, ...]]) -> list[float]:
    """Reparte pesos iguales entre las columnas de un contraste.

    Args:
        columns: Columnas del contraste (modelo, o modelo y estrato).

    Returns:
        Lista con ``1 / len(columns)`` repetido por columna.
    """
    return [1 / len(columns)] * len(columns)


def _difference_in_differences(columns: Sequence[tuple[str, ...]], chunked: Sequence[str]) -> list[float]:
    """(media de modelos de bloques) − (media de controles), peso igual dentro de cada familia."""
    inside = [c[0] in chunked for c in columns]
    k_in, k_out = sum(inside), len(columns) - sum(inside)
    require(k_in and k_out, 'La diferencia de diferencias requiere ambas familias')
    return [1 / k_in if i else -1 / k_out for i in inside]


def _strata_difference(columns: Sequence[tuple[str, ...]], first: str, second: str) -> list[float]:
    """Media sobre modelos de (efecto en `first`) − (efecto en `second`)."""
    models = {c[0] for c in columns}
    return [(1 if c[1] == first else -1 if c[1] == second else 0) / len(models) for c in columns]


class Runner:
    """Ejecuta las pruebas del plan de análisis sobre una tabla ya cargada.

    Attributes:
        frame: Tabla de análisis.
        config: Configuración del análisis (semilla, réplicas, umbrales, supuestos de potencia).
        chunked: Modelos de bloques presentes, en el orden dado.
        digit: Modelos de control (un dígito) presentes, en el orden dado.
        all: Modelos de bloques seguidos de los de control.
    """
    def __init__(self, frame: pd.DataFrame, config: dict[str, Any], order: Sequence[str]) -> None:
        """Prepara el ejecutor y separa los modelos por familia.

        Args:
            frame: Tabla de análisis (ver ``src.analysis.data``).
            config: Configuración del análisis; su ``schema_version`` debe ser 1.
            order: Orden de presentación de los modelos.

        Raises:
            ValueError: Si la versión del esquema no es 1 o no hay modelos de bloques en ``frame``.
        """
        require(config['schema_version'] == 1, 'Configuración de análisis incompatible')
        self.frame, self.config = frame, config
        self.chunked = _models(frame, order, 'chunked')
        self.digit = _models(frame, order, 'digit')
        self.all = self.chunked + self.digit
        require(self.chunked, 'No hay modelos de bloques en los resultados')

    def run_contrast(self, label: str, pairs: Paired, weights: Sequence[float], test: str,
                     arms: tuple[str, str]) -> dict[str, Any]:
        """Calcula un contraste con los parámetros de la configuración y anota los brazos comparados.

        Args:
            label: Etiqueta del contraste (también siembra los generadores aleatorios).
            pairs: Pares problema × columna.
            weights: Un peso por columna de ``pairs``.
            test: ``permutation`` o ``bootstrap``, prueba usada para el valor p.
            arms: Brazos (a, b) comparados, guardados en el resultado.

        Returns:
            Resultado de ``contrast`` con la clave ``arms`` rellena.
        """
        c = self.config
        out = contrast(pairs, weights, seed=c['seed'], label=label, n_boot=c['n_bootstrap'],
                       n_perm=c['n_permutations'], margin=c['equivalence_margin'], test=test)
        out['arms'] = list(arms)
        return out

    # --- hipótesis -----------------------------------------------------------------------------
    def h1(self, frame: pd.DataFrame, outcome: str = 'y_strict', label: str = 'H1') -> dict[str, Any]:
        """H1: efecto de S_R2L frente a O en los modelos de bloques, con prueba de permutación.

        Args:
            frame: Tabla sobre la que se contrasta (puede ser un subconjunto o una variante de sensibilidad).
            outcome: Columna de resultado a usar.
            label: Etiqueta del contraste.

        Returns:
            Contraste con peso igual por modelo de bloques, más la regresión logística condicional en
            ``conditional_logit``.

        Raises:
            ValueError: Si ``frame`` no tiene filas de esos modelos y brazos.
        """
        pairs = paired(frame, 'O', 'S_R2L', self.chunked, outcome)
        out = self.run_contrast(label, pairs, _equal(pairs.columns), 'permutation', ('O', 'S_R2L'))
        out['conditional_logit'] = conditional_logit(pairs)
        return out

    def interaction(self, label: str, frame: pd.DataFrame, arms: tuple[str, str],
                    outcome: str = 'y_strict') -> dict[str, Any]:
        """Contraste de interacción (diferencia de diferencias) entre modelos de bloques y controles.

        Es la estructura de H2 (brazos B y N) y H4 (brazos B y D).

        Args:
            label: Etiqueta del contraste.
            frame: Tabla sobre la que se contrasta.
            arms: Brazos (a, b) comparados.
            outcome: Columna de resultado a usar.

        Returns:
            Contraste por bootstrap con ``conditional_logit`` y término brazo × familia. Si no hay modelos de control,
            un diccionario con ``status`` igual a ``not_estimable``.

        Raises:
            ValueError: Si ``frame`` no tiene filas para esos brazos y modelos.
        """
        if not self.digit:
            return {'label': label, 'status': 'not_estimable', 'p': None, 'reason': 'sin modelos de control'}
        pairs = paired(frame, *arms, self.all, outcome)
        out = self.run_contrast(label, pairs, _difference_in_differences(pairs.columns, self.chunked), 'bootstrap', arms)
        out['conditional_logit'] = conditional_logit(pairs, [1.0 if c[0] in self.chunked else 0.0 for c in pairs.columns])
        return out

    def h3(self) -> dict[str, Any]:
        """H3: efecto de S_1D frente a O en los modelos de bloques, con prueba de permutación.

        Returns:
            Contraste con peso igual por modelo de bloques y su regresión logística condicional.

        Raises:
            ValueError: Si no hay filas para esos brazos y modelos.
        """
        pairs = paired(self.frame, 'O', 'S_1D', self.chunked)
        out = self.run_contrast('H3', pairs, _equal(pairs.columns), 'permutation', ('O', 'S_1D'))
        out['conditional_logit'] = conditional_logit(pairs)
        return out

    def h5(self) -> dict[str, Any]:
        """H5: heterogeneidad del efecto de S_R2L frente a O entre los dos modelos de bloques.

        Returns:
            Contraste por bootstrap de la diferencia entre el primer y el segundo modelo de bloques, con la regresión
            logística condicional de brazo × modelo. Si no hay exactamente dos modelos de bloques, un diccionario con
            ``status`` igual a ``not_estimable``.

        Raises:
            ValueError: Si no hay filas para esos brazos y modelos.
        """
        if len(self.chunked) != 2:
            return {'label': 'H5', 'status': 'not_estimable', 'p': None, 'reason': 'requiere dos modelos de bloques'}
        pairs = paired(self.frame, 'O', 'S_R2L', self.chunked)
        out = self.run_contrast('H5', pairs, [1.0, -1.0], 'bootstrap', ('O', 'S_R2L'))
        out['conditional_logit'] = conditional_logit(pairs, [0.0, 1.0])
        out['interpretation'] = f'{self.chunked[0]} − {self.chunked[1]}'
        return out

    def strata(self, label: str, frame: pd.DataFrame, by: str, first: str, second: str) -> dict[str, Any]:
        """Contraste de S_R2L frente a O en bloques, comparando dos estratos (H6, o S3 por origen).

        Args:
            label: Etiqueta del contraste.
            frame: Tabla sobre la que se contrasta.
            by: Columna que define los estratos (por ejemplo ``dataset`` u ``origin``).
            first: Estrato cuyo efecto se resta en primer lugar.
            second: Estrato cuyo efecto se resta en segundo lugar.

        Returns:
            Contraste por bootstrap de (efecto en ``first``) − (efecto en ``second``), con el efecto por estrato en
            ``by_stratum``. Si falta alguno de los dos estratos, un diccionario con ``status`` igual a
            ``not_estimable``.

        Raises:
            ValueError: Si ``frame`` no tiene filas para esos brazos y modelos.
        """
        pairs = paired(frame, 'O', 'S_R2L', self.chunked, by=by)
        present = {c[1] for c, n in zip(pairs.columns, pairs.complete().sum(axis=0)) if n}
        if not {first, second} <= present:
            return {'label': label, 'status': 'not_estimable', 'p': None, 'reason': f'falta el estrato {first} o {second}'}
        out = self.run_contrast(label, pairs, _strata_difference(pairs.columns, first, second), 'bootstrap', ('O', 'S_R2L'))
        models = len({c[0] for c in pairs.columns})
        out['by_stratum'] = {s: self.run_contrast(f'{label}:{s}', pairs,
                                                  [1 / models if c[1] == s else 0.0 for c in pairs.columns],
                                                  'bootstrap', ('O', 'S_R2L'))
                             for s in (first, second)}
        out['interpretation'] = f'efecto en {first} − efecto en {second}'
        return out

    # --- descriptivos, calidad, sensibilidad ---------------------------------------------------
    def per_model(self, label: str, arms: tuple[str, str]) -> dict[str, Any]:
        """Contraste descriptivo de dos brazos por separado en cada modelo.

        Args:
            label: Prefijo de la etiqueta; cada contraste se etiqueta ``label:modelo``.
            arms: Brazos (a, b) comparados.

        Returns:
            Diccionario modelo -> contraste por bootstrap.

        Raises:
            ValueError: Si algún modelo no tiene filas para esos brazos.
        """
        out = {}
        for model in self.all:
            pairs = paired(self.frame, *arms, [model])
            out[model] = self.run_contrast(f'{label}:{model}', pairs, [1.0], 'bootstrap', arms)
        return out

    def quality(self) -> dict[str, Any]:
        """Indicadores de calidad: fallos de generación, indeterminados, límite de tokens y exactitud.

        Todos se calculan por modelo y condición sobre las filas aplicables.

        Returns:
            Diccionario con las tasas de fallo, el umbral y los pares (modelo:condición) de los brazos de H1 y H2 que
            lo superan (``failure_bounds_required``), la tasa de indeterminados con las alertas por diferencia entre
            brazos, la tasa de llegada al límite de tokens, la exactitud con su tamaño y el recuento de duplicados.
        """
        f = self.frame[self.frame['applicable']]
        generated = f[~f['missing']]
        failure = f.groupby(['model', 'condition'])['missing'].mean()
        indeterminate = generated.groupby(['model', 'condition'])['classification'].apply(lambda s: (s == 'indeterminate').mean())
        limit = generated.groupby(['model', 'condition'])['reached_token_limit'].apply(lambda s: s.fillna(False).astype(bool).mean())
        accuracy = generated.groupby(['model', 'condition'])['y_strict'].agg(['mean', 'count'])
        threshold = self.config['failure_threshold']
        involved = [(m, c) for m in self.chunked for c in ('O', 'S_R2L')] + [(m, c) for m in self.all for c in ('B', 'N')]
        exceeded = sorted({f'{m}:{c}' for m, c in involved if failure.get((m, c), 0.0) > threshold})
        gap = self.config['indeterminate_gap_flag']
        flags = []
        for models, (a, b) in ((self.chunked, ('O', 'S_R2L')), (self.all, ('B', 'N'))):
            for m in models:
                ra, rb = indeterminate.get((m, a)), indeterminate.get((m, b))
                if ra is not None and rb is not None and abs(rb - ra) > gap:
                    flags.append({'model': m, 'arms': [a, b], 'indeterminate_rates': [float(ra), float(rb)]})

        def table(series: pd.Series) -> dict[str, dict[str, float]]:
            """Reorganiza una serie indexada por (modelo, condición) en un diccionario anidado.

            Args:
                series: Serie con índice (modelo, condición).

            Returns:
                Diccionario modelo -> condición -> valor como float, para todos los modelos de la ejecución.
            """
            return {m: {c: float(v) for (mm, c), v in series.items() if mm == m} for m in self.all}

        return {'duplicate_generations': self.frame.attrs.get('duplicates'),
                'failure_rate': table(failure), 'failure_threshold': threshold, 'failure_bounds_required': exceeded,
                'indeterminate_rate': table(indeterminate), 'indeterminate_gap_flags': flags,
                'token_limit_rate': table(limit),
                'accuracy': {m: {c: {'accuracy': float(accuracy.loc[(m, c), 'mean']), 'n': int(accuracy.loc[(m, c), 'count'])}
                                 for (mm, c) in accuracy.index if mm == m} for m in self.all}}

    def bounds(self) -> dict[str, Any]:
        """Peor y mejor caso para H1 y H2 imputando fallos de generación (§9)."""
        out = {}
        for name, models, arms in (('H1', self.chunked, ('O', 'S_R2L')), ('H2', self.all, ('B', 'N'))):
            if name == 'H2' and not self.digit:
                continue
            for case in ('worst', 'best'):
                frame = self.frame.copy()
                missing = frame['missing'] & frame['condition'].isin(arms) & frame['model'].isin(models)
                # Brazo favorecido por la hipótesis: S_R2L (H1); N en bloques y B en controles (H2).
                favored = np.where(frame['condition'] == arms[1], 1.0, 0.0)
                if name == 'H2':
                    favored = np.where(frame['family'] == 'chunked', favored, 1.0 - favored)
                value = (1.0 - favored) if case == 'worst' else favored
                frame.loc[missing, 'y_strict'] = value[missing.to_numpy()]
                out[f'{name}:{case}'] = (self.h1(frame, label=f'S4:H1:{case}') if name == 'H1'
                                         else self.interaction(f'S4:H2:{case}', frame, arms))
        return out

    def sensitivity(self, quality: dict[str, Any]) -> dict[str, Any]:
        """Análisis de sensibilidad S1-S6 del plan.

        Args:
            quality: Resultado de ``quality``; decide si se calculan las cotas S4.

        Returns:
            Diccionario con S1 (sin indeterminados), S2 (solo prueba), S3 (brazo por origen), S4 (cotas de fallos, solo
            si hay brazos por encima del umbral), S5 (sin modelos en bfloat16) y S6 (reglas de formato estrictas de
            v1.3).
        """
        out: dict[str, Any] = {
            'S1_excluding_indeterminate': {'H1': self.h1(self.frame, 'y_excl', 'S1:H1'),
                                           'H2': self.interaction('S1:H2', self.frame, ('B', 'N'), 'y_excl')},
            'S2_test_only': self.h1(self.frame[self.frame['origin'] == 'test'], label='S2:H1')
            if (self.frame['origin'] == 'test').any() else {'status': 'not_estimable', 'reason': 'sin problemas de prueba'},
            'S3_arm_by_origin': self.strata('S3', self.frame, 'origin', 'train', 'test'),
            'S4_failure_bounds': self.bounds() if quality['failure_bounds_required'] else
            {'status': 'not_required', 'reason': f"fallos ≤ {self.config['failure_threshold']:.0%} en los brazos de H1 y H2"},
        }
        excluded = [m for m in self.config['bf16_models'] if m in self.all]
        remaining = self.frame.loc[~self.frame['model'].isin(excluded), 'family']
        if excluded and remaining.nunique() < 2:
            # v1.3: con todos (o una familia entera) en bfloat16 no queda comparación sin bfloat16.
            out['S5_without_bf16'] = {'status': 'not_applicable', 'excluded': excluded,
                                      'reason': 'sin los modelos en bfloat16 no quedan modelos de ambas familias'}
        elif excluded:
            frame = self.frame[~self.frame['model'].isin(excluded)]
            sub = Runner(frame, self.config, [m for m in self.all if m not in excluded])
            out['S5_without_bf16'] = {'excluded': excluded, 'H1': sub.h1(frame, label='S5:H1'),
                                      'H2': sub.interaction('S5:H2', frame, ('B', 'N'))}
        else:
            out['S5_without_bf16'] = {'status': 'not_required', 'reason': 'ningún modelo cambió a bfloat16'}
        # v1.4: las mismas pruebas con las reglas de formato estrictas de v1.3 (respaldos tolerantes = fallo).
        # Los datos simulados no traen y_v13 (columna ausente o vacía): sin extracciones tolerantes, equivale a
        # y_strict. En datos reales y_v13 solo está vacía donde y_strict también lo está, así que no cambia nada.
        v13 = self.frame['y_v13'] if 'y_v13' in self.frame else self.frame['y_strict']
        frame = self.frame.assign(y_v13=v13.fillna(self.frame['y_strict']))
        out['S6_strict_format'] = {'H1': self.h1(frame, 'y_v13', 'S6:H1'),
                                   'H2': self.interaction('S6:H2', frame, ('B', 'N'), 'y_v13')}
        return out

    def power(self, h1: dict[str, Any]) -> dict[str, Any]:
        """Calcula el efecto mínimo detectable alcanzado por modelo en H1.

        Args:
            h1: Resultado de ``h1``; se usa su lista ``detail`` por modelo.

        Returns:
            Diccionario con los supuestos, el número de pares, el MDE y la proporción discordante observada por modelo,
            y ``target_met``, que indica si todos los MDE alcanzan el efecto objetivo.
        """
        a = self.config['power_assumptions']
        per_model = {}
        for detail in h1['detail']:
            n = detail['pairs']
            mde = minimum_detectable(n, a['discordant'], a['alpha'], a['power']) if n else float('nan')
            per_model[detail['column'][0]] = {'pairs': n, 'mde': None if math.isnan(mde) else mde,
                                              'observed_discordant_share': detail['discordant_share']}
        return {'assumptions': a, 'H1_per_model': per_model,
                'target_met': all(v['mde'] is not None and v['mde'] <= a['target_effect'] for v in per_model.values())}


def adjust(results: dict[str, dict[str, Any]], method: str, alpha: float) -> dict[str, Any]:
    """Ajusta por multiplicidad los valores p de una familia de pruebas, modificando ``results`` in situ.

    Args:
        results: Resultados por hipótesis; a las que tienen ``p`` se añade ``p_adjusted`` y ``reject``.
        method: Método de ``statsmodels.stats.multitest.multipletests`` (``holm``, ``fdr_bh``).
        alpha: Nivel de significación familiar.

    Returns:
        Resumen con el método, ``alpha``, las hipótesis contrastadas y las no contrastadas (sin valor p).
    """
    names = [k for k, v in results.items() if v.get('p') is not None]
    if not names:
        return {'method': method, 'tested': [], 'untested': list(results)}
    reject, adjusted, _, _ = multipletests([results[k]['p'] for k in names], alpha=alpha, method=method)
    for name, r, p in zip(names, reject, adjusted):
        results[name]['p_adjusted'] = float(p)
        results[name]['reject'] = bool(r)
    return {'method': method, 'alpha': alpha, 'tested': names, 'untested': [k for k in results if k not in names]}


def run(frame: pd.DataFrame, config: dict[str, Any], order: Sequence[str]) -> dict[str, Any]:
    """Ejecuta el análisis completo del plan sobre la tabla de datos.

    Args:
        frame: Tabla de análisis (ver ``src.analysis.data``).
        config: Configuración del análisis.
        order: Orden de presentación de los modelos.

    Returns:
        Diccionario con las secciones primary (H1, H2), secondary (H3-H6), multiplicity, descriptive, quality,
        sensitivity y power.

    Raises:
        ValueError: Si la configuración es incompatible o no hay modelos de bloques.
    """
    runner = Runner(frame, config, order)
    primary = {'H1': runner.h1(frame), 'H2': runner.interaction('H2', frame, ('B', 'N'))}
    secondary = {'H3': runner.h3(), 'H4': runner.interaction('H4', frame, ('B', 'D')), 'H5': runner.h5(),
                 'H6': runner.strata('H6', frame, 'dataset', 'GSM8K', 'MATH')}
    multiplicity = {'primary': adjust(primary, 'holm', config['alpha']),
                    'secondary': adjust(secondary, 'fdr_bh', config['alpha'])}
    quality = runner.quality()
    return {'plan': config['plan'], 'models': {'chunked': runner.chunked, 'digit': runner.digit},
            'primary': primary, 'secondary': secondary, 'multiplicity': multiplicity,
            'descriptive': {'B_vs_O': runner.per_model('B_vs_O', ('O', 'B')),
                            'W_vs_O': runner.per_model('W_vs_O', ('O', 'W'))},
            'quality': quality, 'sensitivity': runner.sensitivity(quality), 'power': runner.power(primary['H1'])}
