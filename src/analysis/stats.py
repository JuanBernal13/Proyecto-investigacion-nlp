"""Contrastes pareados: diferencias por problema, bootstrap por conglomerados y permutación de signos.

Todo contraste se expresa como Σ_k w_k · media_k, donde media_k es la diferencia media (brazo b − brazo a)
de la columna k (un modelo, o un modelo dentro de un estrato) sobre sus pares completos. El problema es el
conglomerado: el bootstrap remuestrea problemas con todas sus columnas, y la permutación invierte el signo de
todas las diferencias de un problema a la vez.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import warnings
import zlib
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from src.transformations.core import require

CHUNK = 1000


@dataclass(frozen=True)
class Paired:
    """Matrices pareadas de resultados por problema y columna.

    Attributes:
        problems: Identificadores de problema (filas), ordenados.
        columns: Columnas: ``(modelo,)`` o ``(modelo, estrato)``.
        a: Resultados del brazo a (P × K), NaN si falta.
        b: Resultados del brazo b (P × K), NaN si falta.
    """
    problems: list[str]
    columns: list[tuple[str, ...]]
    a: np.ndarray  # P × K, NaN si falta
    b: np.ndarray

    @property
    def diff(self) -> np.ndarray:
        """Diferencia b − a por problema y columna.

        Returns:
            Matriz P × K, NaN donde falta algún brazo.
        """
        return self.b - self.a

    def complete(self) -> np.ndarray:
        """Indica qué pares tienen ambos brazos observados.

        Returns:
            Matriz booleana P × K, verdadera donde la diferencia no es NaN.
        """
        return ~np.isnan(self.diff)


def paired(frame: pd.DataFrame, arm_a: str, arm_b: str, models: Sequence[str], outcome: str = 'y_strict',
           by: str | None = None) -> Paired:
    """Matrices problema × columna de los dos brazos. Columnas: modelo, o (modelo, estrato)."""
    sub = frame[frame['model'].isin(models) & frame['condition'].isin([arm_a, arm_b])]
    require(not sub.empty, f'Sin filas para {arm_a}/{arm_b}')
    keys = ['model'] + ([by] if by else [])
    strata = sorted(sub[by].unique()) if by else [None]
    columns = [(m,) if by is None else (m, s) for m in models for s in strata]
    problems = sorted(sub['problem'].unique())
    wide = sub.set_index(['problem', *keys, 'condition'])[outcome].unstack('condition')
    for arm in (arm_a, arm_b):
        if arm not in wide:
            wide[arm] = np.nan
    wide = wide.unstack(keys)

    def matrix(arm: str) -> np.ndarray:
        """Matriz problema × columna de un brazo.

        Args:
            arm: Brazo (condición) a extraer.

        Returns:
            Matriz P × K de floats, NaN donde no hay observación.
        """
        block = wide[arm]
        index = pd.MultiIndex.from_tuples(columns) if by else pd.Index([c[0] for c in columns])
        return block.reindex(index=problems, columns=index).to_numpy(dtype=float)

    return Paired(problems, columns, matrix(arm_a), matrix(arm_b))


def rng_for(seed: int, label: str) -> np.random.Generator:
    """Generador reproducible e independiente por análisis."""
    return np.random.default_rng(np.random.SeedSequence([seed, zlib.crc32(label.encode('utf-8'))]))


def dot(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Producto matricial con comprobación explícita de finitud.

    numpy 2.x con Accelerate (macOS) emite avisos espurios de división por cero en matmul con entradas
    finitas; se silencian solo aquí y se sustituyen por la comprobación de que entradas y salida son finitas.
    """
    with np.errstate(all='ignore'):
        result = left @ right
    require(bool(np.isfinite(left).all() and np.isfinite(right).all() and np.isfinite(result).all()),
            'Producto matricial no finito')
    return result


def column_means(values: np.ndarray, present: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Medias por columna; `weights` (R × P) son recuentos de bootstrap o signos de permutación."""
    numerator = dot(weights, np.where(present, values, 0.0))
    denominator = dot(np.abs(weights), present.astype(float))  # recuentos (bootstrap) o ±1 (permutación)
    with np.errstate(invalid='ignore', divide='ignore'):
        return numerator / denominator


def _weighted(means: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Σ w·media por réplica; NaN si alguna columna usada no tiene pares en esa réplica."""
    out = np.full(len(means), np.nan)
    ok = ~np.isnan(means).any(axis=1)
    if ok.any():
        out[ok] = dot(means[ok], w)
    return out


def estimate(pairs: Paired, w: np.ndarray) -> float | None:
    """Estimación puntual del contraste Σ w·media sobre los pares completos.

    Args:
        pairs: Pares problema × columna.
        w: Pesos por columna; las de peso 0 se ignoran.

    Returns:
        La estimación, o ``None`` si alguna columna con peso no tiene pares completos.
    """
    present = pairs.complete()
    used = w != 0
    if not present[:, used].any(axis=0).all():
        return None
    means = column_means(pairs.diff[:, used], present[:, used], np.ones((1, len(pairs.problems))))[0]
    return float(dot(means, w[used]))


def bootstrap(pairs: Paired, w: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Distribución bootstrap por conglomerados (problemas) del contraste ponderado.

    Args:
        pairs: Pares problema × columna.
        w: Pesos por columna; las de peso 0 se ignoran.
        n: Número de réplicas.
        rng: Generador aleatorio.

    Returns:
        Estadísticos de las réplicas en que todas las columnas usadas tienen pares (las demás se descartan).
    """
    present, used = pairs.complete(), w != 0
    values, present = pairs.diff[:, used], present[:, used]
    keep = present.any(axis=1)  # solo problemas que aportan a alguna columna usada
    values, present = values[keep], present[keep]
    size = len(values)
    out = []
    for start in range(0, n, CHUNK):
        counts = rng.multinomial(size, np.full(size, 1 / size), size=min(CHUNK, n - start)).astype(float)
        out.append(_weighted(column_means(values, present, counts), w[used]))
    stats = np.concatenate(out)
    return stats[~np.isnan(stats)]


def permutation_p(pairs: Paired, w: np.ndarray, n: int, rng: np.random.Generator) -> float:
    """Inversión aleatoria de signo por problema (intercambio de brazos dentro del problema)."""
    present, used = pairs.complete(), w != 0
    values, present = pairs.diff[:, used], present[:, used]
    keep = present.any(axis=1)
    values, present = values[keep], present[keep]
    observed = abs(_weighted(column_means(values, present, np.ones((1, len(values)))), w[used])[0])
    extreme = 0
    for start in range(0, n, CHUNK):
        signs = rng.choice(np.array([-1.0, 1.0]), size=(min(CHUNK, n - start), len(values)))
        extreme += int((np.abs(_weighted(column_means(values, present, signs), w[used])) >= observed - 1e-12).sum())
    return (1 + extreme) / (n + 1)


def bootstrap_p(stats: np.ndarray) -> float:
    """Bilateral: doble de la menor cola respecto de 0."""
    n = len(stats)
    low, high = (1 + (stats <= 0).sum()) / (n + 1), (1 + (stats >= 0).sum()) / (n + 1)
    return float(min(1.0, 2 * min(low, high)))


def column_details(pairs: Paired) -> list[dict[str, Any]]:
    """Resume cada columna: pares, discordantes, diferencia media y McNemar exacto.

    Args:
        pairs: Pares problema × columna.

    Returns:
        Una entrada por columna con ``pairs``, ``b_only_correct``, ``a_only_correct``, ``discordant_share``,
        ``difference`` y ``mcnemar_exact_p``; los campos que no se pueden calcular valen ``None``.
    """
    out = []
    for k, column in enumerate(pairs.columns):
        d = pairs.diff[:, k]
        d = d[~np.isnan(d)]
        gains, losses = int((d > 0).sum()), int((d < 0).sum())
        out.append({'column': list(column), 'pairs': int(len(d)), 'b_only_correct': gains, 'a_only_correct': losses,
                    'discordant_share': float((gains + losses) / len(d)) if len(d) else None,
                    'difference': float(d.mean()) if len(d) else None,
                    'mcnemar_exact_p': float(binomtest(gains, gains + losses, 0.5).pvalue) if gains + losses else None})
    return out


def contrast(pairs: Paired, w: Sequence[float], *, seed: int, label: str, n_boot: int, n_perm: int,
             margin: float, test: str) -> dict[str, Any]:
    """Estimación, IC 95 % y 90 % (bootstrap percentil), p y equivalencia TOST de un contraste."""
    require(test in {'permutation', 'bootstrap'}, 'Prueba desconocida')
    weights = np.asarray(w, dtype=float)
    require(len(weights) == len(pairs.columns), 'Pesos y columnas no coinciden')
    point = estimate(pairs, weights)
    result: dict[str, Any] = {'label': label, 'arms': None, 'columns': [list(c) for c in pairs.columns],
                              'weights': weights.tolist(), 'estimate': point, 'test': test,
                              'detail': column_details(pairs)}
    if point is None:
        return {**result, 'status': 'not_estimable', 'p': None}
    stats = bootstrap(pairs, weights, n_boot, rng_for(seed, label + ':boot'))
    ci95 = np.percentile(stats, [2.5, 97.5]).tolist()
    ci90 = np.percentile(stats, [5, 95]).tolist()
    p = (permutation_p(pairs, weights, n_perm, rng_for(seed, label + ':perm')) if test == 'permutation'
         else bootstrap_p(stats))
    return {**result, 'status': 'estimated', 'ci95': ci95, 'ci90': ci90, 'p': float(p),
            'bootstrap_replicates': int(len(stats)), 'dropped_replicates': int(n_boot - len(stats)),
            'equivalent_within_margin': bool(-margin < ci90[0] and ci90[1] < margin), 'margin': margin}


def conditional_logit(pairs: Paired, interaction: Sequence[float] | None = None) -> dict[str, Any]:
    """Regresión logística condicional, estratos problema × columna; OR del brazo b frente a a.

    `interaction` da un valor por columna; añade el término brazo × ese valor.
    """
    from statsmodels.discrete.conditional_models import ConditionalLogit
    present = pairs.complete()
    endog, arm, inter, groups = [], [], [], []
    for k in range(len(pairs.columns)):
        for p in np.flatnonzero(present[:, k]):
            group = k * len(pairs.problems) + p
            for flag, y in ((0.0, pairs.a[p, k]), (1.0, pairs.b[p, k])):
                endog.append(y)
                arm.append(flag)
                inter.append(flag * (interaction[k] if interaction is not None else 0.0))
                groups.append(group)
    exog = np.column_stack([arm, inter]) if interaction is not None else np.array(arm)[:, None]
    names = ['arm', 'arm_x_interaction'][:exog.shape[1]]
    y = np.array(endog)
    strata = len(set(groups))
    informative = int((y[1::2] != y[0::2]).sum())  # los pares concordantes no aportan a la verosimilitud condicional
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='Dropped .* groups', category=UserWarning)
            fit = ConditionalLogit(y, exog, groups=np.array(groups)).fit(disp=0)
    except Exception as exc:  # p. ej. sin pares discordantes
        return {'status': 'failed', 'error': f'{type(exc).__name__}: {exc}', 'strata': strata,
                'discordant_strata': informative}
    ci = np.asarray(fit.conf_int())
    params, bse, pvalues = np.asarray(fit.params), np.asarray(fit.bse), np.asarray(fit.pvalues)
    return {'status': 'estimated', 'strata': strata, 'discordant_strata': informative, 'terms': {
        name: {'log_odds': float(params[i]), 'se': float(bse[i]), 'odds_ratio': float(np.exp(params[i])),
               'or_ci95': [float(np.exp(ci[i, 0])), float(np.exp(ci[i, 1]))], 'p': float(pvalues[i])}
        for i, name in enumerate(names)}}
