"""Datos simulados con efecto verdadero conocido para validar el análisis (plan §10.3).

Modelo generativo, por problema i, modelo m y condición k:
  L_im = a_i + b_m + c_im,  a_i ~ N(mu, sd_problem), c_im ~ N(0, sd_pair)
  y_imk = 1[L_im + delta_{familia(m), k} + e_imk > 0],  e_imk ~ Logística(0, noise_scale)
a_i es compartido por los modelos (conglomerado por problema); e_imk genera los pares discordantes.
La exactitud verdadera P(y=1) = E[σ((L + delta) / noise_scale)] se integra con Gauss-Hermite.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd

from src.analysis.data import COLUMNS
from src.analysis.stats import paired, rng_for

DEFAULT_MODELS = (
    ('allenai/OLMo-2-0425-1B-Instruct', 'chunked', -0.2),
    ('meta-llama/Llama-3.2-1B-Instruct', 'chunked', -0.5),
    ('Qwen/Qwen2.5-1.5B-Instruct', 'digit', 0.8),
    ('HuggingFaceTB/SmolLM2-1.7B-Instruct', 'digit', -0.1),
)
NODES, GH_WEIGHTS = np.polynomial.hermite_e.hermegauss(80)
GH_WEIGHTS = GH_WEIGHTS / GH_WEIGHTS.sum()


@dataclass(frozen=True)
class Scenario:
    """Parámetros de un escenario simulado.

    Attributes:
        problems: Número de problemas.
        conditions: Condiciones (brazos) simuladas.
        models: Tuplas (identificador, familia, desplazamiento de dificultad del modelo).
        effects: Efecto en logit por familia y condición.
        mu: Media de la dificultad latente de los problemas.
        sd_problem: Desviación típica entre problemas (compartida por los modelos).
        sd_pair: Desviación típica de la interacción problema × modelo.
        noise_scale: Escala del ruido logístico; controla cuántos pares son discordantes.
        share_math: Proporción de problemas de MATH (el resto es GSM8K).
        share_test: Proporción de problemas de origen test (el resto es train).
        indeterminate_rate: Probabilidad de que una respuesta sea indeterminada.
        missing_rate: Probabilidad de que falte la generación.
    """
    problems: int = 600
    conditions: tuple[str, ...] = ('O', 'S_R2L')
    models: tuple[tuple[str, str, float], ...] = DEFAULT_MODELS
    effects: dict[str, dict[str, float]] = field(default_factory=dict)  # familia -> condición -> delta (logit)
    mu: float = 0.0
    sd_problem: float = 1.5
    sd_pair: float = 0.6
    noise_scale: float = 0.35
    share_math: float = 0.3
    share_test: float = 0.15
    indeterminate_rate: float = 0.0
    missing_rate: float = 0.0

    def delta(self, family: str, condition: str) -> float:
        """Efecto verdadero, en logit, de una condición en una familia.

        Args:
            family: Familia de tokenizador.
            condition: Condición (brazo).

        Returns:
            El efecto configurado, o 0.0 si no hay ninguno.
        """
        return self.effects.get(family, {}).get(condition, 0.0)


def true_accuracy(s: Scenario, offset: float, delta: float) -> float:
    """Exactitud verdadera P(y=1) de un modelo en una condición, integrada con Gauss-Hermite.

    Args:
        s: Escenario.
        offset: Desplazamiento de dificultad del modelo.
        delta: Efecto de la condición en logit.

    Returns:
        Esperanza de la sigmoide sobre la dificultad latente, con desviación conjunta de problema y par.
    """
    sd = np.hypot(s.sd_problem, s.sd_pair)
    return float(GH_WEIGHTS @ (1 / (1 + np.exp(-(s.mu + offset + sd * NODES + delta) / s.noise_scale))))


def true_discordance(s: Scenario, offset: float) -> float:
    """P(pares discordantes) entre dos brazos sin efecto."""
    sd = np.hypot(s.sd_problem, s.sd_pair)
    p = 1 / (1 + np.exp(-(s.mu + offset + sd * NODES) / s.noise_scale))
    return float(GH_WEIGHTS @ (2 * p * (1 - p)))


def true_contrast(s: Scenario, arms: tuple[str, str], weights: dict[str, float]) -> float:
    """Σ_m w_m · (P_m,b − P_m,a) con modelos indexados por id; incluye el factor de indeterminate."""
    keep = 1 - s.indeterminate_rate
    total = 0.0
    for model, family, offset in s.models:
        if model in weights:
            diff = true_accuracy(s, offset, s.delta(family, arms[1])) - true_accuracy(s, offset, s.delta(family, arms[0]))
            total += weights[model] * diff * keep
    return total


def calibrate(s: Scenario, family: str, arms: tuple[str, str], target: float) -> float:
    """Delta en logit que da una diferencia media `target` en los modelos de `family`."""
    models = [m for m in s.models if m[1] == family]

    def gap(delta: float) -> float:
        """Diferencia entre la mejora media de exactitud con un efecto dado y el objetivo.

        Args:
            delta: Efecto candidato en logit para la condición b.

        Returns:
            Mejora media de exactitud respecto del brazo a, menos ``target``.
        """
        return float(np.mean([true_accuracy(s, o, delta) - true_accuracy(s, o, s.delta(family, arms[0]))
                              for _, _, o in models])) - target

    low, high = -6.0, 6.0
    for _ in range(100):
        mid = (low + high) / 2
        low, high = (mid, high) if gap(mid) < 0 else (low, mid)
    return (low + high) / 2


def simulate(s: Scenario, rng: np.random.Generator) -> pd.DataFrame:
    """Genera una tabla de análisis simulada con el modelo generativo del escenario.

    Args:
        s: Escenario.
        rng: Generador aleatorio.

    Returns:
        Tabla con las columnas de ``COLUMNS``; ``y_v13`` queda vacía porque no se simulan extracciones tolerantes.
    """
    n = s.problems
    math_mask = rng.random(n) < s.share_math
    test_mask = rng.random(n) < s.share_test
    problems = [f"{'MATH' if m else 'GSM8K'}-{'test' if t else 'train'}-{i:05d}"
                for i, (m, t) in enumerate(zip(math_mask, test_mask))]
    a = rng.normal(s.mu, s.sd_problem, n)
    rows = []
    for model, family, offset in s.models:
        latent = a + offset + rng.normal(0, s.sd_pair, n)
        for condition in s.conditions:
            y = (latent + s.delta(family, condition) + rng.logistic(0, s.noise_scale, n) > 0).astype(float)
            indeterminate = rng.random(n) < s.indeterminate_rate
            missing = rng.random(n) < s.missing_rate
            for i in range(n):
                classification = 'indeterminate' if indeterminate[i] else ('correct' if y[i] else 'incorrect')
                strict = np.nan if missing[i] else (1.0 if classification == 'correct' else 0.0)
                rows.append({'model': model, 'family': family, 'problem': problems[i],
                             'dataset': 'MATH' if math_mask[i] else 'GSM8K', 'origin': 'test' if test_mask[i] else 'train',
                             'condition': condition, 'applicable': True,
                             'source_status': 'failed' if missing[i] else 'generated',
                             'classification': None if missing[i] else classification, 'missing': bool(missing[i]),
                             'reached_token_limit': False, 'y_strict': strict,
                             'y_excl': np.nan if missing[i] or indeterminate[i] else strict})
    return pd.DataFrame(rows, columns=COLUMNS)


def coverage(s: Scenario, arms: tuple[str, str], models: Sequence[str], weights: Sequence[float], *, reps: int,
             n_boot: int, n_perm: int, seed: int, test: str, margin: float = 0.05) -> dict[str, Any]:
    """Repite simulación y análisis; cobertura del IC 95 %, tasa de rechazo y sesgo frente a la verdad."""
    from src.analysis.stats import contrast
    truth = true_contrast(s, arms, dict(zip(models, weights)))
    hits = rejections = 0
    estimates, discordance = [], []
    for r in range(reps):
        frame = simulate(s, rng_for(seed, f'sim:{r}'))
        pairs = paired(frame, *arms, models)
        result = contrast(pairs, weights, seed=seed + r, label='validation', n_boot=n_boot, n_perm=n_perm,
                          margin=margin, test=test)
        low, high = result['ci95']
        hits += low <= truth <= high
        rejections += result['p'] < 0.05
        estimates.append(result['estimate'])
        discordance.append(np.mean([d['discordant_share'] for d in result['detail']]))
    return {'truth': truth, 'reps': reps, 'coverage95': hits / reps, 'rejection_rate_005': rejections / reps,
            'mean_estimate': float(np.mean(estimates)), 'bias': float(np.mean(estimates) - truth),
            'mean_discordant_share': float(np.mean(discordance)), 'problems': s.problems,
            'n_boot': n_boot, 'n_perm': n_perm, 'test': test}


def with_effect(s: Scenario, family: str, arms: tuple[str, str], target: float) -> Scenario:
    """Devuelve una copia del escenario con el efecto calibrado para una diferencia objetivo.

    Args:
        s: Escenario de partida (no se modifica).
        family: Familia a la que se aplica el efecto.
        arms: Brazos (a, b); el efecto se fija en el brazo b.
        target: Diferencia media de exactitud deseada.

    Returns:
        Nuevo escenario con ``effects[family][arms[1]]`` calibrado con ``calibrate``.
    """
    effects = {k: dict(v) for k, v in s.effects.items()}
    effects.setdefault(family, {})[arms[1]] = calibrate(s, family, arms, target)
    return replace(s, effects=effects)
