"""Efecto mínimo detectable (MDE) para comparaciones pareadas binarias (McNemar, aproximación de Connor 1987)."""
from __future__ import annotations

from math import sqrt
from statistics import NormalDist

Z = NormalDist()


def pairs_needed(d: float, discordant: float, alpha: float, power: float) -> float:
    """n de Connor (1987) para detectar d = p10 - p01 con p_d discordantes, alfa bilateral."""
    if not 0 < abs(d) < discordant <= 1:
        raise ValueError('Se requiere 0 < |d| < p_d <= 1')
    za, zb = Z.inv_cdf(1 - alpha / 2), Z.inv_cdf(power)
    return (za * sqrt(discordant) + zb * sqrt(discordant - d * d)) ** 2 / (d * d)


def minimum_detectable(n: int, discordant: float, alpha: float, power: float) -> float:
    """Menor d detectable con n pares; NaN si ningún d < p_d lo es."""
    low, high = 1e-6, discordant - 1e-9
    if pairs_needed(high, discordant, alpha, power) > n:
        return float('nan')
    for _ in range(200):
        mid = (low + high) / 2
        low, high = (mid, high) if pairs_needed(mid, discordant, alpha, power) > n else (low, mid)
    return high
