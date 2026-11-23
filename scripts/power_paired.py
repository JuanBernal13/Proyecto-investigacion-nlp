"""Efecto mínimo detectable (MDE) para comparaciones pareadas binarias (McNemar, aproximación de Connor 1987).

Para n pares, proporción de pares discordantes p_d, alfa bilateral y potencia, busca la menor
diferencia de exactitud d = p10 - p01 detectable. No usa datos del estudio.

  python scripts/power_paired.py
  python scripts/power_paired.py --n 89 300 600 900 --discordant 0.10 0.15 0.20 --alpha 0.05 0.025
"""
from __future__ import annotations

import argparse
from math import sqrt
from statistics import NormalDist

Z = NormalDist()


def pairs_needed(d: float, discordant: float, alpha: float, power: float) -> float:
    """n de Connor (1987) para detectar d con p_d discordantes."""
    if not 0 < abs(d) < discordant <= 1:
        raise ValueError('Se requiere 0 < |d| < p_d <= 1')
    za, zb = Z.inv_cdf(1 - alpha / 2), Z.inv_cdf(power)
    return (za * sqrt(discordant) + zb * sqrt(discordant - d * d)) ** 2 / (d * d)


def minimum_detectable(n: int, discordant: float, alpha: float, power: float) -> float:
    low, high = 1e-6, discordant - 1e-9
    if pairs_needed(high, discordant, alpha, power) > n:
        return float('nan')
    for _ in range(200):
        mid = (low + high) / 2
        low, high = (mid, high) if pairs_needed(mid, discordant, alpha, power) > n else (low, mid)
    return high


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--n', type=int, nargs='+', default=[89, 300, 600, 900])
    parser.add_argument('--discordant', type=float, nargs='+', default=[0.10, 0.15, 0.20])
    parser.add_argument('--alpha', type=float, nargs='+', default=[0.05, 0.025])
    parser.add_argument('--power', type=float, default=0.80)
    args = parser.parse_args()
    print(f'MDE en puntos porcentuales (potencia {args.power:.0%}, bilateral)')
    print('| pares | p_d | ' + ' | '.join(f'α={a}' for a in args.alpha) + ' |')
    print('|---:|---:|' + '---:|' * len(args.alpha))
    for n in args.n:
        for pd in args.discordant:
            mde = [minimum_detectable(n, pd, a, args.power) for a in args.alpha]
            cells = ' | '.join('—' if m != m else f'{100 * m:.1f}' for m in mde)  # — : ningún efecto < p_d
            print(f'| {n} | {pd:.2f} | {cells} |')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
