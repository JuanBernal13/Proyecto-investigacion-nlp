"""Efecto mínimo detectable (MDE) para comparaciones pareadas binarias (McNemar, aproximación de Connor 1987).

Para n pares, proporción de pares discordantes p_d, alfa bilateral y potencia, busca la menor
diferencia de exactitud d = p10 - p01 detectable. No usa datos del estudio.

  python scripts/power_paired.py
  python scripts/power_paired.py --n 89 300 600 900 --discordant 0.10 0.15 0.20 --alpha 0.05 0.025
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analysis.power import minimum_detectable, pairs_needed  # noqa: E402,F401


def main() -> int:
    """Imprime una tabla Markdown del efecto mínimo detectable para comparaciones pareadas.

    Calcula, para cada combinación de pares, proporción de discordantes y alfa, el MDE en puntos porcentuales;
    muestra «—» cuando ningún efecto menor que la proporción de discordantes es detectable.

    Returns:
        Código de salida del proceso: siempre 0.
    """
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
