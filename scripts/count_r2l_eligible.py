"""Cota superior de problemas donde S_R2L cambia la segmentación; lee solo enunciados, nunca respuestas.

  python scripts/count_r2l_eligible.py RUTA.jsonl CAMPO [RUTA.jsonl CAMPO ...]

Entero elegible: ASCII aislado (sin decimales ni comas de miles adyacentes), ≥4 dígitos y longitud no
múltiplo de 3. Se informa también excluyendo 1800-2099 (probables años). Es un filtro automático:
la revisión humana de intervalos decide la elegibilidad real.
"""
from __future__ import annotations

import json
import re
import sys

INT = re.compile(r'(?<![\d.,])\d+(?![\d]|[.,]\d)')


def integers(text: str) -> list[str]:
    return [m.group() for m in INT.finditer(text)]


def r2l_changes(n: str) -> bool:
    return len(n) >= 4 and len(n) % 3 != 0


def probable_year(n: str) -> bool:
    return len(n) == 4 and 1800 <= int(n) <= 2099


def main(argv: list[str]) -> int:
    if len(argv) < 2 or len(argv) % 2:
        print(__doc__, file=sys.stderr)
        return 1
    for path, field in zip(argv[::2], argv[1::2]):
        with open(path, encoding='utf-8') as stream:
            texts = [json.loads(line)[field] for line in stream if line.strip()]
        eligible = [t for t in texts if any(r2l_changes(n) for n in integers(t))]
        no_years = [t for t in texts if any(r2l_changes(n) and not probable_year(n) for n in integers(t))]
        print(json.dumps({'file': path, 'problems': len(texts), 'eligible': len(eligible),
                          'eligible_excluding_years': len(no_years)}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
