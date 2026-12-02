"""Descarga las fuentes de prueba (GSM8K test, MATH-500) en las revisiones fijadas y verifica su SHA-256.

No se guardan en el repositorio (es público): van a fuentes_test/, fuera de fuentes/, cuyo contenido
está fijado por hash en conditions_v1. Las de entrenamiento ya están en fuentes/.

  python scripts/fetch_sources.py           # descarga lo que falte y verifica todo
  python scripts/fetch_sources.py --check   # solo verifica
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.study.sources import sha256  # noqa: E402


def main() -> int:
    """Descarga las fuentes de prueba que falten y verifica el SHA-256 de todas las de ``configs/study.json``.

    Una descarga solo se instala si su hash coincide con el configurado; con ``--check`` solo verifica.

    Returns:
        Código de salida del proceso: 0 si todas las fuentes están presentes con hash correcto, 1 en caso contrario.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    config = json.loads((ROOT / 'configs/study.json').read_text(encoding='utf-8'))
    status = {}
    for name, spec in config['sources'].items():
        path = ROOT / spec['path']
        if not path.is_file() and not args.check and spec.get('url'):
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix='.part') as tmp:
                with urllib.request.urlopen(spec['url'], timeout=120) as response:  # noqa: S310 (URL fija en config)
                    tmp.write(response.read())
            partial = Path(tmp.name)
            if sha256(partial) == spec['sha256']:
                partial.replace(path)  # solo se instala si el hash coincide
            else:
                partial.unlink()
        status[name] = ('ok' if path.is_file() and sha256(path) == spec['sha256']
                        else 'hash_mismatch' if path.is_file() else 'missing')
    print(json.dumps(status, indent=2))
    return 0 if all(v == 'ok' for v in status.values()) else 1


if __name__ == '__main__':
    raise SystemExit(main())
