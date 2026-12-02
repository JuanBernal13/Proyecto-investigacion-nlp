"""Docstrings añadidos después de congelar el protocolo: comprobación de que el código no cambió.

Los docstrings de funciones y clases de src/ y scripts/ se añadieron el 2026-12-01, después de ejecutar y analizar
el estudio, para cumplir la guía de documentación de la entrega. Eso cambia el SHA-256 de esos archivos, así que ya
no coinciden con configs/protocol_lock.json ni con los hashes de código que guardan los manifiestos (muestras,
conjuntos preparados, condiciones, tokenización, bases de inferencia y análisis). El experimento se ejecutó con los
scripts en su versión congelada (etiqueta protocol-v1), no desde el notebook.

Este módulo sustituye la comparación byte a byte del código por una comparación de su árbol sintáctico (AST) sin
docstrings de funciones y clases: si coincide con el de protocol-v1, el código ejecutable es el mismo. Los
docstrings de módulo no se quitan (los scripts los usan como texto de --help), así que cualquier cambio en ellos
también se detecta.

  python exploratory/docstrings_post_congelacion.py --generar     # una vez, con git: escribe docs/docstrings_post_congelacion.json
  python exploratory/docstrings_post_congelacion.py --verificar   # sin git: compara el código actual con esas huellas

Vive en exploratory/ porque el bloqueo del protocolo fija scripts/*.py y src/**/*.py: un archivo nuevo allí
invalidaría el estado «congelado».
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any
import ast

ROOT = Path(__file__).resolve().parents[1]
LOCK = 'configs/protocol_lock.json'
HUELLAS = 'docs/docstrings_post_congelacion.json'
REFERENCIA = 'protocol-v1'
PYTHON = (3, 11)  # ast.dump depende de la versión de Python: las huellas se calculan y comprueban con 3.11


def sha256(datos: bytes) -> str:
    """Calcula el SHA-256 de un contenido.

    Args:
        datos: Bytes del archivo.

    Returns:
        Resumen hexadecimal de 64 caracteres.
    """
    return hashlib.sha256(datos).hexdigest()


def sin_docstrings(codigo: str) -> str:
    """Representa un módulo Python por su AST sin los docstrings de funciones y clases.

    Se conserva el docstring del módulo. ``ast.dump`` no incluye números de línea, así que tampoco cuentan los
    desplazamientos que produce añadir docstrings; los comentarios no forman parte del AST.

    Args:
        codigo: Texto fuente del módulo.

    Returns:
        Volcado textual del AST normalizado.

    Raises:
        SyntaxError: Si el código no es Python válido.
    """
    arbol = ast.parse(codigo)
    for nodo in ast.walk(arbol):
        if isinstance(nodo, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            cuerpo = nodo.body
            if (cuerpo and isinstance(cuerpo[0], ast.Expr) and isinstance(cuerpo[0].value, ast.Constant)
                    and isinstance(cuerpo[0].value.value, str)):
                nodo.body = cuerpo[1:]
    return ast.dump(arbol)


def huella(codigo: str) -> str:
    """Huella del código ejecutable: SHA-256 del AST sin docstrings de funciones y clases.

    Args:
        codigo: Texto fuente del módulo.

    Returns:
        Resumen hexadecimal de 64 caracteres.
    """
    return sha256(sin_docstrings(codigo).encode('utf-8'))


def _exigir_python() -> None:
    """Exige la versión de Python con la que se calcularon las huellas.

    Raises:
        RuntimeError: Si el intérprete no es Python 3.11.
    """
    if sys.version_info[:2] != PYTHON:
        raise RuntimeError(f'Las huellas AST se calculan con Python {PYTHON[0]}.{PYTHON[1]}; '
                           f'este intérprete es {sys.version_info[0]}.{sys.version_info[1]}')


def generar(root: Path = ROOT, referencia: str = REFERENCIA) -> dict[str, Any]:
    """Calcula las huellas sin docstrings de los archivos ``.py`` congelados, leídos de git en ``referencia``.

    Antes de calcular cada huella exige que el contenido leído de git tenga el SHA-256 registrado en el bloqueo,
    para que las huellas describan exactamente el código congelado.

    Args:
        root: Raíz del repositorio (con historial de git).
        referencia: Etiqueta o commit de la congelación.

    Returns:
        Registro con la referencia, su commit, la fecha y, por archivo, el SHA-256 congelado y la huella.

    Raises:
        RuntimeError: Si un archivo de git no coincide con el SHA-256 del bloqueo, o si no es Python 3.11.
        subprocess.CalledProcessError: Si git no encuentra la referencia o el archivo.
    """
    _exigir_python()
    bloqueo = json.loads((root / LOCK).read_text(encoding='utf-8'))
    commit = subprocess.run(['git', 'rev-parse', f'{referencia}^{{commit}}'], cwd=root, capture_output=True,
                            text=True, check=True).stdout.strip()
    archivos = {}
    for ruta, digest in sorted(bloqueo['files'].items()):
        if not ruta.endswith('.py'):
            continue
        contenido = subprocess.run(['git', 'show', f'{commit}:{ruta}'], cwd=root, capture_output=True,
                                   check=True).stdout
        if sha256(contenido) != digest:
            raise RuntimeError(f'{ruta} en {referencia} no coincide con el SHA-256 del bloqueo')
        archivos[ruta] = {'sha256_congelado': digest, 'huella_sin_docstrings': huella(contenido.decode('utf-8'))}
    return {'schema_version': 1, 'referencia': referencia, 'commit': commit,
            'generado_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
            'python': f'{PYTHON[0]}.{PYTHON[1]}',
            'nota': ('Docstrings de funciones y clases añadidos en src/ y scripts/ el 2026-12-01, después de ejecutar '
                     'y analizar el estudio con el código congelado. La huella es el SHA-256 del AST sin esos '
                     'docstrings (ver exploratory/docstrings_post_congelacion.py).'),
            'archivos': archivos}


def verificar(root: Path = ROOT) -> dict[str, Any]:
    """Compara los archivos bloqueados actuales con la congelación, tolerando solo docstrings añadidos.

    Cada archivo del bloqueo queda como ``idéntico`` (mismo SHA-256), ``solo docstrings`` (``.py`` con la misma
    huella sin docstrings que en la congelación) o ``cambiado``. También se informa de archivos nuevos que
    caerían bajo el bloqueo.

    Args:
        root: Raíz del repositorio.

    Returns:
        Diccionario con ``equivalente`` (True si nada cambió salvo docstrings y no hay archivos nuevos),
        ``por_estado`` (recuento), ``archivos`` (estado de cada archivo) y ``nuevos``.

    Raises:
        RuntimeError: Si no es Python 3.11.
        FileNotFoundError: Si faltan el bloqueo o las huellas.
    """
    _exigir_python()
    sys.path.insert(0, str(root))
    from src.study.protocol import locked_files  # noqa: PLC0415 - import diferido: requiere la raíz en sys.path
    bloqueo = json.loads((root / LOCK).read_text(encoding='utf-8'))
    huellas = json.loads((root / HUELLAS).read_text(encoding='utf-8'))['archivos']
    estados = {}
    for ruta, digest in sorted(bloqueo['files'].items()):
        archivo = root / ruta
        if not archivo.is_file():
            estados[ruta] = 'falta'
        elif sha256(archivo.read_bytes()) == digest:
            estados[ruta] = 'idéntico'
        elif ruta in huellas and huella(archivo.read_text(encoding='utf-8')) == huellas[ruta]['huella_sin_docstrings']:
            estados[ruta] = 'solo docstrings'
        else:
            estados[ruta] = 'cambiado'
    nuevos = sorted(set(locked_files(root, bloqueo['prepared'])) - set(bloqueo['files']))
    conteo = Counter(estados.values())
    return {'equivalente': set(conteo) <= {'idéntico', 'solo docstrings'} and not nuevos,
            'por_estado': dict(conteo), 'archivos': estados, 'nuevos': nuevos}


def _sin_codigo(hashes: dict[str, str]) -> dict[str, str]:
    """Quita de un diccionario ruta → hash las entradas de código Python (cubiertas por :func:`verificar`).

    Args:
        hashes: Hashes de entrada registrados por un paso del pipeline.

    Returns:
        Las mismas entradas salvo las que terminan en ``.py``.
    """
    return {ruta: valor for ruta, valor in hashes.items() if not ruta.endswith('.py')}


def verificar_muestras(root: Path = ROOT, directorio: str = 'data/study/samples_v1') -> dict[str, Any]:
    """Equivalente a ``select_samples.py --verify-dir`` salvo por los hashes de código.

    Vuelve a sortear las muestras desde las fuentes con el código actual y exige filas, hashes de salida, fuentes,
    configuración y resumen idénticos a los guardados. Los hashes de los ``.py`` no se comparan: los cubre
    :func:`verificar`.

    Args:
        root: Raíz del repositorio.
        directorio: Carpeta de las muestras, relativa a la raíz.

    Returns:
        ``{'status': 'verified', 'summary': ...}`` con el resumen guardado.

    Raises:
        ValueError: Si algo distinto del código cambió o una muestra no se reproduce.
    """
    sys.path[:0] = [str(root), str(root / 'scripts')]
    import select_samples  # noqa: PLC0415 - script del pipeline, importable tras ajustar sys.path
    from src.transformations.core import require  # noqa: PLC0415
    archivos, descripcion = select_samples.compute(root)
    descripcion = json.loads(json.dumps(descripcion))  # mismas claves que tras guardar
    carpeta = root / directorio
    manifiesto = json.loads((carpeta / 'manifest.json').read_text(encoding='utf-8'))
    require({k: manifiesto[k] for k in descripcion if k != 'code_hashes'}
            == {k: v for k, v in descripcion.items() if k != 'code_hashes'}, 'Cambió una fuente o el resumen')
    require(_sin_codigo(manifiesto['code_hashes']) == _sin_codigo(descripcion['code_hashes']), 'Cambió la configuración')
    for nombre in select_samples.FILES:
        require(select_samples.read_jsonl(carpeta / nombre) == archivos[nombre], f'{nombre} distinto al recalcular')
        require(sha256((carpeta / nombre).read_bytes()) == manifiesto['output_hashes'][nombre], f'Hash alterado: {nombre}')
    return {'status': 'verified', 'summary': manifiesto['summary']}


def verificar_preparacion(root: Path = ROOT, nombre: str = 'v2') -> dict[str, Any]:
    """Equivalente a ``prepare_study.py --verify`` salvo por los hashes de código.

    Reconstruye los conjuntos desde fuentes, muestras, revisiones y tokenizadores (caché local de Hugging Face) y
    exige igualdad exacta de filas, resumen, tokenizadores y hashes de salida con el registro congelado. Los hashes
    de los ``.py`` no se comparan: los cubre :func:`verificar`.

    Args:
        root: Raíz del repositorio.
        nombre: Nombre del conjunto preparado (``data/study/prepared/<nombre>.json``).

    Returns:
        ``{'status': 'verified', 'name': nombre}``.

    Raises:
        ValueError: Si algo distinto del código cambió o un conjunto no se reproduce.
        OSError: Si falta un tokenizador en la caché local.
    """
    sys.path[:0] = [str(root), str(root / 'scripts')]
    import prepare_study  # noqa: PLC0415 - script del pipeline, importable tras ajustar sys.path
    from src.transformations.core import require  # noqa: PLC0415
    registro = json.loads((root / 'data/study/prepared' / f'{nombre}.json').read_text(encoding='utf-8'))
    resultado = prepare_study.compute(root, registro['drafts_used'], registro['run_id'])
    require(set(resultado['input_hashes']) == set(registro['input_hashes']), 'Cambió la lista de entradas')
    require(_sin_codigo(resultado['input_hashes']) == _sin_codigo(registro['input_hashes']),
            'Cambiaron revisiones, muestras o configuración')
    require(resultado['tokenizers'] == registro['tokenizers'], 'Tokenizadores distintos')
    require(json.loads(json.dumps(resultado['summary'])) == registro['summary'], 'Resumen distinto')
    for ruta, digest in registro['output_hashes'].items():
        require(sha256((root / ruta).read_bytes()) == digest, f'Hash alterado: {ruta}')
    estudio = json.loads((root / 'configs/study.json').read_text(encoding='utf-8'))
    salida = root / estudio['generated_dir'] / nombre
    require(prepare_study.read_jsonl(salida / 'prompts.jsonl') == resultado['prompts']
            and prepare_study.read_jsonl(salida / 'gold.jsonl') == resultado['gold'], 'Enunciados o referencias distintos')
    for conjunto, (entradas, auditorias) in resultado['sets'].items():
        require(prepare_study.read_jsonl(salida / f'set_{conjunto}' / prepare_study.FILES[0]) == entradas
                and prepare_study.read_jsonl(salida / f'set_{conjunto}' / prepare_study.FILES[1]) == auditorias,
                f'Conjunto {conjunto} distinto')
    return {'status': 'verified', 'name': nombre}


def main() -> int:
    """Punto de entrada: genera las huellas desde git o verifica el código actual contra ellas.

    Returns:
        0 si la operación termina bien (y, al verificar, si el código es equivalente); 1 en caso contrario.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    accion = parser.add_mutually_exclusive_group(required=True)
    accion.add_argument('--generar', action='store_true', help=f'escribe {HUELLAS} desde git ({REFERENCIA})')
    accion.add_argument('--verificar', action='store_true')
    args = parser.parse_args()
    if args.generar:
        destino = ROOT / HUELLAS
        if destino.exists():
            print(f'{HUELLAS} ya existe; no se sobrescribe', file=sys.stderr)
            return 1
        registro = generar()
        destino.write_text(json.dumps(registro, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print(json.dumps({'status': 'written', 'archivos': len(registro['archivos']), 'commit': registro['commit']}))
        return 0
    resultado = verificar()
    print(json.dumps({k: resultado[k] for k in ('equivalente', 'por_estado', 'nuevos')}, ensure_ascii=False, indent=2))
    return 0 if resultado['equivalente'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
