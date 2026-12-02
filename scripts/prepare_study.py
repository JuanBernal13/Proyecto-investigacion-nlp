"""Prepara los conjuntos de condiciones A y B del estudio a partir de las revisiones humanas.

  python scripts/prepare_study.py --name v1                 # exige revisiones completas
  python scripts/prepare_study.py --name dryrun --allow-drafts   # ensayo con borradores (no confirmatorio)
  python scripts/prepare_study.py --verify v1               # reconstruye y compara

Escribe en data/study/generated/<nombre>/ (ignorado por git: contiene enunciados de prueba):
prompts.jsonl, gold.jsonl, set_A/ y set_B/ (formato de conditions_v2 + manifest schema 3).
Escribe además data/study/prepared/<nombre>.json (sin texto, con commit): recuentos, exclusiones y hashes.
Requiere las fuentes de prueba y los tokenizadores de los cuatro modelos en la caché local.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from src.study.prepare import SETS, build_sets, references  # noqa: E402
from src.study.reviews import hydrate  # noqa: E402
from src.study.sources import load_all, sha256  # noqa: E402
from src.transformations.core import require  # noqa: E402

FILES = ('condition_inputs.jsonl', 'transformation_audit.jsonl')
CODE = ('scripts/prepare_study.py', 'src/study/prepare.py', 'src/study/sources.py', 'src/study/reviews.py',
        'src/study/drafting.py', 'src/transformations/core.py', 'src/transformations/w_matched.py',
        'src/segmentation/core.py', 'configs/study.json', 'configs/study_review_policy.json',
        'configs/inference.json', 'configs/models.json', 'configs/evaluation.json')


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Lee un archivo JSON Lines ignorando las líneas en blanco.

    Args:
        path: Ruta del archivo.

    Returns:
        Lista de registros, uno por línea no vacía.
    """
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Escribe registros como JSON Lines en un archivo nuevo.

    Args:
        path: Ruta del archivo; debe no existir (se abre en modo ``x``).
        rows: Registros a escribir, uno por línea.

    Raises:
        FileExistsError: Si ``path`` ya existe.
    """
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')


def token_deltas(root: Path) -> tuple[Any, dict[str, str]]:
    """tokens(prompt + B) − tokens(prompt + O) en cada uno de los cuatro tokenizadores fijados."""
    from transformers import AutoTokenizer
    config = json.loads((root / 'configs/inference.json').read_text(encoding='utf-8'))
    models = json.loads((root / 'configs/models.json').read_text(encoding='utf-8'))['models']
    tokenizers = []
    for model in models:
        try:
            tokenizers.append(AutoTokenizer.from_pretrained(model['id'], revision=model['revision'], local_files_only=True))
        except OSError as exc:
            raise RuntimeError(f"Tokenizador de {model['id']} ausente de la caché local (ver README)") from exc

    def count(tokenizer: Any, text: str) -> int:
        """Cuenta los tokens del prompt de inferencia más el texto, con la plantilla de chat del modelo.

        Args:
            tokenizer: Tokenizador de Hugging Face del modelo.
            text: Enunciado que se concatena al prompt de ``configs/inference.json``.

        Returns:
            Número de tokens, incluido el prompt de generación.
        """
        return len(tokenizer.apply_chat_template([{'role': 'user', 'content': config['prompt'] + text}], tokenize=True,
                                                 add_generation_prompt=True, **config['chat_template_kwargs']))

    def deltas(original: str, tagged: str) -> list[int]:
        """Calcula la diferencia de tokens entre el enunciado etiquetado y el original en cada tokenizador.

        Args:
            original: Texto del enunciado original (condición O).
            tagged: Texto del enunciado con los números segmentados (condición B).

        Returns:
            Lista con ``tokens(tagged) - tokens(original)``, en el orden de los modelos de ``configs/models.json``.
        """
        return [count(t, tagged) - count(t, original) for t in tokenizers]

    fingerprints = {m['id']: hashlib.sha256(t.backend_tokenizer.to_str().encode('utf-8')).hexdigest()
                    for m, t in zip(models, tokenizers)}
    return deltas, fingerprints


def compute(root: Path, allow_drafts: bool, run_id: str) -> dict[str, Any]:
    """Reconstruye en memoria los conjuntos A y B, los problemas incluidos y los hashes de entrada.

    Args:
        root: Raíz del repositorio.
        allow_drafts: Si es verdadero, admite revisiones en borrador (ensayo no confirmatorio).
        run_id: Identificador de la ejecución que se anota en las filas.

    Returns:
        Diccionario con ``sets``, ``summary``, ``prompts``, ``gold``, ``input_hashes``, ``tokenizers``,
        ``source_sha256`` y ``drafts_used``.
    """
    study = json.loads((root / 'configs/study.json').read_text(encoding='utf-8'))
    evaluation = json.loads((root / 'configs/evaluation.json').read_text(encoding='utf-8'))
    samples_dir = root / study['samples_dir']
    samples = {'A': [r['id'] for r in read_jsonl(samples_dir / 'sample_A.jsonl')],
               'B': [r['id'] for r in read_jsonl(samples_dir / 'sample_B.jsonl')]}
    pools = load_all(root, study['sources'])
    problems = {r['id']: r for rows in pools.values() for r in rows}
    reviews = {}
    review_files = sorted((root / study['reviews_dir']).glob('R*.jsonl'))
    for path in review_files:
        for review in read_jsonl(path):
            reviews[review['id']] = hydrate(review, problems[review['id']]['problem'])
    needed = sorted(set(samples['A']) | set(samples['B']))
    valid = references([problems[i] for i in needed], evaluation)
    deltas, fingerprints = token_deltas(root)
    sets, summary = build_sets(problems, reviews, samples, valid, deltas, run_id, allow_drafts)
    included = sorted({r['id'] for inputs, _ in sets.values() for r in inputs})
    prompts = [{k: problems[i][k] for k in ('id', 'dataset', 'split', 'source_index', 'problem', 'level', 'subject')
                if k in problems[i]} for i in included]
    gold = [{'id': i, 'answer': problems[i]['answer'], 'solution': problems[i]['solution']} for i in included]
    inputs = {name: sha256(root / name) for name in CODE}
    inputs |= {str(p.relative_to(root)): sha256(p) for p in review_files}
    inputs |= {f"{study['samples_dir']}/manifest.json": sha256(samples_dir / 'manifest.json')}
    return {'sets': sets, 'summary': summary, 'prompts': prompts, 'gold': gold, 'input_hashes': inputs,
            'tokenizers': fingerprints, 'source_sha256': {k: v['sha256'] for k, v in study['sources'].items()},
            'drafts_used': any(s['drafts_used'] for s in summary.values())}


def write(root: Path, name: str, allow_drafts: bool) -> dict[str, Any]:
    """Genera los conjuntos del estudio en ``generated_dir/<name>`` y su registro de preparación sin texto.

    Args:
        root: Raíz del repositorio.
        name: Nombre de la preparación.
        allow_drafts: Si es verdadero, admite revisiones en borrador (no confirmatorio).

    Returns:
        Estado ``written``, rutas de salida y registro, y el resumen sin ``excluded_ids``.

    Raises:
        ValueError: Si ya existe la salida o el registro de ``name``.
    """
    study = json.loads((root / 'configs/study.json').read_text(encoding='utf-8'))
    output = root / study['generated_dir'] / name
    record = root / 'data/study/prepared' / f'{name}.json'
    require(not output.exists() and not record.exists(), f'{name} ya existe; usar otro nombre')
    run_id = f'study-{name}-{uuid4()}'
    result = compute(root, allow_drafts, run_id)
    output.mkdir(parents=True)
    write_jsonl(output / 'prompts.jsonl', result['prompts'])
    write_jsonl(output / 'gold.jsonl', result['gold'])
    gold_rel = str((output / 'gold.jsonl').relative_to(root))
    for set_name, (inputs, audits) in result['sets'].items():
        directory = output / f'set_{set_name}'
        directory.mkdir()
        write_jsonl(directory / FILES[0], inputs)
        write_jsonl(directory / FILES[1], audits)
        manifest = {'schema_version': 3, 'study_set': set_name, 'run_id': run_id, 'name': name,
                    'run_conditions': SETS[set_name]['run_conditions'], 'forced_arms': SETS[set_name]['forced_arms'],
                    'gold_path': gold_rel, 'gold_sha256': sha256(output / 'gold.jsonl'),
                    'drafts_used': result['drafts_used'], 'prepared_record': str(record.relative_to(root)),
                    'output_hashes': {f: sha256(directory / f) for f in FILES}, 'protocol_frozen': False,
                    'model_generations': 0}
        (directory / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    record.parent.mkdir(parents=True, exist_ok=True)
    summary = {'schema_version': 1, 'name': name, 'run_id': run_id, 'timestamp_utc': datetime.now(timezone.utc).isoformat(),
               'drafts_used': result['drafts_used'], 'confirmatory_ready': not result['drafts_used'],
               'summary': result['summary'], 'input_hashes': result['input_hashes'], 'tokenizers': result['tokenizers'],
               'source_sha256': result['source_sha256'],
               'output_hashes': {str(p.relative_to(root)): sha256(p) for p in sorted(output.rglob('*.jsonl'))}}
    record.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return {'status': 'written', 'output': str(output), 'record': str(record),
            'summary': {k: {kk: vv for kk, vv in v.items() if kk != 'excluded_ids'} for k, v in result['summary'].items()}}


def verify(root: Path, name: str) -> dict[str, Any]:
    """Reconstruye todo y exige igualdad exacta de filas y hashes."""
    record = json.loads((root / 'data/study/prepared' / f'{name}.json').read_text(encoding='utf-8'))
    result = compute(root, record['drafts_used'], record['run_id'])
    require(result['input_hashes'] == record['input_hashes'], 'Cambiaron revisiones, muestras, código o configuración')
    require(result['tokenizers'] == record['tokenizers'], 'Tokenizadores distintos')
    require(json.loads(json.dumps(result['summary'])) == record['summary'], 'Resumen distinto')
    for rel, digest in record['output_hashes'].items():
        require(sha256(root / rel) == digest, f'Hash alterado: {rel}')
    study = json.loads((root / 'configs/study.json').read_text(encoding='utf-8'))
    output = root / study['generated_dir'] / name
    require(read_jsonl(output / 'prompts.jsonl') == result['prompts'] and read_jsonl(output / 'gold.jsonl') == result['gold'],
            'Enunciados o referencias distintos')
    for set_name, (inputs, audits) in result['sets'].items():
        require(read_jsonl(output / f'set_{set_name}' / FILES[0]) == inputs
                and read_jsonl(output / f'set_{set_name}' / FILES[1]) == audits, f'Conjunto {set_name} distinto')
    return {'status': 'verified', 'name': name}


def main() -> int:
    """Punto de entrada de la línea de comandos: escribe (``--name``) o verifica (``--verify``) una preparación.

    Returns:
        0 si termina bien; 1 si falla (el error se imprime en stderr como JSON).
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--name')
    group.add_argument('--verify')
    parser.add_argument('--allow-drafts', action='store_true')
    args = parser.parse_args()
    try:
        result = verify(ROOT, args.verify) if args.verify else write(ROOT, args.name, args.allow_drafts)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({'status': 'failed', 'error': f'{type(exc).__name__}: {exc}'}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
