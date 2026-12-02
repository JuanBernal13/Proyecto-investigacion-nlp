"""Revisión humana de intervalos numéricos del estudio (plan §4.2), un archivo por revisor.

  python scripts/review_tool.py draft --reviewer R1      # crea data/study/reviews/R1.jsonl con borradores
  python scripts/review_tool.py review --reviewer R1     # revisión interactiva; guarda tras cada problema
  python scripts/review_tool.py status                   # progreso de los tres revisores
  python scripts/review_tool.py validate [--require-complete]

Cada revisor edita solo su archivo (sin conflictos de git). Requiere las fuentes de prueba
(scripts/fetch_sources.py). Los problemas de la auditoría de desarrollo muestran además la respuesta de
referencia y exigen el comando r.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.study.drafting import draft  # noqa: E402
from src.study.reviews import HELP, apply, dehydrate, hydrate, render, validate  # noqa: E402
from src.study.sources import load_all  # noqa: E402
from src.transformations.core import require  # noqa: E402


def load_json(path: Path) -> dict[str, Any]:
    """Lee un archivo JSON en UTF-8.

    Args:
        path: Ruta del archivo.

    Returns:
        El objeto JSON decodificado.
    """
    return json.loads(path.read_text(encoding='utf-8'))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Lee un archivo JSON Lines ignorando las líneas en blanco.

    Args:
        path: Ruta del archivo.

    Returns:
        Lista de registros, uno por línea no vacía.
    """
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def save(path: Path, rows: list[dict[str, Any]]) -> None:
    """Escritura atómica (un corte no deja el archivo a medias), sin texto de los enunciados (repositorio público)."""
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False, encoding='utf-8', newline='\n') as tmp:
        for row in rows:
            tmp.write(json.dumps(dehydrate(row), ensure_ascii=False) + '\n')
        tmp.flush()
        os.fsync(tmp.fileno())
    Path(tmp.name).replace(path)


class Context:
    """Configuración, asignaciones y fuentes de problemas compartidas por los subcomandos."""
    def __init__(self, root: Path) -> None:
        """Carga la configuración del estudio, la política de revisión y las asignaciones de muestra.

        Args:
            root: Raíz del repositorio.
        """
        self.root = root
        self.study = load_json(root / 'configs/study.json')
        self.policy = load_json(root / 'configs/study_review_policy.json')
        samples = root / self.study['samples_dir']
        self.assignments = read_jsonl(samples / 'assignments.jsonl')
        self.audit_ids = {r['id'] for r in read_jsonl(samples / 'audit_dev.jsonl')}
        self.reviews_dir = root / self.study['reviews_dir']
        self._problems: dict[str, dict[str, Any]] | None = None

    @property
    def problems(self) -> dict[str, dict[str, Any]]:
        """Problemas de todas las fuentes indexados por id, cargados la primera vez que se piden.

        Returns:
            Diccionario de id a registro del problema.
        """
        if self._problems is None:
            pools = load_all(self.root, self.study['sources'])
            self._problems = {r['id']: r for rows in pools.values() for r in rows}
        return self._problems

    def load_reviews(self, path: Path) -> list[dict[str, Any]]:
        """Lee un archivo de revisiones y restituye el texto de los enunciados.

        Args:
            path: Archivo ``.jsonl`` de un revisor.

        Returns:
            Lista de revisiones completas (hidratadas con el enunciado).
        """
        return [hydrate(r, self.problems[r['id']]['problem']) for r in read_jsonl(path)]

    def path(self, reviewer: str) -> Path:
        """Devuelve la ruta del archivo de revisiones de un revisor.

        Args:
            reviewer: Identificador del revisor; debe figurar en la política.

        Returns:
            Ruta ``<reviews_dir>/<reviewer>.jsonl``.

        Raises:
            ValueError: Si el revisor no está en la política.
        """
        require(reviewer in self.policy['reviewers'], f'Revisor desconocido: {reviewer}')
        return self.reviews_dir / f'{reviewer}.jsonl'


def cmd_draft(ctx: Context, reviewer: str) -> dict[str, Any]:
    """Crea el archivo de borradores de un revisor con los problemas que tiene asignados.

    Args:
        ctx: Contexto con configuración y problemas.
        reviewer: Identificador del revisor.

    Returns:
        Estado ``drafted``, revisor, número de problemas y ruta del archivo.

    Raises:
        ValueError: Si el revisor es desconocido o su archivo ya existe.
    """
    path = ctx.path(reviewer)
    require(not path.exists(), f'{path} ya existe: no se sobrescriben revisiones')
    pilot = {r['id']: r for r in read_jsonl(ctx.root / 'data/processed/pilot_40_review_v1.jsonl')}
    rows = [draft(ctx.problems[a['id']], reviewer, pilot.get(a['id'])) for a in ctx.assignments if a['reviewer'] == reviewer]
    ctx.reviews_dir.mkdir(parents=True, exist_ok=True)
    save(path, rows)
    return {'status': 'drafted', 'reviewer': reviewer, 'problems': len(rows), 'file': str(path)}


def cmd_review(ctx: Context, reviewer: str, read=input, write=print) -> dict[str, Any]:
    """Ejecuta la revisión interactiva de los problemas pendientes, guardando tras cada aceptación.

    Args:
        ctx: Contexto con configuración y problemas.
        reviewer: Identificador del revisor.
        read: Función que lee un comando del usuario a partir de un indicador (por defecto ``input``).
        write: Función que muestra texto al usuario (por defecto ``print``).

    Returns:
        Estado ``saved``, revisor, problemas completados ahora y pendientes restantes.

    Raises:
        ValueError: Si el revisor es desconocido.
    """
    path = ctx.path(reviewer)
    rows = ctx.load_reviews(path)
    pending = [i for i, r in enumerate(rows) if r['human_review_status'] != 'completed']
    write(f'{len(pending)} pendientes de {len(rows)}. ? para ayuda.')
    done = 0
    for index in pending:
        review = rows[index]
        problem = ctx.problems[review['id']]
        audit = review['id'] in ctx.audit_ids
        while True:
            write('\n' + '=' * 78 + f"\n{review['id']}  ({done + 1}/{len(pending)})" + ('   [AUDITORÍA]' if audit else ''))
            write(render(review, problem['problem']))
            if audit:
                write(f"\n  referencia: {problem['answer']}\n  solución: {problem['solution'][:600]}")
            try:
                candidate, action = apply(review, read('> '), problem['problem'], ctx.policy)
            except ValueError as exc:
                write(f'  ! {exc}')
                continue
            if action == 'help':
                write(HELP.format(reasons=', '.join(ctx.policy['allowed_exclusion_reasons'])))
                continue
            if action in {'skip', 'quit'}:
                break
            if action == 'accept':
                try:
                    validate(candidate, problem['problem'], ctx.policy, audit)
                except ValueError as exc:
                    write(f'  ! No se puede aceptar: {exc}')
                    continue
            review = candidate
            if action == 'accept':
                rows[index] = review
                save(path, rows)
                done += 1
                break
        if action == 'quit':
            break
    return {'status': 'saved', 'reviewer': reviewer, 'completed_now': done,
            'pending': sum(1 for r in rows if r['human_review_status'] != 'completed')}


def cmd_status(ctx: Context) -> dict[str, Any]:
    """Resume el progreso de revisión de cada revisor.

    Args:
        ctx: Contexto con configuración y problemas.

    Returns:
        Por revisor, el recuento por estado de revisión y de rechazados, o un aviso si no tiene borradores.
    """
    out = {}
    for reviewer in ctx.policy['reviewers']:
        path = ctx.path(reviewer)
        if not path.exists():
            out[reviewer] = 'sin borradores (ejecutar draft)'
            continue
        rows = read_jsonl(path)
        out[reviewer] = dict(Counter(r['human_review_status'] for r in rows)) | {
            'rejected': sum(r['source_issue'] == 'reject_problem' for r in rows)}
    return out


def cmd_validate(ctx: Context, require_complete: bool) -> dict[str, Any]:
    """Valida las revisiones completadas de todos los revisores.

    Args:
        ctx: Contexto con configuración y problemas.
        require_complete: Si es verdadero, exige además que no haya pendientes ni borradores sin crear.

    Returns:
        Estado ``valid`` o ``invalid``, recuentos de completadas, pendientes y borradores ausentes, y hasta 50 errores.

    Raises:
        ValueError: Si un problema aparece revisado por más de un revisor o hay un revisor desconocido.
    """
    errors, completed, pending = [], 0, 0
    seen: set[str] = set()
    for reviewer in ctx.policy['reviewers']:
        path = ctx.path(reviewer)
        rows = ctx.load_reviews(path) if path.exists() else []
        for review in rows:
            require(review['id'] not in seen, f"Revisión duplicada: {review['id']}")
            seen.add(review['id'])
            if review['human_review_status'] != 'completed':
                pending += 1
                continue
            try:
                validate(review, ctx.problems[review['id']]['problem'], ctx.policy, review['id'] in ctx.audit_ids)
                completed += 1
            except ValueError as exc:
                errors.append(str(exc))
    missing = sorted({a['id'] for a in ctx.assignments} - seen)
    ok = not errors and (not require_complete or (not pending and not missing))
    return {'status': 'valid' if ok else 'invalid', 'completed': completed, 'pending': pending,
            'missing_drafts': len(missing), 'errors': errors[:50]}


def main() -> int:
    """Punto de entrada de la línea de comandos con los subcomandos ``draft``, ``review``, ``status`` y ``validate``.

    Returns:
        0 si termina bien; 1 si falla, si es interrumpido o si la validación da ``invalid``.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('draft', 'review'):
        sub.add_parser(name).add_argument('--reviewer', required=True)
    sub.add_parser('status')
    sub.add_parser('validate').add_argument('--require-complete', action='store_true')
    args = parser.parse_args()
    try:
        ctx = Context(ROOT)
        result = {'draft': lambda: cmd_draft(ctx, args.reviewer), 'review': lambda: cmd_review(ctx, args.reviewer),
                  'status': lambda: cmd_status(ctx),
                  'validate': lambda: cmd_validate(ctx, args.require_complete)}[args.command]()
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result.get('status') != 'invalid' else 1
    except (ValueError, KeyboardInterrupt) as exc:
        print(json.dumps({'status': 'failed', 'error': str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
