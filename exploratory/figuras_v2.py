"""Figuras del informe docs/resultados_v2.md a partir de results/analysis_v2 y results/exploratory_v2.

  python exploratory/figuras_v2.py      # escribe docs/figuras_v2/*.png (directorio nuevo)

Paleta: categórica de referencia (bloques = azul, controles = naranja), validada con el validador de dataviz
(ΔE CVD 24,7; visión normal 33,6). Las estimaciones agrupadas van en tinta neutra.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs/figuras_v2'
SURFACE, INK, INK2, GRID, BAND = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df', '#f0efec'
CHUNKED, DIGIT, POOLED = '#2a78d6', '#eb6834', '#0b0b0b'  # sensibilidad: INK2
SHORT = {'allenai/OLMo-2-0425-1B-Instruct': 'OLMo-2-1B', 'meta-llama/Llama-3.2-1B-Instruct': 'Llama-3.2-1B',
         'Qwen/Qwen2.5-1.5B-Instruct': 'Qwen2.5-1.5B', 'HuggingFaceTB/SmolLM2-1.7B-Instruct': 'SmolLM2-1.7B'}
FAMILY = {'allenai/OLMo-2-0425-1B-Instruct': CHUNKED, 'meta-llama/Llama-3.2-1B-Instruct': CHUNKED,
          'Qwen/Qwen2.5-1.5B-Instruct': DIGIT, 'HuggingFaceTB/SmolLM2-1.7B-Instruct': DIGIT}

plt.rcParams.update({'font.size': 10, 'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                     'ytick.color': INK, 'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE,
                     'savefig.facecolor': SURFACE})


def pp(c: dict) -> tuple[float, float, float]:
    """Convierte un contraste en puntos porcentuales.

    Args:
        c: Contraste con ``estimate`` y ``ci95`` (proporciones).

    Returns:
        Tupla ``(estimación, límite inferior, límite superior)`` del IC 95 %, en puntos porcentuales.
    """
    return 100 * c['estimate'], 100 * c['ci95'][0], 100 * c['ci95'][1]


def forest(ax, rows, xlim, margin=5.0):
    """rows: (etiqueta, (est, lo, hi) | None, color, negrita). None = encabezado de grupo."""
    ax.axvspan(-margin, margin, color=BAND, zorder=0, lw=0)
    ax.axvline(0, color=INK2, lw=1, zorder=1)
    y = 0
    ticks, labels, weights = [], [], []
    for label, value, color, bold in rows:
        y -= 1
        if value is None:
            ax.text(xlim[0], y, label, va='center', ha='left', fontsize=10, fontweight='bold', color=INK,
                    bbox={'facecolor': SURFACE, 'edgecolor': 'none', 'pad': 1.5}, zorder=4)
            continue
        est, lo, hi = value
        ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle='round', zorder=2)
        ax.plot(est, y, 'o', ms=8 if bold else 7, color=color, mec=SURFACE, mew=2, zorder=3)
        ax.annotate(f'{est:+.1f}  [{lo:+.1f}, {hi:+.1f}]', xy=(1.02, y), xycoords=('axes fraction', 'data'),
                    va='center', ha='left', fontsize=9, color=INK2, annotation_clip=False)
        ticks.append(y)
        labels.append(label)
        weights.append('bold' if bold else 'normal')
    ax.set_yticks(ticks, labels)
    for t, w in zip(ax.get_yticklabels(), weights):
        t.set_fontweight(w)
    ax.set_ylim(y - 0.7, 0.3)
    ax.set_xlim(*xlim)
    ax.tick_params(axis='y', length=0)
    ax.grid(axis='x', color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)


def main() -> int:
    """Punto de entrada: genera las figuras 1 a 3 en ``docs/figuras_v2``.

    Returns:
        Código de salida: 0 si se escribieron las figuras.

    Raises:
        SystemExit: Si el directorio de salida ya existe.
    """
    if OUT.exists():
        raise SystemExit(f'{OUT} ya existe')
    conf = json.loads((ROOT / 'results/analysis_v2/results.json').read_text(encoding='utf-8'))
    expl = json.loads((ROOT / 'results/exploratory_v2/exploratory.json').read_text(encoding='utf-8'))
    OUT.mkdir(parents=True)
    legend = [Line2D([], [], color=CHUNKED, marker='o', lw=2, label='Bloques de 3 dígitos'),
              Line2D([], [], color=DIGIT, marker='o', lw=2, label='Un dígito (controles)'),
              Line2D([], [], color=POOLED, marker='o', lw=2, label='Contraste preregistrado')]

    # Figura 1: H1 y H2, agregados y por modelo.
    p, pm = conf['primary'], expl['per_model']
    rows = [('H1 · S_R2L − O (esperado > 0)', None, None, False),
            ('Agrupado (Holm p = 0,0006)', pp(p['H1']), POOLED, True)]
    rows += [(SHORT[m], pp(c), FAMILY[m], False) for m, c in pm['H1_O_vs_S_R2L'].items()]
    rows += [('H2 · (N − B) bloques − (N − B) controles (esperado > 0)', None, None, False),
             ('Interacción (Holm p = 0,003)', pp(p['H2']), POOLED, True)]
    rows += [(f'N − B · {SHORT[m]}', pp(c), FAMILY[m], False) for m, c in pm['N_vs_B'].items()]
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    forest(ax, rows, (-12, 8))
    ax.set_xlabel('Diferencia de exactitud (pp), IC 95 % bootstrap por problema · zona gris: equivalencia ±5 pp')
    ax.legend(handles=legend, loc='lower left', bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=9)
    fig.savefig(OUT / 'fig1_h1_h2.png', dpi=200, bbox_inches='tight', pad_inches=0.15)
    plt.close(fig)

    # Figura 2: sensibilidad de H1 y H2.
    s, o = conf['sensitivity'], expl['origin']['H1_GSM8K_by_origin']
    rows = [('H1 · S_R2L − O', None, None, False),
            ('Primario (n = 832 pares/modelo)', pp(p['H1']), POOLED, True),
            ('S1 · sin indeterminate', pp(s['S1_excluding_indeterminate']['H1']), INK2, False),
            ('S6 · formato estricto v1.3', pp(s['S6_strict_format']['H1']), INK2, False),
            ('S3 · solo entrenamiento (737)', pp(s['S3_arm_by_origin']['by_stratum']['train']), INK2, False),
            ('S2/S3 · solo prueba (95)', pp(s['S2_test_only']), INK2, False),
            ('Expl. · GSM8K entrenamiento (421)', pp(o['train']), INK2, False),
            ('Expl. · GSM8K prueba (86)', pp(o['test']), INK2, False),
            ('H2 · interacción N − B × familia', None, None, False),
            ('Primario', pp(p['H2']), POOLED, True),
            ('S1 · sin indeterminate', pp(s['S1_excluding_indeterminate']['H2']), INK2, False),
            ('S6 · formato estricto v1.3', pp(s['S6_strict_format']['H2']), INK2, False)]
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    forest(ax, rows, (-14, 12))
    ax.set_xlabel('Diferencia de exactitud (pp), IC 95 % · zona gris: equivalencia ±5 pp')
    fig.savefig(OUT / 'fig2_sensibilidad.png', dpi=200, bbox_inches='tight', pad_inches=0.15)
    plt.close(fig)

    # Figura 3: H3 y H4 (otra escala; los efectos son un orden de magnitud mayores).
    sec = conf['secondary']
    rows = [('H3 · S_1D − O', None, None, False), ('Agrupado', pp(sec['H3']), POOLED, True)]
    rows += [(SHORT[m], pp(c), FAMILY[m], False) for m, c in pm['H3_O_vs_S_1D'].items()]
    rows += [('H4 · (D − B) bloques − (D − B) controles', None, None, False), ('Interacción', pp(sec['H4']), POOLED, True)]
    rows += [(f'D − B · {SHORT[m]}', pp(c), FAMILY[m], False) for m, c in pm['D_vs_B'].items()]
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    forest(ax, rows, (-62, 12))
    ax.set_xlabel('Diferencia de exactitud (pp), IC 95 % · zona gris: equivalencia ±5 pp')
    ax.legend(handles=legend, loc='lower left', bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=9)
    fig.savefig(OUT / 'fig3_h3_h4.png', dpi=200, bbox_inches='tight', pad_inches=0.15)
    plt.close(fig)
    print(json.dumps({'status': 'written', 'output': str(OUT)}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
