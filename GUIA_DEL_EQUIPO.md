# Guía del equipo: el experimento y lo que falta

Estado al 2026-11-23, rama `forced-segmentation`. **Todo el código está escrito y probado (260 pruebas).** Lo que falta es trabajo humano (revisión) y de GPU (ejecuciones). Este documento explica el experimento, lista lo pendiente en orden y lo reparte entre tres personas.

---

## 1. El experimento en una página

**Pregunta.** ¿Cambia la exactitud de un LLM cuando cambia **solo** la forma en que se parten en tokens los números de un problema de matemáticas, con el texto idéntico?

**Por qué es difícil de medir.** Si se cambia el texto (`12345` → `12,345`), cambian a la vez la tokenización y la notación, y no se puede separar una de otra. Por eso el diseño tiene tres capas:

1. **Evidencia principal: segmentación forzada.** OLMo-2-1B y Llama-3.2-1B parten los números en bloques de 3 dígitos de izquierda a derecha (`12345` → `123│45`). A estos modelos se les entrega **el mismo texto** con otros tokens:

   | Brazo | Tokens de `12345` | Qué cambia |
   |---|---|---|
   | O (canónico) | `123│45` | nada (referencia) |
   | S_R2L | `12│345` | solo la alineación con los miles; mismo número de tokens |
   | S_1D | `1│2│3│4│5` | un token por dígito |

2. **Controles negativos.** Qwen2.5 y SmolLM2 ya parten cada dígito por separado, así que las comas o los espacios no pueden cambiar su segmentación. Si las comas (condición N) tienen el mismo efecto en ellos que en OLMo/Llama, el efecto es de formato y no de tokenización. Es la prueba de falsación (H2).
3. **Condiciones textuales** (O, B = `<num>12345</num>`, N = comas, D = dígitos separados, W = espacios dobles de igual tamaño que B) en los cuatro modelos.

**Hipótesis primarias** (plan §3): **H1**, S_R2L frente a O en los modelos de bloques; **H2**, el efecto de N frente a B es mayor en los modelos de bloques que en los controles.

**Datos** (plan §4):

| Muestra | Origen | Uso | Tamaño (ensayo con borradores) |
|---|---|---|---|
| A | 400 GSM8K test + 200 MATH-500 (por nivel) | O, B, N, D, W en los 4 modelos | 573 tras excluir referencias no verificables |
| B | Censo de problemas con un entero de ≥4 dígitos de longitud no múltiplo de 3 (prueba + entrenamiento) | O, B, N en los 4 modelos + S_R2L y S_1D en OLMo/Llama | 828 |
| Auditoría | 40 del piloto + 10 de entrenamiento | revisión humana de transformaciones y referencias | 50 |

Los tamaños definitivos salen de la revisión humana. Con ~830 pares en B, el análisis detecta efectos de ~4–5 puntos (plan §7; validado con simulación).

**Análisis** (plan §6): diferencias pareadas por problema, bootstrap por problema, permutación, Holm para {H1, H2}, Benjamini-Hochberg para las secundarias, equivalencia con margen ±5 puntos. Ya está implementado y validado: `results/analysis_validation_v1/`.

**Documentos de referencia:** `docs/plan_de_analisis.md` (preregistro, v1.3) y `README.md`.

---

## 2. Lo que falta, en orden

```text
  [0] Preparación común (los tres)
        │
  [1] Revisión humana ──────────────┐        [2] GPU: pesos + comprobación previa
      (R1, R2, R3 en paralelo)      │            (persona 2)
        │                           │              │
  [3] Preparar conjuntos v2 ◄───────┘        [4] Piloto en GPU + auditoría de salidas
      (persona 1)                                 (personas 2 y 3)
        │                                          │
        └──────────────► [5] Congelar protocolo ◄──┘   (persona 1)
                               │
                         [6] Ejecutar A y B + evaluar   (persona 2; persona 3 si hay otra GPU)
                               │
                         [7] Análisis e informe          (persona 3, con todos)
```

| Paso | Bloquea a | Comando principal | Responsable |
|---|---|---|---|
| 0. Preparación | todo | ver §4 | los tres |
| 1. Revisión humana (2.035 problemas) | 3 | `python scripts/review_tool.py review --reviewer RX` | R1, R2, R3 |
| 2. Comprobación en GPU de los 4 modelos | 5 | `python scripts/gpu_preflight.py --model M` | persona 2 |
| 3. Preparar conjuntos finales | 5, 6 | `python scripts/prepare_study.py --name v2` | persona 1 |
| 4. Piloto en GPU y auditoría del verificador | 5 | `python scripts/run_study.py infer/evaluate --set pilot ...` | personas 2 y 3 |
| 5. Congelar | 6 | `python scripts/freeze_protocol.py --freeze --prepared v2` | persona 1 |
| 6. Ejecutar y evaluar A y B (~20.800 generaciones) | 7 | `python scripts/run_study.py infer/evaluate --set A|B ...` | persona 2 (+3) |
| 7. Análisis e informe | — | `python scripts/run_study.py analyze --prepared v2` | persona 3 |

`python scripts/freeze_protocol.py --check --prepared v2` muestra en cualquier momento qué requisitos de la congelación faltan.

---

## 3. Reparto entre tres personas

Cada persona revisa su archivo (R1, R2 o R3) **y además** lleva una línea de trabajo. Las revisiones ya están repartidas al azar y equilibradas en `data/study/samples_v1/assignments.jsonl`.

### Persona 1: datos y protocolo (revisor R1)

| Tarea | Detalle | Entregable |
|---|---|---|
| Revisar R1 | 679 problemas, 19 de auditoría | `data/study/reviews/R1.jsonl` completo |
| Adjudicar `GSM8K-train-03515` | Está en R1. Enunciado ambiguo («both … boxes in 4 seconds»: ¿4 s por caja o por pareja?). Decidir si la referencia es correcta (`r correct`/`r ambiguous`) o rechazar el problema (`x nota`) | decisión con nota |
| Coordinar la revisión | `python scripts/review_tool.py status` cada pocos días; resolver dudas de política entre revisores (§5) | revisiones coherentes |
| Preparar los conjuntos | Cuando `review_tool.py validate --require-complete` dé `valid`: `prepare_study.py --name v2`, luego `--verify v2`, y `run_study.py tokenization --prepared v2`. Necesita los 4 tokenizadores (incluido Llama: aceptar la licencia de Meta) | `data/study/prepared/v2.json` con commit; `data/study/generated/v1/` compartido en privado |
| Congelar | Tras los pasos 2 y 4: `freeze_protocol.py --check`, luego `--freeze --prepared v2`; commit de `configs/protocol_lock.json`; `git tag protocol-v1` | protocolo congelado |
| Registro de desviaciones | Todo cambio posterior a la congelación va a la tabla de §12 del plan | plan al día |
| (Opcional) Depósito público | Subir el plan congelado a OSF, si el grupo lo decide | enlace con fecha |

### Persona 2: GPU y ejecución (revisor R2)

| Tarea | Detalle | Entregable |
|---|---|---|
| Revisar R2 | 678 problemas, 16 de auditoría | `R2.jsonl` completo |
| Preparar la máquina GPU | Entorno de §4 con `requirements.lock.txt` (Windows x64 + CUDA 12.6) o equivalente; descargar los pesos (~12 GB en total) con `--allow-download` en la primera ejecución | entorno listo |
| Comprobación previa (plan §10.1–10.2) | `gpu_preflight.py --model M` para los 4 modelos. Veredicto `switch_to_bfloat16`: poner `"cuda_dtype": "bfloat16"` en ese modelo de `configs/models.json`, añadirlo a `bf16_models` de `configs/analysis.json`, borrar su informe y repetir | `results/preflight/*.json` con commit, los 4 en `pass` |
| Piloto | Para cada modelo: `run_study.py infer --prepared v2 --set pilot --model M` y `evaluate` igual (674 generaciones en total) | bases del piloto, compartidas en privado |
| Ejecución del estudio | Tras congelar: `infer` y `evaluate` con `--set A` y `--set B` para cada modelo; `run_study.py status --prepared v2` para el progreso | 8 bases de inferencia y 8 de evaluación |
| Copias de seguridad | `experiments/` y `results/study/` están fuera de git (contienen salidas sobre problemas de prueba): copiarlos a almacenamiento privado del grupo al terminar cada modelo | copias |

### Persona 3: análisis y calidad (revisor R3)

| Tarea | Detalle | Entregable |
|---|---|---|
| Revisar R3 | 678 problemas, 15 de auditoría | `R3.jsonl` completo |
| Auditar el piloto con la persona 2 | Con las salidas reales: tasa de `indeterminate` por condición, cortes por `max_new_tokens`, ¿el verificador acierta? Revisar a mano ~50 casos `indeterminate` o dudosos. Si hay que cambiar el prompt, el verificador o los límites, **hacerlo antes de congelar** y registrarlo en el plan | informe breve del piloto |
| Libro de códigos de tipos de error | Antes de ver resultados confirmatorios: categorías (p. ej., error de acarreo, error en frontera de bloque, error de extracción, razonamiento), guía de anotación y protocolo de acuerdo entre anotadores (kappa de Cohen, ≥2 anotadores sobre una submuestra). Es análisis exploratorio (plan §3) | `docs/tipos_de_error.md` |
| (Opcional) Contaminación de OLMo-2 | OLMo publica sus datos de entrenamiento: comprobar si contienen los problemas de la muestra B | nota exploratoria |
| Análisis | Con todo evaluado: `run_study.py analyze --prepared v2` → `results/analysis_v2/results.json`. Interpretar según el plan (§6–§11, incluida la lista de lo que no se concluirá) | tablas, figuras e informe |
| Ejecución (si hay segunda GPU) | Tomar 1–2 modelos completos de la persona 2 (ver §6) | bases de esos modelos |

**Carga estimada de revisión:** la mayoría de los problemas viene bien prerrellenada y se acepta con Enter. Con 20–40 s por problema son **4–8 horas por persona**, más tiempo en los de auditoría y en MATH con mucho LaTeX.

---

## 4. Preparación común (los tres)

```bash
git fetch && git checkout forced-segmentation
python3.11 -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.lock.txt                          # en otra plataforma: requirements.txt + torch adecuado
python scripts/fetch_sources.py                               # descarga GSM8K test y MATH-500 a fuentes_test/ (verifica SHA-256)
python scripts/select_samples.py --verify-dir data/study/samples_v1
python -m pytest tests -q
```

- **Tokenizadores** (para preparar conjuntos y para las pruebas completas): `hf download <modelo> tokenizer.json tokenizer_config.json special_tokens_map.json config.json --revision <revisión de configs/models.json>`. Llama-3.2 exige aceptar la licencia en https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct y `hf auth login` **en una terminal interactiva normal**. Lo necesitan la persona 1 (preparación) y quien ejecute Llama.
- Sin las fuentes de prueba o sin los tokenizadores, algunas pruebas se omiten; no es un error.

---

## 5. Cómo revisar

```bash
python scripts/review_tool.py review --reviewer R1      # R2 / R3 según corresponda
```

Cada problema se muestra con sus números marcados `[N:dígitos]` y la propuesta del borrador (APROBAR o proteger con motivo). La herramienta guarda tras cada problema; se puede salir (`q`) y seguir otro día.

| Comando | Efecto |
|---|---|
| Enter | aceptar tal como está |
| `y N` | aprobar el número N |
| `p N motivo` | proteger el número N (`date`, `decimal`, `fraction`, `mixed_fraction`, `existing_thousands_separator`, `compound_latex`, `exponent`, `numeric_list`, `table`, `digit_identity_or_rule`, `sign_or_operator`) |
| `i ambiguous` / `i none` | marcar el enunciado como ambiguo o correcto (ambiguo exige nota) |
| `x nota` | rechazar el problema (sale del estudio) |
| `r correct` / `r incorrect` / `r ambiguous` | solo en auditoría: ¿la respuesta de referencia es correcta? |
| `n nota`, `s`, `q`, `?` | nota, saltar, salir, ayuda |

**Política** (`configs/study_review_policy.json`): aprobar **solo** enteros que sean una cantidad entera del enunciado (`$4000`, `12 apples`, `2000 dollars`). Proteger años y fechas, decimales, fracciones, separadores de miles ya existentes, exponentes, listas, códigos o identificadores, números pegados a un signo (`x - 5`) y cualquier número dentro de LaTeX compuesto (en MATH solo puede aprobarse un `$7$` aislado). **Ante la duda, proteger.** El borrador acierta en casos típicos, pero tiende a proteger de más en MATH; un año que en realidad es una cantidad (`in 2000 boxes`) debe aprobarse a mano.

**Git:** cada persona solo hace commit de su archivo (`data/study/reviews/RX.jsonl`); así no hay conflictos. Los archivos no contienen el texto de los enunciados.

---

## 6. Cómputo

- **Total: 20.912 generaciones** (A: 1.900 por modelo; B: 2.496 por modelo de control y 4.160 por modelo de bloques; conjuntos `v2`) **+ 674 del piloto**. Ver `python scripts/run_study.py plan --prepared v2` cuando exista v1.
- **Tiempo:** `gpu_preflight.py` informa los segundos por tarea de cada modelo. Total ≈ Σ (generaciones del modelo × segundos por tarea). A 5 s por tarea serían ~29 horas de GPU; con `max_new_tokens=1024` y atención `eager`, la cifra real puede ser mayor.
- **Un modelo, una máquina.** La reanudación comprueba que el hardware no cambió; no se reparte un mismo modelo entre GPUs distintas. Con dos o tres GPUs, repartir por modelo: OLMo-2 (6.039), Llama-3.2 (6.039), Qwen2.5 + SmolLM2 (8.766).
- Las ejecuciones se pueden interrumpir (`Ctrl+C`) y reanudar con el mismo comando: lo ya generado no se repite.

---

## 7. Reglas que no hay que romper

1. **No publicar datos de prueba.** El repositorio es público. `fuentes_test/`, `data/study/generated/`, `experiments/` y `results/study/` están en `.gitignore`; se comparten por almacenamiento privado del grupo.
2. **No sobrescribir.** Ningún script sobrescribe resultados; para repetir algo se usa un nombre nuevo (`v2`, …).
3. **No editar archivos bloqueados por hash.** `conditions_v1` fija `src/transformations/core.py`, `configs/environment.json`, `configs/transformations.json`, `scripts/diagnose.py`, `scripts/validate_pilot_review.py` y `scripts/prepare_pilot_conditions.py`. Tras congelar, **todo** el código, las configuraciones y las revisiones quedan fijados; cualquier cambio invalida el bloqueo y es una desviación que se registra en el plan.
4. **No mirar resultados confirmatorios antes de congelar.** Las ejecuciones con `--allow-unfrozen` son solo ensayos y el análisis las marca como no confirmatorias.
5. **El piloto no entra en el análisis confirmatorio.** Sirve para ingeniería.

---

## 8. Riesgos conocidos

- **MATH aporta poco a H1/H2.** Tras la revisión con borradores, solo ~8 problemas de MATH-500 son elegibles para S_R2L; B depende sobre todo de entrenamiento. El plan lo cubre con el análisis solo con prueba y la interacción brazo × origen (§6.5).
- **27 problemas de MATH-500 tienen referencias que el verificador no interpreta**; se excluyen (plan §4.3). Si la auditoría del piloto muestra muchos `indeterminate` en MATH, valorar mejoras del verificador **antes** de congelar.
- **W en SmolLM2** añade de media 1,25 tokens menos que B (fusiona algunos espacios dobles); en los demás modelos, ±1.
- **Llama-3.2 es de acceso restringido**; si Meta revoca el acceso, la persona 1 no puede preparar ni verificar conjuntos.
- **La revisión con IA del piloto** se audita ahora por personas; si la auditoría cambia decisiones del piloto, el piloto sigue sirviendo solo para ingeniería.

---

## 9. Cuándo está terminado

- [ ] `review_tool.py validate --require-complete` → `valid`
- [ ] `data/study/prepared/v2.json` con commit y `prepare_study.py --verify v2` → `verified`
- [ ] `results/preflight/*.json`: los 4 modelos en `pass`
- [ ] Piloto ejecutado, evaluado y auditado; ajustes (si los hubo) registrados en el plan
- [ ] `freeze_protocol.py --check --prepared v2` → `ready_to_freeze: true`; congelado, commit y etiqueta `protocol-v1`
- [ ] `run_study.py status --prepared v2`: A y B completos y evaluados en los 4 modelos
- [ ] `run_study.py analyze --prepared v2` → `results/analysis_v2/` con `"confirmatory": true`
- [ ] Informe con tablas, figuras, tipos de error y las limitaciones de §11 del plan
