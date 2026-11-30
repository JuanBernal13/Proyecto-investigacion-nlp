# Plan de análisis y preregistro

**Estado:** v1.4 (2026-11-30). Decisiones de diseño resueltas y código de análisis validado; **todavía no congelado**: faltan los pasos 3–4 de §12 (hashes y etiqueta). No existe ninguna generación de las muestras A y B; solo las del preflight y del piloto (§10), que no entran en ningún análisis confirmatorio. Nada de este plan se ha ajustado a resultados.

| Versión | Fecha | Cambio |
|---|---|---|
| v0.1 | 2026-11-23 | Borrador con cuatro decisiones abiertas. |
| v1.0 | 2026-11-23 | Decisiones 1–4 resueltas con las opciones recomendadas; añadidas la regla de tamaño alcanzado (§7) y los análisis de sensibilidad (§6.5). |
| v1.0 (sin cambio de diseño) | 2026-11-23 | Código de análisis implementado y validado con simulación (§10.3, §13). |
| v1.1 | 2026-11-23 | W emparejada en tokens con B (`conditions_v2`); antes de cualquier generación. |
| v1.2 | 2026-11-23 | Implementación de las muestras (§4.2-4.4): marco sin figuras [asy], exclusión por contaminación, definición de la auditoría de desarrollo, conjunto B con O/B/N, regla de variantes repetidas (§6.6), comprobaciones en GPU y piloto previos (§10), congelación por archivo de bloqueo (§12). Antes de cualquier generación. |
| v1.3 | 2026-11-29 | Precisión `bfloat16` en los cuatro modelos (§10.1) tras el preflight en float16: Qwen2.5 y OLMo-2 dieron salidas degeneradas. La sensibilidad 5 (§6.5) deja de ser aplicable. Detector de salidas degeneradas corregido (un solo carácter repetido). Ejecución en RunPod: RTX 3090 (Community Cloud), Linux, PyTorch 2.6.0+cu126 desde `requirements.txt`. Conjunto preparado `v2` y `tokenization_v4` (mismo contenido; cambian solo los hashes de `configs/models.json`). Antes de cualquier generación de A o B y antes del piloto. |
| v1.4 | 2026-11-30 | Tras el piloto (§10): extracción de GSM8K más tolerante con el formato (última etiqueta `<final>` completa; sin etiqueta, último número del texto si la respuesta no se cortó por el límite de tokens) y `$` inicial o punto final admitidos (§5). Nueva sensibilidad 6 con las reglas estrictas de v1.3 (§6.5). SmolLM2 responde sin razonamiento: se acepta como comportamiento del modelo y se anota (§10, §11). Veredicto del preflight en `bfloat16`: solo bloquean los fallos numéricos; los bucles de razonamiento se informan (§10.1). Antes de cualquier generación de A o B. |

Las decisiones se tomaron antes de existir ninguna generación de los modelos del estudio.

---

## 1. Propósito y alcance

Este documento fija, antes de observar resultados, qué se compara, con qué datos, con qué modelo estadístico, qué se considera evidencia a favor o en contra de cada hipótesis y qué no se concluirá. Todo análisis no descrito aquí se informará como exploratorio.

El piloto (40 problemas, `salida/`) solo valida ingeniería: sus resultados de exactitud no entran en ningún análisis confirmatorio ni se usan para elegir hipótesis, márgenes o tamaños.

## 2. Pregunta y diseño

> ¿Cambia la exactitud de un LLM cuando cambia **solo** la segmentación en tokens de los enteros de un problema, manteniendo el texto idéntico?

Diseño intra-problema y pareado. Cada problema se presenta en varias condiciones al mismo modelo con decodificación determinista (`do_sample=false`). Cuatro modelos con papeles distintos (ver README, «Papel de cada modelo en el diseño»):

| Papel | Modelos | Segmentación numérica |
|---|---|---|
| Evidencia principal | OLMo-2-0425-1B-Instruct, Llama-3.2-1B-Instruct | bloques de hasta 3 dígitos de izquierda a derecha |
| Controles negativos | Qwen2.5-1.5B-Instruct, SmolLM2-1.7B-Instruct | un token por dígito |

Condiciones (definiciones en README):

| ID | Texto | Tokens de los enteros | Modelos |
|---|---|---|---|
| O | original | canónicos | todos |
| S_R2L | idéntico a O | bloques de derecha a izquierda (alineados con los miles); mismo número de tokens que O | bloques |
| S_1D | idéntico a O | un token por dígito | bloques |
| B | `<num>…</num>` | canónicos | todos |
| N | `<num>12,345</num>` | comas | todos |
| D | `<num>1 2 3 4 5</num>` | espacios | todos |
| W | espacios dobles en prosa, tantos como tokens añade B al problema (`conditions_v2`) | canónicos | todos |

Variable de exposición mecanística, medida antes de generar (`data/processed/tokenization_v2`): `straddling_tokens`, tokens cuyos dígitos cruzan una frontera de miles. En los modelos de bloques, O la produce en todo entero de ≥4 dígitos con longitud no múltiplo de 3; S_R2L, N, D y S_1D la eliminan.

## 3. Hipótesis

Todas las pruebas son bilaterales. Se indica la dirección esperada para que un resultado en sentido contrario se informe como tal, no para usar pruebas unilaterales.

### Confirmatorias (familia primaria)

**H1 — Alineación forzada.** En los modelos de bloques, la exactitud difiere entre S_R2L y O.
*Esperado:* S_R2L > O. Antecedente: Singh y Strouse (2024, «Tokenization counts: the impact of tokenization on arithmetic in frontier LLMs») observaron mejor aritmética con segmentación de derecha a izquierda en GPT-3.5/4, pero lo indujeron con comas, que también cambian el texto. Aquí el texto y el número de tokens se mantienen constantes.

**H2 — Prueba de falsación con controles.** El efecto de N frente a B es mayor en los modelos de bloques que en los de un dígito.
*Esperado:* interacción positiva. N realinea la segmentación solo en los modelos de bloques; en los controles solo añade comas. Si el efecto de N es igual en ambos grupos (equivalencia, §8), la explicación por segmentación del efecto de N no se sostiene y se atribuye a formato.

### Secundarias

- **H3:** S_1D frente a O en los modelos de bloques (¿la segmentación de un dígito ayuda o perjudica?).
- **H4:** interacción D frente a B × familia de tokenizador (análoga a H2).
- **H5:** heterogeneidad de H1 entre OLMo-2 y Llama-3.2 (interacción brazo × modelo).
- **H6:** H1 por dataset (GSM8K, MATH).

### Descriptivas y de control

- **B frente a O** en todos los modelos: efecto de las etiquetas; comprobación de manipulación.
- **W frente a O**: referencia de ruido por perturbación no numérica **del mismo tamaño que B**. En `conditions_v2`, W añade los mismos tokens que B en cada problema (±1 en Qwen2.5, OLMo-2 y Llama-3.2; en SmolLM2, 1,25 menos de media). Se informa junto a B frente a O: si las etiquetas mueven la exactitud y W, con el mismo número de tokens, no, el efecto de B no se debe solo a la longitud. Es aplicable solo donde B lo es.
- Exactitud por modelo: solo descriptiva; nunca se interpreta como efecto del tokenizador.

### Exploratorias (sin corrección; se etiquetan como tales)

- Dentro de O, asociación entre `straddling_tokens` y error, ajustando por número de dígitos, número de enteros, tokens del problema y nivel MATH. Es observacional.
- Errores localizados en la frontera de bloques (requiere el libro de códigos de tipos de error, pendiente).
- Efecto según la posición del entero en la solución de referencia (¿se usa en una operación?).

## 4. Datos y muestra

### 4.1 Hallazgo que condiciona el tamaño

S_R2L (H1) y N (H2) solo son aplicables a enteros de ≥4 dígitos (S_R2L además exige longitud no múltiplo de 3). Su frecuencia en los conjuntos reservados para evaluación es baja. Recuento automático con `scripts/count_r2l_eligible.py`, que lee solo enunciados y nunca respuestas, sobre las revisiones fijadas en `configs/environment.json`; es una **cota superior** antes de la revisión humana:

| Fuente | Problemas | Elegibles S_R2L | Excluyendo 1800–2099 (probables años) |
|---|---:|---:|---:|
| GSM8K test | 1.319 | 87 | **72** |
| MATH-500 | 500 | 30 | **17** |
| GSM8K train | 7.473 | 459 | 384 |
| MATH train (PRM800K) | 12.000 | 920 | 554 |

MATH-500 se descargó del almacenamiento LFS de `openai/prm800k` en la revisión fijada; su SHA-256 coincide con el puntero LFS (`35dc4108…`). Los conjuntos de prueba no se guardan en el repositorio.

Con solo los conjuntos de prueba, H1 tendría como máximo ~89 pares por modelo, independientemente del objetivo de 600 problemas.

### 4.2 Muestras propuestas

**Muestra A — condiciones textuales (O, B, N, D, W).** La prevista: 400 GSM8K test + 200 MATH-500, muestreo aleatorio estratificado por dataset (y por nivel en MATH), semilla 2026, con probabilidades de inclusión registradas. Excluye problemas solapados con el piloto o la auditoría humana de desarrollo.

**Muestra B — brazos forzados (O, S_R2L, S_1D) para H1.**

> **DECISIÓN 1 (2026-11-23): censo de elegibles de prueba + entrenamiento.**
>
> La muestra B incluye todos los problemas elegibles para S_R2L, tras revisión humana, de GSM8K test, MATH-500, GSM8K train y MATH train, excluidos el piloto y los casos de la auditoría de desarrollo. No se muestrea: es un censo, así que no hay probabilidades de inclusión que registrar.
>
> - Cota superior ≈ 1.027 problemas; tras revisión, previsiblemente 600–900.
> - La revisión humana se limita a los enteros de ≥4 dígitos de cada enunciado: confirmar que son cantidades enteras y no fechas, identificadores, códigos ni partes de otra notación.
> - Se registra el origen (train/test) de cada problema.
>
> Justificación: el contraste es intra-problema, así que una posible contaminación por entrenamiento afecta a ambos brazos por igual. La memorización podría comprimir el efecto; por eso §6.5 preregistra un análisis solo con prueba y la interacción brazo × origen.
>
> Alternativa descartada: solo prueba, con ~89 pares por modelo, que solo detectaría efectos de ≥11 puntos (§7). Un nulo sería casi no informativo.

H2 usa los problemas de la muestra A donde N es aplicable. Si son muy pocos (cota: 88 + 31 contando años), se amplían con los elegibles de la muestra B bajo la misma regla.

### 4.2 bis Implementación de las muestras (v1.2)

`scripts/select_samples.py` → `data/study/samples_v1/` (solo identificadores y hashes; el repositorio es público):

- **Marco.** Se excluyen los problemas MATH con figuras `[asy]` (42 de MATH-500, 1.084 de MATH train): los modelos solo reciben texto. El piloto ya aplicaba esta regla.
- **Contaminación entre particiones.** Se excluye todo problema de entrenamiento cuyo texto normalizado coincide con otro (2 duplicados exactos dentro de MATH train) o que comparte una secuencia de 13 palabras con un problema de prueba del mismo dataset (264). Ningún problema del piloto solapa con los conjuntos de prueba.
- **Muestra A.** 400 GSM8K test (aleatorio simple, probabilidad 400/1.319) y 200 MATH-500 estratificados por nivel con asignación proporcional (18, 36, 43, 51 y 52 de los niveles 1 a 5).
- **Muestra B.** Candidatos: problemas de las cuatro fuentes con un entero aislado de ≥4 dígitos y longitud no múltiplo de 3 (1.427). La revisión humana decide la elegibilidad final. **El conjunto B ejecuta O, B y N en los cuatro modelos y los brazos forzados en los de bloques**: B y N amplían H2, porque en la muestra A N solo es aplicable en ~28 problemas.
- **Auditoría de desarrollo (50).** Los 40 problemas del piloto, cuya revisión hecha con IA se audita ahora por personas, más 10 problemas de entrenamiento al azar sin candidatos S_R2L. Se excluyen de B. En ellos la revisión incluye comprobar la respuesta de referencia.
- **Revisión humana.** 2.035 problemas (A ∪ B ∪ auditoría) repartidos al azar entre tres revisores (679, 678, 678), con borradores generados por reglas explícitas (`src/study/drafting.py`) que la persona confirma o corrige.

Tamaños provisionales de un ensayo con los borradores sin revisar (no confirmatorio): A = 573 problemas (27 de MATH excluidos por referencia no verificable) y B = 828. Los tamaños finales los fija la revisión humana y se registran en `data/study/prepared/<nombre>.json`; se aplica la regla de tamaño alcanzado de §7.

### 4.3 Exclusiones preespecificadas

- Problemas con respuesta de referencia no verificable por el evaluador (`indeterminate` en la autocomprobación de referencias).
- Problemas cuyo prompt no cabe en el contexto (no esperado: el máximo del piloto es 336 de 3.072 tokens).
- Problemas donde la revisión humana no aprueba ningún entero aplicable.

Ninguna exclusión se basa en resultados de los modelos.

## 5. Variables

**Resultado primario.** `correct` ∈ {1, 0} por (problema, condición, modelo), según el verificador (`src/evaluation/`). Codificación primaria estricta: `incorrect` e `indeterminate` = 0.

> **DECISIÓN 2 (2026-11-23): codificación estricta en el análisis primario.**
>
> `indeterminate` cuenta como 0. Seguir el formato `<final>` forma parte de la tarea, y excluir respuestas según una variable posterior al tratamiento sesgaría la comparación si una condición afecta a la extracción.
>
> - Sensibilidad (§6.5): excluir `indeterminate`, analizando solo pares completos.
> - Se informa la tasa de `indeterminate` por condición y modelo. Una diferencia > 5 puntos entre brazos se señala como posible efecto de formato sobre la extracción.

> **v1.4 (2026-11-30): extracción tolerante en GSM8K, decidida con el piloto y antes de cualquier generación de A o B.**
>
> En el piloto, entre el 57 % y el 76 % de las respuestas de Qwen2.5, OLMo-2 y Llama-3.2 quedaban `indeterminate`, casi siempre por no escribir `<final>` o escribirlo varias veces, y la tasa variaba entre condiciones. Con la regla estricta, el resultado mediría sobre todo la obediencia al formato. Reglas de GSM8K desde v1.4:
>
> 1. Una sola etiqueta `<final>…</final>` completa: su contenido (como antes).
> 2. Varias etiquetas: la última completa (`last_final_tag`; la misma regla que MATH).
> 3. Ninguna: la línea final «Final answer: …» (como antes) o, si no existe, el último número del texto (`last_number_fallback`), **solo si la respuesta terminó sola**. Una respuesta cortada por `max_new_tokens` queda `indeterminate` (`truncated_without_final`): su último número sería casual (p. ej. un bucle).
> 4. Se admite un `$` inicial y un punto final alrededor del número (`$60,000.`); el resto sigue igual (sin unidades ni porcentajes).
> 5. Si el contenido de la etiqueta no es un número limpio (`13,000 steps`, `8000 + 6000 = 14000`, `\boxed{45} dollars`), se toma su último número (`tag_last_number`).
> 6. Antes de extraer, `<num>…</num>` copiado del enunciado se lee como lo define el prompt: un entero cuyos espacios son formato (`<num>12 0 0 0</num>` = 12000). Sin esto, el respaldo leería «0» y penalizaría solo la condición D.
>
> Límite conocido: si el modelo escribe un número con dígitos separados **sin** etiquetas (`1 2 0 0 0`), el respaldo toma el último dígito. Afecta sobre todo a D; la tasa de respaldos por condición y la sensibilidad 6 lo hacen visible.
>
> `indeterminate` sigue contando como 0. Cada evaluación guarda la regla usada (`extraction`), se informa la tasa de respaldos tolerantes por condición y modelo, y la sensibilidad 6 repite H1 y H2 con las reglas de v1.3.

**Covariables (de `tokenization_v2`):** número de enteros, dígitos, enteros de ≥4 dígitos, tokens del problema, `straddling_tokens`, dígitos fuera de enteros aprobados; dataset; nivel y materia MATH; origen train/test.

## 6. Análisis estadístico

Software: Python 3.11 con `statsmodels`, `scipy` y `numpy` fijados en `requirements.lock.txt`. Semilla 2026 para remuestreos. El código de análisis se escribe y se prueba con datos simulados **antes** de las generaciones y se congela con este plan.

### 6.1 H1 (primaria)

- **Estimando:** diferencia de exactitud S_R2L − O, promediada sobre problemas elegibles y sobre los dos modelos de bloques (peso igual).
- **Estimación e intervalo:** diferencia de proporciones pareada; IC 95 % por bootstrap de conglomerados (remuestreo de problemas, incluyendo ambos modelos del problema; 10.000 réplicas, percentil).
- **Prueba:** permutación pareada. Intercambio aleatorio de las etiquetas de brazo dentro de cada problema, aplicado a la vez en ambos modelos; 10.000 permutaciones.
- **Escala relativa:** razón de odds por regresión logística condicional con estratos problema × modelo (`statsmodels` `ConditionalLogit`).
- **Por modelo (replicación):** McNemar exacto y diferencia de proporciones con IC.

### 6.2 H2 (primaria)

- **Estimando:** (N − B en modelos de bloques) − (N − B en controles), diferencia de diferencias de exactitud sobre problemas donde N es aplicable, peso igual por modelo dentro de cada familia.
- **Intervalo y prueba:** bootstrap de conglomerados por problema (10.000). El valor p bootstrap es el doble de la menor cola.
- **Escala relativa:** logística condicional con estratos problema × modelo, término N y N × familia (el efecto principal de familia queda absorbido por los estratos).
- **Lectura preespecificada:**
  - interacción > 0 y significativa → apoyo a segmentación;
  - interacción equivalente a 0 (§8) con efecto de N ≠ 0 en ambas familias → efecto de formato;
  - cualquier otro caso → no concluyente.

### 6.3 Secundarias

H3 y H4, como H1 y H2. H5: término brazo × modelo en la logística condicional. H6: H1 estratificada por dataset.

### 6.4 Multiplicidad

- **Primaria {H1, H2}:** Holm, α familiar = 0,05.
- **Secundarias {H3–H6}:** Benjamini-Hochberg, FDR = 0,05.
- **Descriptivas y exploratorias:** intervalos sin corrección, etiquetados como tales.

### 6.5 Análisis de sensibilidad (preregistrados, sin corrección de multiplicidad)

Se informan junto al análisis primario. No sustituyen su conclusión; una discrepancia se discute explícitamente.

1. H1 y H2 excluyendo `indeterminate` (pares completos).
2. H1 solo con problemas de prueba (GSM8K test y MATH-500).
3. H1 con el término brazo × origen (train/test). Una interacción indicaría que la memorización modula el efecto.
4. Cotas de peor y mejor caso si los fallos superan el 2 % (§9).
5. H1 y H2 sin los modelos que hayan cambiado a `bfloat16` (§10.1), si alguno lo hizo. **v1.3: no aplicable.** Los cuatro modelos usan `bfloat16`, así que no quedan modelos de ambas familias; la precisión ya no difiere entre familias y no puede confundir H2.
6. **(v1.4)** H1 y H2 con las reglas de extracción estrictas de v1.3: las respuestas extraídas con `last_final_tag`, `last_number_fallback` o `tag_last_number` cuentan como 0. Si la conclusión cambia, el efecto depende de cómo se evalúa el formato y así se informa.

### 6.6 Variantes repetidas (v1.2)

Los problemas que están en A y en B generan O, B y N en ambos conjuntos. En el análisis se conserva la copia del conjunto A (determinista: A se lista antes que B). El porcentaje de copias con la misma clasificación se informa como determinismo entre ejecuciones (`quality.duplicate_generations`).

## 7. Potencia

`scripts/power_paired.py` (aproximación de Connor, 1987, para pares binarios) calcula el efecto mínimo detectable con potencia 80 %, bilateral, en puntos porcentuales de exactitud por modelo. `p_d` es la proporción de pares discordantes (un brazo acierta y el otro no). Es desconocida: el piloto no la estima con precisión y no se usará para ello; 0,10–0,20 es un rango plausible para perturbaciones de formato.

| Pares por modelo | p_d | α = 0,05 | α = 0,025 (Holm, peor caso) |
|---:|---:|---:|---:|
| 89 | 0,10 | 9,3 | — |
| 89 | 0,15 | 11,3 | 12,5 |
| 89 | 0,20 | 13,1 | 14,4 |
| 300 | 0,15 | 6,2 | 6,9 |
| 600 | 0,10 | 3,6 | 4,0 |
| 600 | 0,15 | 4,4 | 4,9 |
| 900 | 0,15 | 3,6 | 4,0 |

«—»: ningún efecto menor que p_d es detectable.

Agrupar los dos modelos de bloques reduce el MDE, pero menos de lo que sugiere duplicar n, porque comparten problemas. El bootstrap por conglomerados lo tiene en cuenta.

> **DECISIÓN 3 (2026-11-23): objetivo de 5 puntos con potencia 80 %, p_d = 0,15 y α = 0,025.**
>
> Exige **≥ ~600 pares por modelo** en la muestra B, alcanzable con la decisión 1.
>
> **Regla de tamaño alcanzado.** La muestra B es el censo completo tras la revisión, sea cual sea su tamaño. Si queda por debajo de 600 pares por modelo:
>
> - no se añaden problemas de otras fuentes ni se relajan los criterios de elegibilidad;
> - se informa el MDE alcanzado con `scripts/power_paired.py`, calculado con el n real y p_d = 0,15, antes de ver resultados;
> - un resultado nulo se interpreta solo mediante el análisis de equivalencia (§8).
>
> La revisión y la congelación del censo terminan antes de cualquier generación de la muestra B.

## 8. Equivalencia

Un resultado no significativo no se interpreta como ausencia de efecto. Se declara equivalencia solo si el IC al 90 % (TOST, α = 0,05 por lado) queda dentro de ±margen.

> **DECISIÓN 4 (2026-11-23): margen de ±5 puntos de exactitud** para H1 (por modelo y agrupado) y para la interacción de H2.
>
> Es un juicio sustantivo, no una consecuencia de la potencia: por debajo de 5 puntos, un cambio de segmentación no se considera relevante para evaluar o usar estos modelos. Un margen mayor haría la equivalencia demasiado fácil de declarar; uno menor exigiría muestras inalcanzables (§7). El investigador debe poder defender este juicio ante el comité.

## 9. Datos faltantes y fallos

- El motor nunca repite un intento (`started` o `failed` quedan registrados).
- Si los fallos no superan el 2 % por modelo y brazo: análisis entre pares completos.
- Si lo superan: además, cotas de peor y mejor caso (faltantes como 0 en el brazo favorecido y 1 en el otro, y viceversa).
- Un par con cualquier brazo faltante sale del análisis pareado de ese contraste.
- Se informan los recuentos de `context_overflow`, `reached_token_limit` y `indeterminate` por condición y modelo.

## 10. Comprobaciones previas a la congelación

Se ejecutan sobre el piloto o datos de desarrollo y no tocan las muestras A y B:

Implementación (v1.2): `scripts/gpu_preflight.py`, por modelo y en la GPU del estudio. Genera dos veces cada una de 8 tareas O del piloto y 2 S_R2L, y comprueba determinismo, salidas degeneradas, formato `<final>`, velocidad y memoria. Antes de congelar se ejecuta además el **piloto completo** (cuatro modelos, `run_study.py --set pilot`) para auditar el verificador con salidas reales (tasas de `indeterminate`, cortes por límite de tokens). El piloto no entra en ningún análisis confirmatorio; si obliga a cambiar el prompt, el verificador o los límites, el cambio se hace antes de congelar y se registra en este documento.

1. **Precisión numérica:** prueba de humo por modelo en `float16`. Si aparecen salidas degeneradas (NaN, repeticiones, texto vacío), cambiar ese modelo a `bfloat16` y documentarlo.
   **Resultado (2026-11-29, RTX 3090, v1.3).** En `float16`, Qwen2.5 produjo solo `!` hasta el límite de 1.024 tokens en las 8 tareas (id 0 tras NaN; 0 % de `<final>`) y OLMo-2 dio salidas degeneradas (veredicto `switch_to_bfloat16`, 50 % de `<final>`); SmolLM2 pasó; Llama-3.2 no llegó a ejecutarse. El detector original no vio el caso de Qwen2.5 (la cadena de `!` no tiene espacios y cuenta como una sola palabra); se añadió la detección por carácter dominante. Se cambian **los cuatro** modelos a `bfloat16`, no solo los que fallaron: los cuatro se publican en `bfloat16` (`torch_dtype` de cada `config.json`) y, con precisión mixta, la precisión diferiría entre bloques y controles, que es justo la comparación de H2. Los informes en `float16` se conservan en `results/preflight_fp16/`.
   **Regla del veredicto en `bfloat16` (v1.4).** El preflight busca fallos numéricos de precisión. En `bfloat16` (mismo rango que `float32`, sin el desbordamiento de `float16`) solo bloquean la congelación la salida vacía o dominada por un carácter; los bucles de razonamiento (texto coherente que repite un paso hasta el límite de tokens) son conducta del modelo y se informan (`repetition_loops`) sin bloquear. Motivo: OLMo-2 dio `investigate` por un único bucle en 1 de 10 tareas; la decodificación es determinista, así que repetir o cambiar las tareas no era una opción honesta. En el estudio esos bucles cuentan como 0 (`truncated_without_final`, §5) y se informan como `reached_token_limit` (§9).
   **Piloto (2026-11-30, RTX 3090, `bfloat16`, 674 respuestas; no entra en ningún análisis confirmatorio).**

   | Modelo | Respuestas | Correctas (reglas v1.3) | Indeterminadas (v1.3) | Correctas (v1.4) | Indeterminadas (v1.4) | Extracción tolerante (v1.4) |
   |---|---:|---:|---:|---:|---:|---:|
   | Qwen2.5-1.5B | 147 | 10 % | 76 % | 28 % | 5 % | 65 % |
   | SmolLM2-1.7B | 147 | 3 % | 26 % | 6 % | 1 % | 12 % |
   | OLMo-2-1B | 190 | 18 % | 62 % | 49 % | 7 % | 52 % |
   | Llama-3.2-1B | 190 | 12 % | 57 % | 33 % | 2 % | 54 % |

   Una muestra de respuestas extraídas con el último número y clasificadas `incorrect` confirma que ese número es la respuesta final que el propio modelo enuncia. **SmolLM2** responde casi siempre solo con `<final> N </final>` (22 tokens de media) aunque el prompt pide el razonamiento; se acepta como comportamiento del modelo, sin cambiar el prompt (v1.4), y se anota como límite de H2 (§11). OLMo-2 entra en bucles de razonamiento en 10 de 190 respuestas (llegan al límite de tokens); con v1.4 quedan `indeterminate` (`truncated_without_final`).

2. **Determinismo:** repetir un 5 % aleatorio (semilla 2026) de tareas O del piloto por modelo. Se informa el porcentaje de salidas idénticas. Si es < 99 %, la variación de hardware forma parte del ruido y así se informa.
3. **Código de análisis** probado con datos simulados en los que el efecto verdadero es conocido (0 y 5 puntos), comprobando la cobertura de los intervalos. **Hecho (2026-11-23)**: `results/analysis_validation_v1/validation.json`, 1.000 repeticiones por escenario, 600 problemas, 2.000 réplicas de bootstrap y de permutación (el análisis real usa 10.000). Criterio: cobertura dentro de 0,95 ± 0,017 y, sin efecto, tasa de rechazo dentro de 0,05 ± 0,017.

   | Escenario | Efecto verdadero | Cobertura IC 95 % | Rechazo a α = 0,05 | Sesgo |
   |---|---:|---:|---:|---:|
   | H1 sin efecto | 0 | 0,958 | 0,041 | −0,0002 |
   | H1 | 0,05 | 0,948 | 0,985 | −0,0004 |
   | H2 sin interacción (efecto de formato común de 3 puntos) | 0 | 0,947 | 0,052 | −0,0001 |
   | H2 | 0,05 | 0,947 | 0,872 | −0,0003 |

   La potencia simulada de H1 (0,985) supera la del cálculo por modelo de §7 porque agrupa los dos modelos de bloques. Depende de los supuestos del simulador (p_d ≈ 0,16, correlación entre modelos a través de la dificultad del problema) y no modifica la decisión 3.

## 11. Lo que no se concluirá

- Que un tokenizador sea mejor que otro a partir de diferencias de exactitud entre modelos.
- Efectos causales de B, N, D o W sobre la «comprensión numérica»: cambian también la notación.
- Exactitud poblacional a partir de la muestra B, que está enriquecida (sin ponderar) en enteros largos.
- Generalización más allá de modelos de ~1–1,7 B parámetros, decodificación determinista, este prompt y estos datasets.
- Que S_R2L aísle la alineación de la rareza: las segmentaciones no canónicas son poco frecuentes en entrenamiento; S_1D ayuda a acotarlo, no a eliminarlo.
- (v1.4) Que la ausencia de efecto en SmolLM2 pruebe ausencia de efecto en los controles: responde sin razonamiento y acierta un 3 % en el piloto, cerca del suelo. En H2, una diferencia nula en SmolLM2 puede deberse a ese suelo; se informa por modelo y la interpretación de H2 se apoya sobre todo en Qwen2.5.

## 12. Congelación y desviaciones

Antes de cualquier generación de las muestras A o B:

1. ~~Resolver las decisiones pendientes 1–4 y pasar este documento a v1.0.~~ Hecho el 2026-11-23.
2. ~~Implementar y probar el código de análisis (§6, §10.3).~~ Hecho el 2026-11-23 (§13).
3. Congelar con `scripts/freeze_protocol.py --freeze --prepared <nombre>`. Exige revisiones completas, el conjunto preparado sin borradores, las comprobaciones de GPU de los cuatro modelos y la validación del análisis. Escribe `configs/protocol_lock.json` con el SHA-256 de este documento, las configuraciones, todo el código, las muestras, las revisiones, el conjunto preparado y los informes. Los indicadores `protocol_frozen` de las configuraciones del piloto no se cambian: los scripts del piloto, fijados por hash, exigen que sigan en `false`. Los conjuntos del estudio no se ejecutan sin bloqueo válido (salvo ensayos con `--allow-unfrozen`, que el análisis marca como no confirmatorios).
4. Hacer commit del archivo de bloqueo y etiquetarlo (`git tag protocol-v1`).
5. Opcional, decisión del investigador: depositar el plan en un registro público (p. ej. OSF) con fecha.

Toda desviación posterior se añade a la tabla, con fecha, motivo y si ocurrió antes o después de ver resultados:

| Fecha | Sección | Cambio | Motivo | ¿Antes de ver resultados? |
|---|---|---|---|---|
| — | — | — | — | — |

## 13. Implementación

| Sección del plan | Código |
|---|---|
| §5 codificación del resultado | `src/analysis/data.py`: `y_strict` (indeterminate = 0) e `y_excl` (indeterminate = NaN); los fallos de generación son NaN en ambas |
| §6.1–6.3 contrastes | `src/analysis/stats.py`: diferencias pareadas por problema, bootstrap por conglomerados, permutación de signos, McNemar exacto, logística condicional |
| §6.1–6.5, §9 | `src/analysis/plan.py` |
| §7 potencia y MDE alcanzado | `src/analysis/power.py` y `scripts/power_paired.py` |
| §10.3 validación | `src/analysis/simulate.py` y `scripts/validate_analysis.py` |
| Parámetros | `configs/analysis.json` (semilla, réplicas, α, margen, umbrales, `bf16_models`) |
| Ejecución | `scripts/analyze_results.py --input INFERENCIA EVALUACIÓN ... --output-dir NUEVO` |
| Muestras, contaminación, reparto de revisión | `src/study/sampling.py`, `scripts/select_samples.py` |
| Borradores y revisión humana | `src/study/drafting.py`, `src/study/reviews.py`, `scripts/review_tool.py` |
| Conjuntos A y B | `src/study/prepare.py`, `scripts/prepare_study.py` |
| §10.1-10.2 comprobaciones en GPU | `scripts/gpu_preflight.py` |
| §12 congelación | `src/study/protocol.py`, `scripts/freeze_protocol.py` |
| Ejecución por modelo y conjunto | `scripts/run_study.py` |

Convenciones fijadas por el código:

- Los contrastes pesan igual cada modelo.
- Los intervalos son percentiles del bootstrap.
- El valor p del bootstrap es el doble de la menor cola respecto de 0.
- La permutación invierte el signo de todas las diferencias de un problema a la vez.
- Mientras `protocol_frozen=false`, `analyze_results.py` marca la salida como no confirmatoria.

## Referencias

- Connor, R. J. (1987). Sample size for testing differences in proportions for the paired-sample design. *Biometrics*, 43(1), 207–211.
- Singh, A. K. y Strouse, D. J. (2024). Tokenization counts: the impact of tokenization on arithmetic in frontier LLMs. arXiv:2402.14903.
