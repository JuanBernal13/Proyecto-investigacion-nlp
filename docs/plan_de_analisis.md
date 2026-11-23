# Plan de análisis y preregistro

**Estado:** BORRADOR v0.1 (2026-11-23). No congelado. Ninguna generación de los modelos del estudio existe todavía; nada de este plan se ha ajustado a resultados.

Las secciones marcadas **DECISIÓN PENDIENTE** deben resolverse antes de congelar. Cada una incluye la opción recomendada y por qué.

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
| W | espacios dobles en prosa | canónicos | todos |

Variable de exposición mecanística, medida antes de generar (`data/processed/tokenization_v1`): `straddling_tokens`, tokens cuyos dígitos cruzan una frontera de miles. En los modelos de bloques, O la produce en todo entero de ≥4 dígitos con longitud no múltiplo de 3; S_R2L, N, D y S_1D la eliminan.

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
- **W frente a O**: referencia de ruido por perturbación no numérica. Advertencia conocida: W añade ~35 tokens de media, más que cualquier condición numérica, así que no es un control calibrado del número de tokens.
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

> **DECISIÓN PENDIENTE 1 — fuente de la muestra B.**
>
> - **(Recomendada) Censo de elegibles de prueba + entrenamiento.** Todos los problemas elegibles tras revisión humana de GSM8K test, MATH-500, GSM8K train y MATH train, excluidos el piloto y los casos de la auditoría de desarrollo. Cota superior ≈ 1.027; tras revisión, previsiblemente 600–900. El contraste es intra-problema, así que la posible contaminación por entrenamiento afecta a ambos brazos por igual. Aun así, la memorización podría comprimir el efecto. Se preregistra un análisis de sensibilidad solo con prueba y la interacción brazo × origen (train/test).
> - **Solo prueba.** ~89 pares por modelo: solo detecta efectos de ≥11 puntos (§7). Un resultado nulo sería casi no informativo.
>
> Coste de la recomendada: revisar intervalos numéricos en ~1.000 problemas. Para S_R2L basta revisar los enteros de ≥4 dígitos, no todo el enunciado.

H2 usa los problemas de la muestra A donde N es aplicable. Si son muy pocos (cota: 88 + 31 contando años), se amplían con los elegibles de la muestra B bajo la misma regla.

### 4.3 Exclusiones preespecificadas

- Problemas con respuesta de referencia no verificable por el evaluador (`indeterminate` en la autocomprobación de referencias).
- Problemas cuyo prompt no cabe en el contexto (no esperado: el máximo del piloto es 336 de 3.072 tokens).
- Problemas donde la revisión humana no aprueba ningún entero aplicable.

Ninguna exclusión se basa en resultados de los modelos.

## 5. Variables

**Resultado primario.** `correct` ∈ {1, 0} por (problema, condición, modelo), según el verificador (`src/evaluation/`). Codificación primaria estricta: `incorrect` e `indeterminate` = 0.

> **DECISIÓN PENDIENTE 2 — tratamiento de `indeterminate`.**
>
> - **(Recomendada) Estricta en el análisis primario.** Seguir el formato `<final>` forma parte de la tarea. Sensibilidad: excluir `indeterminate` (análisis entre pares completos).
> - **Excluir en el primario.** Más cercano a «razonamiento», pero condicionado a una variable posterior al tratamiento: si una condición rompe la extracción, excluirla sesga la comparación.
>
> En ambos casos se informa la tasa de `indeterminate` por condición y modelo. Una diferencia > 5 puntos entre brazos se señala como posible efecto de formato sobre la extracción.

**Covariables (de `tokenization_v1`):** número de enteros, dígitos, enteros de ≥4 dígitos, tokens del problema, `straddling_tokens`, dígitos fuera de enteros aprobados; dataset; nivel y materia MATH; origen train/test.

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

> **DECISIÓN PENDIENTE 3 — efecto mínimo de interés y potencia.** Recomendación: potencia 80 % para 5 puntos con p_d = 0,15 y α = 0,025, lo que exige **≥ ~600 pares por modelo** en la muestra B. Solo es alcanzable con la opción recomendada de la decisión 1.

## 8. Equivalencia

Un resultado no significativo no se interpreta como ausencia de efecto. Se declara equivalencia solo si el IC al 90 % (TOST, α = 0,05 por lado) queda dentro de ±margen.

> **DECISIÓN PENDIENTE 4 — margen de equivalencia.** Recomendación: **±5 puntos** de exactitud para H1 y para la interacción de H2. Es un juicio sustantivo que debe defender el investigador, no una consecuencia de la potencia: la pregunta es por debajo de qué diferencia un cambio de segmentación no importaría para evaluar o usar estos modelos. Un margen mayor haría la equivalencia demasiado fácil de declarar; uno menor exigiría muestras inalcanzables (§7).

## 9. Datos faltantes y fallos

- El motor nunca repite un intento (`started` o `failed` quedan registrados).
- Si los fallos no superan el 2 % por modelo y brazo: análisis entre pares completos.
- Si lo superan: además, cotas de peor y mejor caso (faltantes como 0 en el brazo favorecido y 1 en el otro, y viceversa).
- Un par con cualquier brazo faltante sale del análisis pareado de ese contraste.
- Se informan los recuentos de `context_overflow`, `reached_token_limit` y `indeterminate` por condición y modelo.

## 10. Comprobaciones previas a la congelación

Se ejecutan sobre el piloto o datos de desarrollo y no tocan las muestras A y B:

1. **Precisión numérica:** prueba de humo por modelo en `float16`. Si aparecen salidas degeneradas (NaN, repeticiones, texto vacío), cambiar ese modelo a `bfloat16` y documentarlo.
2. **Determinismo:** repetir un 5 % aleatorio (semilla 2026) de tareas O del piloto por modelo. Se informa el porcentaje de salidas idénticas. Si es < 99 %, la variación de hardware forma parte del ruido y así se informa.
3. **Código de análisis** probado con datos simulados en los que el efecto verdadero es conocido (0 y 5 puntos), comprobando la cobertura de los intervalos.

## 11. Lo que no se concluirá

- Que un tokenizador sea mejor que otro a partir de diferencias de exactitud entre modelos.
- Efectos causales de B, N, D o W sobre la «comprensión numérica»: cambian también la notación.
- Exactitud poblacional a partir de la muestra B, que está enriquecida (sin ponderar) en enteros largos.
- Generalización más allá de modelos de ~1–1,7 B parámetros, decodificación determinista, este prompt y estos datasets.
- Que S_R2L aísle la alineación de la rareza: las segmentaciones no canónicas son poco frecuentes en entrenamiento; S_1D ayuda a acotarlo, no a eliminarlo.

## 12. Congelación y desviaciones

Antes de cualquier generación de las muestras A o B:

1. Resolver las decisiones pendientes 1–4 y pasar este documento a v1.0.
2. Implementar y probar el código de análisis (§6, §10.3).
3. Poner `protocol_frozen=true` en las configuraciones y registrar el SHA-256 de este documento junto con el del código de análisis.
4. Etiquetar el commit (`protocol-v1`).
5. Opcional, decisión del investigador: depositar el plan en un registro público (p. ej. OSF) con fecha.

Toda desviación posterior se añade a la tabla, con fecha, motivo y si ocurrió antes o después de ver resultados:

| Fecha | Sección | Cambio | Motivo | ¿Antes de ver resultados? |
|---|---|---|---|---|
| — | — | — | — | — |

## Referencias

- Connor, R. J. (1987). Sample size for testing differences in proportions for the paired-sample design. *Biometrics*, 43(1), 207–211.
- Singh, A. K. y Strouse, D. J. (2024). Tokenization counts: the impact of tokenization on arithmetic in frontier LLMs. arXiv:2402.14903.
