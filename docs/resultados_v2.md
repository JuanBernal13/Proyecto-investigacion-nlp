# Resultados del estudio v2

**Estado:** análisis confirmatorio ejecutado el 2026-11-30 con el código congelado (`protocol-v1`, commit `0ac58d2`) sobre el conjunto preparado `v2`. Salida: `results/analysis_v2/` (`"confirmatory": true`). Este documento interpreta esa salida según `docs/plan_de_analisis.md` v1.4 (§6–§11).

Las secciones marcadas **exploratorio** no estaban preespecificadas, o el plan las declara exploratorias. No llevan corrección de multiplicidad y no cambian ninguna conclusión confirmatoria. Su código está en `exploratory/` y su salida en `results/exploratory_v2/`.

Convenciones: diferencias en puntos porcentuales (pp) de exactitud, brazo indicado menos referencia. IC 95 % bootstrap percentil por problema (10.000 réplicas). Equivalencia: IC 90 % dentro de ±5 pp (TOST, decisión 4).

---

## 0. Resumen

1. **H1 (primaria): se rechaza la nula, pero en sentido contrario al esperado.** Forzar la segmentación de derecha a izquierda, con el texto y el número de tokens idénticos, **reduce** la exactitud 4,0 pp [−6,0; −2,1] (Holm p = 0,0006; OR 0,60 [0,47; 0,77]). En ningún modelo la alineación con los miles ayuda.
2. **El efecto agrupado se debe a Llama-3.2** (−6,1 pp [−9,0; −3,2]). En OLMo-2 es −1,9 pp [−4,4; +0,5], **equivalente a cero** con el margen de ±5. H5 confirma la heterogeneidad (BH p = 0,038).
3. **El perjuicio se concentra en problemas de entrenamiento** (S3: −4,7 pp en entrenamiento frente a +1,6 en prueba; interacción p = 0,046 sin corrección). *Exploratorio:* en GSM8K de entrenamiento, Llama-3.2 pierde exactitud con **cualquier** cambio de la secuencia de tokens: B −13 pp, N −16, S_R2L −9. En GSM8K de prueba no la pierde con ninguno. Además acierta el 54 % en entrenamiento frente al 30 % en prueba en la condición O. Es la firma de la memorización. La lectura más defendible de H1: la segmentación alineada con los miles no ayuda a estos modelos. En OLMo-2 no cambia nada relevante; en Llama-3.2 el perjuicio es compatible con interrumpir respuestas memorizadas, más que con un efecto aritmético de la segmentación.
4. **H2 (primaria): se rechaza la nula, también con signo contrario** (−3,9 pp [−6,4; −1,3]; Holm p = 0,003). Las comas perjudican a los modelos de bloques y no a los controles. Con la lectura preespecificada (§6.2), el resultado es **no concluyente**: no es la interacción positiva que apoyaría la segmentación ni la equivalencia que indicaría formato. Además **no resiste la sensibilidad 6**: con las reglas de formato estrictas da −1,4 pp [−3,7; +1,0], equivalente a cero, así que depende de cómo se evalúa el formato. Lo único robusto es la penalización de las comas en OLMo-2: −4,6 pp, −3,9 con formato estricto, presente en entrenamiento y en prueba.
5. **H3:** un token por dígito (S_1D) es catastrófico: −30,2 pp [−33,0; −27,4]. *Exploratorio:* los modelos leen mal los números. Entre el 22 y el 26 % de las salidas contiene una variante a distancia 1 del entero forzado (entre el 1 y el 2 % en O).
6. **H4:** los dígitos separados por espacios (D) hunden a los modelos de bloques (OLMo-2 −53 pp, Llama-3.2 −27) mucho más que a los controles (Qwen2.5 −12, SmolLM2 −3,5). La interacción es −32,7 pp. Es un efecto de notación y de lectura del número (§11), no de segmentación aislada.
7. **Calidad:** 20.912 de 20.912 generaciones, 0 fallos. Las 348 variantes duplicadas entre ejecuciones dan la misma clasificación (100 %).

---

## 1. Integridad y ejecución

| Comprobación | Resultado |
|---|---|
| Bloqueo del protocolo | `configs/protocol_lock.json`, congelado el 2026-11-30 a las 02:08:45 UTC; commit `0ac58d2`, etiqueta `protocol-v1`. Estado al analizar: 0 archivos cambiados, 0 nuevos. |
| Orden temporal | Las 8 ejecuciones A y B se crearon entre las 02:09:22 y las 07:03:56 UTC, todas **después** del bloqueo. El piloto se ejecutó antes (00:17 UTC), como exige §10. |
| Identidad de las ejecuciones | Todas con `confirmatory: true`, `bfloat16`, NVIDIA RTX 3090 y PyTorch 2.6.0+cu126. |
| Generaciones | 20.912 de 20.912 previstas. A: 1.900 por modelo. B: 2.496 por control y 4.160 por modelo de bloques. 0 `failed` y 0 `started`. Todas evaluadas. |
| Archivos recibidos | El SHA-256 de `results_A.tgz`, `results_B.tgz` y `pilot_bundle.tgz` coincide con `SHA256SUMS`. |
| Determinismo entre ejecuciones (§6.6) | 348 variantes repetidas (29 problemas en A y en B × O/B/N × 4 modelos): 348 con la misma clasificación (100 %). |
| Fallos (§9) | 0 % en todos los modelos y brazos. La sensibilidad 4 (cotas) no es necesaria. |

**Tamaño alcanzado (§7, decisión 3).** B tiene 832 problemas, es decir, 832 pares por modelo para H1 (objetivo: ≥ 600). El MDE alcanzado es de **4,1 pp** (p_d = 0,15, α = 0,025, potencia del 80 %). La discordancia observada fue 0,135 en OLMo-2 y 0,189 en Llama-3.2.

**Composición.**

| Conjunto | GSM8K test | MATH-500 | GSM8K train | MATH train | Total |
|---|---:|---:|---:|---:|---:|
| A | 400 | 173 | — | — | 573 (27 excluidos por referencia no verificable) |
| B | 86 | 9 | 421 | 316 | 832 |

La parte de prueba de B es pequeña (95). Todo lo que se diga sobre «solo prueba» tiene un MDE de unos 12 pp.

---

## 2. Exactitud por modelo y condición (descriptivo)

Exactitud (%) con la codificación primaria (indeterminate = 0), con n entre paréntesis. **Las columnas no están pareadas**: cada condición se mide en sus problemas aplicables (O cubre A ∪ B; S_R2L y S_1D solo B; W y D solo A). Los contrastes de las secciones 3 a 5 sí son pareados. Por §11, la diferencia entre modelos no se interpreta como efecto del tokenizador.

| Modelo | O | B | N | D | W | S_R2L | S_1D |
|---|---:|---:|---:|---:|---:|---:|---:|
| OLMo-2-1B | 45,1 (1.376) | 47,9 (1.264) | 38,2 (832) | 3,2 (376) | 54,7 (461) | 40,5 (832) | 8,7 (832) |
| Llama-3.2-1B | 38,1 | 31,5 | 26,4 | 5,9 | 40,6 | 30,8 | 10,2 |
| Qwen2.5-1.5B | 28,2 | 29,0 | 26,6 | 20,2 | 31,2 | — | — |
| SmolLM2-1.7B | 4,1 | 5,4 | 3,5 | 3,7 | 4,8 | — | — |

SmolLM2 está cerca del suelo (4 %), como anticipaba §11. La evidencia de los controles en H2 descansa sobre todo en Qwen2.5.

---

## 3. Hipótesis primarias

![H1 y H2](figuras_v2/fig1_h1_h2.png)

### 3.1 H1: alineación forzada (S_R2L − O, modelos de bloques)

| | Diferencia | IC 95 % | IC 90 % | p | Holm | OR (logit condicional) |
|---|---:|---|---|---:|---:|---|
| **Agrupado** | **−4,0** | [−6,0; −2,1] | [−5,7; −2,4] | 0,0003 (permutación) | **0,0006** | 0,60 [0,47; 0,77] |
| OLMo-2-1B | −1,9 | [−4,4; +0,5] | [−4,1; +0,1] | McNemar 0,16 | — | — |
| Llama-3.2-1B | −6,1 | [−9,0; −3,2] | [−8,5; −3,6] | McNemar 6 × 10⁻⁵ | — | — |

Pares discordantes (solo S_R2L acierta / solo O acierta): OLMo-2, 48 / 64; Llama-3.2, 53 / 104.

Los IC por modelo los pide §6.1 («por modelo: McNemar exacto y diferencia de proporciones con IC»). El código congelado emite la diferencia y McNemar por modelo, pero no el intervalo. Se calculan con las mismas funciones congeladas (`src/analysis/stats.contrast`) en `exploratory/analisis_v2.py` (sección 9).

**Lectura.** Se rechaza la nula. La dirección es la **contraria** a la esperada (§3: «esperado S_R2L > O»), y así se informa. No hay replicación entre modelos:

- **OLMo-2:** el efecto es equivalente a cero con el margen de ±5 (IC 90 % [−4,1; +0,1]).
- **Llama-3.2:** el perjuicio es claro y no es equivalente a cero.

El antecedente de Singh y Strouse (2024), mejor aritmética con segmentación de derecha a izquierda, no se reproduce en estos modelos de 1 B cuando solo cambian los tokens.

### 3.2 H2: N − B × familia de tokenizador

| | Diferencia | IC 95 % | IC 90 % | p (bootstrap) | Holm |
|---|---:|---|---|---:|---:|
| **Interacción** (bloques − controles) | **−3,9** | [−6,4; −1,3] | [−6,0; −1,7] | 0,003 | **0,003** |
| N − B · OLMo-2-1B | −4,6 | [−7,3; −1,8] | | McNemar 0,002 | |
| N − B · Llama-3.2-1B | −2,6 | [−5,8; +0,5] | | McNemar 0,11 | |
| N − B · Qwen2.5-1.5B | +1,1 | [−1,4; +3,6] | equivalente | McNemar 0,46 | |
| N − B · SmolLM2-1.7B | −0,5 | [−1,6; +0,6] | equivalente | McNemar 0,52 | |

En la logística condicional, el efecto de N en los controles es OR 1,08 [0,77; 1,50] y la interacción N × bloques es OR 0,63 [0,42; 0,94] (p = 0,024).

**Lectura preespecificada (§6.2).**

- Interacción > 0 y significativa → apoyo a la segmentación. **No se cumple:** es significativa, pero negativa.
- Interacción equivalente a 0 con efecto de N en ambas familias → formato. **No se cumple:** la interacción no es equivalente a 0 y N no tiene efecto en los controles.
- **Cualquier otro caso → no concluyente.**

Lo observado: las comas perjudican a los modelos de bloques y no afectan a los controles (Qwen2.5 y SmolLM2 son equivalentes a cero). La sensibilidad 6 anula la interacción (sección 6), así que, por la regla de §6.5, el resultado de H2 **depende de cómo se evalúa el formato**.

Hay además una bandera de calidad: Qwen2.5 tiene un 16,7 % de indeterminate en B y un 22,0 % en N, una diferencia de 5,3 pp por encima del umbral de 5. Puede ser un efecto de formato sobre la extracción en el control principal (§5, decisión 2).

### 3.3 Multiplicidad

Holm sobre {H1, H2} con α = 0,05: se rechazan las dos nulas (p ajustadas 0,0006 y 0,003). Los dos rechazos van en sentido contrario al esperado.

---

## 4. Hipótesis secundarias (Benjamini-Hochberg, FDR = 0,05)

![H3 y H4](figuras_v2/fig3_h3_h4.png)

| | Contraste | Estimación | IC 95 % | p | p BH | Decisión |
|---|---|---:|---|---:|---:|---|
| H3 | S_1D − O (bloques) | −30,2 | [−33,0; −27,4] | 0,0001 | 0,0004 | rechaza |
| | · OLMo-2 | −33,8 | [−37,4; −30,3] | | | |
| | · Llama-3.2 | −26,7 | [−30,3; −23,2] | | | |
| H4 | (D − B) bloques − (D − B) controles | −32,7 | [−37,1; −28,5] | 0,0002 | 0,0004 | rechaza |
| | · D − B: OLMo-2 / Llama-3.2 | −53,2 / −27,4 | [−58,2; −48,1] / [−32,2; −22,6] | | | |
| | · D − B: Qwen2.5 / SmolLM2 | −11,7 / −3,5 | [−16,0; −7,7] / [−6,4; −0,8] | | | |
| H5 | efecto H1 en OLMo-2 − en Llama-3.2 | +4,2 | [+0,5; +7,9] | 0,028 | 0,038 | rechaza |
| H6 | efecto H1 en GSM8K − en MATH | −0,8 | [−4,7; +3,1] | 0,70 | 0,70 | no rechaza; **equivalente** (IC 90 % [−4,0; +2,5]) |
| | · GSM8K / MATH | −4,3 / −3,5 | [−7,1; −1,7] / [−6,5; −0,8] | | | |

Notas:

- **H3:** OR 0,08 [0,06; 0,11]. Pares discordantes (solo S_1D acierta / solo O acierta): OLMo-2, 16 / 297; Llama-3.2, 29 / 251.
- **H4:** D se aplica a enteros de cualquier longitud de la muestra A (n = 376 por modelo). Cambia el texto, así que es un efecto de notación (§11). Las salidas muestran lecturas erróneas directas: `<num>1 2 0</num>` se lee como 1.200 y `<num>3 0</num>` como 3. El suelo de SmolLM2 limita su comparación.
- **H5:** la heterogeneidad es significativa en la escala de diferencias. En la escala de odds no lo es: el término brazo × modelo da OR 0,68 [0,41; 1,12], p = 0,13. Se informan ambas.
- **H6:** «MATH» en B es casi todo MATH de entrenamiento (316 de 325).

---

## 5. Descriptivos de control: B y W frente a O

| Modelo | B − O (n = 1.264) | W − O (n = 461) |
|---|---|---|
| OLMo-2-1B | +0,2 [−2,1; +2,5] (equivalente) | −2,2 [−5,9; +1,5] |
| Llama-3.2-1B | **−8,0 [−10,8; −5,2]** | −2,8 [−6,7; +1,3] |
| Qwen2.5-1.5B | +1,2 [−1,2; +3,6] (equivalente) | +0,6 [−3,0; +4,3] (equivalente) |
| SmolLM2-1.7B | +1,3 [0,0; +2,7] (equivalente) | +0,6 [−1,5; +2,8] (equivalente) |

Las etiquetas `<num>` solo perjudican a Llama-3.2. W añade los mismos tokens que B sin etiquetar números y no tiene un efecto comparable. Por tanto, el efecto de B en Llama-3.2 no se debe solo a la longitud. Como H2 usa B como referencia, en Llama-3.2 la comparación N − B parte de una exactitud ya reducida (N − O = −10,5 pp, sección 9).

---

## 6. Sensibilidad (§6.5; sin corrección)

![Sensibilidad](figuras_v2/fig2_sensibilidad.png)

| | H1 (S_R2L − O) | H2 (interacción) |
|---|---|---|
| Primario | −4,0 [−6,0; −2,1] | −3,9 [−6,4; −1,3] |
| S1 · excluye indeterminate | −4,4 [−6,7; −2,1], p = 0,0002 | −4,9 [−8,0; −1,7], p = 0,004 |
| S2 · solo prueba (95 pares por modelo) | +1,6 [−4,2; +7,4], p = 0,73 | — |
| S3 · brazo × origen | entrenamiento −4,7 [−6,9; −2,7]; prueba +1,6 [−4,2; +7,9]; diferencia −6,3 [−12,8; −0,2], p = 0,046 | — |
| S4 · cotas por fallos | no necesaria (0 % de fallos) | no necesaria |
| S5 · sin `bfloat16` | no aplicable (v1.3) | no aplicable |
| S6 · formato estricto v1.3 | −2,0 [−3,7; −0,2], p = 0,032; **equivalente** (IC 90 % [−3,4; −0,5]) | **−1,4 [−3,7; +1,0], p = 0,26; equivalente** (IC 90 % [−3,4; +0,6]) |

**H1 es robusta a la codificación de indeterminate (S1) y conserva el signo y la significación con formato estricto (S6).** En S6 su tamaño se reduce a la mitad: el efecto es real, pero pequeño, y queda dentro del margen de ±5. Por modelo en S6: OLMo-2 0,0 [−2,0; +2,0] y Llama-3.2 −4,0 [−6,6; −1,3]. El perjuicio de Llama-3.2 se mantiene con cualquier regla de extracción.

**H2 no es robusta a S6.** La interacción desaparece también en la escala de odds: OR 0,95 [0,60; 1,50] frente a 0,63 en el primario. No es solo la compresión hacia el suelo que produce la regla estricta. Por modelo en S6:

- OLMo-2 mantiene la penalización de N (−3,85; McNemar p = 0,012).
- Llama-3.2 pasa de −2,6 a +0,1.
- Qwen2.5 pasa de +1,1 a −0,4.

**S2 y S3:** en los 95 problemas de prueba no se detecta efecto. El intervalo es demasiado ancho para afirmar ausencia: no es equivalente a cero e incluye −4. La diferencia entre entrenamiento y prueba roza la significación sin corrección. La sección 9 la examina sin el desequilibrio de datasets entre los dos orígenes.

---

## 7. Calidad: indeterminate y límite de tokens (§9)

Tasa de `indeterminate` (%):

| Modelo | O | B | N | D | W | S_R2L | S_1D |
|---|---:|---:|---:|---:|---:|---:|---:|
| OLMo-2-1B | 18,8 | 10,0 | 10,6 | 16,2 | 13,4 | 20,6 | 25,8 |
| Llama-3.2-1B | 17,2 | 15,6 | 17,3 | 9,0 | 8,9 | 19,4 | 19,1 |
| Qwen2.5-1.5B | 20,3 | 16,7 | 22,0 | 10,1 | 10,6 | — | — |
| SmolLM2-1.7B | 5,2 | 1,4 | 1,7 | 2,4 | 2,4 | — | — |

Respuestas que alcanzan `max_new_tokens` (%):

| Modelo | O | B | N | D | W | S_R2L | S_1D |
|---|---:|---:|---:|---:|---:|---:|---:|
| OLMo-2-1B | 5,3 | 4,6 | 5,6 | 12,5 | 5,2 | 5,2 | 10,5 |
| Llama-3.2-1B | 7,0 | 6,8 | 9,1 | 5,6 | 2,8 | 9,4 | 8,9 |
| Qwen2.5-1.5B | 8,1 | 6,0 | 8,2 | 5,3 | 3,9 | — | — |
| SmolLM2-1.7B | 2,0 | 0,5 | 0,2 | 0,8 | 0,9 | — | — |

`context_overflow`: 0. Entre O y S_R2L, la diferencia de indeterminate es menor de 5 pp en los dos modelos de bloques. La única bandera es la de Qwen2.5 entre B y N (sección 3.2). En MATH, la causa dominante de indeterminate es `no_complete_boxed`: no hay `<final>` ni un `\boxed{}` completo.

---

## 8. Lectura conjunta (según §6 y §11)

**Lo que los datos permiten afirmar:**

1. Con el texto y el número de tokens constantes, forzar la segmentación alineada con los miles **no mejora** la exactitud de ninguno de los dos modelos de bloques.
   - En OLMo-2, el efecto es equivalente a cero (±5 pp).
   - En Llama-3.2, el efecto es negativo: −6 pp, robusto a las reglas de extracción.
2. Las segmentaciones más alejadas de la canónica perjudican más:
   - S_R2L (mismos tokens por número, otros límites): entre 0 y −6 pp.
   - S_1D (un token por dígito): −30 pp, con lecturas erróneas del número.

   Es coherente con que estos modelos dependan de su segmentación canónica. §11 impide atribuirlo a la «alineación» frente a la «rareza» de la segmentación: S_R2L es no canónica y, por tanto, poco frecuente en entrenamiento.
3. Las comas (N) no ayudan a los modelos de bloques. Les perjudican, sobre todo a OLMo-2 de forma robusta, y no afectan a los controles. La realineación por comas tampoco produce la mejora que motivaba H2.

**Lo que no permiten afirmar:**

- Que S_R2L perjudique en general. El efecto agrupado se apoya en Llama-3.2 y, dentro de él, en problemas de entrenamiento. Con 95 pares de prueba no se puede ni confirmar ni descartar un efecto de unos 4 pp en problemas no vistos.
- Que H2 apoye o refute la explicación por segmentación. Es no concluyente por la regla preespecificada y sensible a la evaluación del formato.
- Cualquier efecto causal de B, N, D o W sobre la «comprensión numérica» (§11): cambian la notación.
- Nada sobre exactitud poblacional a partir de B, que está enriquecida en enteros largos (§11).

**Amenaza principal a la validez de H1: la memorización (sección 9.2).** La decisión 1 incluyó problemas de entrenamiento suponiendo que la memorización, como mucho, *comprimiría* el efecto. Los datos sugieren lo contrario para Llama-3.2: la memorización puede *producir* un efecto negativo, porque cualquier cambio de la secuencia de tokens interrumpe la recuperación de una respuesta aprendida. El plan previó exactamente este control (S2 y S3). Su resultado es el que más pesa en la interpretación.

---

## 9. Análisis complementarios y exploratorios

Código: `exploratory/analisis_v2.py` y `exploratory/figuras_v2.py`. Salida: `results/exploratory_v2/exploratory.json`.

### 9.1 Contrastes por modelo con IC (complemento de §6.1)

| Contraste | OLMo-2 | Llama-3.2 | Qwen2.5 | SmolLM2 |
|---|---|---|---|---|
| S_R2L − O | −1,9 [−4,4; +0,5] equiv. | −6,1 [−9,0; −3,2] | — | — |
| S_R2L − O, formato estricto | 0,0 [−2,0; +2,0] equiv. | −4,0 [−6,6; −1,3] | — | — |
| S_1D − O | −33,8 [−37,4; −30,3] | −26,7 [−30,3; −23,2] | — | — |
| N − B | −4,6 [−7,3; −1,8] | −2,6 [−5,8; +0,5] | +1,1 [−1,4; +3,6] equiv. | −0,5 [−1,6; +0,6] equiv. |
| N − O | −4,2 [−7,2; −1,2] | −10,5 [−13,8; −7,2] | +0,4 [−2,5; +3,2] equiv. | −0,6 [−2,0; +0,7] equiv. |
| D − B | −53,2 [−58,2; −48,1] | −27,4 [−32,2; −22,6] | −11,7 [−16,0; −7,7] | −3,5 [−6,4; −0,8] |

### 9.2 Origen y memorización (exploratorio)

Para separar el origen del dataset, todo se calcula dentro de GSM8K del conjunto B (421 de entrenamiento y 86 de prueba, seleccionados con la misma regla).

**Exactitud en O:**

| Modelo | GSM8K train | GSM8K test | Diferencia |
|---|---:|---:|---:|
| OLMo-2-1B | 66,0 % | 54,7 % | +11 |
| Llama-3.2-1B | 54,4 % | 30,2 % | **+24** |
| Qwen2.5-1.5B | 37,5 % | 32,6 % | +5 |
| SmolLM2-1.7B | 4,5 % | 4,7 % | 0 |

**Efecto de cada perturbación de la secuencia de tokens (brazo − O), por origen:**

| Modelo | Brazo | GSM8K train | GSM8K test |
|---|---|---|---|
| Llama-3.2 | B | **−13,1 [−18,5; −7,8]** | +1,2 [−8,1; +10,5] |
| Llama-3.2 | N | **−15,9 [−20,9; −10,7]** | −1,2 [−11,6; +8,1] |
| Llama-3.2 | S_R2L | **−8,6 [−13,1; −4,3]** | +5,8 [−3,5; +15,1] |
| OLMo-2 | B | +1,4 [−2,9; +5,7] | −7,0 [−16,3; +2,3] |
| OLMo-2 | N | −6,4 [−11,2; −1,7] | −4,7 [−15,1; +4,7] |
| OLMo-2 | S_R2L | −2,4 [−6,4; +1,7] | −3,5 [−11,6; +4,7] |
| Qwen2.5 | B / N | −0,5 / +1,7 | +1,2 / −2,3 |
| SmolLM2 | B / N | +1,0 / +0,5 | −1,2 / 0,0 |

H1 agrupada dentro de GSM8K da −5,5 [−8,6; −2,5] en entrenamiento y +1,2 [−5,2; +7,6] en prueba.

**Lectura.** En Llama-3.2, la ventaja de 24 pp en entrenamiento y la pérdida en entrenamiento ante *cualquier* cambio de tokens, incluidas las etiquetas sin comas, forman la firma de un modelo que ha visto GSM8K de entrenamiento. Esta pérdida no aparece en prueba ni en los controles, y no es específica de la segmentación.

OLMo-2 no muestra ese patrón: su penalización por comas aparece en los dos orígenes.

Límite: los intervalos de prueba son anchos (n = 86), y la diferencia de exactitud entre orígenes podría deberse en parte a la dificultad. Que los controles no muestren la diferencia lo hace poco probable.

### 9.3 Fidelidad de los números forzados (exploratorio)

Para los 1.040 enteros cuya segmentación cambia entre O y S_R2L (832 problemas de B), se busca cada entero en la salida del modelo:

- **Eco:** el entero aparece literal, con o sin comas.
- **Con comas:** aparece escrito con comas.
- **Casi acierto:** no aparece, pero sí un número a distancia de edición 1. Es una señal de lectura errónea.

| Modelo | Brazo | Eco | Con comas | Salidas con casi acierto | Exactitud con / sin casi acierto |
|---|---|---:|---:|---:|---|
| OLMo-2 | O | 96,9 % | 2,4 % | 1,2 % | 10 % / 42,8 % |
| OLMo-2 | S_R2L | 93,3 % | **47,2 %** | 2,8 % | 0 % / 41,7 % |
| OLMo-2 | S_1D | 52,6 % | 27,6 % | **22,5 %** | 2 % / 10,5 % |
| Llama-3.2 | O | 93,1 % | 3,3 % | 2,3 % | 0 % / 37,8 % |
| Llama-3.2 | S_R2L | 90,2 % | **67,4 %** | 4,8 % | 0 % / 32,3 % |
| Llama-3.2 | S_1D | 61,3 % | 43,3 % | **26,0 %** | 2 % / 13,1 % |

**Lectura.**

- **S_R2L:** los modelos casi siempre leen bien el número, pero lo reescriben con comas: un bloque `3│414` se interpreta como «3,414». Las lecturas erróneas suben poco (+1,5 y +2,5 pp de salidas), lo que explica como mucho unos 0,6 y 1 pp del efecto de H1. En Llama-3.2, la mayor parte del perjuicio ocurre en salidas que leen bien el número (37,8 % → 32,3 %): es un fallo posterior en el razonamiento, no de percepción.
- **S_1D:** la lectura errónea es masiva y explica gran parte de H3.

Límites: el modelo no está obligado a repetir el número, y un número a distancia 1 puede aparecer legítimamente en un cálculo. La tasa en O (1–2 %) sirve de suelo de ruido.

### 9.4 Composición de la extracción (explica S6)

| Modelo | Condición | `<final>` único | Aciertos por regla tolerante | Exactitud con formato estricto |
|---|---|---:|---:|---:|
| OLMo-2 | O / B / N / S_R2L | 23,8 / 48,5 / 47,1 / 22,7 % | 71,5 / 42,6 / 41,8 / 70,6 % | 12,9 / 27,5 / 22,2 / 11,9 % |
| Llama-3.2 | O / B / N / S_R2L | 42,6 / 43,8 / 47,4 / 39,9 % | 48,3 / 48,7 / 40,9 / 52,0 % | 19,7 / 16,1 / 15,6 / 14,8 % |
| Qwen2.5 | O / B / N | 21,7 / 26,3 / 25,1 % | 64,2 / 67,2 / 67,0 % | 10,1 / 9,5 / 8,8 % |
| SmolLM2 | O / B / N | 85,7 / 86,2 / 87,6 % | 12,3 / 16,2 / 10,3 % | 3,6 / 4,5 / 3,1 % |

- **O y S_R2L** tienen la misma composición de extracción en los dos modelos de bloques. H1 no es un artefacto del formato; con reglas estrictas se reduce porque la exactitud estricta es 3 o 4 veces menor.
- **Las etiquetas `<num>` duplican el uso de `<final>` en OLMo-2** (del 24 al 48 %). B y N cambian el cumplimiento del formato, lo que hace frágiles las comparaciones con O en la escala estricta.
- Con la regla de v1.3, la mayoría de las respuestas correctas de Qwen2.5, OLMo-2 y Llama-3.2 contarían como error. La extracción tolerante de v1.4 estaba justificada (§5).

### 9.5 `straddling_tokens` dentro de O (observacional; plan §3)

Logística por modelo sobre los problemas en O (n = 1.376): acierto según los tokens que cruzan una frontera de miles, ajustando por dígitos, número de enteros, tokens del problema, dataset y nivel de MATH, y origen. En los controles, cuyo straddling real es 0, se usa como **placebo** el de OLMo-2: mismos enteros, regla de bloques.

| Modelo | OR por token que cruza | IC 95 % | p |
|---|---:|---|---:|
| OLMo-2 | 0,74 | [0,52; 1,04] | 0,09 |
| Llama-3.2 | 0,74 | [0,52; 1,07] | 0,11 |
| Qwen2.5 (placebo) | 1,13 | [0,78; 1,64] | 0,52 |
| SmolLM2 (placebo) | 1,14 | [0,54; 2,38] | 0,73 |

Observacionalmente, cruzar fronteras de miles se asocia a algo más de error en los modelos de bloques y no en los placebos, en la dirección de la hipótesis original. No es significativo, y la manipulación experimental (H1) da el signo contrario. Ilustra por qué el diseño con segmentación forzada era necesario: la asociación observacional habría sugerido un efecto que el experimento no confirma.

---

## 10. Desviaciones y notas de procedimiento

- **Desviaciones del análisis:** ninguna. Todos los contrastes confirmatorios proceden de `scripts/run_study.py analyze --prepared v2` con el código bloqueado.
- **Omisión de implementación:** el código congelado no emite el IC por modelo de H1 que pide §6.1. Se calcula en `exploratory/analisis_v2.py` con las mismas funciones; solo cambia la etiqueta de la semilla, así que las réplicas bootstrap no coinciden número a número. Debería anotarse en la tabla de desviaciones del plan (§12). Editar `docs/plan_de_analisis.md` cambia su hash y el estado del bloqueo pasa a «no congelado», así que conviene hacerlo después de archivar este análisis (commit con `results/analysis_v2/`).
- **Código exploratorio fuera de `scripts/` y `src/`:** el bloqueo fija `scripts/*.py` y `src/**/*.py`, y un archivo nuevo ahí lo invalidaría.
- **Encabezado del plan:** el texto de «Estado» de `docs/plan_de_analisis.md` v1.4 («todavía no congelado; no existe ninguna generación de A y B») es anterior a la congelación y quedó fijado así en el hash. El estado real lo da `configs/protocol_lock.json`.
- **`pilot_bundle.tgz` contiene `results/preflight/*.json` antiguos:** OLMo-2 aparece con veredicto `investigate`, de la regla anterior a v1.4, y difieren de los bloqueados. No deben extraerse sobre el repositorio, porque romperían el bloqueo. Ver sección 11.
- **Pendiente:** el libro de códigos de tipos de error (`docs/tipos_de_error.md`) no existe. El análisis exploratorio de «errores en la frontera de bloques» (§3) sigue pendiente; la sección 9.3 es solo una aproximación automática.

## 11. Reproducción

```bash
# desde la raíz del repositorio; experiments/ y results/study/ están en .gitignore
tar -xzf ../resultados_estudio_v2/results_A.tgz
tar -xzf ../resultados_estudio_v2/results_B.tgz
tar -xzf ../resultados_estudio_v2/pilot_bundle.tgz --exclude 'results/preflight*'   # no pisar archivos bloqueados
python scripts/run_study.py status --prepared v2       # 20.912 generaciones, todas evaluadas
python scripts/run_study.py analyze --prepared v2      # results/analysis_v2/ (confirmatorio)
python exploratory/analisis_v2.py                      # results/exploratory_v2/
python exploratory/figuras_v2.py                       # docs/figuras_v2/
```

El análisis exploratorio necesita también `data/study/generated/v2/` (tokenización y prompts), que no está en git.

## 12. Próximos pasos sugeridos

1. **Contaminación:** comprobar si los problemas de entrenamiento de B están en los datos publicados de OLMo-2 (tarea opcional ya prevista en la guía del equipo). Para Llama-3.2 no hay datos públicos; la sección 9.2 es la mejor evidencia indirecta disponible.
2. **Replicación de H1 sin memorización:** el único estrato limpio (prueba, 95 problemas) tiene un MDE de unos 12 pp. Un conjunto de problemas posterior al corte de entrenamiento de los modelos, con enteros elegibles, permitiría contrastar H1 sin este confusor. Sería un estudio nuevo y preregistrado aparte.
3. **Libro de códigos de errores** y anotación con dos personas sobre una submuestra de S_R2L frente a O en Llama-3.2, para caracterizar el fallo de razonamiento que no es de lectura (sección 9.3).
4. **Registrar** en la tabla de desviaciones (§12 del plan) la omisión de los IC por modelo, después de archivar el análisis.

## Referencias

- Singh, A. K. y Strouse, D. J. (2024). Tokenization counts: the impact of tokenization on arithmetic in frontier LLMs. arXiv:2402.14903.
