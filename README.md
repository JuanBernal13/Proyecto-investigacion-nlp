# Tokenización de texto matemático y desempeño de LLMs

Investigación sobre cómo la presentación de problemas matemáticos, su tokenización y el desempeño de modelos de lenguaje con pesos congelados se relacionan.

**Estado (2026-12-01):** estudio completo. Protocolo congelado el 2026-11-30 (`configs/protocol_lock.json`, etiqueta `protocol-v1`); 20.912 generaciones en GPU sin fallos; análisis confirmatorio en `results/analysis_v2/`, interpretación en [`docs/resultados_v2.md`](docs/resultados_v2.md) y artículo en `informe/informe.pdf`. Para reproducir los resultados, ver [Entrega final](#entrega-final-cómo-reproducir-los-resultados). El diseño completo está en [`docs/plan_de_analisis.md`](docs/plan_de_analisis.md).

## Entrega final: cómo reproducir los resultados

**Integrantes:** David Alfonso Pérez Rojas (202316091), Juan Andrés Bernal Gil (202110848) y Nicolás De La Hoz (201729392), Universidad de los Andes.

| Entregable | Dónde |
|---|---|
| Notebook ejecutado | [`notebooks/segmentacion_numerica.ipynb`](notebooks/segmentacion_numerica.ipynb) |
| Artículo (PDF, plantilla ACM) | `informe/informe.pdf`; fuente LaTeX en `docs/informe_fuente/` |
| Paquete de datos (.zip) | Incluido en el paquete de entrega, carpeta `01_Codigo_y_datos/Datos/` (tres `.tgz` con `SHA256SUMS.txt`, y ya descomprimido en `experiments/v2/` y `results/study/v2/`) |
| Video de la presentación (YouTube) | [youtu.be/HqVsXB2IdTE](https://youtu.be/HqVsXB2IdTE) |
| Diapositivas (PDF) | [`informe/diapositivas.pdf`](informe/diapositivas.pdf); editable en [Google Slides](https://docs.google.com/presentation/d/1XpzxDeAenxwElqIWXtWE2zNZDeBnt-5zWrStbXcxLAQ/edit) |

### Excepción: la inferencia se ejecutó en una GPU externa

El equipo no tiene GPU local. La comprobación previa de los modelos, el piloto y las 20.912 generaciones del estudio se ejecutaron en **RunPod, 1 × NVIDIA GeForce RTX 3090 (24 GB), Linux, Python 3.11.10, PyTorch 2.6.0+cu126, `bfloat16`**, con los scripts de este repositorio (procedimiento en [`docs/runpod.md`](docs/runpod.md)). Las bases SQLite resultantes (`experiments/v2/`) van en el paquete de datos.

El notebook está ejecutado de principio a fin en CPU. Con `EJECUTAR_INFERENCIA = False` (valor entregado) **no genera texto**: lee esas bases en solo lectura y muestra su procedencia (GPU, versiones, fechas, hashes). Todo lo demás lo recalcula y lo compara con los archivos del artículo: hashes de las fuentes, reconstrucción de muestras y condiciones, re-evaluación de las respuestas, análisis confirmatorio y exploratorio, y figuras. Termina con 17 comprobaciones de reproducibilidad, todas superadas. Con una GPU CUDA y el código de `protocol-v1` (ver la nota siguiente), `EJECUTAR_INFERENCIA = True` relanza la inferencia con el mismo orquestador.

### Nota: docstrings añadidos al final (los hashes del código cambiaron)

Los docstrings de las funciones y clases de `src/`, `scripts/`, `exploratory/` y `generar_piloto_40.py` se añadieron el 2026-12-01, **después** de ejecutar y analizar el estudio, para cumplir la guía de documentación de la entrega. El experimento no se ejecutó desde el notebook, sino con los scripts del repositorio en su versión congelada (etiqueta `protocol-v1`, commit `0ac58d2`).

Añadir docstrings cambia el SHA-256 de los archivos. Por eso el código actual ya no coincide con `configs/protocol_lock.json` ni con los hashes de código de los manifiestos (muestras, conjuntos preparados, condiciones, tokenización, bases de inferencia y análisis). Esos registros no se reescribieron: documentan la versión con la que se corrió el experimento. En consecuencia:

- `python exploratory/docstrings_post_congelacion.py --verificar` demuestra que solo cambiaron docstrings. Compara el AST sin docstrings de cada archivo con el de `protocol-v1` (huellas en `docs/docstrings_post_congelacion.json`) y exige que los demás archivos bloqueados sigan idénticos byte a byte. El notebook hace esta comprobación en la sección 0.1.
- Las comprobaciones que comparan hashes de código fallan con la versión actual: `select_samples.py --verify-dir`, `prepare_study.py --verify`, `prepare_conditions_v2.py --verify-dir`, `measure_tokenization.py --verify-dir`, `run_inference.py --check` y 18 de las pruebas de `tests/` (las demás pasan). En la versión congelada pasan todas. El notebook verifica muestras y conjuntos con funciones equivalentes que omiten solo los hashes de los `.py`.
- **Relanzar la inferencia requiere el código congelado** (`git checkout protocol-v1`): `run_inference.py` se niega a ejecutar si el SHA-256 de su código no coincide con los manifiestos.

No se entrena ni se ajusta ningún modelo: se usan modelos preentrenados de Hugging Face en revisiones (commits) fijadas en `configs/models.json`, así que no hay pesos propios que compartir.

### Estructura de carpetas

```text
notebooks/          notebook principal, ejecutado: carga, preprocesamiento, modelado, evaluación y análisis
configs/            configuración de modelos, inferencia, evaluación, análisis, estudio y bloqueo del protocolo
src/                transformaciones, segmentación forzada, inferencia, evaluación, análisis y estudio (congelado)
scripts/            comandos del pipeline (congelados); scripts/runpod/: ejecución en la GPU externa
exploratory/        análisis exploratorios, figuras y verificación de los docstrings añadidos (fuera del protocolo congelado)
fuentes/            GSM8K y MATH de entrenamiento (en git)
fuentes_test/       GSM8K test y MATH-500 (paquete de datos o scripts/fetch_sources.py; fuera de git)
salida/             piloto de 40 problemas (data/processed/: su revisión, variantes y tokenización)
data/study/         muestras, revisiones humanas y registro preparado; generated/ (paquete de datos): variantes, referencias y tokenización
experiments/v2/     bases de inferencia producidas en la GPU (paquete de datos)
results/            analysis_v2/ (confirmatorio), exploratory_v2/, preflight/, validación; study/v2/ (paquete de datos): evaluaciones
docs/               plan de análisis, resultados, figuras, guía de RunPod y fuente LaTeX del artículo
informe/            artículo en PDF
tests/              pruebas unitarias y de integración
```

### Instalación y ejecución

Requiere Python 3.11. El notebook corre en CPU (macOS, Linux o Windows).

```bash
git clone https://github.com/JuanBernal13/Proyecto-investigacion-nlp.git
cd Proyecto-investigacion-nlp
# Descomprimir el paquete de datos en la raíz: crea fuentes_test/, data/study/generated/, experiments/v2/ y results/study/v2/
unzip datos_segmentacion_numerica.zip -d .
python3.11 -m venv .venv
source .venv/bin/activate                  # Windows: .venv\Scripts\activate
pip install -r requirements-notebook.txt   # en Linux, solo CPU: añadir --extra-index-url https://download.pytorch.org/whl/cpu
```

Tokenizadores: la verificación de la preparación (`VERIFICAR_PREPARACION = True`, sección 2.3) reconstruye los conjuntos con los cuatro tokenizadores y los lee de la caché local de Hugging Face. Llama-3.2 es de acceso restringido: aceptar la licencia en https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct, ejecutar `hf auth login` y descargar los cuatro (solo los tokenizadores, pocos MB):

```bash
python -c "import json; from transformers import AutoTokenizer; [AutoTokenizer.from_pretrained(m['id'], revision=m['revision']) for m in json.load(open('configs/models.json'))['models']]"
```

Sin acceso a Llama-3.2, poner `VERIFICAR_PREPARACION = False` en la primera celda de código: es la única comprobación que lo necesita.

Ejecutar el notebook (abrirlo y «Run All», o sin interfaz):

```bash
jupyter lab notebooks/segmentacion_numerica.ipynb
# o bien
jupyter nbconvert --to notebook --execute --inplace notebooks/segmentacion_numerica.ipynb
```

Todas las rutas son relativas a la raíz del repositorio; el notebook la localiza solo.

### Orden de ejecución

Hay un único notebook y es el último paso. El pipeline completo que lo precede, por si se quiere regenerar algo desde cero:

| # | Paso | Comando | Dónde |
|---|---|---|---|
| 1 | Descargar los conjuntos de prueba (verifica SHA-256) | `python scripts/fetch_sources.py` | CPU |
| 2 | Filtrado y muestreo | `python scripts/select_samples.py` → `data/study/samples_v1/` | CPU |
| 3 | Revisión humana | `python scripts/review_tool.py review --reviewer R1` (R2, R3) | manual |
| 4 | Conjuntos preparados y tokenización | `python scripts/prepare_study.py --name v2`; `python scripts/run_study.py tokenization --prepared v2` | CPU |
| 5 | Comprobación previa, piloto, congelación e inferencia | `scripts/gpu_preflight.py`, `scripts/freeze_protocol.py`, `scripts/run_study.py infer` (ver `docs/runpod.md`) | **GPU** |
| 6 | Evaluación y análisis confirmatorio | `python scripts/run_study.py evaluate ...`; `python scripts/run_study.py analyze --prepared v2` | CPU |
| 7 | Exploratorios y figuras | `python exploratory/analisis_v2.py`; `python exploratory/figuras_v2.py` | CPU |
| 8 | **Notebook**: verifica y reproduce 1–7, salvo la inferencia | `notebooks/segmentacion_numerica.ipynb` | CPU |

### Hardware y tiempos

| Etapa | Hardware | Tiempo aproximado |
|---|---|---|
| Notebook completo | Apple Silicon (arm64, 14 núcleos), solo CPU | 3–4 min |
| Re-evaluación de todas las respuestas de MATH (opcional, `REEVALUAR_MATH_COMPLETO = True`) | CPU | +20 min |
| Comprobación previa de los 4 modelos (10 problemas × 2 pasadas cada uno) | RunPod, 1 × RTX 3090 (24 GB) | pocos minutos por modelo, más la descarga de los pesos (~12 GB) |
| Piloto (674 generaciones) | RunPod, 1 × RTX 3090 | 21 min |
| Estudio A + B (20.912 generaciones) | RunPod, 1 × RTX 3090, 4 procesos en paralelo | 12,6 h de reloj (33,2 h sumando los 4 procesos) |

### Datos: fuentes, licencias y transformaciones

| Conjunto | Problemas | Fuente original | Licencia |
|---|---:|---|---|
| GSM8K train / test | 7.473 / 1.319 | Cobbe et al. (2021), https://github.com/openai/grade-school-math | MIT |
| MATH train (partición de PRM800K) | 12.000 | Hendrycks et al. (2021); Lightman et al. (2023), https://github.com/openai/prm800k | MIT |
| MATH-500 (test) | 500 | Lightman et al. (2023), https://github.com/openai/prm800k | MIT |

Los conjuntos de prueba y todo lo que contiene sus enunciados o salidas sobre ellos no se versiona (el repositorio es público): va en el paquete de datos. Contenido del paquete y script que produce cada parte:

| Contenido | Tipo | Script que lo genera |
|---|---|---|
| `fuentes/`, `fuentes_test/` | originales | descargados de las fuentes fijadas por SHA-256 (`scripts/fetch_sources.py`) |
| `salida/`, `data/processed/` | piloto procesado | `generar_piloto_40.py`, `scripts/prepare_pilot_conditions.py`, `scripts/prepare_conditions_v2.py`, `scripts/measure_tokenization.py` |
| `data/study/samples_v1/` | muestras | `scripts/select_samples.py` |
| `data/study/reviews/` | anotación humana | `scripts/review_tool.py` |
| `data/study/prepared/v2.json`, `data/study/generated/v2/` | conjuntos procesados, referencias y tokenización | `scripts/prepare_study.py`, `scripts/run_study.py tokenization` |
| `experiments/v2/` | salidas de los modelos | `scripts/run_study.py infer` (GPU) |
| `results/study/v2/`, `results/analysis_v2/`, `results/exploratory_v2/` | evaluaciones y análisis | `scripts/run_study.py evaluate` / `analyze`, `exploratory/analisis_v2.py` |

Para armar el paquete desde una copia con todos los datos: `zip -r datos_segmentacion_numerica.zip fuentes fuentes_test salida data experiments/v2 results` (~240 MB sin comprimir).

## Objetivo

> ¿Cómo se relacionan las características de tokenización de los enunciados matemáticos con los errores de un LLM, y cuánto cambia su exactitud al modificar de forma controlada la presentación del mismo problema?

Se miden segmentación de números, consumo de tokens, exactitud, sensibilidad al formato, tipos de error, latencia y memoria GPU, comparando cuatro modelos preentrenados sin fine-tuning ni APIs comerciales, elegidos para que la segmentación de números varíe entre ellos.

Las transformaciones también alteran la familiaridad de la notación: **el diseño no identifica un efecto causal exclusivo del tokenizador**.

## Datos

| Conjunto | Desarrollo | Piloto | Evaluación prevista |
|---|---:|---:|---:|
| GSM8K | 7.473 | 30 | 400 |
| MATH (PRM800K) | 12.000 | 10 | 200 |
| **Total** | **19.473** | **40** | **600** |

El piloto usa semillas 2026 (MATH) y 2027 (GSM8K) y sobrerrepresenta números largos: no es una muestra poblacional ni tiene pesos de inclusión. GSM8K test y MATH-500 no están en el repositorio; el cruce de solapamientos está pendiente.

## Condiciones experimentales

| ID | Cambio | Ejemplo |
|---|---|---|
| O | Original | `12345` |
| B | Entero delimitado | `<num>12345</num>` |
| N | Comas de miles | `<num>12,345</num>` |
| D | Dígitos separados | `<num>1 2 3 4 5</num>` |
| W | Espacios dobles en prosa autorizada, tantos como tokens añade B al mismo problema | fuera de expresiones protegidas |

B, N y D usan los mismos números y delimitadores. W no se aplica sobre B/N/D. No se transforman decimales, fechas, fracciones, exponentes, identificadores ni notación ambigua. Los offsets son caracteres Unicode de Python, `[inicio, fin)`.

| Dataset | O | B | N | D | W |
|---|---:|---:|---:|---:|---:|
| GSM8K | 30 | 30 | 11 | 29 | 30 |
| MATH | 10 | 2 | 1 | 2 | 2 |
| **Total aplicable** | **40** | **32** | **12** | **31** | **32** |

Se conservan 200 variantes (`data/processed/conditions_v2`): 147 aplicables y 53 no aplicables, que no cuentan como aciertos ni errores. El piloto requiere hasta 588 generaciones textuales entre los cuatro modelos, más 86 de segmentación forzada (43 por modelo de bloques): 674 en total. Los controles recuperaron los 94 valores aprobados en B/N/D; W duplica 477 espacios. Son conteos de transformación, no de desempeño.

**W emparejada con B (conditions_v2).** En `conditions_v1`, W duplicaba todos los espacios autorizados (1.416): añadía ~35 tokens por problema, unas 3 veces lo que añade B, así que no servía como control de tamaño. En `conditions_v2` (`scripts/prepare_conditions_v2.py`, `src/transformations/w_matched.py`), W duplica solo k espacios, repartidos uniformemente entre los autorizados en v1. k es la media, sobre los cuatro tokenizadores, de los tokens que B añade a ese problema (`tokenization_v1`). Así, B − O y W − O añaden los mismos tokens, y solo difieren en si la perturbación toca los números. W solo es aplicable donde B lo es (32 problemas; los 8 de MATH sin enteros aprobados no tienen condición numérica con la que compararla). O, B, N y D son idénticas a v1. Resultado (`tokenization_v2`): en Qwen2.5, OLMo-2 y Llama-3.2, W − B queda en ±1 token en todos los problemas; en SmolLM2, que fusiona algunos espacios dobles en un token, W añade de media 1,25 tokens menos que B (máximo 7). `conditions_v1` se conserva y sigue verificándose en HEAD (`prepare_pilot_conditions.py --verify-dir`). `tokenization_v1` se conserva como registro histórico: se verifica en el commit `024942e`, pero no en HEAD, porque sus hashes incluyen `configs/inference.json`, que ahora apunta a v2.

### Brazos de segmentación forzada (S_R2L, S_1D)

Solo para OLMo-2 y Llama-3.2. El texto es **idéntico al de O**, carácter por carácter; lo único que cambia son los tokens con que se entregan al modelo los enteros aprobados en B (los mismos 94 valores verificados):

| ID | Esquema | `12345` | Tokens frente a O | Qué aísla |
|---|---|---|---|---|
| O | canónico, de izquierda a derecha | `123│45` | — | referencia |
| S_R2L | de derecha a izquierda, alineado con los miles | `12│345` | **los mismos** | alineación posicional con número de tokens y texto constantes |
| S_1D | un token por dígito | `1│2│3│4│5` | más | segmentación de un dígito, como en Qwen2.5/SmolLM2 |

Funcionamiento (`src/segmentation/`, `force_prompt` en `src/inference/runtime.py`): se renderiza la plantilla, se codifica con offsets y se exige que reproduzca exactamente los tokens de la plantilla; se sustituyen solo los tokens que cubren cada entero aprobado, tras comprobar que su segmentación canónica es L2R y que lo delimitan exactamente. Se exige que `decode` del prompt forzado sea idéntico al canónico. Cada resultado guarda `input_token_ids`, `canonical_input_token_ids`, `segmentation_scheme` y `forced_spans`. Los demás números (fechas, decimales, protegidos) conservan la tokenización canónica.

Un brazo es aplicable si cambia al menos un entero: S_R2L exige un entero de ≥4 dígitos cuya longitud no sea múltiplo de 3 (`123456` es igual en ambos sentidos); S_1D, uno de ≥2 dígitos. Piloto, por modelo:

| Dataset | S_R2L | S_1D |
|---|---:|---:|
| GSM8K | 11 | 29 |
| MATH | 1 | 2 |
| **Total aplicable** | **12** | **31** |

Doce casos S_R2L sirven para validar el código, no para estimar el efecto: la muestra final debe seleccionar deliberadamente enteros de ≥4 dígitos con longitud no múltiplo de 3. Las segmentaciones no canónicas son poco frecuentes en entrenamiento: S_R2L mezcla alineación con rareza; S_1D es también no canónica y ayuda a separar ambas, sin eliminar la confusión.

## Modelos

| Modelo | Revisión | Segmentación de números | Estado |
|---|---|---|---|
| `Qwen/Qwen2.5-1.5B-Instruct` | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` | un token por dígito | pesos no descargados |
| `HuggingFaceTB/SmolLM2-1.7B-Instruct` | `31b70e2e869a7173562077fd711b654946d38674` | un token por dígito | pesos no descargados |
| `allenai/OLMo-2-0425-1B-Instruct` | `48d788eca847d4d7548f375ad03d3c9312f6139e` | bloques de hasta 3 dígitos, de izquierda a derecha | pesos no descargados (~3 GB) |
| `meta-llama/Llama-3.2-1B-Instruct` | `9213176726f574b556790deb65791e0c5aa438b6` | bloques de hasta 3 dígitos, de izquierda a derecha | pesos no descargados (~2,5 GB); acceso restringido |

Segmentación verificada con el `tokenizer.json` de cada revisión. Con Qwen2.5 y SmolLM2, B, N y D producen exactamente la misma secuencia de tokens de dígitos en los 40 problemas del piloto: N y D solo añaden comas o espacios, así que en esos modelos miden sensibilidad al formato, no a la segmentación. OLMo-2 y Llama-3.2 cambian la segmentación entre condiciones:

| Condición | Texto | OLMo-2 / Llama-3.2 | Qwen2.5 / SmolLM2 |
|---|---|---|---|
| B | `12345` | `123│45` (desalineado con las unidades de mil) | `1│2│3│4│5` |
| N | `12,345` | `12│,│345` (alineado) | `1│2│,│3│4│5` |
| D | `1 2 3 4 5` | `1│ │2│ │3│ │4│ │5` | igual |

Papel de cada modelo en el diseño (las diferencias entre modelos confunden tokenizador con arquitectura, datos, tamaño y ajuste, así que no se usan como evidencia de segmentación):

1. **Evidencia principal — segmentación forzada en OLMo-2 y Llama-3.2 (ver «Brazos de segmentación forzada»).** El mismo texto se entrega con distintas secuencias de tokens: `12345` como `123│45` (canónica), `12│345` (alineada con los miles) o `1│2│3│4│5`. Ambos vocabularios contienen los 1.110 bloques de 1 a 3 dígitos y `decode` devuelve el texto idéntico, así que solo cambia la segmentación: mismo modelo, mismos pesos y misma notación. Las segmentaciones no canónicas son raras en entrenamiento; comparar los tres brazos permite separar alineación posicional de rareza, pero no eliminarla. Dos modelos con vocabularios distintos (~78 % compartido) y datos distintos permiten replicar el efecto.
2. **Controles negativos — Qwen2.5 y SmolLM2.** Solo tienen tokens de un dígito, así que B, N y D no pueden cambiar su segmentación: cualquier efecto de N o D en ellos es de formato. Si muestran el mismo efecto de N que OLMo-2 y Llama-3.2, la explicación por tokenización queda refutada. Dos controles permiten comprobar si el efecto de formato es similar entre modelos, condición para restarlo. Comparar efectos en escala log-odds: los niveles de exactitud difieren.
3. **Solo descriptivo — exactitud entre modelos.** Nunca se interpreta como efecto del tokenizador.

OLMo-2 también publica sus datos de entrenamiento, lo que permite comprobar la contaminación directamente.

Los modelos se definen en `configs/models.json`. La lista `models` de `configs/environment.json` queda congelada en los dos modelos originales porque ese archivo forma parte de los hashes de `conditions_v1`; `scripts/diagnose.py` (también incluido en esos hashes) solo inspecciona esos dos. `run_inference.py --check` sí informa sobre los cuatro.

Configuración en `configs/inference.json`: pesos congelados, `do_sample=false`, lote de uno, `max_new_tokens=1024`, contexto de `4096`, plantilla de chat oficial, `float16` en GPU y `float32` en CPU, atención `eager`, un modelo a la vez y sin truncamiento silencioso. `chat_template_kwargs` fija `date_string="26 Jul 2024"`: la plantilla de Llama 3.2 inserta la fecha del día si no se fija, lo que cambiaría los tokens de entrada entre días y rompería la reanudación y la reproducibilidad. Las plantillas que no usan esa variable la ignoran.

### Modelo a explorar: Phi-4-mini

`microsoft/Phi-4-mini-instruct` (revisión candidata `cfbefacb99257ffa30c83adab238a50856ac3083`, licencia MIT, sin acceso restringido) admite el mismo experimento de segmentación forzada: separa números en bloques de hasta 3 dígitos de izquierda a derecha y su vocabulario contiene los 1.110 bloques de 1 a 3 dígitos, incluidos los ceros iniciales (verificado el 2026-11-22 con su `tokenizer.json`).

Interés: es el candidato con el vocabulario más distinto (≈200 000 tokens; solo ~40 % compartido con OLMo-2 y ~46 % con Llama 3.2), de modo que sería la prueba más fuerte de que un efecto de segmentación no depende de un vocabulario concreto. No se incluye por ahora porque:

- **Tamaño:** 3,8 B parámetros, ≈7,7 GB de pesos en `float16` más caché; la VRAM disponible no está documentada.
- **Techo de exactitud:** Microsoft informa ≈88 % en GSM8K, frente a ≈44 % de Llama-3.2-1B. Cerca del techo, un cambio de formato apenas puede mover la exactitud y los efectos se subestiman; si se incluye, comparar en escala log-odds y por estratos de dificultad.
- **Tamaño distinto:** rompe la comparación entre modelos de ~1–1,5 B parámetros.

Candidatos descartados en la misma revisión: StableLM-2-1.6B-chat (tiene tokens de varios dígitos, pero su preprocesado separa siempre dígitos, así que nunca se entrenaron: forzarlos daría entradas no vistas), Granite-3.3-2B y Ministral-8B (un dígito por token), SmolLM3-3B (mismo conjunto de tokens que Llama 3.2: no aporta un vocabulario nuevo) y gpt-oss-20b (demasiado grande y con formato de razonamiento propio).

## Métricas de tokenización

`scripts/measure_tokenization.py` mide, con el tokenizador oficial de cada revisión fijada y sin pesos, cada variante aplicable de cada modelo; resultado en `data/processed/tokenization_v4/` (un JSONL por modelo y `manifest.json` con hashes y resúmenes por condición). Para cada entero aprobado, localizado en el texto de su variante (dentro de las etiquetas en B/N/D, desplazado en W), guarda sus tokens, dígitos por token, separadores (comas, espacios), tokens mixtos y **tokens que cruzan una frontera de miles** (`straddling_tokens`: en `123│45`, `123` mezcla miles y unidades; en `12│345`, ninguno). Por variante: tokens de entrada y del problema, ajuste al contexto y tokens con dígitos fuera de los enteros aprobados (fechas, decimales y otros protegidos). En S_R2L y S_1D usa la misma función que construye la entrada del modelo.

Piloto (14 enteros de ≥4 dígitos, todos de longitud no múltiplo de 3):

| Condición | OLMo-2 / Llama-3.2: dígitos por token | Cruces de miles | Qwen2.5 / SmolLM2 |
|---|---:|---:|---|
| O, B, W | 1,73 | 14 de 14 enteros largos | 1 dígito por token; 0 cruces en todas las condiciones |
| N | 1,85 | 0 (las comas realinean) | |
| D, S_1D | 1,00 | 0 | |
| S_R2L | 1,85 | 0, con los mismos tokens que O | |

Todos los prompts caben en el contexto: el mayor ocupa 336 tokens de los 3.072 disponibles para la entrada (4.096 − 1.024 reservados para la salida). W añade de media lo mismo que B (~15 tokens; ver «W emparejada con B»).

Son métricas de entrada, no de desempeño. `--verify-dir` recalcula todo y exige coincidencia exacta; como los hashes incluyen `scripts/run_inference.py` y el código de segmentación, cualquier cambio en ellos exige generar un `tokenization_v2` en lugar de editar el existente.

## Verificación

| Estado | Significado |
|---|---|
| `correct` | Coincidencia bajo las reglas documentadas. |
| `incorrect` | Discrepancia matemática determinada. |
| `indeterminate` | Extracción fallida, sintaxis no soportada, timeout u otro impedimento. |

**GSM8K:** referencia del marcador `####`, comparación de racionales exactos sin tolerancia. Predicción (plan v1.4): una etiqueta `<final>...</final>`, la última si hay varias o, sin etiqueta y si la respuesta no se cortó, el último número del texto; se admite un `$` inicial. Cada evaluación guarda la regla usada (`extraction`).
**MATH:** último `<final>...</final>` completo o último `\boxed{...}` completo, con SymPy, parser LaTeX y plazo externo de 10 segundos. No cubre toda la sintaxis MATH.

Inferencia y evaluación usan diarios SQLite separados, escritura incremental y reanudación con identidad verificada. No se sobrescriben resultados ni se repiten intentos inciertos. Un fallo de extracción no demuestra un error de razonamiento.

## Qué existe

- `fuentes/`: 7.473 problemas GSM8K y 12.000 MATH de entrenamiento (desarrollo). Los conjuntos de prueba (GSM8K test, MATH-500) **no** están en el repositorio, que es público: `scripts/fetch_sources.py` los descarga en `fuentes_test/` (ignorado) y verifica su SHA-256.
- `salida/`, `data/processed/`: piloto de 40 problemas, su revisión (hecha con IA), `conditions_v2/` (variantes vigentes, W emparejada con B) y `tokenization_v4/` (métricas vigentes). `conditions_v1/`, `tokenization_v1/`, `tokenization_v2/` y `tokenization_v3/` se conservan como registro histórico.
- `data/study/samples_v1/`: muestras A (600), B (1.427 candidatos), auditoría de desarrollo (50) y reparto de la revisión entre R1, R2 y R3; solo identificadores y hashes.
- `data/study/reviews/R1.jsonl`, `R2.jsonl`, `R3.jsonl`: borradores de revisión (pendientes), uno por revisor, sin texto de los enunciados.
- `docs/plan_de_analisis.md`: plan de análisis y preregistro v1.3.
- `src/`: transformaciones (bloqueadas por hash), segmentación forzada, inferencia, evaluación, análisis y estudio (`src/study/`).
- `scripts/`: ver «Cómo ejecutar» y `GUIA_DEL_EQUIPO.md`.
- `results/analysis_validation_v1/`: validación del análisis con simulación (superada).
- `tests/`: 260 pruebas.

## Pasos del estudio

Completados (detalle y reparto original en [`GUIA_DEL_EQUIPO.md`](GUIA_DEL_EQUIPO.md)): revisión humana de 2.035 problemas, conjuntos preparados `v2`, comprobación previa y piloto en GPU, congelación (`protocol-v1`, 2026-11-30), ejecución y evaluación de A y B (20.912 generaciones) y análisis confirmatorio. Pendientes exploratorios: libro de códigos de tipos de error y comprobación de contaminación de OLMo-2.

## Cómo ejecutar

Requiere Python 3.11. El lock fija Windows x64 con PyTorch CUDA 12.6; en otra plataforma, instalar `requirements.txt` con la rueda de PyTorch correspondiente al hardware.

```bash
python3.11 -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.lock.txt
pip check
```

Comprobaciones que no descargan modelos ni generan respuestas del estudio. Varias comparan hashes de código y solo pasan con la versión congelada (`git checkout protocol-v1`); ver [la nota sobre los docstrings](#nota-docstrings-añadidos-al-final-los-hashes-del-código-cambiaron):

```bash
python scripts/diagnose.py
python scripts/validate_pilot_review.py
python scripts/prepare_pilot_conditions.py --verify-dir data/processed/conditions_v1
python scripts/prepare_conditions_v2.py --verify-dir data/processed/conditions_v2
python scripts/run_inference.py --check
python scripts/measure_tokenization.py --verify-dir data/processed/tokenization_v4
python scripts/fetch_sources.py --check
python scripts/select_samples.py --verify-dir data/study/samples_v1
python scripts/review_tool.py status
python scripts/evaluate_results.py --check
python -m pytest tests -q
```

Las pruebas con tokenizadores reales (`tests/test_segmentation.py`) se omiten si los tokenizadores no están en la caché local de Hugging Face; para ejecutarlas, descargar solo los archivos del tokenizador de cada revisión fijada (`hf download <modelo> tokenizer.json tokenizer_config.json special_tokens_map.json config.json --revision <revisión>`; Llama-3.2 requiere sesión iniciada). `run_inference.py --check` muestra tareas y aplicables por modelo en el piloto: 200/147 para Qwen2.5 y SmolLM2, 280/190 para OLMo-2 y Llama-3.2.

`--check` del evaluador contrasta las 40 referencias consigo mismas: detecta incompatibilidades, no mide exactitud. Para guardar otra comprobación, usar un nombre de salida nuevo; la evidencia existente no se sobrescribe.

Ejecución directa del piloto (para el estudio, usar `scripts/run_study.py`, que fija rutas y reanuda; ver `GUIA_DEL_EQUIPO.md`):

```bash
python scripts/run_inference.py --execute --model Qwen/Qwen2.5-1.5B-Instruct --output-dir experiments/qwen_pilot_v1 --limit 1
python scripts/run_inference.py --execute --model Qwen/Qwen2.5-1.5B-Instruct --output-dir experiments/qwen_pilot_v1 --resume --limit 200
python scripts/evaluate_results.py --evaluate --input-db experiments/qwen_pilot_v1/results.sqlite3 --output-dir results/qwen_pilot_eval_v1
# Con los cuatro modelos evaluados (un --input por modelo):
python scripts/analyze_results.py --input experiments/qwen_pilot_v1/results.sqlite3 results/qwen_pilot_eval_v1/evaluation.sqlite3 [...] --output-dir results/pilot_analysis_v1
```

Cada modelo usa su propio directorio. Llama-3.2 es de acceso restringido: aceptar la licencia en https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct e iniciar sesión (`hf auth login`, en una terminal interactiva) antes de usar `--allow-download`. Sin pesos locales los comandos fallan de forma explícita; `--allow-download` habilita varios gigabytes de descarga.

**No ejecutar `generar_piloto_40.py` sobre la muestra existente:** puede sobrescribirla.

## Límites

- El diseño no aísla el tokenizador de la familiaridad de la notación.
- El piloto está enriquecido en números largos; no permite estimar exactitud poblacional sin ponderación.
- MATH aporta poco a H1 y H2: tras la revisión con borradores, solo ~8 problemas de MATH-500 son elegibles para S_R2L; la muestra B depende sobre todo de problemas de entrenamiento (análisis de sensibilidad solo con prueba en el plan, §6.5).
- El verificador no cubre toda la sintaxis MATH ni prueba todos los pasos de una solución.
- Los resultados y su interpretación están en [`docs/resultados_v2.md`](docs/resultados_v2.md) y en el artículo. Una diferencia no significativa no demuestra equivalencia.

Los artefactos incluyen hashes de datos y componentes. `.gitattributes` preserva los bytes originales para no invalidar esos controles.
