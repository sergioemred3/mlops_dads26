# Proyecto final MLOps — enfermedad cardíaca (Heart Disease)

Solución MLOps de alcance reducido para el caso **Heart Disease**: entrenar y guardar un
pipeline reproducible, registrar los experimentos, predecir por lotes y por HTTP con el
mismo artefacto, y analizar el drift de los datos de entrada.

```text
datos + hash ──▶ train (CV en train) ──▶ artefacto + MLflow ──▶ batch · API ──▶ log de inferencia
                                                                     └──────▶ drift (Evidently)
```

> **Autores:** Sergio del Olmo y Aitor Illán · **Rama:** `sergio` ·
> **Repositorio:** <https://github.com/sergioemred3/mlops_dads26> ·

## Datos

| | |
|---|---|
| Fuente | [UCI Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease), subconjunto Cleveland. Janosi, Steinbrunn, Pfisterer y Detrano (1989), <https://doi.org/10.24432/C52P4X> |
| Licencia | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Fichero | [`data/alt/heart_disease.csv`](data/alt/heart_disease.csv) · diccionario en [`data/alt/README.md`](data/alt/README.md) |
| SHA-256 | `6d2db9bce9b8181df4f149b4ed34d8873682e093026bcb52e86eae1e8b7fdd58` |
| Objetivo | `target` binario: 0 = ausencia (etiqueta original 0), 1 = presencia (etiqueta original > 0) |

`train.py` **verifica el hash antes de entrenar** (`data.verificar_hash`) y lo guarda en
los metadatos del modelo; si el CSV cambia, el entrenamiento se detiene.

**EDA** ([`notebooks/eda_heart_disease.ipynb`](notebooks/eda_heart_disease.ipynb)):
303 filas, 13 predictoras + `target`, ningún código fuera del diccionario; ausentes solo en
`ca` (4) y `thal` (2), que se **imputan dentro del pipeline** (mediana / moda, ajustadas
solo con train); **0 duplicados** (exactos y en las predictoras), por lo que ningún
paciente queda a la vez en train y test; clases 164 / 139 (≈ 54/46). `ca` se trata como
**numérica** (recuento ordinal 0-3, según el diccionario) y el resto de códigos
como **categóricas**.

**Partición:** 80/20 estratificada con semilla 42 → **242 / 61 filas**, con un 45,9 % de
clase positiva en ambas. No hay validación fija: con 303 filas dejaría unos 49 casos.
Las configuraciones se comparan con **validación cruzada estratificada (5 pliegues) solo
en train**; test se registra en cada run, como en clase, pero **no se usa para elegir**.

## Estructura

```text
.
├── README.md                   # este fichero: informe, comandos y mapa del proyecto
├── pyproject.toml · uv.lock    # Python 3.12 y dependencias con versiones fijadas
├── configs/                    # parámetros y rutas (nada de rutas absolutas en el código)
│   ├── dev.yaml                #   la que se usa por defecto (modelo final)
│   ├── preprod.yaml            #   otro entorno (--entorno preprod)
│   └── example.yaml            #   plantilla documentada
├── data/alt/                   # dataset, diccionario y metadata.json con el hash
├── ejemplos/                   # entradas de ejemplo para el batch (válidas e inválidas)
├── notebooks/
│   └── eda_heart_disease.ipynb # EDA breve
├── src/mlops_course/
│   ├── config.py               #   carga configs/<entorno>.yaml y resuelve rutas
│   ├── data.py                 #   variables, verificación del hash y partición 80/20
│   ├── models.py               #   pipeline (imputación + escalado/one-hot + modelo) y factory
│   ├── train.py                #   CV en train, búsqueda, MLflow, artefacto y metadatos
│   ├── experimentos.py         #   registro estructurado CSV/JSON exportado desde MLflow
│   ├── schemas.py              #   contrato de entrada/salida (Pydatic)
│   ├── predict.py              #   carga del artefacto, batch y registro de inferencia
│   ├── api.py                  #   API FastAPI: POST /predict y GET /health
│   ├── visualization.py        #   matrices de confusión (Plotly)
│   └── monitoring.py           #   referencia vs ventana actual e informe de drift
├── tests/                      # 31 tests (pytest)
├── reports/                    # registro de experimentos, figuras e informes de drift
├── logs/inferencia.jsonl       # registro de inferencia (sin valores clínicos)
└── artifacts/                  # (se genera) modelo y metadatos — ignorado por Git
```

## Preparar el entorno

Requisitos: uv y Git. uv descarga Python 3.12 (fijado en
`.python-version`) e instala las versiones exactas de `uv.lock`.

```bash
git clone https://github.com/sergioemred3/mlops_dads26.git
cd mlops_dads26
git switch sergio
uv sync
```

## Comandos

A ejecutarse desde la raíz del proyecto y en este orden: el batch, la API, el
drift y parte de los tests necesitan el modelo entrenado.

| Paso | Comando | Resultado |
|---|---|---|
| 1. Entrenar | `uv run python -m mlops_course.train --busqueda` | Modelo final en `artifacts/` y run registrado en MLflow |
| 2. Registro | `uv run python -m mlops_course.experimentos` | `reports/experimentos.csv` y `.json`. En una copia recién clonada se regenera con los runs de tu MLflow local; el registro versionado corresponde a los 6 runs originales |
| 3. Batch | `uv run python -m mlops_course.predict --input ejemplos/pacientes_nuevos.csv` | `reports/predicciones.csv` |
| 4. API | `uv run uvicorn mlops_course.api:app --host 127.0.0.1 --port 8000` | API en <http://127.0.0.1:8000/docs> |
| 5. Drift | `uv run python -m mlops_course.monitoring simular --escenario covariables` y después `... informe --escenario covariables` (igual con `estable`) | `reports/drift_report_<escenario>.html` y `drift_resumen_<escenario>.json` |
| 6. Tests | `uv run pytest` | 31 tests |
| MLflow | `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001 --workers 1` | Runs en <http://127.0.0.1:5001> |
| Estilo | `uv run ruff check .` y `uv run ruff format --check .` | Lint y formato |

Sin `--busqueda`, `train` usa los parámetros fijos de `configs/dev.yaml`; `--run-name`
permite dar nombre al run. `--entorno preprod` (o `APP_ENV=preprod`) cambia de
configuración.

## Experimentos y resultados

Cada configuración se fijó en `configs/dev.yaml`, **se hizo commit y después se
entrenó**; así cada run queda ligado al commit exacto que lo generó. Registro completo en
[`reports/experimentos.csv`](reports/experimentos.csv) (también en JSON).

| Run | Versión | Commit | CV recall | CV precisión | CV AUC | Test recall | Test AUC |
|---|---|---|---|---|---|---|---|
| `dummy` (línea base) | 4 | `d2fde23` | 0,000 | 0,000 | 0,500 | 0,000 | 0,500 |
| `regresion_logistica` (C=1) | 5 | `2ce4135` | 0,784 | 0,878 | 0,906 | 0,929 | 0,958 |
| `regresion_logistica-busqueda` | 6 | `2ce4135` | **0,819** | 0,848 | 0,907 | 0,929 | 0,958 |
| `random_forest` (300 árboles) | 7 | `7e6fc91` | 0,765 | 0,822 | 0,888 | 0,929 | 0,939 |
| `random_forest-busqueda` | 8 | `20f0001` | 0,792 | 0,810 | 0,897 | 0,893 | 0,952 |
| **`regresion_logistica-busqueda` (modelo final)** | **9** | `b68b513` | **0,819** | 0,848 | 0,907 | 0,929 | 0,958 |

**Métrica principal: recall de la clase positiva.** Un falso negativo es un paciente
enfermo que no se detecta, el error más costoso en un cribado. La precisión se vigila como
control: sin ella, un modelo que marcara a todos como enfermos tendría recall 1.

**Regla de selección:** mayor *CV recall*, siempre que la precisión no se desplome. Gana la
regresión logística con búsqueda (`C=1`, `class_weight=balanced`): frente a la misma sin
búsqueda gana 3,5 puntos de recall a cambio de 3 de precisión; en train (aprox. 111 enfermos)
equivale a **unos 4 enfermos más detectados por unas 4 falsas alarmas más**, un
intercambio favorable si un falso negativo cuesta más que un falso positivo. El random
forest no mejora a la regresión logística en recall. La línea
base (`DummyClassifier`) no detecta ningún enfermo (recall 0, AUC 0,5): todo lo que
supera eso lo aporta el modelo.

**Evaluación final en test (61 pacientes, umbral 0,5):** recall 0,929 · precisión 0,8125 ·
F1 0,867 · AUC 0,958 · accuracy 0,869.

| | Predicho: sano | Predicho: enfermo |
|---|---|---|
| **Real: sano (33)** | 27 | 6 falsas alarmas |
| **Real: enfermo (28)** | **2 no detectados** | 26 detectados |

![Matriz de confusión en test](reports/figuras/matriz_confusion.png)
![Curva ROC en test](reports/figuras/curva_roc.png)

## Trazabilidad

`artifacts/metadata.json` relaciona el artefacto con su configuración, datos y código:

```json
{
  "model_version": 9,
  "mlflow_run_id": "6b5336faafa44f2baaeca517b3ecc682",
  "run_name": "regresion_logistica-busqueda",
  "parametros": {"clasificador__C": 1.0, "clasificador__class_weight": "balanced"},
  "umbral": 0.5,
  "datos_sha256": "6d2db9bc…7fdd58",
  "git_commit": "b68b5132629d98f832c7a43a728e374994b8d0b3",
  "git_cambios_sin_commit": false
}
```

Los mismos datos (hash, commit y si había cambios sin commit) se guardan como *tags* de
cada run de MLflow, junto con la configuración, las métricas `cv_*` y `test_*`, las
matrices de confusión y la curva ROC. El registro CSV/JSON **solo exporta runs entrenados
sin cambios pendientes de commit**, los únicos reproducibles: para repetir uno,
`git switch --detach <commit>` y el mismo comando de `train`.

## Inferencia y errores

Batch y API usan **el mismo artefacto** (no se reentrena al predecir) y **el mismo
contrato** (`schemas.Paciente`): 13 campos obligatorios, códigos categóricos cerrados
(p. ej. `cp ∈ {1, 2, 3, 4}`), rangos plausibles, `ca` y `thal` admiten `null` (el pipeline
los imputa) y se rechaza cualquier campo extra, incluido `target`.

**Batch.** Si faltan o sobran columnas, se rechaza el lote entero con un mensaje que las
enumera. Si una fila tiene un valor no admitido, solo esa fila queda sin predicción, con
el motivo en la columna `error`; el resto se predice y se conserva el orden de entrada.

`uv run python -m mlops_course.predict --input ejemplos/pacientes_invalidos.csv` →
`4 filas procesadas: 2 predichas, 2 con error`. La salida es la entrada más estas columnas
(extracto):

| Fila | `probabilidad` | `enfermedad` | `error` |
|---|---|---|---|
| 1 | 0,188 | 0 | |
| 2 | | | `cp: Input should be 1, 2, 3 or 4` |
| 3 | | | `age: Input should be less than or equal to 100; thal: Input should be 3, 6 or 7` |
| 4 | 0,104 | 0 | |

**API.** Ejemplo válido (primera fila de `ejemplos/pacientes_nuevos.csv`):

```json
POST /predict
{"age": 63, "sex": 1, "cp": 1, "trestbps": 145, "chol": 233, "fbs": 1, "restecg": 2,
 "thalach": 150, "exang": 0, "oldpeak": 2.3, "slope": 3, "ca": 0, "thal": 6}

200 → {"enfermedad": 0, "probabilidad": 0.188, "umbral": 0.5, "model_version": 9}
```

La probabilidad coincide con la del batch para el mismo paciente. Ejemplo inválido
(`"age": 150, "cp": 5`):

```json
422 → {"detail": [   (extracto)
  {"loc": ["body", "age"], "msg": "Input should be less than or equal to 100", "input": 150},
  {"loc": ["body", "cp"],  "msg": "Input should be 1, 2, 3 or 4", "input": 5}]}
```

Sin artefacto, la API arranca igualmente y `/health` y `/predict` responden **503** con el
motivo (`No existe …/artifacts/model.joblib. Para ello tienes que entrenar antes un
modelo.`).

En PowerShell: `Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict
-ContentType "application/json" -Body '<json>'` (o desde <http://127.0.0.1:8000/docs>).

**Registro de inferencia** (`logs/inferencia.jsonl`): una línea por ejecución batch o
petición a la API, **sin ningún valor clínico**:

```json
{"fecha": "2026-12-21T16:52:46", "origen": "api", "model_version": 9, "n_registros": 1, "n_errores": 0}
```

## Monitorización y drift

- **Referencia:** la partición de train (242 filas).
- **Ventana actual:** una **copia** de test (61 filas, sin `target`), **sin remuestrear**.
   Ni el dataset original ni el test de evaluación se modifican.
- **Escenarios:** `estable`, la copia sin cambios, que actúa como **control**; y
  `covariables`, con un **cambio controlado** definido en `configs/dev.yaml`:
  `age` +10 años y `thalach` −15 lpm (población atendida más envejecida, con menor
  frecuencia cardíaca máxima).
- **Método y criterio:** valores por defecto de `DataDriftPreset` de Evidently. Con menos
  de 1.000 filas de referencia aplica Kolmogorov-Smirnov a las numéricas, chi-cuadrado a
  las categóricas (y a `ca`) y Z-test a las binarias; **drift si p < 0,05**. Drift del
  conjunto si se desvía al menos el 50 % de las columnas. También se vigila la
  probabilidad predicha (*prediction drift*).

| Columna | `estable` (control) | `covariables` | Lectura |
|---|---|---|---|
| `age` | ok (p = 0,81) | **drift** (p < 0,001) | Cambio introducido, detectado |
| `thalach` | ok (p = 0,95) | **drift** (p < 0,001) | Cambio introducido, detectado |
| `chol`, `ca`, `thal`, `restecg` | drift | drift | Ruido de muestreo |
| probabilidad predicha | ok (p = 0,32) | ok (p = 0,29) | Media 0,477 → 0,550: sin *prediction drift* |
| Columnas con drift | 4/14 | 6/14 | Ningún escenario alcanza el 50 % |

Informes: [`drift_report_covariables.html`](reports/drift_report_covariables.html) y
[`drift_report_estable.html`](reports/drift_report_estable.html)

**Interpretación.**

1. **El cambio controlado se detecta:** `age` y `thalach` pasan de "ok" a drift claro.
2. **Con muestras pequeñas hay falsos positivos.** En el control ya se marcan 4 columnas:
   en `restecg`, el valor 1 aparece 1 vez en train y 3 en test, y con frecuencias tan bajas
   el chi-cuadrado da p casi igual 0 sin cambio real; además, con 14 contrastes a p < 0,05 es
   esperable que alguno salte por azar.
3. **Drift no equivale a pérdida de rendimiento.** Las entradas cambian, pero la
   probabilidad predicha apenas se mueve.

## Tests

`uv run pytest` ejecuta **31 tests**.

| Fichero | Qué comprueba |
|---|---|
| `test_schemas.py` | Contrato: acepta el ejemplo válido y `null` en `ca`/`thal`; rechaza códigos y rangos no admitidos, campos ausentes, campos extra y `target` |
| `test_artefacto.py` | **Carga del pipeline** guardado y sus metadatos; **predicción válida**, con ausentes y reproducible |
| `test_api.py` | `/health` 200; `/predict` válido 200; **inválido 422** con los campos señalados; sin modelo 503; registro de la inferencia sin escribir en el log real |
| `test_predict.py` | Batch: lote con `target` o con columnas ausentes rechazado; fila inválida aislada. Coherencia entre contrato y variables del modelo |
| `test_ejemplo.py` | Pipeline con datos sintéticos, imputación, categorías nuevas y configuración sin rutas absolutas |

## Decisiones, limitación y siguiente paso

**Decisiones principales:** partición 80/20 con validación cruzada en train en lugar de una
validación fija de 49 casos; recall como métrica principal con la precisión como control;
`ca` como numérica. imputación dentro del pipeline; un único contrato para batch y API; 
y, en drift, una copia del test sin remuestrear con un control.

**Limitación hallada:** el tamaño de la muestra. Con 303 pacientes de un único centro y
un test de 61, las métricas tienen mucha variabilidad (en test, cada paciente mueve el
recall unos 3,6 puntos), los contrastes de drift dan falsos positivos y el umbral de
decisión se ha dejado en 0,5 sin ajustar.

**Siguiente paso:** ajustar el umbral de decisión con validación cruzada en train según el
coste relativo de falsos negativos y falsos positivos, registrándolo como un run más en
MLflow y documentando el nuevo equilibrio FN/FP.

## Organización del trabajo

Inicialmente se repartieron las tareas de este modo: Aitor, análisis exploratorio, preparación
de los datos, entrenamiento, validación cruzada y evaluación; Sergio, registro de
experimentos con MLflow, inferencia batch, API con FastAPI, monitorización de drift y
gestión de artefactos y metadatos; y, de forma compartida, el repositorio, los tests, la
integración, la documentación y la demo.

Durante el desarrollo, acordamos que cada integrante desarrollara la solución
completa en su propia rama para que ambos dominaran todo el flujo.
Esta rama contiene el desarrollo completo de **Sergio**; el historial de commits refleja la
autoría. En cualquier caso, ambos conocemos el funcionamiento general del proyecto y sus
principales decisiones técnicas.

## Reglas del proyecto

- **No se suben** a Git: `.venv/`, `artifacts/`, `mlflow.db`, `mlruns/`, secretos ni
  datos personales (ya están en `.gitignore`).
- **No se modifica** `uv.lock`: las versiones están fijadas.
- Los artefactos `joblib` solo se cargan si los ha generado el propio proyecto.
- **Un commit por cada cambio de configuración, antes de entrenar**, para que cada run sea
  reproducible desde su commit.
