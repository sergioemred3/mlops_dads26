"""Entrenamiento del modelo de abandono.

Uso (desde la raíz del proyecto):

    uv run python -m mlops_course.train               # baseline
    uv run python -m mlops_course.train --busqueda    # sesión 2: GridSearchCV acotado
    APP_ENV=preprod uv run python -m mlops_course.train
"""

import argparse
import json
from datetime import datetime
from typing import Any

import joblib
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from mlops_course.config import load_config, resolve_path, tracking_uri
from mlops_course.data import load_data, split_data, x_y
from mlops_course.models import build_pipeline
from mlops_course.visualization import plot_confusion_matrix


def evaluate(model: Pipeline, X: pd.DataFrame, y: pd.Series, umbral: float) -> dict:
    """Métricas de clasificación con el umbral de decisión configurado."""
    # Calcular la probabilidad de la clase 1 con predict_proba, aplicar el
    # umbral y devolver un dict con roc_auc, f1, precision, recall y accuracy.
    y_prob = model.predict_proba(X)[:, 1]
    y_pred = (y_prob >= umbral).astype(int)

    dict_metricas = {
        "roc_auc": roc_auc_score(y, y_prob),
        "f1": f1_score(y, y_pred),
        "precision": precision_score(y, y_pred, zero_division=0),
        "recall": recall_score(y, y_pred),
        "accuracy": accuracy_score(y, y_pred),
    }

    return dict_metricas


def save_artifacts(model: Pipeline, metadatos: dict[str, Any], cfg: dict) -> None:
    """Guarda el pipeline (joblib) y sus metadatos (JSON) en `artifacts/`."""
    # Crear la carpeta si no existe, guardar el modelo con joblib.dump en
    # cfg["artefactos"]["modelo"] y los metadatos con json.dump en
    # cfg["artefactos"]["metadatos"]. Usa resolve_path para las rutas.
    # Serializamos nuestro modelo
    ruta_modelo = resolve_path(cfg["artefactos"]["modelo"])
    ruta_modelo.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, filename=ruta_modelo)

    # Guardamos nuestros metadatos
    ruta_metadatos = resolve_path(cfg["artefactos"]["metadatos"])

    with ruta_metadatos.open("w", encoding="utf-8") as f:
        json.dump(metadatos, f, indent=2, ensure_ascii=False)

    print(f"Modelo guardado en {ruta_modelo} y metadatos en {ruta_metadatos}")


def search(cfg: dict, train: pd.DataFrame) -> tuple[Pipeline, dict, float]:
    """Búsqueda acotada de hiperparámetros con validación cruzada SOLO sobre train."""
    # TODO S2: crear un GridSearchCV con build_pipeline(...), param_grid,
    # cv=StratifiedKFold(..., shuffle=True, random_state=semilla) y scoring
    # tomados de cfg["busqueda"]. Ajustarlo SOLO con train y devolver
    # (best_estimator_, best_params_, best_score_).

    # Obtenemos las variables independientes y el target del conjunto de datos
    # de entrenamiento
    X_train, y_train = x_y(train)

    # Cargamos la configuración de búsqueda de hiperparámetros
    busqueda = cfg["busqueda"]

    # Creamos el pipeline
    modelo = build_pipeline(cfg["modelo"]["tipo"], cfg["modelo"]["parametros"])

    # Creamos nuestro grid search
    grid_search = GridSearchCV(
        estimator=modelo,
        param_grid=busqueda["param_grid"],
        scoring=busqueda["scoring"],
        # cv=busqueda["cv"],
        cv=StratifiedKFold(
            n_splits=busqueda["cv"], shuffle=True, random_state=cfg["semilla"]
        ),
        n_jobs=-1,
    )

    grid_search.fit(X_train, y_train)

    # Mostramos los resultados y los devolvemos
    print(f"Mejor resultado de {busqueda['scoring']}: {grid_search.best_score_:.4f}")
    print(f"Mejores hiperparámetros: {grid_search.best_params_}")

    return (
        grid_search.best_estimator_,
        grid_search.best_params_,
        grid_search.best_score_,
    )


def log_to_mlflow(
    cfg: dict,
    model: Pipeline,
    params: dict,
    metricas: dict[str, float],
    X_ejemplo: pd.DataFrame,
    run_name: str,
    lista_graficos: list,
) -> tuple[str, str]:
    """Registra parámetros, métricas y modelo. Devuelve (run_id, versión registrada)."""
    # TODO S2: set_tracking_uri(tracking_uri(cfg)), set_experiment, y dentro de
    # mlflow.start_run(run_name=...): log_params, log_param("umbral", ...),
    # log_metrics, log_dict(cfg, "config.yaml") y mlflow.sklearn.log_model(...,
    # name="model", input_example=X_ejemplo, registered_model_name=...,
    # serialization_format="cloudpickle"). Devolver (run_id, versión registrada).

    # Indicamos cuál es la BBDD a utilizar de MLflow
    mlflow.set_tracking_uri(tracking_uri(cfg))

    # Seteamos el experimento (proyecto, caso de uso, etc. Ejemplo: iris, churn,
    # lo que sea) sobre el que vamos a trabajar
    mlflow.set_experiment(cfg["mlflow"]["experimento"])

    # Hacemos log del modelo que acabamos de entrenar
    with mlflow.start_run(run_name=run_name) as run:
        # Hiperparámetros y otros valores de configuración
        mlflow.log_params(params)
        (mlflow.log_param("umbral", cfg["modelo"]["umbral"]),)

        # Guardamos las métricas
        mlflow.log_metrics(metricas)

        # Guardamos nuestro fichero de configuración
        mlflow.log_dict(cfg, "config.yaml")

        # Guardamos el modelo entrenado en MLflow
        model_info = mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=X_ejemplo,
            registered_model_name=cfg["mlflow"]["modelo_registrado"],
            serialization_format="cloudpickle",
        )

        # Registramos la matriz de confusión
        for grafico in lista_graficos:
            # Generamos la ruta completa donde se guardará la imagen del gráfico
            ruta_imagen = resolve_path(f"artifacts/{grafico['nombre']}")

            # Guardamos la figura en la ruta generada
            if grafico["formato"] == "png":
                grafico["archivo"].savefig(ruta_imagen)  # Matplotlib
            elif grafico["formato"] == "html":
                grafico["objeto_python"].write_html(
                    ruta_imagen
                )  # Plotlygrafico["archivo"].savefig(ruta_imagen)

            mlflow.log_figure(grafico["objeto_python"], f"graficos/{grafico['nombre']}")

        # Guardamos la estructura del dataset (aparecerá en el apartado Dataset)
        dataset = mlflow.data.from_pandas(X_ejemplo)
        mlflow.log_input(dataset, context="training")

        # Guardamos una foto de los datos tanto en Parquet como CSV
        # Se verán en "Artifacts"
        mlflow.log_table(X_ejemplo, "datasets/muestra_churn.parquet")
        mlflow.log_artifact("./data/churn.csv", "datasets")

        # Etiquetamos la ejecución
        mlflow.set_tags({"entorno": cfg["entorno"], "tipo": cfg["modelo"]["tipo"]})

    # Obtenemos el run_id y la versión registrada
    run_id = run.info.run_id
    version = model_info.registered_model_version

    return run_id, version


def generar_matriz_confusion_png(y_true, y_pred, labels=(0, 1), porcentajes=False):
    """Genera y muestra una matriz de confusión.

    Args:
        y_true (_type_): Valores verdaderos.
        y_pred (_type_): Valores predichos.
        labels (list, optional): Etiquetas de las clases. Defaults to [0, 1].
        porcentajes (bool, optional): Si es True, normaliza la matriz a porcentajes.
            Defaults to False.

    Returns:
        ConfusionMatrixDisplay: Objeto de visualización de la matriz de confusión.
    """

    # Determinamos si la matriz de confusión se normaliza a porcentajes o no.
    if porcentajes:
        normalize = "true"
    else:
        normalize = None

    # Calculamos la matriz de confusión y generamos la visualización.
    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize=normalize)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)

    # Descomentar la línea para mostrar
    fig = Figure()
    ax = fig.subplots()
    disp.plot(ax=ax, cmap=plt.cm.Blues)

    return fig


def main() -> None:

    # Generamos los diferentes argumentos que recibirá nuestro script
    print("hola clase!! :)")
    parser = argparse.ArgumentParser(description="Entrena el modelo de abandono")
    parser.add_argument("--entorno", default=None, help="dev | preprod (o APP_ENV)")
    parser.add_argument("--busqueda", action="store_true", help="GridSearchCV acotado")
    args = parser.parse_args()

    # Cargar la configuración
    cfg = load_config(args.entorno)
    print(f"El parametro es: {args.busqueda}")

    # Cargar los datos y dividir en train, validación y test
    df = load_data(resolve_path(cfg["datos"]["ruta"]), es_entrenamiento=True)
    train, val, test = split_data(
        df,
        test_size=cfg["datos"]["test_size"],
        val_size=cfg["datos"]["val_size"],
        semilla=cfg["semilla"],
    )
    print(f"Filas -> train: {len(train)}, validación: {len(val)}, test: {len(test)}")
    X_train, y_train = x_y(train)
    umbral = cfg["modelo"]["umbral"]

    if args.busqueda:
        model, params, cv_score = search(cfg, train)
        run_name = "busqueda-grid"
    else:
        model = build_pipeline(cfg["modelo"]["tipo"], cfg["modelo"]["parametros"])
        model.fit(X_train, y_train)
        params = cfg["modelo"]["parametros"]
        run_name = "prueba_3"
        cv_score = None

    metricas = {f"val_{k}": v for k, v in evaluate(model, *x_y(val), umbral).items()}
    # El test se mira una vez, con el modelo ya elegido; no se usa para seleccionar.
    metricas |= {f"test_{k}": v for k, v in evaluate(model, *x_y(test), umbral).items()}
    if cv_score is not None:
        metricas["cv_mejor_score"] = cv_score
    for nombre, valor in metricas.items():
        print(f"  {nombre}: {valor:.4f}")

    # Obtenemos el conjunto de datos de validación separado en X e y
    X_val, y_val = x_y(val)

    # Predecimos con el conjunto de datos de validación
    y_val_pred = (model.predict_proba(X_val)[:, 1] >= umbral).astype(int)

    # Generamos la matriz de confusión para la validación
    # Usamos la función de la matriz de confusión que hemos hecho en clase
    # y genera archivos PNG
    matriz_confusion_png = generar_matriz_confusion_png(y_val, y_val_pred)
    matriz_confusion_porcentajes_png = generar_matriz_confusion_png(
        y_val, y_val_pred, porcentajes=True
    )

    # Usamos la función del módulo visualization.py que genera las matrices
    # con Plotly
    # Estas matrices se generan en HTML (son interactivas)
    matriz_confusion_html = plot_confusion_matrix(y_val, y_val_pred)
    matriz_confusion_porcentajes_html = plot_confusion_matrix(
        y_val, y_val_pred, normalize="true"
    )

    lista_graficos = [
        {
            "nombre": "matriz_confusion.png",
            "formato": "png",
            "objeto_python": matriz_confusion_png,
        },
        {
            "nombre": "matriz_confusion_porcentajes.png",
            "formato": "png",
            "objeto_python": matriz_confusion_porcentajes_png,
        },
        {
            "nombre": "matriz_confusion.html",
            "formato": "html",
            "objeto_python": matriz_confusion_html,
        },
        {
            "nombre": "matriz_confusion_porcentajes.html",
            "formato": "html",
            "objeto_python": matriz_confusion_porcentajes_html,
        },
    ]

    # Registramos el modelo y sus métricas en MLflow, obteniendo el run_id
    # y la versión del modelo.
    run_id, version = log_to_mlflow(
        cfg,
        model,
        params,
        metricas,
        X_train.head(5),
        run_name,
        lista_graficos=lista_graficos,
    )

    metadatos = {
        "model_version": version,
        "mlflow_run_id": run_id,
        "run_name": run_name,
        "tipo": cfg["modelo"]["tipo"],
        "parametros": params,
        "umbral": umbral,
        "entorno": cfg["entorno"],
        "entrenado_en": datetime.now().isoformat(timespec="seconds"),
        "metricas": metricas,
    }
    save_artifacts(model, metadatos, cfg)

    # Cargamos el modelo ya serializado, hay dos opciones
    ## Opción 1:
    ## Recargar el artefacto con joblib.load y comprobar con np.allclose
    ## que predict_proba sobre validación coincide con el modelo en memoria.
    ruta_modelo = resolve_path(cfg["artefactos"]["modelo"])
    modelo_recuperado = joblib.load(ruta_modelo)
    assert np.allclose(
        modelo_recuperado.predict_proba(X_val), model.predict_proba(X_val)
    )

    ## Opción 2:
    ## Recuperamos el modelo de aquellos que se ha registrado en MLflow
    modelo_recuperado = mlflow.sklearn.load_model(
        f"models:/{cfg['mlflow']['modelo_registrado']}/{version}"
    )
    assert np.allclose(
        modelo_recuperado.predict_proba(X_val), model.predict_proba(X_val)
    )

    # Hacemos la predicción sobre el conjunto de validación con el modelo recuperado
    df_resultado_val = modelo_recuperado.predict(X_val)
    print(df_resultado_val)
    print(f"Modelo del run {run_id} recuperado y verificado.")


if __name__ == "__main__":
    main()
