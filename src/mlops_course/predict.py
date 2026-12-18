"""Carga del modelo y predicción (en memoria y batch sobre CSV).

Uso batch, desde la raíz del proyecto:

    uv run python -m mlops_course.predict --input ejemplos/pacientes_nuevos.csv \
        --output reports/predicciones.csv

La salida es la entrada + probabilidad, clase, umbral, versión del modelo y, en
las filas no válidas, el motivo del error (columna `error`).
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from pydantic import ValidationError

from mlops_course.config import load_config, resolve_path, tracking_uri
from mlops_course.schemas import Paciente

# Las columnas de entrada salen del contrato (schemas.py), no de data.py:
# el servicio valida contra el mismo esquema en batch y en la API.
CAMPOS = list(Paciente.model_fields)


def load_model(cfg: dict) -> tuple[Any, dict]:
    """Carga el pipeline local y sus metadatos desde las rutas de la configuración.

    Solo cargar artefactos joblib generados por nosotros: deserializar un fichero
    no confiable puede ejecutar código.
    """
    # Cargamos la ruta del modelo y comprobamos si existe
    ruta_modelo = resolve_path(cfg["artefactos"]["modelo"])
    if not ruta_modelo.exists():
        raise FileNotFoundError(
            f"No existe {ruta_modelo}. Para ello tienes que entrenar antes un modelo."
        )

    # Deserializamos nuestro modelo
    modelo = joblib.load(ruta_modelo)

    # Leemos nuestros metadatos (JSON)
    ruta_metadatos = resolve_path(cfg["artefactos"]["metadatos"])

    if not ruta_metadatos.exists():
        raise FileNotFoundError(
            f"No existe {ruta_metadatos}. Para ello tienes que entrenar antes "
            "un modelo y generar sus metadatos."
        )

    with ruta_metadatos.open("r", encoding="utf-8") as f:
        metadatos = json.load(f)

    return modelo, metadatos


def load_registered_model(cfg: dict, version: str):
    """Carga una versión concreta del Model Registry de MLflow."""
    mlflow.set_tracking_uri(tracking_uri(cfg))
    uri = f"models:/{cfg['mlflow']['modelo_registrado']}/{version}"
    return mlflow.sklearn.load_model(uri)


def predict_df(model, df: pd.DataFrame, umbral: float) -> pd.DataFrame:
    """Devuelve `probabilidad` de enfermedad y clase `enfermedad` para cada fila.

    Las columnas se toman del propio pipeline (`feature_names_in_`), en el orden
    con el que se entrenó: scikit-learn exige ese mismo orden al predecir.
    """
    columnas = list(getattr(model, "feature_names_in_", CAMPOS))
    y_proba = model.predict_proba(df[columnas])[:, 1]
    y_pred = (y_proba >= umbral).astype(int)
    return pd.DataFrame({"probabilidad": y_proba, "enfermedad": y_pred}, index=df.index)


def validar_lote(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[int, str]]:
    """Valida un lote contra el contrato `Paciente`.

    - Columnas que faltan o sobran (incluido `target`): error de todo el lote,
      porque no se puede predecir ninguna fila con un esquema incorrecto.
    - Valores no admitidos: error solo de esa fila; el resto se predice.

    Returns:
        (filas válidas, {índice de fila: mensaje de error})

    Raises:
        ValueError: Si las columnas del CSV no coinciden con el contrato.
    """
    faltan = [c for c in CAMPOS if c not in df.columns]
    sobran = [c for c in df.columns if c not in CAMPOS]
    if faltan or sobran:
        raise ValueError(
            f"Columnas incorrectas. Faltan: {faltan or 'ninguna'}. "
            f"Sobran: {sobran or 'ninguna'}. Esperadas: {CAMPOS}"
        )

    # Los vacíos del CSV llegan como NaN; el contrato los espera como None.
    registros = df.astype(object).where(df.notna(), None).to_dict("records")
    errores = {}
    for indice, registro in zip(df.index, registros, strict=True):
        try:
            Paciente(**registro)
        except ValidationError as error:
            errores[indice] = "; ".join(
                f"{e['loc'][0]}: {e['msg']}" for e in error.errors()
            )
    return df.drop(index=list(errores)), errores


def registrar_inferencia(
    cfg: dict, origen: str, model_version: Any, n_registros: int, n_errores: int
) -> None:
    """Añade una línea JSON al registro de inferencia, SIN valores clínicos."""
    ruta = resolve_path(cfg["inferencia"]["log"])
    ruta.parent.mkdir(parents=True, exist_ok=True)
    entrada = {
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "origen": origen,
        "model_version": model_version,
        "n_registros": n_registros,
        "n_errores": n_errores,
    }
    with ruta.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entrada, ensure_ascii=False) + "\n")


def batch_predict(cfg: dict, entrada: Path, salida: Path) -> pd.DataFrame:
    """Scoring batch: lee un CSV, valida, predice y guarda el resultado."""
    modelo, metadatos = load_model(cfg)
    umbral = cfg["modelo"]["umbral"]

    df = pd.read_csv(entrada)
    validas, errores = validar_lote(df)

    # Si todas las filas son inválidas no hay nada que predecir: columnas vacías.
    prediccion = (
        predict_df(modelo, validas, umbral)
        if not validas.empty
        else pd.DataFrame(columns=["probabilidad", "enfermedad"], dtype=float)
    )
    # Unimos por índice: las filas con error quedan con NaN y se conserva el orden.
    df_resultado = df.join(prediccion)
    df_resultado["enfermedad"] = df_resultado["enfermedad"].astype("Int64")
    df_resultado["umbral"] = umbral
    df_resultado["model_version"] = metadatos["model_version"]
    df_resultado["error"] = pd.Series(errores, dtype="string")

    salida.parent.mkdir(parents=True, exist_ok=True)
    df_resultado.to_csv(salida, index=False)
    registrar_inferencia(
        cfg, "batch", metadatos["model_version"], len(df), len(errores)
    )

    print(
        f"{len(df)} filas procesadas: {len(validas)} predichas, "
        f"{len(errores)} con error -> {salida}"
    )
    return df_resultado


def main() -> None:
    parser = argparse.ArgumentParser(description="Predicción batch sobre un CSV")
    parser.add_argument("--entorno", default=None)
    parser.add_argument("--input", default="ejemplos/pacientes_nuevos.csv")
    parser.add_argument("--output", default="reports/predicciones.csv")
    args = parser.parse_args()
    cfg = load_config(args.entorno)
    try:
        resultado = batch_predict(
            cfg, resolve_path(args.input), resolve_path(args.output)
        )
    except (FileNotFoundError, ValueError) as error:
        # Error comprensible y código de salida != 0, sin traza de Python.
        sys.exit(f"ERROR: {error}")
    print(resultado.to_string(index=False))


if __name__ == "__main__":
    main()
