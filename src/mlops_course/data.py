"""Carga, validación y partición de datos del caso Heart Disease (Cleveland)."""

import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# Tipos según el diccionario de data/alt/README.md: `ca` es discreta (0-3), por
# eso va con las numéricas; el resto de códigos son categóricos.
NUMERICAS = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
CATEGORICAS = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]
FEATURES = NUMERICAS + CATEGORICAS
TARGET = "target"

CATEGORIAS = {
    "sex": [0, 1],
    "cp": [1, 2, 3, 4],
    "fbs": [0, 1],
    "restecg": [0, 1, 2],
    "exang": [0, 1],
    "slope": [1, 2, 3],
    "thal": [3, 6, 7],
}


def verificar_hash(ruta_csv: str | Path, ruta_metadatos: str | Path) -> str:
    """Comprueba que el CSV es el facilitado por el profesor.

    Calcula el SHA-256 del CSV y lo compara con `csv_sha256` del metadata.json.

    Returns:
        El hash verificado, para guardarlo en los metadatos del modelo.

    Raises:
        ValueError: Si el hash no coincide (el CSV se ha modificado).
    """
    hash_csv = hashlib.sha256(Path(ruta_csv).read_bytes()).hexdigest()
    with Path(ruta_metadatos).open("r", encoding="utf-8") as f:
        hash_esperado = json.load(f)["csv_sha256"]
    if hash_csv != hash_esperado:
        raise ValueError(
            f"El hash de {ruta_csv} ({hash_csv}) no coincide con el de "
            f"{ruta_metadatos} ({hash_esperado}): el CSV se ha modificado."
        )
    return hash_csv


def load_data(ruta: str | Path, es_entrenamiento: bool = True) -> pd.DataFrame:
    """Lee el CSV y comprueba que contiene las columnas esperadas.
    Args:
        ruta: Ruta al archivo CSV.
        es_entrenamiento: Indica si los datos que se cargan son de entrenamiento
            (contendrán el target). Por defecto es True.

    Returns:
        DataFrame con los datos cargados.
    """
    df = pd.read_csv(ruta)

    # Comprobamos las columnas faltantes si es para entrenamiento o prediccion
    if es_entrenamiento:
        lista_columnas = [*FEATURES, TARGET]
    else:
        lista_columnas = [*FEATURES]

    columnas_faltantes = [c for c in lista_columnas if c not in df.columns]

    if columnas_faltantes:
        raise ValueError(
            f"Faltan columnas en el CSV cuya ruta es {ruta}: {columnas_faltantes}"
        )

    return df


def split_data(
    df: pd.DataFrame, test_size: float, val_size: float, semilla: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Partición reproducible y estratificada en train / validación / test.

    `val_size` es la fracción de lo que queda tras separar test.
    Args:
        df: DataFrame con los datos completos.
        test_size: Fracción de datos a reservar para el conjunto de test.
        val_size: Fracción de datos a reservar para el conjunto de validación.
        semilla: Semilla para la aleatoriedad.

    Returns:
        Tupla con (train, validación, test) DataFrames.
    """
    df_resto, df_test = train_test_split(
        df, test_size=test_size, stratify=df[TARGET], random_state=semilla
    )

    df_train, df_val = train_test_split(
        df_resto, test_size=val_size, stratify=df_resto[TARGET], random_state=semilla
    )

    return df_train, df_val, df_test


def x_y(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separa features y target."""
    X = df[FEATURES]
    y = df[TARGET]
    return X, y
