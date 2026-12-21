"""Tests del artefacto real: el pipeline guardado por `train.py`.

Requieren haber entrenado antes (ver README):

    uv run python -m mlops_course.train --busqueda
    uv run pytest tests/test_artefacto.py -v

Si no existe el artefacto, se marcan como *skipped* (no como fallo).
"""

import numpy as np
import pandas as pd
import pytest

from mlops_course.config import load_config
from mlops_course.predict import load_model, predict_df
from mlops_course.schemas import Paciente

EJEMPLO = Paciente.model_config["json_schema_extra"]["examples"][0]


@pytest.fixture(scope="module")
def artefacto():
    """Carga el pipeline y sus metadatos desde las rutas de la configuración."""
    try:
        return load_model(load_config("dev"))
    except FileNotFoundError as error:
        pytest.skip(f"Sin artefacto entrenado: {error}")


def test_carga_el_pipeline_con_sus_metadatos(artefacto):
    modelo, metadatos = artefacto
    assert hasattr(modelo, "predict_proba")
    for clave in ["model_version", "umbral", "mlflow_run_id", "datos_sha256"]:
        assert clave in metadatos
    assert 0 <= metadatos["umbral"] <= 1


def test_prediccion_valida(artefacto):
    modelo, metadatos = artefacto
    resultado = predict_df(modelo, pd.DataFrame([EJEMPLO]), metadatos["umbral"])
    assert list(resultado.columns) == ["probabilidad", "enfermedad"]
    assert resultado["probabilidad"].between(0, 1).all()
    assert set(resultado["enfermedad"]) <= {0, 1}


def test_prediccion_con_ausentes_imputados(artefacto):
    """ca y thal pueden llegar vacíos: el pipeline los imputa."""
    modelo, metadatos = artefacto
    paciente = pd.DataFrame([EJEMPLO | {"ca": None, "thal": None}])
    resultado = predict_df(modelo, paciente, metadatos["umbral"])
    assert resultado["probabilidad"].between(0, 1).all()


def test_prediccion_reproducible(artefacto):
    modelo, metadatos = artefacto
    entrada = pd.DataFrame([EJEMPLO] * 3)
    primera = predict_df(modelo, entrada, metadatos["umbral"])
    segunda = predict_df(modelo, entrada, metadatos["umbral"])
    assert np.allclose(primera["probabilidad"], segunda["probabilidad"])
