"""Tests de ejemplo (bonus, no obligatorios).

Ejecutar desde la raíz del proyecto:

    uv run --group dev pytest

Los tests que dependen de un TODO aún sin resolver se marcan como *skipped*
(no como fallo). A medida que completes las prácticas, pasarán a ejecutarse.
"""

import pandas as pd
import pytest

from mlops_course.config import load_config, resolve_path
from mlops_course.data import CATEGORIAS, FEATURES
from mlops_course.models import build_estimator, build_pipeline
from mlops_course.predict import predict_df


def pendiente(funcion, *args):
    """Ejecuta `funcion`; si es un TODO sin resolver, salta el test."""
    try:
        return funcion(*args)
    except NotImplementedError as error:
        pytest.skip(str(error))


@pytest.fixture
def datos_pequenos() -> pd.DataFrame:
    """40 pacientes sintéticos con todos los códigos válidos y algún ausente."""
    filas = []
    for i in range(40):
        fila = {c: CATEGORIAS[c][i % len(CATEGORIAS[c])] for c in CATEGORIAS}
        fila |= {
            "age": 40 + i,
            "trestbps": 120 + i,
            "chol": 200 + i,
            "thalach": 150 - i,
            "oldpeak": i / 10,
            "ca": i % 4,
            "target": int(i < 20),
        }
        filas.append(fila)
    df = pd.DataFrame(filas)
    # Ausentes como en el dataset real: el pipeline debe imputarlos.
    df.loc[[0, 5], "ca"] = None
    df.loc[[3], "thal"] = None
    return df


def test_configuracion_dev_sin_rutas_absolutas():
    cfg = load_config("dev")
    assert cfg["entorno"] == "dev"
    assert not cfg["datos"]["ruta"].startswith("/")
    assert resolve_path(cfg["datos"]["ruta"]).exists()


def test_factory_rechaza_tipos_desconocidos():
    with pytest.raises(ValueError, match="no soportado"):
        build_estimator("modelo_inventado")


def test_pipeline_devuelve_probabilidad_y_clase(datos_pequenos):
    model = pendiente(build_pipeline, "regresion_logistica", {"max_iter": 500})
    model.fit(datos_pequenos[FEATURES], datos_pequenos["target"])
    resultado = pendiente(predict_df, model, datos_pequenos, 0.5)
    assert list(resultado.columns) == ["probabilidad", "enfermedad"]
    assert len(resultado) == len(datos_pequenos)
    assert resultado["probabilidad"].between(0, 1).all()
    assert set(resultado["enfermedad"]) <= {0, 1}


def test_pipeline_tolera_categorias_nuevas(datos_pequenos):
    model = pendiente(build_pipeline, "regresion_logistica", {"max_iter": 500})
    model.fit(datos_pequenos[FEATURES], datos_pequenos["target"])
    nueva = datos_pequenos.head(1).assign(cp=9)
    assert pendiente(predict_df, model, nueva, 0.5).shape == (1, 2)
