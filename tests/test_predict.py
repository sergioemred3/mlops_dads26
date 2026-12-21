"""Tests del batch (`validar_lote`) y de la coherencia contrato-datos."""

import pandas as pd
import pytest

from mlops_course.data import FEATURES
from mlops_course.predict import validar_lote
from mlops_course.schemas import Paciente

EJEMPLO = Paciente.model_config["json_schema_extra"]["examples"][0]


def test_contrato_coincide_con_las_variables_del_modelo():
    """El esquema de serving y data.FEATURES deben describir las mismas columnas."""
    assert set(Paciente.model_fields) == set(FEATURES)


def test_lote_con_target_se_rechaza_entero():
    lote = pd.DataFrame([EJEMPLO | {"target": 1}])
    with pytest.raises(ValueError, match="target"):
        validar_lote(lote)


def test_lote_con_columna_ausente_se_rechaza_entero():
    lote = pd.DataFrame([EJEMPLO]).drop(columns="chol")
    with pytest.raises(ValueError, match="chol"):
        validar_lote(lote)


def test_fila_invalida_no_impide_predecir_el_resto():
    lote = pd.DataFrame([EJEMPLO, EJEMPLO | {"cp": 5}, EJEMPLO | {"ca": None}])
    validas, errores = validar_lote(lote)
    assert list(validas.index) == [0, 2]
    assert list(errores) == [1]
    assert "cp" in errores[1]
