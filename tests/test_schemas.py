"""Tests del contrato de entrada/salida (schemas.py).

No dependen del modelo ni de los datos: solo de Pydantic.

    uv run pytest tests/test_schemas.py -v
"""

import pytest
from pydantic import ValidationError

from mlops_course.schemas import Paciente, Prediccion

# Ejemplo válido: el mismo que publica el esquema (y la documentación /docs).
EJEMPLO = Paciente.model_config["json_schema_extra"]["examples"][0]


def test_acepta_el_ejemplo_valido():
    paciente = Paciente(**EJEMPLO)
    assert paciente.cp == 1
    assert paciente.oldpeak == pytest.approx(2.3)


@pytest.mark.parametrize("campo", ["ca", "thal"])
def test_acepta_null_en_columnas_con_ausentes(campo):
    """ca y thal tienen ausentes en el dataset: el pipeline los imputa."""
    assert getattr(Paciente(**(EJEMPLO | {campo: None})), campo) is None


@pytest.mark.parametrize(
    "cambio",
    [
        pytest.param({"cp": 5}, id="codigo-cp-no-admitido"),
        pytest.param({"thal": 4}, id="codigo-thal-no-admitido"),
        pytest.param({"age": 150}, id="edad-fuera-de-rango"),
        pytest.param({"chol": -10}, id="colesterol-negativo"),
        pytest.param({"oldpeak": float("inf")}, id="oldpeak-infinito"),
        pytest.param({"target": 1}, id="target-no-es-entrada"),
        pytest.param({"edad": 63}, id="campo-desconocido"),
    ],
)
def test_rechaza_valores_invalidos(cambio):
    with pytest.raises(ValidationError):
        Paciente(**(EJEMPLO | cambio))


@pytest.mark.parametrize("campo", ["ca", "thal", "age"])
def test_rechaza_campos_ausentes(campo):
    """Obligatorio incluso si admite null: la clave tiene que venir."""
    incompleto = {k: v for k, v in EJEMPLO.items() if k != campo}
    with pytest.raises(ValidationError):
        Paciente(**incompleto)


def test_el_error_indica_el_campo_y_los_valores_admitidos():
    """El mensaje tiene que ser comprensible para quien llama a la API."""
    with pytest.raises(ValidationError) as error:
        Paciente(**(EJEMPLO | {"cp": 5}))
    detalle = error.value.errors()[0]
    assert detalle["loc"] == ("cp",)
    assert "1, 2, 3 or 4" in detalle["msg"]


def test_contrato_de_salida():
    Prediccion(enfermedad=1, probabilidad=0.7, umbral=0.5, model_version=3)
    with pytest.raises(ValidationError):
        Prediccion(enfermedad=1, probabilidad=1.7, umbral=0.5, model_version=3)
    with pytest.raises(ValidationError):
        Prediccion(enfermedad=2, probabilidad=0.7, umbral=0.5, model_version=3)
