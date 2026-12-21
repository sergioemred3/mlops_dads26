"""Tests de la API con el TestClient de FastAPI (sin arrancar uvicorn).

`registrar_inferencia` se sustituye por una función que solo anota las
llamadas: así los tests no escriben en el registro de inferencia real.
"""

import pytest
from fastapi.testclient import TestClient

from mlops_course import api
from mlops_course.schemas import Paciente

VALIDO = Paciente.model_config["json_schema_extra"]["examples"][0]
INVALIDO = VALIDO | {"age": 150, "cp": 5}


@pytest.fixture
def registro(monkeypatch) -> list[dict]:
    """Sustituye el registro de inferencia y devuelve las llamadas anotadas."""
    llamadas = []

    def anotar(cfg, origen, model_version, n_registros, n_errores):
        llamadas.append({"n_registros": n_registros, "n_errores": n_errores})

    monkeypatch.setattr(api, "registrar_inferencia", anotar)
    return llamadas


@pytest.fixture
def cliente(registro):
    """API arrancada con el artefacto real (salta si no hay modelo entrenado)."""
    with TestClient(api.app) as cliente:
        if "modelo" not in api.estado:
            pytest.skip("Sin artefacto entrenado: ejecuta antes train.py")
        yield cliente


def test_health_con_modelo(cliente):
    respuesta = cliente.get("/health")
    assert respuesta.status_code == 200
    assert respuesta.json()["status"] == "ok"


def test_predict_valido(cliente, registro):
    respuesta = cliente.post("/predict", json=VALIDO)
    assert respuesta.status_code == 200
    cuerpo = respuesta.json()
    assert cuerpo["enfermedad"] in (0, 1)
    assert 0 <= cuerpo["probabilidad"] <= 1
    assert cuerpo["model_version"] == api.estado["model_version"]
    assert registro == [{"n_registros": 1, "n_errores": 0}]


def test_predict_invalido_devuelve_422_comprensible(cliente, registro):
    respuesta = cliente.post("/predict", json=INVALIDO)
    assert respuesta.status_code == 422
    campos = {error["loc"][-1] for error in respuesta.json()["detail"]}
    assert campos == {"age", "cp"}
    assert registro == [{"n_registros": 1, "n_errores": 1}]


def test_sin_modelo_devuelve_503(monkeypatch, registro):
    def sin_artefacto(cfg):
        raise FileNotFoundError("No existe artifacts/model.joblib")

    monkeypatch.setattr(api, "load_model", sin_artefacto)
    with TestClient(api.app) as cliente:
        salud = cliente.get("/health")
        prediccion = cliente.post("/predict", json=VALIDO)
    assert salud.status_code == 503
    assert salud.json()["status"] == "sin_modelo"
    assert prediccion.status_code == 503
    assert "model.joblib" in prediccion.json()["detail"]
