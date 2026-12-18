"""Contrato de entrada/salida del servicio de predicción.

Lo comparten la API (valida la entrada y la respuesta) y la interfaz Streamlit
(valida la respuesta recibida). Solo depende de Pydantic: la UI no necesita
importar scikit-learn ni cargar el modelo.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Paciente(BaseModel):
    """Una fila de entrada con las 13 variables predictoras (sin `target`)."""

    model_config = ConfigDict(
        extra="forbid",  # rechaza campos desconocidos, incluido "target"
        json_schema_extra={
            "examples": [
                {
                    "age": 63,
                    "sex": 1,
                    "cp": 1,
                    "trestbps": 145,
                    "chol": 233,
                    "fbs": 1,
                    "restecg": 2,
                    "thalach": 150,
                    "exang": 0,
                    "oldpeak": 2.3,
                    "slope": 3,
                    "ca": 0,
                    "thal": 6,
                }
            ]
        },
    )

    age: int = Field(ge=18, le=100, description="Edad en años")
    sex: Literal[0, 1] = Field(description="0 femenino, 1 masculino")
    cp: Literal[1, 2, 3, 4] = Field(description="Tipo de dolor torácico")
    trestbps: int = Field(ge=60, le=250, description="Presión arterial en reposo, mmHg")
    chol: int = Field(ge=80, le=700, description="Colesterol sérico, mg/dl")
    fbs: Literal[0, 1] = Field(description="Glucemia en ayunas > 120 mg/dl")
    restecg: Literal[0, 1, 2] = Field(description="Electrocardiograma en reposo")
    thalach: int = Field(ge=50, le=230, description="Frecuencia cardíaca máxima")
    exang: Literal[0, 1] = Field(description="Angina inducida por ejercicio")
    oldpeak: float = Field(ge=0, le=10, allow_inf_nan=False, description="Depresión ST")
    slope: Literal[1, 2, 3] = Field(description="Pendiente del segmento ST")
    # Obligatorios, pero admiten null: el pipeline imputa los ausentes.
    ca: Literal[0, 1, 2, 3] | None = Field(description="Vasos coloreados (0-3)")
    thal: Literal[3, 6, 7] | None = Field(description="3 normal, 6 fijo, 7 reversible")


class Prediccion(BaseModel):
    """Respuesta validada de POST /predict."""

    enfermedad: Literal[0, 1]  # antes: abandona
    probabilidad: float = Field(ge=0, le=1, allow_inf_nan=False)
    umbral: float = Field(ge=0, le=1, allow_inf_nan=False)
    model_version: int
