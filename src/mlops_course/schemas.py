"""Contrato de entrada/salida del servicio de predicción.

Lo comparten la API (valida la entrada y la respuesta) y la interfaz Streamlit
(valida la respuesta recibida). Solo depende de Pydantic: la UI no necesita
importar scikit-learn ni cargar el modelo.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Cliente(BaseModel):
    """Representa una fila de entrada con las features del modelo."""

    # Configuración común del contrato: no aceptar campos desconocidos ayuda
    # a detectar errores tipográficos en las peticiones.
    model_config = ConfigDict(
        extra="forbid",
        # Este ejemplo se publica también en la documentación OpenAPI de FastAPI.
        json_schema_extra={
            "examples": [
                {
                    "antiguedad_meses": 12,
                    "cuota_mensual": 70.35,
                    "tipo_contrato": "mensual",
                    "tipo_internet": "fibra",
                    "metodo_pago": "cheque_electronico",
                }
            ]
        },
    )

    # Features del cliente que se usarán como entrada del modelo
    antiguedad_meses: int = Field(ge=0, le=120, description="Meses como cliente")
    cuota_mensual: float = Field(
        gt=0, le=500, allow_inf_nan=False, description="Cuota mensual del cliente"
    )
    tipo_contrato: Literal["mensual", "anual", "bianual"]
    tipo_internet: Literal["dsl", "fibra", "sin_internet"]
    metodo_pago: Literal[
        "cheque_electronico", "cheque_postal", "transferencia", "tarjeta"
    ]


class Prediccion(BaseModel):
    """Representa la respuesta validada de POST /predict."""

    # Literal limita la clase a los dos valores posibles del problema binario.
    abandona: Literal[0, 1]
    # Las probabilidades y el umbral deben ser números finitos entre 0 y 1.
    probabilidad: float = Field(ge=0, le=1, allow_inf_nan=False)
    umbral: float = Field(ge=0, le=1, allow_inf_nan=False)
    # Una versión no vacía permite identificar qué modelo generó la respuesta.
    model_version: int


class Persona(BaseModel):
    nombre: str
    edad: int = Field(ge=0, le=120)
    altura: float
