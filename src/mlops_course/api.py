"""API de predicción con FastAPI.

Arranque (desde la raíz del proyecto):

    uv run uvicorn mlops_course.api:app --host 127.0.0.1 --port 8000

Documentación interactiva: http://127.0.0.1:8000/docs
"""

from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException

from mlops_course.config import load_config
from mlops_course.predict import load_model, predict_df
from mlops_course.schemas import Cliente, Prediccion

# Estado compartido por los endpoints y rellenado durante el ciclo de vida
# de la aplicación (una vez al arrancar, no por cada petición).
estado: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Gestiona los recursos compartidos durante la vida de la API.

    Args:
        app: Aplicación FastAPI que está iniciando o cerrando.

    Yields:
        None: Cede el control a FastAPI mientras la aplicación está activa.
    """
    # El bloque anterior a `yield` se ejecuta al arrancar y el posterior,
    # al cerrar la aplicación. Así el modelo no se carga en cada petición.

    # Cargamos la configuración y el modelo al arrancar la API
    cfg = load_config()
    modelo, metadatos = load_model(cfg)

    # Guardamos el modelo y sus metadatos en el estado compartido
    estado.update(
        modelo=modelo,
        umbral=metadatos["umbral"],
        model_version=metadatos["model_version"],
    )

    print(f"Cargado modelo: {estado['model_version']} con umbral {estado['umbral']}")

    # Cede el control a FastAPI mientras la aplicación está activa
    # El control se cede a FastAPI hasta que la aplicación se cierre
    yield

    # Evita conservar referencias al modelo después de cerrar la API.
    estado.clear()


app = FastAPI(title="API de abandono de clientes", version="1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    """Devuelve el estado de salud y la versión del modelo cargado.

    Returns:
        dict: Estado de la API y versión del modelo, si se ha cargado.
    """
    return {"status": "ok", "model_version": estado.get("model_version")}


@app.post("/predict", response_model=Prediccion)
def predict(cliente: Cliente) -> Prediccion:
    """Predice la probabilidad de abandono de un cliente.

    Args:
        cliente: Datos de entrada validados según el esquema Cliente.

    Returns:
        Prediccion: Clase predicha, probabilidad, umbral y versión del modelo.

    Raises:
        HTTPException: Si el modelo no está disponible o falla la predicción.

    FastAPI responde con HTTP 422 automáticamente si la entrada no cumple
    el contrato definido por el esquema Cliente.
    """
    # Comprobamos si el modelo está cargado en el estado compartido
    if "modelo" not in estado:
        raise HTTPException(status_code=503, detail="Modelo no disponible")

    # Cargamos una fila de cliente en un DataFrame
    df_cliente = pd.DataFrame([cliente.model_dump()])

    # Obtenemos la predicción
    df_prediccion = predict_df(estado["modelo"], df_cliente, estado["umbral"])

    # Extraemos los valores de la predicción
    resultado = Prediccion(
        abandona=int(df_prediccion["abandona"].iloc[0]),
        probabilidad=float(df_prediccion["probabilidad"].iloc[0]),
        umbral=float(estado["umbral"]),
        model_version=estado["model_version"],
    )
    return resultado
