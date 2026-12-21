"""API de predicción con FastAPI.

Arranque (desde la raíz del proyecto):

    uv run uvicorn mlops_course.api:app --host 127.0.0.1 --port 8000

Documentación interactiva: http://127.0.0.1:8000/docs
"""

from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError

from mlops_course.config import load_config
from mlops_course.predict import load_model, predict_df, registrar_inferencia
from mlops_course.schemas import Paciente, Prediccion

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
    estado["cfg"] = cfg
    try:
        modelo, metadatos = load_model(cfg)
    except FileNotFoundError as error:
        # La API arranca igualmente: /health y /predict responden 503 con
        # este mensaje en lugar de que uvicorn falle con una traza.
        estado["error_carga"] = str(error)
        print(f"API arrancada SIN modelo: {error}")
    else:
        # Guardamos el modelo y sus metadatos en el estado compartido
        estado.update(
            modelo=modelo,
            umbral=metadatos["umbral"],
            model_version=metadatos["model_version"],
        )
        print(
            f"Cargado modelo: {estado['model_version']} con umbral {estado['umbral']}"
        )

    # Cede el control a FastAPI mientras la aplicación está activa
    # El control se cede a FastAPI hasta que la aplicación se cierre
    yield

    # Evita conservar referencias al modelo después de cerrar la API.
    estado.clear()


app = FastAPI(title="API de Heart Disease", version="1.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def entrada_invalida(request: Request, error: RequestValidationError):
    """Anota la petición rechazada (422) en el registro de inferencia.

    FastAPI valida la entrada antes de llamar a `predict`, así que el rechazo
    solo puede registrarse aquí. La respuesta 422 es la estándar de FastAPI.
    """
    if request.url.path == "/predict" and "cfg" in estado:
        registrar_inferencia(estado["cfg"], "api", estado.get("model_version"), 1, 1)
    return await request_validation_exception_handler(request, error)


@app.get("/health")
def health(response: Response) -> dict:
    """Devuelve el estado de salud y la versión del modelo cargado.

    Returns:
        dict: Estado de la API y versión del modelo; 503 si no hay modelo.
    """
    if "modelo" not in estado:
        response.status_code = 503
        return {"status": "sin_modelo", "detalle": estado.get("error_carga")}
    return {"status": "ok", "model_version": estado.get("model_version")}


@app.post("/predict", response_model=Prediccion)
def predict(paciente: Paciente) -> Prediccion:
    """Predice la probabilidad de enfermedad cardíaca de un paciente.

    Args:
        paciente: Datos de entrada validados según el esquema Paciente.

    Returns:
        Prediccion: Clase predicha, probabilidad, umbral y versión del modelo.

    Raises:
        HTTPException: Si el modelo no está disponible o falla la predicción.

    FastAPI responde con HTTP 422 automáticamente si la entrada no cumple
    el contrato definido por el esquema Paciente.
    """
    # Comprobamos si el modelo está cargado en el estado compartido
    if "modelo" not in estado:
        raise HTTPException(
            status_code=503,
            detail=estado.get("error_carga", "Modelo no disponible"),
        )

    # Cargamos una fila de paciente en un DataFrame
    df_paciente = pd.DataFrame([paciente.model_dump()])

    # Obtenemos la predicción
    df_prediccion = predict_df(estado["modelo"], df_paciente, estado["umbral"])

    # Extraemos los valores de la predicción
    resultado = Prediccion(
        enfermedad=int(df_prediccion["enfermedad"].iloc[0]),
        probabilidad=float(df_prediccion["probabilidad"].iloc[0]),
        umbral=float(estado["umbral"]),
        model_version=estado["model_version"],
    )
    registrar_inferencia(estado["cfg"], "api", estado["model_version"], 1, 0)
    return resultado
