"""Interfaz Streamlit: formulario que consume la API por HTTP.

La UI NO carga el modelo ni calcula predicciones: envía la fila a POST /predict
y muestra lo que devuelve la API (probabilidad, clase, umbral y versión).

Arranque (con la API ya levantada, en otra terminal):

    uv run streamlit run src/mlops_course/ui.py --server.address 127.0.0.1 \
        --server.port 8501

`API_URL` permite apuntar a otra dirección (por defecto http://127.0.0.1:8000).
"""

import os

import requests
import streamlit as st
from pydantic import ValidationError

from mlops_course.schemas import Prediccion

# URL de la API y configuración de tiempo de espera para las peticiones HTTP
API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000").rstrip("/")

# Separa el tiempo máximo para establecer la conexión del tiempo de respuesta.
TIMEOUT = (3, 15)  # (conexión, lectura) en segundos

# La configuración de página debe ocurrir antes de crear componentes de Streamlit.
st.set_page_config(page_title="Predicción de abandono", page_icon="📉")
st.title("Predicción de abandono")
st.caption(f"API: {API_URL}")

# Agrupar los controles en un formulario evita enviar una petición por cada
# cambio: los valores se procesan juntos al pulsar el botón.
with st.form("cliente"):
    antiguedad = st.number_input(
        "Antigüedad (meses)", min_value=0, max_value=120, value=12
    )
    cuota = st.number_input(
        "Cuota mensual (€)", min_value=0.01, max_value=500.0, value=70.35
    )
    contrato = st.selectbox("Tipo de contrato", ["mensual", "anual", "bianual"])
    internet = st.selectbox("Tipo de internet", ["dsl", "fibra", "sin_internet"])
    pago = st.selectbox(
        "Método de pago",
        ["cheque_electronico", "cheque_postal", "transferencia", "tarjeta"],
    )
    enviado = st.form_submit_button("Predecir")

if enviado:
    # Los widgets devuelven valores de Python; se convierten explícitamente
    # al formato de tipos que espera el contrato de la API.
    payload = {
        "antiguedad_meses": int(antiguedad),
        "cuota_mensual": float(cuota),
        "tipo_contrato": contrato,
        "tipo_internet": internet,
        "metodo_pago": pago,
    }

    # Llamamos a la API y manejamos posibles errores de conexión o tiempo de espera.
    response = None

    try:
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=TIMEOUT)
        response.raise_for_status()

    # Capturamos errores de conexión y tiempo de espera por separado.
    except requests.Timeout:
        # Mostramos un error si la respuesta no cumple con el contrato
        st.error("La API tardó demasiado. No se obtuvo una predicción.")
    except requests.ConnectionError:
        # Mostramos un error si la respuesta no cumple con el contrato
        st.error("No se puede conectar con la API. Comprueba API_URL y el servicio.")
    else:
        # Intentamos validar la respuesta de la API con el esquema Prediccion
        try:
            # Validamos la respuesta JSON de la API con el esquema Prediccion
            resultado = Prediccion.model_validate(response.json())
        except (requests.exceptions.JSONDecodeError, ValidationError):
            # Mostramos un error si la respuesta no cumple con el contrato
            st.error(
                "Respuesta incompatible con el contrato. No se muestra predicción."
            )
        else:
            # Se muestra exactamente lo que devuelve la API; no se recalcula nada.
            ## Mostramos la predicción validada por el esquema Prediccion
            st.metric("Probabilidad de abandono", f"{resultado.probabilidad:.2%}")

            # Mostramos la barra de progreso según la probabilidad de abandono
            st.progress(resultado.probabilidad)

            # Mostramos la clase predicha (abandona) y los metadatos del modelo
            st.write("Clase predicha (abandona):", resultado.abandona)

            # Mostramos los metadatos del modelo (umbral y versión)
            st.caption(
                f"Umbral: {resultado.umbral:g} · Modelo: {resultado.model_version}"
            )

            # Mostramos información adicional sobre la predicción
            st.info("Es una predicción del modelo, no un abandono observado.")
