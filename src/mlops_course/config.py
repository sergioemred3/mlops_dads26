"""Carga de configuración no sensible desde `configs/<entorno>.yaml`.

- El entorno se elige con la variable `APP_ENV` (por defecto `dev`).
- Las rutas del YAML son relativas a la raíz del proyecto.
- Los secretos NO van en el YAML: se leen de variables de entorno.
"""

import os
from pathlib import Path
from typing import Any

import yaml

# El archivo está en src/mlops_course; dos niveles por encima de esa carpeta
# está la raíz del paquete alumnos, donde están configs/, data/ y artifacts/.
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(entorno: str | None = None) -> dict[str, Any]:
    """Carga la configuración YAML de un entorno y aplica overrides.

    El entorno se toma del argumento si se proporciona; en caso contrario,
    se usa APP_ENV y, si tampoco existe, se asume ``dev``.

    Args:
        entorno: Nombre del entorno cuya configuración se va a cargar.

    Returns:
        dict[str, Any]: Configuración del entorno con overrides aplicados.

    Raises:
        FileNotFoundError: Si no existe el archivo YAML del entorno.
    """
    entorno = entorno or os.environ.get("APP_ENV", "dev")
    ruta = PROJECT_ROOT / "configs" / f"{entorno}.yaml"
    if not ruta.exists():
        raise FileNotFoundError(f"No existe la configuración {ruta}")
    with ruta.open(encoding="utf-8") as f:
        # safe_load interpreta YAML sin permitir la construcción de objetos
        # arbitrarios a partir del contenido del archivo.
        cfg = yaml.safe_load(f)

    # Las variables de entorno tienen prioridad sobre el YAML, lo que permite
    # cambiar este valor al desplegar sin modificar el archivo de configuración.
    if uri := os.environ.get("MLFLOW_TRACKING_URI"):
        cfg["mlflow"]["tracking_uri"] = uri
    return cfg


def resolve_path(ruta: str | Path) -> Path:
    """Resuelve una ruta relativa respecto a la raíz del proyecto.

    Args:
        ruta: Ruta absoluta o relativa configurada en el proyecto.

    Returns:
        Path: Ruta absoluta, preservando las rutas que ya lo eran.
    """
    ruta = Path(ruta)
    return ruta if ruta.is_absolute() else PROJECT_ROOT / ruta


def tracking_uri(cfg: dict[str, Any]) -> str:
    """Devuelve la URI de MLflow con las rutas SQLite ancladas al proyecto.

    Las rutas de base de datos SQLite relativas dependen del directorio de
    trabajo del proceso. Convertirlas aquí en absolutas evita esa ambigüedad.

    Args:
        cfg: Configuración que contiene ``mlflow.tracking_uri``.

    Returns:
        str: URI de seguimiento lista para pasar a MLflow.
    """
    uri = cfg["mlflow"]["tracking_uri"]
    prefijo = "sqlite:///"
    # Solo se ancla la ruta dentro de una URI SQLite si es relativa; las URI
    # de otros backends y las rutas absolutas se devuelven sin cambios.
    if uri.startswith(prefijo) and not Path(uri[len(prefijo) :]).is_absolute():
        return prefijo + (PROJECT_ROOT / uri[len(prefijo) :]).as_posix()
    return uri
