"""Monitorización: ventana actual con un cambio controlado e informe de drift.

Uso (desde la raíz del proyecto, con el modelo ya entrenado):

    uv run python -m mlops_course.monitoring simular --escenario estable
    uv run python -m mlops_course.monitoring informe --escenario estable
    uv run python -m mlops_course.monitoring simular --escenario covariables
    uv run python -m mlops_course.monitoring informe --escenario covariables

- Referencia: la partición de train (con la que se ajustó el modelo).
- Ventana actual: una COPIA de test (61 filas, sin `target`), sin remuestrear:
  con un test tan pequeño, remuestrear con reemplazo inflaría el tamaño de muestra
  y haría "significativo" cualquier cambio. Ni el dataset original ni el test de
  evaluación se modifican.

Escenarios:
- estable:     copia de test sin cambios. Es el CONTROL: lo que se marque aquí es
               ruido de muestreo entre dos muestras pequeñas, no un cambio real.
- covariables: cambio controlado en `monitorizacion.cambio` del YAML (por defecto
               +10 años en `age` y -15 lpm en `thalach`). Cambia P(X); sin
               etiquetas no se puede saber si cambia el rendimiento.

Método y criterio: los valores por defecto de `DataDriftPreset` de Evidently (como
en clase). Con una referencia de menos de 1.000 filas, Evidently aplica
Kolmogorov-Smirnov a las numéricas, chi-cuadrado a las categóricas (y a las
discretas con pocos valores, como `ca`) y Z-test a las binarias, y marca drift si
p < 0,05. Hay drift del conjunto si se desvía al menos el 50 % de las columnas.
"""

import argparse
import json

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset

from mlops_course.config import load_config, resolve_path
from mlops_course.data import (
    CATEGORICAS,
    FEATURES,
    NUMERICAS,
    TARGET,
    load_data,
    split_data,
)
from mlops_course.predict import load_model, predict_df

ESCENARIOS = ["estable", "covariables"]


def _particiones(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = load_data(resolve_path(cfg["datos"]["ruta"]))
    return split_data(df, cfg["datos"]["test_size"], cfg["semilla"])


def _ruta(cfg: dict, clave: str, escenario: str):
    return resolve_path(cfg["monitorizacion"][clave].format(escenario=escenario))


def simular_ventana(test: pd.DataFrame, escenario: str, cambio: dict) -> pd.DataFrame:
    """Genera la ventana "actual": copia de test sin etiquetas y, en `covariables`,
    con el cambio controlado sumado a las variables indicadas en `cambio`."""
    ventana = test.drop(columns=TARGET).copy()
    if escenario == "covariables":
        for columna, incremento in cambio.items():
            ventana[columna] = ventana[columna] + incremento
    return ventana


def con_predicciones(model, df: pd.DataFrame, umbral: float) -> pd.DataFrame:
    """Añade la probabilidad predicha para poder vigilar también prediction drift."""
    return df.assign(probabilidad=predict_df(model, df, umbral)["probabilidad"])


def informe_drift(referencia: pd.DataFrame, actual: pd.DataFrame, salida) -> dict:
    """Genera el informe HTML de Evidently y devuelve un resumen por columna."""
    columnas = FEATURES + ["probabilidad"]
    definicion = DataDefinition(
        numerical_columns=NUMERICAS + ["probabilidad"],
        categorical_columns=CATEGORICAS,
    )
    snapshot = Report([DataDriftPreset()]).run(
        reference_data=Dataset.from_pandas(
            referencia[columnas], data_definition=definicion
        ),
        current_data=Dataset.from_pandas(actual[columnas], data_definition=definicion),
    )
    salida.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(salida))

    resumen = {}
    for metrica in snapshot.dict()["metrics"]:
        if not metrica["metric_name"].startswith("ValueDrift("):
            continue
        config, valor = metrica["config"], float(metrica["value"])
        umbral = config["threshold"]
        # p-valor: drift si es MENOR que el umbral; distancia: si lo SUPERA
        es_p_valor = "p_value" in config["method"]
        drift = valor < umbral if es_p_valor else valor >= umbral
        resumen[config["column"]] = {
            "metodo": config["method"],
            "valor": valor,
            "umbral": umbral,
            "drift": drift,
        }
    return resumen


def main() -> None:
    parser = argparse.ArgumentParser(description="Monitorización y drift")
    parser.add_argument("accion", choices=["simular", "informe"])
    parser.add_argument("--escenario", default="covariables", choices=ESCENARIOS)
    parser.add_argument("--entorno", default=None)
    args = parser.parse_args()

    cfg = load_config(args.entorno)
    mon = cfg["monitorizacion"]
    ruta_ref = resolve_path(mon["referencia"])
    ruta_act = _ruta(cfg, "actual", args.escenario)

    if args.accion == "simular":
        train, test = _particiones(cfg)
        ruta_ref.parent.mkdir(parents=True, exist_ok=True)
        train.to_csv(ruta_ref, index=False)
        ventana = simular_ventana(test, args.escenario, mon["cambio"])
        ventana.to_csv(ruta_act, index=False)
        print(f"Referencia (train): {len(train)} filas -> {ruta_ref}")
        print(f"Ventana actual ({args.escenario}): {len(ventana)} filas -> {ruta_act}")
        for columna in mon["cambio"]:
            print(
                f"  {columna}: media ref {train[columna].mean():.1f}"
                f" | actual {ventana[columna].mean():.1f}"
            )

    else:
        model, metadatos = load_model(cfg)
        umbral = cfg["modelo"]["umbral"]
        referencia = con_predicciones(model, pd.read_csv(ruta_ref), umbral)
        actual = con_predicciones(model, pd.read_csv(ruta_act), umbral)
        ruta_informe = _ruta(cfg, "informe", args.escenario)
        resumen = informe_drift(referencia, actual, ruta_informe)

        derivadas = [c for c, r in resumen.items() if r["drift"]]
        resultado = {
            "escenario": args.escenario,
            "model_version": metadatos["model_version"],
            "filas_referencia": len(referencia),
            "filas_actual": len(actual),
            "columnas_con_drift": derivadas,
            "proporcion_columnas_con_drift": len(derivadas) / len(resumen),
            "media_probabilidad": {
                "referencia": float(referencia.probabilidad.mean()),
                "actual": float(actual.probabilidad.mean()),
            },
            "columnas": resumen,
        }
        ruta_resumen = _ruta(cfg, "resumen", args.escenario)
        with ruta_resumen.open("w", encoding="utf-8") as f:
            json.dump(resultado, f, indent=2, ensure_ascii=False)

        print(f"Modelo {metadatos['model_version']} · escenario {args.escenario}")
        for columna, r in resumen.items():
            marca = "DRIFT" if r["drift"] else "ok"
            print(
                f"  {columna:<13} {marca:<5} {r['valor']:.4f}"
                f" (umbral {r['umbral']}, {r['metodo']})"
            )
        print(
            f"Columnas con drift: {len(derivadas)}/{len(resumen)}"
            f" · media de probabilidad: ref {referencia.probabilidad.mean():.3f}"
            f" | actual {actual.probabilidad.mean():.3f}"
        )
        print(f"Informe -> {ruta_informe}\nResumen -> {ruta_resumen}")


if __name__ == "__main__":
    main()
