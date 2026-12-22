"""Registro estructurado de experimentos (CSV y JSON) exportado desde MLflow.

MLflow es la fuente de verdad; este registro se regenera cuando haga falta:

    uv run python -m mlops_course.experimentos

Solo se exportan los runs entrenados sin cambios pendientes de commit
(`git_cambios_sin_commit = False`): son los únicos reproducibles con su commit.
"""

import argparse
import json

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient

from mlops_course.config import load_config, resolve_path, tracking_uri


def exportar_experimentos(cfg: dict, incluir_sin_commit: bool = False) -> pd.DataFrame:
    """Lee los runs del experimento y guarda el registro en CSV y JSON.

    Returns:
        Una fila por run, ordenadas por fecha de inicio.

    Raises:
        ValueError: Si el experimento no tiene runs exportables.
    """
    mlflow.set_tracking_uri(tracking_uri(cfg))
    runs = mlflow.search_runs(
        experiment_names=[cfg["mlflow"]["experimento"]],
        order_by=["attributes.start_time ASC"],
    )
    if not incluir_sin_commit and not runs.empty:
        runs = runs[runs["tags.git_cambios_sin_commit"] == "False"]
    if runs.empty:
        raise ValueError(
            "No hay runs exportables. Haz commit y entrena después: "
            "los runs con cambios sin commit no se exportan."
        )

    # Versión registrada de cada run en el Model Registry
    versiones = {
        v.run_id: int(v.version)
        for v in MlflowClient().search_model_versions(
            f"name='{cfg['mlflow']['modelo_registrado']}'"
        )
    }

    registro = pd.DataFrame(
        {
            "run_id": runs["run_id"],
            "run_name": runs["tags.mlflow.runName"],
            "inicio": runs["start_time"].dt.strftime("%Y-%m-%dT%H:%M:%S"),
            "tipo": runs["tags.tipo"],
            "model_version": runs["run_id"].map(versiones),
            "git_commit": runs["tags.git_commit"],
            "datos_sha256": runs["tags.datos_sha256"],
        }
    )
    # Parámetros y métricas: todas las columnas que MLflow haya registrado
    parametros = runs.filter(like="params.").rename(columns=lambda c: c[7:])
    parametros = parametros.reindex(sorted(parametros.columns), axis=1)
    metricas = runs.filter(like="metrics.").rename(columns=lambda c: c[8:])
    registro = (
        pd.concat(
            [registro, parametros, metricas.reindex(sorted(metricas.columns), axis=1)],
            axis=1,
        )
        .dropna(axis=1, how="all")  # columnas de runs excluidos (p. ej. val_*)
        .reset_index(drop=True)
    )

    ruta_csv = resolve_path(cfg["experimentos"]["csv"])
    ruta_json = resolve_path(cfg["experimentos"]["json"])
    ruta_csv.parent.mkdir(parents=True, exist_ok=True)
    registro.to_csv(ruta_csv, index=False)
    with ruta_json.open("w", encoding="utf-8") as f:
        json.dump(
            json.loads(registro.to_json(orient="records")),
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"{len(registro)} runs exportados -> {ruta_csv} y {ruta_json}")
    return registro


def main() -> None:
    parser = argparse.ArgumentParser(description="Exporta el registro de experimentos")
    parser.add_argument("--entorno", default=None, help="dev | preprod (o APP_ENV)")
    parser.add_argument(
        "--incluir-sin-commit",
        action="store_true",
        help="Incluye también los runs entrenados con cambios sin commit",
    )
    args = parser.parse_args()
    cfg = load_config(args.entorno)
    registro = exportar_experimentos(cfg, args.incluir_sin_commit)
    resumen = ["run_name", "model_version", "cv_recall", "cv_precision", "test_recall"]
    print(registro[resumen].to_string(index=False))


if __name__ == "__main__":
    main()
