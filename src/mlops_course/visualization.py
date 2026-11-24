"""Visualizaciones de clasificación con Plotly, sin entrenar ni modificar modelos.

Las funciones devuelven ``plotly.graph_objects.Figure``: usa ``fig.show()`` en
un notebook o ``fig.write_html("grafico.html")`` para abrirlo en el navegador.
Las curvas y distribuciones son binarias: etiquetas 0/1 y probabilidades de la
clase 1, no las etiquetas devueltas por ``predict``. La matriz admite multiclase.
"""

from collections.abc import Sequence

import numpy as np
import plotly.graph_objects as go
from numpy.typing import ArrayLike, NDArray
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.utils.multiclass import unique_labels


def _paired_inputs(
    y_true: ArrayLike, values: ArrayLike
) -> tuple[NDArray[np.generic], NDArray[np.generic]]:
    """Convierte dos entradas en vectores NumPy y comprueba su compatibilidad.

    Args:
        y_true: Etiquetas reales, como lista, array 1D o Series.
        values: Predicciones o probabilidades correspondientes a esas etiquetas.

    Returns:
        Tupla con las etiquetas y los valores como arrays unidimensionales,
        no vacíos y de igual longitud, conservando sus tipos de datos.

    Raises:
        ValueError: Alguna entrada no es unidimensional, está vacía o las
            longitudes no coinciden.
    """
    y = np.asarray(y_true)
    other = np.asarray(values)
    if y.ndim != 1 or other.ndim != 1:
        raise ValueError("Las entradas deben ser vectores unidimensionales.")
    if y.size == 0 or y.size != other.size:
        raise ValueError("Las entradas deben tener igual longitud y no estar vacías.")
    return y, other


def _binary_inputs(
    y_true: ArrayLike, y_proba: ArrayLike
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Valida las etiquetas y probabilidades para los gráficos binarios.

    Comparte el mismo contrato de entrada entre las curvas y los histogramas.

    Args:
        y_true: Vector de etiquetas reales que debe contener las clases 0 y 1.
        y_proba: Vector numérico de probabilidades de la clase 1, con la misma
            longitud que y_true.

    Returns:
        Tupla con las etiquetas como enteros de 64 bits y las probabilidades
        como números de coma flotante de 64 bits.

    Raises:
        ValueError: Entradas incompatibles según _paired_inputs, etiquetas
            distintas de 0/1, ausencia de alguna clase o probabilidades
            no numéricas, no finitas o fuera de [0, 1].
    """
    y, proba = _paired_inputs(y_true, y_proba)
    # No basta con tener etiquetas válidas: ROC necesita ambas clases presentes.
    if not np.isin(y, [0, 1]).all() or np.unique(y).size != 2:
        raise ValueError("y_true debe contener ambas clases: 0 y 1.")
    # NumPy identifica con i/u los enteros y con f los números reales.
    # Excluimos texto, booleanos y complejos antes de convertir a float.
    if proba.dtype.kind not in "iuf":
        raise ValueError("y_proba debe contener probabilidades numéricas entre 0 y 1.")
    proba = proba.astype(np.float64)
    if not np.isfinite(proba).all() or ((proba < 0) | (proba > 1)).any():
        raise ValueError("y_proba debe contener probabilidades finitas entre 0 y 1.")
    return y.astype(np.int64), proba


def _validate_threshold(umbral: float) -> None:
    """Comprueba que el umbral permite tomar una decisión sobre probabilidades.

    Args:
        umbral: Valor de referencia entre 0 y 1, ambos incluidos.

    Raises:
        ValueError: El umbral es NaN, infinito o está fuera de [0, 1].
    """
    if not np.isfinite(umbral) or not 0 <= umbral <= 1:
        raise ValueError("El umbral debe ser finito y estar entre 0 y 1.")


def plot_confusion_matrix(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    normalize: bool = False,
    class_names: Sequence[str] | None = None,
    title: str = "Matriz de confusión",
) -> go.Figure:
    """Representa aciertos y errores en clasificación binaria o multiclase.

    Args:
        y_true: Etiquetas reales, como lista, array 1D o Series.
        y_pred: Etiquetas predichas, de igual longitud que y_true.
        normalize: Si es True, muestra proporciones por clase real (filas).
            Una clase sin ejemplos reales tiene su fila a cero.
        class_names: Nombres opcionales en el orden de las etiquetas ordenadas
            presentes en y_true o y_pred. Por defecto se muestran las etiquetas.
        title: Título del gráfico.

    Returns:
        Figura Plotly. Filas = clase real; columnas = clase predicha.
        La diagonal contiene los aciertos.

    Raises:
        ValueError: Entradas vacías, no unidimensionales, de distinta longitud,
            etiquetas no válidas para clasificación o número de nombres incorrecto.

    Examples:
        >>> fig = plot_confusion_matrix([0, 0, 1, 1], [0, 1, 0, 1])
        >>> fig.show()
    """
    y, pred = _paired_inputs(y_true, y_pred)
    labels = unique_labels(y, pred)
    names = [str(label) for label in labels]
    if class_names is not None:
        if isinstance(class_names, str) or len(class_names) != len(labels):
            raise ValueError("class_names debe tener un nombre por clase.")
        names = list(class_names)
        if any(not isinstance(name, str) for name in names):
            raise ValueError("Los nombres de las clases deben ser cadenas de texto.")
        if len(set(names)) != len(names):
            raise ValueError("Los nombres de las clases deben ser distintos.")
    matrix = confusion_matrix(
        y, pred, labels=labels, normalize="true" if normalize else None
    )
    text = [
        [f"{value:.1%}" if normalize else str(value) for value in row] for row in matrix
    ]
    fig = go.Figure(
        go.Heatmap(
            z=matrix,
            x=names,
            y=names,
            text=text,
            texttemplate="%{text}",
            colorscale="Blues",
            zmin=0,
            zmax=1 if normalize else None,
            colorbar={"title": "Proporción" if normalize else "Recuento"},
            hovertemplate="Real: %{y}<br>Predicha: %{x}<br>%{text}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Clase predicha",
        yaxis_title="Clase real",
        template="plotly_white",
        height=500,
    )
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=names)
    fig.update_yaxes(
        type="category",
        categoryorder="array",
        categoryarray=names,
        autorange="reversed",
    )
    return fig


def plot_roc_curve(
    y_true: ArrayLike,
    y_proba: ArrayLike,
    *,
    title: str = "Curva ROC",
) -> go.Figure:
    """Dibuja la curva ROC y su área (ROC-AUC), independiente de un umbral fijo.

    Args:
        y_true: Vector de etiquetas reales 0/1; debe contener ambas clases.
        y_proba: Vector de probabilidades de la clase 1, entre 0 y 1.
            En modelos con classes_ igual a [0, 1], usa predict_proba(X)[:, 1].
        title: Título del gráfico.

    Returns:
        Figura Plotly con ROC-AUC en la leyenda y diagonal aleatoria.
        Una curva próxima a la esquina superior izquierda es mejor.

    Raises:
        ValueError: Vectores vacíos, dimensiones o longitudes incompatibles,
            etiquetas distintas de 0/1, una sola clase o probabilidades no válidas.

    Examples:
        >>> fig = plot_roc_curve([0, 0, 1, 1], [0.1, 0.6, 0.4, 0.9])
        >>> fig.show()
    """
    y, proba = _binary_inputs(y_true, y_proba)
    fpr, tpr, _ = roc_curve(y, proba)
    fig = go.Figure(
        go.Scatter(
            x=fpr,
            y=tpr,
            mode="lines",
            name=f"ROC-AUC = {roc_auc_score(y, proba):.3f}",
        )
    )
    fig.add_scatter(
        x=[0, 1], y=[0, 1], mode="lines", name="Azar", line={"dash": "dash"}
    )
    fig.update_layout(
        title=title,
        xaxis_title="Tasa de falsos positivos (1 - especificidad)",
        yaxis_title="Sensibilidad (recall)",
        template="plotly_white",
    )
    fig.update_xaxes(range=[0, 1])
    fig.update_yaxes(range=[0, 1.05])
    return fig


def plot_precision_recall_curve(
    y_true: ArrayLike,
    y_proba: ArrayLike,
    *,
    title: str = "Curva precisión-recall",
) -> go.Figure:
    """Dibuja precisión frente a recall, útil con clases desbalanceadas.

    Args:
        y_true: Vector de etiquetas reales 0/1; debe contener ambas clases.
        y_proba: Vector de probabilidades de la clase 1, entre 0 y 1.
        title: Título del gráfico.

    Returns:
        Figura Plotly con Average Precision (AP, no el área trapezoidal) en la
        leyenda y referencia igual a la proporción de positivos. La esquina
        superior derecha es ideal; AP se compara con esa prevalencia.

    Raises:
        ValueError: Vectores vacíos, dimensiones o longitudes incompatibles,
            etiquetas distintas de 0/1, una sola clase o probabilidades no válidas.

    Examples:
        >>> fig = plot_precision_recall_curve([0, 0, 1, 1], [0.1, 0.6, 0.4, 0.9])
        >>> fig.show()
    """
    y, proba = _binary_inputs(y_true, y_proba)
    precision, recall, _ = precision_recall_curve(y, proba)
    fig = go.Figure(
        go.Scatter(
            x=recall,
            y=precision,
            mode="lines",
            line={"shape": "hv"},
            name=f"AP = {average_precision_score(y, proba):.3f}",
        )
    )
    prevalence = float(y.mean())
    fig.add_scatter(
        x=[0, 1],
        y=[prevalence, prevalence],
        mode="lines",
        name=f"Referencia: positivos = {prevalence:.1%}",
        line={"dash": "dash"},
    )
    fig.update_layout(
        title=title,
        xaxis_title="Recall (sensibilidad)",
        yaxis_title="Precisión (precision)",
        template="plotly_white",
    )
    fig.update_xaxes(range=[0, 1])
    fig.update_yaxes(range=[0, 1.05])
    return fig


def plot_threshold_metrics(
    y_true: ArrayLike,
    y_proba: ArrayLike,
    *,
    umbral: float = 0.5,
    title: str = "Métricas según el umbral",
) -> go.Figure:
    """Compara precision, recall y F1 para 101 umbrales entre 0 y 1.

    Explora umbrales sobre validación, nunca sobre test para elegir el modelo.

    Args:
        y_true: Vector de etiquetas reales 0/1; debe contener ambas clases.
        y_proba: Vector de probabilidades de la clase 1, entre 0 y 1.
        umbral: Umbral de referencia entre 0 y 1, señalado con una línea.
            Una probabilidad igual al umbral se clasifica como positiva.
        title: Título del gráfico.

    Returns:
        Figura Plotly con tres curvas. Si no hay positivos predichos, precision
        y F1 valen 0 (zero_division=0), no son métricas omitidas.

    Raises:
        ValueError: Vectores vacíos, dimensiones o longitudes incompatibles,
            etiquetas distintas de 0/1, una sola clase, probabilidades no válidas
            o umbral no finito/fuera de [0, 1].

    Examples:
        >>> fig = plot_threshold_metrics([0, 0, 1, 1], [0.1, 0.6, 0.4, 0.9])
        >>> fig.show()
    """
    y, proba = _binary_inputs(y_true, y_proba)
    _validate_threshold(umbral)
    thresholds = np.linspace(0, 1, 101)
    metrics = np.array(
        [
            precision_recall_fscore_support(
                y, proba >= threshold, average="binary", zero_division=0
            )[:3]
            for threshold in thresholds
        ]
    )
    fig = go.Figure()
    for index, name in enumerate(["Precisión", "Recall", "F1"]):
        fig.add_scatter(x=thresholds, y=metrics[:, index], mode="lines", name=name)
    fig.add_vline(x=umbral, line_dash="dash", annotation_text=f"Umbral = {umbral:g}")
    fig.update_layout(
        title=title,
        xaxis_title="Umbral (predicción positiva si probabilidad >= umbral)",
        yaxis_title="Valor de la métrica",
        template="plotly_white",
    )
    fig.update_xaxes(range=[0, 1])
    fig.update_yaxes(range=[0, 1.05])
    return fig


def plot_probability_distribution(
    y_true: ArrayLike,
    y_proba: ArrayLike,
    *,
    umbral: float = 0.5,
    title: str = "Probabilidades por clase real",
) -> go.Figure:
    """Superpone histogramas de probabilidades separados por clase real.

    Args:
        y_true: Vector de etiquetas reales 0/1; debe contener ambas clases.
        y_proba: Vector de probabilidades de la clase 1, entre 0 y 1.
        umbral: Umbral entre 0 y 1 señalado con una línea; proba >= umbral
            se interpreta como predicción positiva.
        title: Título del gráfico.

    Returns:
        Figura Plotly con intervalos comunes de anchura 0.05. Cada histograma
        suma el 100% de su clase, no del total. Más separación suele indicar
        mejor discriminación; esta figura no mide calibración.

    Raises:
        ValueError: Vectores vacíos, dimensiones o longitudes incompatibles,
            etiquetas distintas de 0/1, una sola clase, probabilidades no válidas
            o umbral no finito/fuera de [0, 1].

    Examples:
        >>> fig = plot_probability_distribution([0, 0, 1, 1], [0.1, 0.6, 0.4, 0.9])
        >>> fig.show()
    """
    y, proba = _binary_inputs(y_true, y_proba)
    _validate_threshold(umbral)
    fig = go.Figure()
    for label in [0, 1]:
        values = proba[y == label]
        fig.add_histogram(
            x=values,
            name=f"Clase real {label} (n={len(values)})",
            histnorm="percent",
            xbins={"start": 0, "end": 1, "size": 0.05},
            opacity=0.6,
        )
    fig.add_vline(x=umbral, line_dash="dash", annotation_text=f"Umbral = {umbral:g}")
    fig.update_layout(
        title=title,
        xaxis_title="Probabilidad de la clase 1",
        yaxis_title="Porcentaje dentro de cada clase",
        barmode="overlay",
        template="plotly_white",
    )
    fig.update_xaxes(range=[0, 1])
    return fig
