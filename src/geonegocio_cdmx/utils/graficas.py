"""Estilo común de las gráficas del proyecto y guardado de figuras y tablas en ``reports/``.

Todos los notebooks y módulos usan la misma paleta y el mismo formato para que el reporte y la
presentación se vean como una sola pieza::

    from geonegocio_cdmx.utils.graficas import COLORES, aplicar_estilo, guardar_figura

    aplicar_estilo()
    fig, ax = plt.subplots()
    ax.plot(x, y, color=COLORES["acento"])
    guardar_figura(fig, "01_tamano_directorio")
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import StrMethodFormatter

from geonegocio_cdmx.config import load_config

logger = logging.getLogger(__name__)

# Un color fuerte para lo que se mide (salones), gris para el contexto.
COLORES = {
    "acento": "#b5174b",  # salones y la serie principal
    "secundario": "#2f6690",  # segunda serie en comparaciones
    "terciario": "#d08c2e",  # tercera serie en comparaciones
    "tinta": "#1d232a",  # títulos y anotaciones
    "gris": "#8d969e",  # contexto (toda la DENUE, otros giros)
    "gris_claro": "#d6dbe0",  # rejillas, fondos de barras
}
DPI_GUARDADO = 200


def aplicar_estilo() -> None:
    """Fija el estilo de matplotlib para todas las gráficas de la sesión."""
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "figure.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": COLORES["gris"],
            "axes.labelcolor": COLORES["tinta"],
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlecolor": COLORES["tinta"],
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": COLORES["gris_claro"],
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "xtick.color": COLORES["tinta"],
            "ytick.color": COLORES["tinta"],
            "font.size": 10,
            "legend.frameon": False,
        }
    )


def formato_miles(ax: Axes, eje: str = "y") -> None:
    """Muestra el eje con separador de miles (20,000 en lugar de 20000)."""
    formato = StrMethodFormatter("{x:,.0f}")
    (ax.yaxis if eje == "y" else ax.xaxis).set_major_formatter(formato)


def _carpeta(tipo: str, subcarpeta: str, cfg: dict | None) -> Path:
    cfg = cfg or load_config()
    carpeta = cfg["paths"]["reports"] / tipo / subcarpeta
    carpeta.mkdir(parents=True, exist_ok=True)
    return carpeta


def guardar_figura(
    fig: Figure, nombre: str, subcarpeta: str = "eda", cfg: dict | None = None
) -> Path:
    """Guarda una figura como PNG en ``<paths.reports>/figures/<subcarpeta>/<nombre>.png``.

    Args:
        fig: Figura de matplotlib.
        nombre: Nombre del archivo sin extensión (ej. ``"01_tamano_directorio"``).
        subcarpeta: Carpeta dentro de ``reports/figures``.
        cfg: Configuración del proyecto; por defecto ``load_config()``.

    Returns:
        Ruta del archivo escrito.
    """
    ruta = _carpeta("figures", subcarpeta, cfg) / f"{nombre}.png"
    fig.savefig(ruta, dpi=DPI_GUARDADO, bbox_inches="tight")
    logger.info("Figura guardada en %s", ruta)
    return ruta


def guardar_tabla(
    df: pd.DataFrame, nombre: str, subcarpeta: str = "eda", cfg: dict | None = None
) -> Path:
    """Guarda una tabla como CSV en ``<paths.reports>/tablas/<subcarpeta>/<nombre>.csv``.

    Args:
        df: Tabla a guardar; el índice se escribe solo si tiene nombre.
        nombre: Nombre del archivo sin extensión.
        subcarpeta: Carpeta dentro de ``reports/tablas``.
        cfg: Configuración del proyecto; por defecto ``load_config()``.

    Returns:
        Ruta del archivo escrito.
    """
    ruta = _carpeta("tablas", subcarpeta, cfg) / f"{nombre}.csv"
    df.to_csv(ruta, index=df.index.name is not None)
    logger.info("Tabla guardada en %s", ruta)
    return ruta
