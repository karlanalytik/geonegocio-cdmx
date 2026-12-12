"""Figuras de la presentación ejecutiva (``docs/presentacion/``) con la paleta del ITAM.

Genera, desde las tablas versionadas de ``reports/tablas/`` y la tabla por AGEB de
``etl.universo``, las figuras que usa ``docs/presentacion/index.html`` y las escribe en
``<paths.presentacion>`` (``docs/presentacion/assets/``). También copia ahí el diagrama de fuentes
de ``docs/img/``. Incluye mapas estáticos de los salones: tasa por cada 10 mil habitantes por
AGEB y conteo por hexágono H3. Al regenerar una tabla, la presentación se actualiza con::

    uv run python -m geonegocio_cdmx.utils.figuras_presentacion

Estilo de consultoría: sin bordes ni fondos, rejilla mínima, etiquetas de datos directas, el
dato clave en verde ITAM y el resto en grises. Las figuras miden 9 pulgadas de ancho con letra de
18 pt o más, para que al ocupar media diapositiva (unos 970 px de 1920) el texto quede en 24 px o
más. Cada figura pesa menos de 1,000 KB (límite del
hook ``check-added-large-files``).
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

import geopandas as gpd
import h3
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from shapely.geometry import Polygon

from geonegocio_cdmx.config import PROJECT_ROOT, load_config
from geonegocio_cdmx.etl.denue import SCIAN_SALONES, cargar_edicion

logger = logging.getLogger(__name__)

# Verde de itam.mx (variable --green de su hoja de estilos) y neutros de la presentación.
VERDE = "#006851"
TEXTO = "#1F2A24"
GRIS_OSCURO = "#5F6B66"
GRIS = "#B8C0BC"
GRIS_CLARO = "#E6EAE8"
ACENTO = "#B08D3C"  # dorado apagado: AGEBs habitadas sin salones
DPI = 150
LIMITE_KB = 1_000
# Escala secuencial de verdes (de claro al verde ITAM) para los mapas.
VERDES = ["#9FCBBB", "#5EA488", "#2C7F62", VERDE]  # se distinguen del blanco
POBLACION_MINIMA = 100  # debajo de esto la tasa por habitante es inestable (EDA 04)
RESOLUCION_H3 = 8  # hexágonos de ~0.74 km²
CLASES_TASA = ["0", "Hasta 15", "15 a 25", "25 a 40", "Más de 40"]
CLASES_H3 = ["1 a 10", "11 a 25", "26 a 50", "Más de 50"]

NOMBRES_VARIABLES = {
    "area_km2": "Área",
    "pobtot": "Población",
    "hab_por_km2": "Densidad",
    "tvivparhab": "Viviendas",
    "pct_60ymas": "% de 60 años y más",
    "graproes": "Escolaridad",
    "pct_auto": "% con automóvil",
    "pct_internet": "% con internet",
    "n_salones": "Salones",
}


def aplicar_estilo() -> None:
    """Estilo de matplotlib para proyectar: letra grande, sin marco ni rejilla vertical."""
    plt.rcParams.update(
        {
            "font.family": ["Helvetica Neue", "Arial", "sans-serif"],
            "font.size": 18,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": GRIS,
            "axes.labelcolor": GRIS_OSCURO,
            "axes.grid": False,
            "xtick.color": GRIS_OSCURO,
            "ytick.color": TEXTO,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _tabla(cfg: dict, nombre: str) -> pd.DataFrame:
    """Lee una tabla de ``reports/tablas/``; si falta, dice qué la genera."""
    ruta = cfg["paths"]["reports"] / "tablas" / f"{nombre}.csv"
    if not ruta.exists():
        logger.error("No existe %s", ruta)
        raise FileNotFoundError(f"No existe {ruta}; ejecuta el EDA o el ETL que la genera")
    return pd.read_csv(ruta)


def _guardar(fig: Figure, destino: Path, nombre: str) -> Path:
    """Guarda la figura en PNG y verifica que no pase el límite de tamaño del repo."""
    ruta = destino / f"{nombre}.png"
    fig.savefig(ruta, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    kb = ruta.stat().st_size / 1024
    if kb > LIMITE_KB:
        logger.error("%s pesa %.0f KB (límite %d KB)", ruta.name, kb, LIMITE_KB)
        raise ValueError(f"{ruta.name} pesa {kb:.0f} KB, más que el límite de {LIMITE_KB} KB")
    logger.info("Figura %s (%.0f KB)", ruta.name, kb)
    return ruta


def figura_altas(cfg: dict, destino: Path) -> Path:
    """Altas de 05/2025 a 05/2026 contadas por CLEE contra las reales (por ``id``)."""
    tabla = _tabla(cfg, "eda/01_altas_bajas_id_clee")
    fila = tabla[tabla["ventana"].str.startswith("2025-05")].iloc[0]
    valores = pd.Series(
        {
            "Altas por clave CLEE": fila["altas_clee"],
            "Altas por identificador (id)": fila["altas_id"],
        }
    )
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.barh(valores.index[::-1], valores.values[::-1], color=[VERDE, GRIS], height=0.6)
    for i, v in enumerate(valores.values[::-1]):
        ax.text(v, i, f"  {v:,.0f}", va="center", fontsize=22, color=TEXTO)
    ax.set_xlim(0, valores.max() * 1.3)
    ax.set_xticks([])
    ax.tick_params(axis="y", labelsize=19, length=0)
    return _guardar(fig, destino, "altas_id_clee")


def figura_ceros(cfg: dict, destino: Path) -> Path:
    """AGEBs habitadas sin salones: observadas contra esperadas por cada modelo."""
    tabla = _tabla(cfg, "eda/04_ceros_y_dispersion").set_index("indicador")["valor"]
    valores = pd.Series(
        {
            "Observadas": tabla["Ceros observados en la muestra"],
            "Poisson": tabla["Ceros esperados: Poisson con población"],
            "Binomial\nnegativa": tabla["Ceros esperados: binomial negativa con población"],
            "Binomial neg.\ncon perfil": tabla[
                "Ceros esperados: binomial negativa con población, área y perfil"
            ],
        }
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(valores.index, valores.values, color=[VERDE, GRIS, GRIS, GRIS], width=0.6)
    for i, v in enumerate(valores.values):
        ax.text(i, v, f"{v:,.0f}", ha="center", va="bottom", fontsize=22, color=TEXTO)
    ax.set_yticks([])
    ax.spines["bottom"].set_color(GRIS)
    ax.tick_params(axis="x", labelsize=18, length=0)
    return _guardar(fig, destino, "ceros_esperados")


def figura_tasa_tamano(cfg: dict, destino: Path) -> Path:
    """Salones por cada 10 mil habitantes según el tamaño de la AGEB (100 o más habitantes)."""
    tabla = _tabla(cfg, "eda/04_poblacion_por_tamano").set_index("habitantes_en_la_ageb")
    tasas = tabla["salones_por_10mil_hab"].drop(["0", "1 a 99"])
    colores = [VERDE if i in (0, len(tasas) - 1) else GRIS for i in range(len(tasas))]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar([e.replace(" a ", "\na ") for e in tasas.index], tasas.values, color=colores, width=0.6)
    for i, v in enumerate(tasas.values):
        ax.text(i, v, f"{v:.0f}", ha="center", va="bottom", fontsize=22, color=TEXTO)
    ax.set_yticks([])
    ax.spines["bottom"].set_color(GRIS)
    ax.set_xlabel("Habitantes en la AGEB", fontsize=18)
    ax.tick_params(axis="x", labelsize=18, length=0)
    return _guardar(fig, destino, "tasa_por_tamano")


def figura_moran(cfg: dict, destino: Path) -> Path:
    """I de Moran por variable: cuánto se parecen las AGEBs vecinas."""
    tabla = _tabla(cfg, "eda/04_semejanza_agebs").set_index("variable")
    moran = tabla["moran_vecinos"].rename(NOMBRES_VARIABLES).sort_values()
    colores = [VERDE if v == "Salones" else GRIS for v in moran.index]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(moran.index, moran.values, color=colores, height=0.7)
    for i, v in enumerate(moran.values):
        ax.text(v, i, f"  {v:.2f}", va="center", fontsize=19, color=TEXTO)
    ax.set_xlim(0, 0.9)
    ax.set_xticks([])
    ax.tick_params(axis="y", labelsize=19, length=0)
    return _guardar(fig, destino, "moran_vecinos")


def figura_mapa_universo(cfg: dict, destino: Path) -> Path:
    """Mapa del universo: AGEBs con salones, sin salones y sin población."""
    universo = _universo(cfg)
    grupos = {
        "Con salones": (universo["n_salones"].gt(0) & ~universo["sin_poblacion"], GRIS_CLARO),
        "Sin salones": (universo["n_salones"].eq(0) & ~universo["sin_poblacion"], VERDE),
        "Sin población": (universo["sin_poblacion"], GRIS_OSCURO),
    }
    fig, ax = plt.subplots(figsize=(6, 7))
    for filtro, color in grupos.values():
        universo[filtro].plot(ax=ax, color=color, edgecolor="white", linewidth=0.1)
    for nombre, (filtro, _) in grupos.items():
        logger.info("Mapa del universo: %s = %d AGEBs", nombre, int(filtro.sum()))
    ax.set_axis_off()  # la leyenda va en el HTML, con letra de 24 px o más
    return _guardar(fig, destino, "mapa_universo")


def clasificar_tasa(universo: pd.DataFrame) -> pd.Series:
    """Clase de la tasa de salones por cada 10 mil habitantes de cada AGEB.

    Args:
        universo: Tabla por AGEB con ``n_salones`` y ``pobtot``.

    Returns:
        Una de ``CLASES_TASA``, o ``"Sin dato"`` si la AGEB tiene menos de
        ``POBLACION_MINIMA`` habitantes.
    """
    poblada = universo["pobtot"].ge(POBLACION_MINIMA)
    tasa = 1e4 * universo["n_salones"] / universo["pobtot"].where(poblada)
    condiciones = [
        ~poblada,
        tasa.eq(0),
        tasa.le(15),
        tasa.le(25),
        tasa.le(40),
    ]
    return pd.Series(
        np.select(condiciones, ["Sin dato", *CLASES_TASA[:4]], default=CLASES_TASA[4]),
        index=universo.index,
    )


def contar_por_h3(latitud: pd.Series, longitud: pd.Series, resolucion: int) -> pd.Series:
    """Cuenta puntos por celda H3.

    Args:
        latitud: Latitudes en WGS84.
        longitud: Longitudes en WGS84.
        resolucion: Resolución H3.

    Returns:
        Conteo por celda, indexado por el identificador H3.
    """
    celdas = [
        h3.latlng_to_cell(lat, lon, resolucion) for lat, lon in zip(latitud, longitud, strict=True)
    ]
    return pd.Series(celdas, dtype=str).value_counts()


def _leyenda(ax, etiquetas_colores: list[tuple[str, str]]) -> None:
    """Leyenda de cuadros de color a la derecha del mapa, con letra grande."""
    marcas = [plt.Rectangle((0, 0), 1, 1, color=color) for _, color in etiquetas_colores]
    ax.legend(
        marcas,
        [etiqueta for etiqueta, _ in etiquetas_colores],
        loc="center left",
        bbox_to_anchor=(1.0, 0.5),
        fontsize=19,
        frameon=False,
        handlelength=1.2,
    )


def figura_mapa_tasa(cfg: dict, destino: Path) -> Path:
    """Mapa de salones por cada 10 mil habitantes por AGEB."""
    universo = _universo(cfg)
    clases = clasificar_tasa(universo)
    colores = {"0": ACENTO} | dict(zip(CLASES_TASA[1:], VERDES, strict=True))
    colores["Sin dato"] = GRIS_CLARO
    fig, ax = plt.subplots(figsize=(6, 7))
    for clase, color in colores.items():
        universo[clases.eq(clase)].plot(ax=ax, color=color, edgecolor="white", linewidth=0.08)
    nombres = {"0": "0: habitadas sin salones"}
    etiquetas = [
        (f"{nombres.get(c, c)} ({int(clases.eq(c).sum()):,})", colores[c]) for c in colores
    ]
    _leyenda(ax, etiquetas)
    ax.set_axis_off()
    return _guardar(fig, destino, "mapa_tasa_ageb")


def figura_mapa_h3(cfg: dict, destino: Path) -> Path:
    """Mapa de salones por hexágono H3 (resolución 8), con el contorno de la CDMX."""
    edicion = cfg["denue"]["edicion_referencia"]
    denue = cargar_edicion(edicion, ["codigo_act", "latitud", "longitud"], cfg)
    salones = denue[denue["codigo_act"].eq(SCIAN_SALONES)].dropna(subset=["latitud", "longitud"])
    conteo = contar_por_h3(salones["latitud"], salones["longitud"], RESOLUCION_H3)
    hexagonos = gpd.GeoDataFrame(
        {"celda": conteo.index, "salones": conteo.to_numpy()},
        geometry=[
            Polygon([(lon, lat) for lat, lon in h3.cell_to_boundary(c)]) for c in conteo.index
        ],
        crs="EPSG:4326",
    )
    cortes = [0, 10, 25, 50, np.inf]
    clases = pd.cut(hexagonos["salones"], cortes, labels=CLASES_H3).astype(str)
    limite = cfg["paths"]["processed"] / f"marco_entidad_{cfg['marco']['version']}.parquet"
    fig, ax = plt.subplots(figsize=(6, 7))
    if limite.exists():
        gpd.read_parquet(limite).plot(ax=ax, color="white", edgecolor=GRIS, linewidth=0.8)
    else:
        logger.warning("No existe %s; el mapa va sin contorno de la CDMX", limite)
    colores = dict(zip(CLASES_H3, VERDES, strict=True))
    for clase, color in colores.items():
        hexagonos[clases.eq(clase)].plot(ax=ax, color=color, edgecolor="white", linewidth=0.15)
    etiquetas = [(f"{c} ({int(clases.eq(c).sum()):,})", colores[c]) for c in colores]
    _leyenda(ax, etiquetas)
    ax.set_axis_off()
    logger.info(
        "Mapa H3: %d salones en %d hexágonos de resolución %d",
        len(salones),
        len(hexagonos),
        RESOLUCION_H3,
    )
    return _guardar(fig, destino, "mapa_h3_salones")


def _universo(cfg: dict) -> gpd.GeoDataFrame:
    """Tabla por AGEB de la edición de referencia (salida de ``etl.universo``)."""
    edicion = cfg["denue"]["edicion_referencia"]
    ruta = cfg["paths"]["processed"] / f"universo_agebs_{edicion}.parquet"
    if not ruta.exists():
        logger.error("No existe %s", ruta)
        raise FileNotFoundError(f"No existe {ruta}; corre antes etl.universo")
    return gpd.read_parquet(ruta)


def copiar_diagrama(destino: Path) -> Path:
    """Copia el diagrama de fuentes de ``docs/img/`` a la carpeta de la presentación."""
    origen = PROJECT_ROOT / "docs" / "img" / "conexion_fuentes_ageb.png"
    if not origen.exists():
        raise FileNotFoundError(f"No existe {origen}")
    ruta = destino / origen.name
    shutil.copyfile(origen, ruta)
    logger.info("Diagrama copiado a %s", ruta)
    return ruta


def generar(cfg: dict | None = None) -> list[Path]:
    """Genera todas las figuras de la presentación.

    Args:
        cfg: Configuración del proyecto; por defecto ``load_config()``.

    Returns:
        Rutas de los archivos escritos.
    """
    cfg = cfg or load_config()
    destino = cfg["paths"]["presentacion"]
    destino.mkdir(parents=True, exist_ok=True)
    aplicar_estilo()
    return [
        copiar_diagrama(destino),
        figura_altas(cfg, destino),
        figura_mapa_universo(cfg, destino),
        figura_ceros(cfg, destino),
        figura_tasa_tamano(cfg, destino),
        figura_moran(cfg, destino),
        figura_mapa_tasa(cfg, destino),
        figura_mapa_h3(cfg, destino),
    ]


def main() -> None:
    """Punto de entrada de línea de comandos."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    rutas = generar()
    logger.info("%d archivos en %s", len(rutas), rutas[0].parent)


if __name__ == "__main__":
    main()
