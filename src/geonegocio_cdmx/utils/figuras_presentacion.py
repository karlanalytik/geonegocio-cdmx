"""Figuras de la presentación ejecutiva (``docs/presentacion/``) con la paleta del ITAM.

Genera, desde las tablas versionadas de ``reports/tablas/`` y la tabla por AGEB de
``etl.universo``, las figuras que usa ``docs/presentacion/index.html`` y las escribe en
``<paths.presentacion>`` (``docs/presentacion/assets/``). También copia ahí el diagrama de fuentes
de ``docs/img/``. Incluye mapas estáticos de los salones (tasa por cada 10 mil habitantes por
AGEB y conteo por hexágono H3) y, del modelado, el mapa de AGEB candidatas y la importancia de
las variables. También deja una versión ligera del mapa interactivo de ``evaluation.mapa``
(``mapa_brecha.html``) para incrustarla como ``<iframe>``: polígonos más simplificados para que pese
menos de 1,000 KB, Leaflet servido desde ``assets/leaflet/`` (copia de Leaflet 1.9.4 de npm,
licencia BSD-2) en lugar del CDN y el mapa base gris claro de Esri en lugar del de CARTO, que
ahora exige clave de API (sus teselas salen con la marca "API KEY REQUIRED"). Con internet se ve
el mapa base; sin internet, los polígonos y los datos se ven igual sobre fondo blanco. Al
regenerar una tabla, la presentación se actualiza con::

    uv run python -m geonegocio_cdmx.utils.figuras_presentacion

Estilo de consultoría: sin bordes ni fondos, rejilla mínima, etiquetas de datos directas, el
dato clave en verde ITAM y el resto en grises. Las figuras miden 9 pulgadas de ancho con letra de
18 pt o más, para que al ocupar media diapositiva (unos 970 px de 1920) el texto quede en 24 px o
más. Cada figura pesa menos de 1,000 KB (límite del
hook ``check-added-large-files``).
"""

from __future__ import annotations

import logging
import re
import shutil
from pathlib import Path

import geopandas as gpd
import h3
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
from matplotlib.figure import Figure
from shapely.geometry import Polygon

from geonegocio_cdmx.config import PROJECT_ROOT, load_config
from geonegocio_cdmx.etl.denue import SCIAN_SALONES, cargar_edicion
from geonegocio_cdmx.evaluation import mapa as mapa_brecha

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
# Clases del mapa de brecha (``evaluation.brecha``): candidatas con los dos modelos, solo con el
# boosting, el resto del modelo y las AGEB del universo que no entraron al ajuste.
COBERTURA_NOMINAL = 0.80  # 1 - alpha de evaluation.conformal (alpha = 0.2)
AGEB_MINIMAS_SUBCOBERTURA = 100  # con menos AGEB, la cobertura de una alcaldía es muy ruidosa
CLASES_ZONAS = [
    "En zona, también al 95 %",
    "En zona (al 80 o 90 %)",
    "Candidata aislada",
    "Resto de las AGEB",
    "Fuera del modelo",
]
ZONAS_EN_TABLA = 5  # primeras zonas por brecha total (tabla de la presentación y rótulos)
CLASES_BRECHA = ["Robustas", "Solo con el boosting", "Resto de las AGEB", "Fuera del modelo"]
# Mapa interactivo para el iframe: simplificación y precisión que lo dejan bajo LIMITE_KB.
TOLERANCIA_MAPA_WEB_M = 35  # metros (``evaluation.mapa`` usa 15 m y pesa más de 1,000 KB)
PRECISION_MAPA_WEB = 1e-4  # grados (~11 m)
LEAFLET_CDN = "https://unpkg.com/leaflet@1.9.4/dist/"
LEAFLET_LOCAL = "leaflet/"
# Capas de teselas de la plantilla (mapa base de CARTO): se cambian por el de Esri, que no pide
# clave. Fondo gris claro y, encima de los polígonos, solo las etiquetas (como en la plantilla).
CAPA_TESELAS = re.compile(r"(?:const \w+ = )?L\.tileLayer\(.*?\)\.addTo\(map\);", re.DOTALL)
ESRI = "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/"
MAPA_BASE = (
    f"L.tileLayer('{ESRI}World_Light_Gray_Base/MapServer/tile/{{z}}/{{y}}/{{x}}',\n"
    "      { attribution: 'Mapa base © Esri | DENUE y Censo 2020, INEGI', maxNativeZoom: 16,"
    " maxZoom: 18 }).addTo(map);\n"
    f"    L.tileLayer('{ESRI}World_Light_Gray_Reference/MapServer/tile/{{z}}/{{y}}/{{x}}',\n"
    "      { pane: 'shadowPane', maxNativeZoom: 16, maxZoom: 18 }).addTo(map);"
)
# Al abrir, el mapa encuadra todas las AGEB y deja libre el panel de la derecha.
ENCUADRE = (
    "map.fitBounds(capa.getBounds(), { paddingTopLeft: [20, 20], "
    "paddingBottomRight: [470, 20] });\n    "
)
ANCLA_ENCUADRE = "function leyenda() {"
# Letra más grande en los paneles del mapa para que se lea al proyectar dentro de la diapositiva,
# y fondo blanco mientras carga el mapa base (o si no hay internet).
ESTILO_PROYECCION = (
    "<style>.leaflet-container{background:#fff}.panel{font-size:20px}#info{width:430px}"
    "#info h1{font-size:24px}.modo button{font-size:18px}.leaflet-popup-content{font-size:18px}"
    ".barra,#leyenda div[style*='width:200px']{width:340px!important}</style>"
)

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
    "log_pob": "Población (log)",
    "pct_18ymas": "% de 18 años y más",
    "pct_fem": "% de mujeres",
    "tasa_pea": "Participación económica",
    "pct_ocupada": "% ocupada",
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


def _tabla(cfg: dict, nombre: str, dtype: dict[str, type] | None = None) -> pd.DataFrame:
    """Lee una tabla de ``reports/tablas/``; si falta, dice qué la genera."""
    ruta = cfg["paths"]["reports"] / "tablas" / f"{nombre}.csv"
    if not ruta.exists():
        logger.error("No existe %s", ruta)
        raise FileNotFoundError(f"No existe {ruta}; ejecuta el EDA o el ETL que la genera")
    return pd.read_csv(ruta, dtype=dtype)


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


def figura_importancia(cfg: dict, destino: Path) -> Path:
    """Importancia por permutación de las variables del boosting (``evaluation.interpretacion``).

    Cada barra es cuánto sube la devianza fuera de muestra al barajar la variable; las dos más
    importantes van en verde.
    """
    tabla = _tabla(cfg, "importancia_permutacion_gb")
    importancia = (
        tabla.set_index("variable")["aumento_deviance"].rename(NOMBRES_VARIABLES).sort_values()
    )
    colores = [VERDE if i >= len(importancia) - 2 else GRIS for i in range(len(importancia))]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(importancia.index, importancia.values, color=colores, height=0.7)
    for i, v in enumerate(importancia.values):
        ax.text(v, i, f"  {v:.2f}", va="center", fontsize=19, color=TEXTO)
    ax.set_xlim(0, importancia.max() * 1.25)
    ax.set_xticks([])
    ax.tick_params(axis="y", labelsize=19, length=0)
    return _guardar(fig, destino, "importancia_variables")


def figura_cobertura(cfg: dict, destino: Path) -> Path:
    """Cobertura empírica del intervalo conforme por alcaldía contra el nivel nominal.

    Lee ``cobertura_conformal.csv`` (``evaluation.brecha``): una fila por alcaldía y una fila
    ``TOTAL``. La alcaldía con menor cobertura entre las de 100 AGEB o más va en dorado: es el
    subcubrimiento que más pesa en las candidatas.

    Raises:
        ValueError: Si la tabla no trae la fila ``TOTAL``.
    """
    tabla = _tabla(cfg, "cobertura_conformal", dtype={"mun": str})
    es_total = tabla["mun"].eq("TOTAL")
    if not es_total.any():
        logger.error("cobertura_conformal.csv no trae la fila TOTAL")
        raise ValueError("cobertura_conformal.csv no trae la fila TOTAL")
    total = float(tabla.loc[es_total, "cobertura"].iloc[0])
    alcaldias = tabla[~es_total].sort_values("cobertura")
    grandes = alcaldias[alcaldias["n"] >= AGEB_MINIMAS_SUBCOBERTURA]
    resaltada = grandes["alcaldia"].iloc[0] if len(grandes) else None
    colores = [ACENTO if a == resaltada else GRIS for a in alcaldias["alcaldia"]]

    fig, ax = plt.subplots(figsize=(10, 8))
    posiciones = np.arange(len(alcaldias))
    ax.barh(posiciones, alcaldias["cobertura"] * 100, color=colores, height=0.7)
    for i, v in enumerate(alcaldias["cobertura"] * 100):
        # Bajo el nominal la etiqueta va dentro de la barra para no cruzar la línea del 80 %.
        dentro = v < COBERTURA_NOMINAL * 100
        ax.text(
            v,
            i,
            f"{v:.1f} %  " if dentro else f"  {v:.1f} %",
            ha="right" if dentro else "left",
            va="center",
            fontsize=17,
            color=TEXTO,
        )
    ax.axvline(COBERTURA_NOMINAL * 100, color=VERDE, linewidth=2.5)
    ax.text(
        COBERTURA_NOMINAL * 100,
        len(alcaldias) - 0.2,
        f" nominal {COBERTURA_NOMINAL:.0%}  ·  global {total:.1%}".replace("%", " %"),
        color=VERDE,
        fontsize=17,
        va="bottom",
    )
    ax.set_yticks(posiciones, alcaldias["alcaldia"])
    ax.set_xlim(50, 100)
    ax.set_ylim(-0.6, len(alcaldias) + 0.6)
    ax.set_xticks([])
    ax.tick_params(axis="y", labelsize=17, length=0)
    return _guardar(fig, destino, "cobertura_alcaldias")


def clasificar_brecha(agebkey: pd.Series, ranking: pd.DataFrame) -> pd.Series:
    """Clase de cada AGEB del universo en el mapa de brecha.

    Args:
        agebkey: Claves de las AGEB del universo (``etl.universo``).
        ranking: Tabla de ``evaluation.brecha`` con ``ageb_key``, ``candidata`` y ``robusta``.

    Returns:
        Una de ``CLASES_BRECHA`` por AGEB, con el índice de ``agebkey``. Las AGEB que no están en
        el ranking (sin población o con variables faltantes) quedan como "Fuera del modelo".
    """
    marcas = ranking.set_index("ageb_key")[["candidata", "robusta"]].astype(bool)
    candidata = agebkey.map(marcas["candidata"])
    robusta = agebkey.map(marcas["robusta"])
    condiciones = [candidata.isna(), robusta.eq(True), candidata.eq(True)]
    clases = np.select(
        condiciones, [CLASES_BRECHA[3], CLASES_BRECHA[0], CLASES_BRECHA[1]], CLASES_BRECHA[2]
    )
    return pd.Series(clases, index=agebkey.index)


def figura_mapa_brecha(cfg: dict, destino: Path) -> Path:
    """Mapa de las AGEB candidatas: observado bajo el intervalo al 80 % con uno o dos modelos."""
    universo = _universo(cfg)
    ranking = _tabla(cfg, "brecha_agebs", dtype={"ageb_key": str})
    clases = clasificar_brecha(universo["agebkey"], ranking)
    colores = dict(zip(CLASES_BRECHA, [VERDE, VERDES[0], GRIS_CLARO, GRIS], strict=True))
    fig, ax = plt.subplots(figsize=(6, 7))
    for clase in reversed(CLASES_BRECHA):  # las robustas al final, encima de todo
        universo[clases.eq(clase)].plot(
            ax=ax, color=colores[clase], edgecolor="white", linewidth=0.08
        )
    etiquetas = [(f"{c} ({int(clases.eq(c).sum()):,})", colores[c]) for c in CLASES_BRECHA]
    _leyenda(ax, etiquetas)
    ax.set_axis_off()
    for clase in CLASES_BRECHA:
        logger.info("Mapa de brecha: %s = %d AGEBs", clase, int(clases.eq(clase).sum()))
    return _guardar(fig, destino, "mapa_brecha")


def clasificar_zonas(
    agebkey: pd.Series, ranking: pd.DataFrame, membresia: pd.DataFrame
) -> pd.Series:
    """Clase de cada AGEB del universo en el mapa de zonas prioritarias.

    Args:
        agebkey: Claves de las AGEB del universo (``etl.universo``).
        ranking: Tabla de ``evaluation.brecha`` con ``ageb_key`` y ``candidata``.
        membresia: Tabla ``zonas_agebs`` de ``evaluation.zonas`` (``ageb_key``, ``zona``,
            ``c95``): las AGEB candidatas que forman zonas de dos o más vecinas.

    Returns:
        Una de ``CLASES_ZONAS`` por AGEB, con el índice de ``agebkey``.
    """
    candidata = agebkey.map(ranking.set_index("ageb_key")["candidata"].astype(bool))
    c95 = agebkey.map(membresia.set_index("ageb_key")["c95"].astype(bool))
    condiciones = [candidata.isna(), c95.eq(True), c95.eq(False), candidata.eq(True)]
    clases = np.select(condiciones, [CLASES_ZONAS[4], *CLASES_ZONAS[:3]], CLASES_ZONAS[3])
    return pd.Series(clases, index=agebkey.index)


def zonas_a_etiquetar(zonas: pd.DataFrame) -> list[str]:
    """Zonas que se rotulan en el mapa: las primeras por brecha total y las que siguen siendo
    candidatas completas al 95 % (todas sus AGEB lo son)."""
    primeras = zonas["zona"].head(ZONAS_EN_TABLA).tolist()
    completas_95 = zonas.loc[zonas["c95"].eq(zonas["agebs"]), "zona"].tolist()
    return primeras + [z for z in completas_95 if z not in primeras]


def _rotular_sin_encimar(ax, rotulos: list[tuple[str, object]]) -> None:
    """Rotula puntos del mapa probando desplazamientos hasta que el rótulo no tape a otro."""
    desplazamientos = [(6, 6), (6, -20), (-34, 6), (-34, -20), (14, 18), (-44, -30)]
    ocupados = []
    renderer = ax.figure.canvas.get_renderer()
    for texto, punto in rotulos:
        for dx, dy in desplazamientos:
            rotulo = ax.annotate(
                texto,
                (punto.x, punto.y),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=14,
                fontweight="bold",
                color=TEXTO,
                bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.85},
            )
            caja = rotulo.get_window_extent(renderer).expanded(1.05, 1.1)
            if not any(caja.overlaps(otra) for otra in ocupados):
                ocupados.append(caja)
                break
            rotulo.remove()
        else:
            logger.warning("No hubo lugar libre para el rótulo %s; se deja encimado", texto)
            ocupados.append(caja)
            ax.add_artist(rotulo)


def figura_mapa_zonas(cfg: dict, destino: Path) -> Path:
    """Mapa de las zonas prioritarias (``evaluation.zonas``) con la paleta de la presentación.

    Las AGEB de una zona van en verde, más oscuro si siguen siendo candidatas al 95 %; las
    candidatas aisladas, en verde claro. Se rotulan las primeras zonas por brecha total y las
    que se sostienen completas al 95 %.
    """
    universo = _universo(cfg)
    ranking = _tabla(cfg, "brecha_agebs", dtype={"ageb_key": str})
    membresia = _tabla(cfg, "zonas_agebs", dtype={"ageb_key": str})
    zonas = _tabla(cfg, "zonas_prioritarias")
    clases = clasificar_zonas(universo["agebkey"], ranking, membresia)
    colores = dict(zip(CLASES_ZONAS, [VERDE, VERDES[1], VERDES[0], GRIS_CLARO, GRIS], strict=True))

    fig, ax = plt.subplots(figsize=(6, 7))
    for clase in reversed(CLASES_ZONAS):  # las zonas al final, encima de todo
        universo[clases.eq(clase)].plot(
            ax=ax, color=colores[clase], edgecolor="white", linewidth=0.08
        )
    etiquetadas = zonas_a_etiquetar(zonas)
    en_zona = universo.merge(membresia, left_on="agebkey", right_on="ageb_key")
    contornos = en_zona[en_zona["zona"].isin(etiquetadas)].dissolve(by="zona")
    if len(contornos) != len(etiquetadas):
        logger.error("Zonas sin polígono: %s", set(etiquetadas) - set(contornos.index))
        raise ValueError("Hay zonas de zonas_prioritarias.csv sin AGEB en el universo")
    contornos.boundary.plot(ax=ax, color=TEXTO, linewidth=0.7)
    ax.set_axis_off()
    _rotular_sin_encimar(
        ax, [(z, f.geometry.representative_point()) for z, f in contornos.iterrows()]
    )
    marcas = [plt.Rectangle((0, 0), 1, 1, color=colores[c]) for c in CLASES_ZONAS]
    ax.legend(
        marcas,
        [f"{c} ({int(clases.eq(c).sum()):,})" for c in CLASES_ZONAS],
        loc="upper center",  # debajo del mapa, en dos columnas: no tapa ninguna AGEB
        bbox_to_anchor=(0.5, 0.03),
        ncol=2,
        fontsize=14,
        frameon=False,
        handlelength=1.0,
    )
    logger.info("Mapa de zonas: %d rotuladas (%s)", len(etiquetadas), ", ".join(etiquetadas))
    return _guardar(fig, destino, "mapa_zonas")


def usar_leaflet_local(html: str) -> str:
    """Prepara el mapa web para el iframe de la presentación.

    Cambia Leaflet del CDN por la copia de ``assets/leaflet/``, cambia el mapa base de CARTO por
    el de Esri (fondo y etiquetas), encuadra todas las AGEB al abrir y agrega el estilo de la
    presentación. Solo el mapa base necesita internet.

    Args:
        html: Mapa web que escribe ``evaluation.mapa.mapa_web``.

    Returns:
        El HTML listo para ``assets/mapa_brecha.html``.

    Raises:
        ValueError: Si el HTML no carga Leaflet del CDN esperado, no trae las dos capas de
            teselas o no tiene dónde encuadrar el mapa (cambió la plantilla).
    """
    capas = CAPA_TESELAS.findall(html)
    if len(capas) != 2:
        logger.error("El mapa web trae %d capas de teselas; se esperaban 2", len(capas))
        raise ValueError(
            f"El mapa web trae {len(capas)} capas de teselas; revisa evaluation/mapa_plantilla.html"
        )
    # En una sola pasada: la primera capa se cambia por las dos de Esri y la segunda se quita.
    inicio_primera = CAPA_TESELAS.search(html).start()
    html = CAPA_TESELAS.sub(lambda capa: MAPA_BASE if capa.start() == inicio_primera else "", html)
    if html.count(ANCLA_ENCUADRE) != 1:
        logger.error("El mapa web no tiene la función leyenda() para encuadrar el mapa")
        raise ValueError("El mapa web cambió; revisa evaluation/mapa_plantilla.html")
    html = html.replace(ANCLA_ENCUADRE, ENCUADRE + ANCLA_ENCUADRE)
    for archivo in ("leaflet.css", "leaflet.js"):
        url = LEAFLET_CDN + archivo
        if url not in html:
            logger.error("El mapa web no carga %s", url)
            raise ValueError(f"El mapa web no carga {url}; revisa evaluation/mapa_plantilla.html")
        html = html.replace(url, LEAFLET_LOCAL + archivo)
    html = html.replace("</head>", ESTILO_PROYECCION + "</head>", 1)
    # Sin espacios al final de línea y con salto final, como piden los hooks de pre-commit.
    return "\n".join(linea.rstrip() for linea in html.splitlines()) + "\n"


def exportar_mapa_interactivo(cfg: dict, destino: Path) -> Path:
    """Versión ligera del mapa interactivo de la brecha para incrustarla como ``<iframe>``.

    Reusa ``evaluation.mapa`` (unión con el ranking y escritura del HTML) sobre los polígonos del
    universo, con más simplificación y menos decimales para pasar el límite de tamaño del repo.
    """
    leaflet = destino / LEAFLET_LOCAL / "leaflet.js"
    if not leaflet.exists():
        logger.error("No existe %s", leaflet)
        raise FileNotFoundError(f"No existe {leaflet}; copia Leaflet 1.9.4 (npm) a esa carpeta")
    edicion = cfg["denue"]["edicion_referencia"]
    poligonos = mapa_brecha.leer_poligonos(
        cfg["paths"]["processed"] / f"universo_agebs_{edicion}.parquet"
    )
    ranking = _tabla(cfg, "brecha_agebs", dtype={"ageb_key": str})
    gdf = mapa_brecha.unir(poligonos, ranking)
    metrico = gdf.to_crs(gdf.estimate_utm_crs())
    metrico["geometry"] = metrico.geometry.simplify(TOLERANCIA_MAPA_WEB_M, preserve_topology=True)
    gdf = metrico.to_crs(mapa_brecha.CRS_WEB)
    gdf["geometry"] = shapely.set_precision(gdf.geometry.values, PRECISION_MAPA_WEB)
    if gdf.geometry.is_empty.any():
        raise ValueError("La simplificación dejó AGEB sin geometría; baja la tolerancia")
    ruta = mapa_brecha.mapa_web(gdf, destino / "mapa_brecha.html")
    ruta.write_text(usar_leaflet_local(ruta.read_text(encoding="utf-8")), encoding="utf-8")
    kb = ruta.stat().st_size / 1024
    if kb > LIMITE_KB:
        logger.error("%s pesa %.0f KB (límite %d KB)", ruta.name, kb, LIMITE_KB)
        raise ValueError(f"{ruta.name} pesa {kb:.0f} KB, más que el límite de {LIMITE_KB} KB")
    logger.info("Mapa interactivo %s: %d AGEB (%.0f KB)", ruta.name, len(gdf), kb)
    return ruta


def copiar_figura_mapa_interactivo(cfg: dict, destino: Path) -> Path:
    """Copia la figura de ``evaluation.mapa``: respaldo del iframe en el PDF y sin internet."""
    origen = cfg["paths"]["reports"] / "mapa" / "mapa_brecha.png"
    if not origen.exists():
        raise FileNotFoundError(f"No existe {origen}; corre antes evaluation.mapa")
    ruta = destino / "mapa_brecha_interactivo.png"
    shutil.copyfile(origen, ruta)
    kb = ruta.stat().st_size / 1024
    if kb > LIMITE_KB:
        raise ValueError(f"{ruta.name} pesa {kb:.0f} KB, más que el límite de {LIMITE_KB} KB")
    logger.info("Figura del mapa interactivo copiada a %s (%.0f KB)", ruta, kb)
    return ruta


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
        figura_importancia(cfg, destino),
        figura_cobertura(cfg, destino),
        figura_mapa_brecha(cfg, destino),
        figura_mapa_zonas(cfg, destino),
        exportar_mapa_interactivo(cfg, destino),
        copiar_figura_mapa_interactivo(cfg, destino),
    ]


def main() -> None:
    """Punto de entrada de línea de comandos."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    rutas = generar()
    logger.info("%d archivos en %s", len(rutas), rutas[0].parent)


if __name__ == "__main__":
    main()
