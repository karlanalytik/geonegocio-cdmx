"""Exporta capas de los salones para explorarlas en Kepler.gl (o QGIS, lonboard, etc.).

Escribe en ``<paths.mapas>`` (``data/processed/mapas/``, no se versiona) tres archivos listos
para arrastrar a https://kepler.gl/demo, que procesa los datos en el navegador sin subirlos:

- ``salones_<edicion>.csv``: un renglón por salón de belleza con coordenadas (``lat``, ``lng``),
  nombre, tamaño, AGEB, alcaldía y su celda H3 en resoluciones 8 y 9.
- ``agebs_<edicion>.geojson``: polígonos del universo (simplificados a 5 m para que pesen poco)
  con salones, población, tasa por cada 10 mil habitantes y marcas de calidad.
- ``limite_cdmx.geojson``: el contorno de la CDMX.

Uso (desde la raíz del repo; requiere haber corrido el ETL completo)::

    uv run python -m geonegocio_cdmx.utils.exportar_mapas

Reglas DQ: se exportan todos los salones con coordenadas y todas las AGEBs del universo, y la
simplificación no puede dejar geometrías inválidas; si algo no cuadra, se detiene.
"""

from __future__ import annotations

import logging
from pathlib import Path

import geopandas as gpd
import h3
import numpy as np
import pandas as pd
from shapely import make_valid

from geonegocio_cdmx.config import load_config
from geonegocio_cdmx.etl.denue import SCIAN_SALONES, cargar_edicion

logger = logging.getLogger(__name__)

TOLERANCIA_M = 5  # simplificación de polígonos, en metros (UTM 14N)
CRS_METRICO = "EPSG:32614"
CRS_GUARDADO = "EPSG:4326"
POBLACION_MINIMA = 100  # debajo de esto la tasa por habitante es inestable (EDA 04)
DECIMALES = 6  # ~10 cm en coordenadas geográficas
ALCALDIAS = {
    "002": "Azcapotzalco", "003": "Coyoacán", "004": "Cuajimalpa", "005": "Gustavo A. Madero",
    "006": "Iztacalco", "007": "Iztapalapa", "008": "Magdalena Contreras", "009": "Milpa Alta",
    "010": "Álvaro Obregón", "011": "Tláhuac", "012": "Tlalpan", "013": "Xochimilco",
    "014": "Benito Juárez", "015": "Cuauhtémoc", "016": "Miguel Hidalgo",
    "017": "Venustiano Carranza",
}  # fmt: skip


def capa_salones(df_denue: pd.DataFrame) -> pd.DataFrame:
    """Salones con coordenadas, con su celda H3 y su alcaldía.

    Args:
        df_denue: Una edición de la DENUE con ``id``, ``nom_estab``, ``codigo_act``,
            ``per_ocu``, ``agebkey``, ``latitud`` y ``longitud``.

    Returns:
        Un renglón por salón con ``lat``/``lng`` (nombres que Kepler.gl reconoce como
        coordenadas), ``h3_8`` y ``h3_9``.
    """
    salones = df_denue[df_denue["codigo_act"].eq(SCIAN_SALONES)].dropna(
        subset=["latitud", "longitud"]
    )
    capa = pd.DataFrame(
        {
            "id": salones["id"].to_numpy(),
            "nom_estab": salones["nom_estab"].to_numpy(),
            "per_ocu": salones["per_ocu"].to_numpy(),
            "agebkey": salones["agebkey"].to_numpy(),
            "alcaldia": salones["agebkey"].str[2:5].map(ALCALDIAS).to_numpy(),
            "lat": salones["latitud"].round(DECIMALES).to_numpy(),
            "lng": salones["longitud"].round(DECIMALES).to_numpy(),
        }
    )
    for resolucion in (8, 9):
        capa[f"h3_{resolucion}"] = [
            h3.latlng_to_cell(lat, lng, resolucion)
            for lat, lng in zip(capa["lat"], capa["lng"], strict=True)
        ]
    return capa


def capa_agebs(universo: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Polígonos del universo simplificados, con salones, población y tasa.

    Args:
        universo: Tabla por AGEB (``etl.universo``) en ``EPSG:4326``.

    Returns:
        Una fila por AGEB con ``alcaldia``, ``n_salones``, ``pobtot``, ``salones_10mil`` (nulo
        si la AGEB tiene menos de ``POBLACION_MINIMA`` habitantes) y marcas de calidad.

    Raises:
        ValueError: Si la simplificación deja geometrías inválidas que no se pueden reparar.
    """
    capa = universo[
        ["agebkey", "cve_mun", "n_salones", "pobtot", "sin_poblacion", "con_suprimidos", "geometry"]
    ].copy()
    capa["alcaldia"] = capa["cve_mun"].map(ALCALDIAS)
    poblada = capa["pobtot"].ge(POBLACION_MINIMA)
    capa["salones_10mil"] = np.where(
        poblada, (1e4 * capa["n_salones"] / capa["pobtot"].where(poblada)).round(1), np.nan
    )
    simplificada = capa.to_crs(CRS_METRICO).simplify(TOLERANCIA_M, preserve_topology=True)
    capa["geometry"] = simplificada.to_crs(CRS_GUARDADO).values
    invalidas = ~capa.is_valid
    if invalidas.any():
        logger.warning("Se reparan %d geometrías tras simplificar", int(invalidas.sum()))
        capa.loc[invalidas, "geometry"] = make_valid(capa.loc[invalidas, "geometry"].values)
    if not capa.is_valid.all():
        raise ValueError("La simplificación dejó geometrías inválidas")
    columnas = [
        "agebkey",
        "alcaldia",
        "n_salones",
        "pobtot",
        "salones_10mil",
        "sin_poblacion",
        "con_suprimidos",
        "geometry",
    ]
    return gpd.GeoDataFrame(capa[columnas], geometry="geometry", crs=CRS_GUARDADO)


def _geojson(gdf: gpd.GeoDataFrame, ruta: Path) -> Path:
    """Escribe GeoJSON con coordenadas de ``DECIMALES`` decimales."""
    gdf.to_file(ruta, driver="GeoJSON", COORDINATE_PRECISION=DECIMALES)
    logger.info("%s (%.1f MB, %d registros)", ruta.name, ruta.stat().st_size / 1e6, len(gdf))
    return ruta


def exportar(cfg: dict | None = None) -> list[Path]:
    """Exporta las tres capas de la edición de referencia.

    Args:
        cfg: Configuración del proyecto; por defecto ``load_config()``.

    Returns:
        Rutas de los archivos escritos.

    Raises:
        FileNotFoundError: Si falta la tabla por AGEB o el límite estatal.
        ValueError: Si las capas no cuadran con sus fuentes.
    """
    cfg = cfg or load_config()
    edicion = cfg["denue"]["edicion_referencia"]
    procesados = cfg["paths"]["processed"]
    destino = cfg["paths"]["mapas"]
    destino.mkdir(parents=True, exist_ok=True)

    ruta_universo = procesados / f"universo_agebs_{edicion}.parquet"
    ruta_limite = procesados / f"marco_entidad_{cfg['marco']['version']}.parquet"
    for ruta, modulo in ((ruta_universo, "etl.universo"), (ruta_limite, "etl.ageb")):
        if not ruta.exists():
            logger.error("No existe %s", ruta)
            raise FileNotFoundError(f"No existe {ruta}; corre antes {modulo}")

    columnas = ["id", "nom_estab", "codigo_act", "per_ocu", "agebkey", "latitud", "longitud"]
    denue = cargar_edicion(edicion, columnas, cfg)
    salones = capa_salones(denue)
    esperados = int(
        (
            denue["codigo_act"].eq(SCIAN_SALONES) & denue[["latitud", "longitud"]].notna().all(1)
        ).sum()
    )
    if len(salones) != esperados:
        raise ValueError(f"Salones exportados {len(salones)} contra {esperados} en la DENUE")
    ruta_salones = destino / f"salones_{edicion}.csv"
    salones.to_csv(ruta_salones, index=False)
    logger.info("%s (%d salones)", ruta_salones.name, len(salones))

    universo = gpd.read_parquet(ruta_universo)
    agebs = capa_agebs(universo)
    if len(agebs) != len(universo):
        raise ValueError(f"AGEBs exportadas {len(agebs)} contra {len(universo)} del universo")

    return [
        ruta_salones,
        _geojson(agebs, destino / f"agebs_{edicion}.geojson"),
        _geojson(gpd.read_parquet(ruta_limite), destino / "limite_cdmx.geojson"),
    ]


def main() -> None:
    """Punto de entrada de línea de comandos."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    rutas = exportar()
    logger.info("Capas para Kepler.gl en %s: arrástralas a https://kepler.gl/demo", rutas[0].parent)


if __name__ == "__main__":
    main()
