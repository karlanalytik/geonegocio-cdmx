"""Tabla por AGEB: el universo del modelo (DENUE + Censo 2020 + marco geoestadístico).

Une por ``agebkey`` las salidas de los tres ETL y escribe:

- ``<paths.processed>/universo_agebs_<edicion>.parquet``: GeoParquet en WGS84 (``EPSG:4326``),
  una fila por AGEB urbana con Censo y polígono: ``cve_mun`` (alcaldía, para la validación
  cruzada por grupos), ``n_salones`` y ``n_micro`` de la edición de referencia de la DENUE (0 si
  no tiene salones), ``area_km2``, los indicadores del Censo, las marcas ``sin_poblacion`` y
  ``con_suprimidos`` y el polígono.
- ``<paths.reports>/tablas/cifras_control_universo_agebs.csv``: cifras control.

Uso (desde la raíz del repo; requiere haber corrido ``etl.denue``, ``etl.censo`` y
``etl.ageb``)::

    uv run python -m geonegocio_cdmx.etl.universo

Decisiones:

- Universo = AGEBs urbanas con Censo **y** polígono: la validación espacial y los mapas
  necesitan la geometría. Las AGEBs del Censo sin polígono se excluyen y se cuentan.
- Las AGEBs sin salones entran con ``n_salones = 0``: son ceros reales, no faltantes.
- Las AGEBs sin población o con indicadores suprimidos se marcan y no se descartan: esa
  decisión es del modelado.
- Aquí no se calculan variables derivadas (porcentajes, tasas): eso es de ``features``.
"""

from __future__ import annotations

import argparse
import logging

import geopandas as gpd
import pandas as pd

from geonegocio_cdmx.config import load_config

logger = logging.getLogger(__name__)

COLUMNAS_SALONES = ["n_salones", "n_micro"]
ARCHIVO_CIFRAS = "cifras_control_universo_agebs.csv"


def construir_universo(
    salones: pd.DataFrame, censo: pd.DataFrame, marco: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    """Une las tres fuentes por ``agebkey`` en una fila por AGEB del universo.

    Args:
        salones: Salones por AGEB de una edición (``etl.denue``): ``agebkey``, ``n_salones`` y
            ``n_micro``.
        censo: Indicadores por AGEB (``etl.censo``), con ``agebkey`` y ``pobtot``.
        marco: Polígonos de las AGEBs urbanas (``etl.ageb``) con ``agebkey`` y ``area_km2``.

    Returns:
        Una fila por AGEB con Censo y polígono, ordenada por ``agebkey``, en el CRS del marco.
    """
    indicadores = [c for c in censo.columns if c != "agebkey"]
    base = marco[["agebkey", "area_km2", "geometry"]].merge(censo, on="agebkey", how="inner")
    base = base.merge(salones[["agebkey", *COLUMNAS_SALONES]], on="agebkey", how="left")
    base[COLUMNAS_SALONES] = base[COLUMNAS_SALONES].fillna(0).astype(int)
    base["cve_mun"] = base["agebkey"].str[2:5]
    base["sin_poblacion"] = base["pobtot"].eq(0)
    base["con_suprimidos"] = base[indicadores].isna().any(axis=1)
    columnas = [
        "agebkey",
        "cve_mun",
        *COLUMNAS_SALONES,
        "area_km2",
        *indicadores,
        "sin_poblacion",
        "con_suprimidos",
        "geometry",
    ]
    base = base.sort_values("agebkey").reset_index(drop=True)[columnas]
    return gpd.GeoDataFrame(base, geometry="geometry", crs=marco.crs)


def _salones_fuera(gdf: gpd.GeoDataFrame, salones: pd.DataFrame) -> int:
    """Salones de la DENUE en AGEBs que no están en el universo (rurales o sin Censo)."""
    return int(salones.loc[~salones["agebkey"].isin(gdf["agebkey"]), "n_salones"].sum())


def validar(gdf: gpd.GeoDataFrame, salones: pd.DataFrame) -> None:
    """Reglas DQ de la tabla: claves únicas, conteos completos y salones que cuadran.

    Args:
        gdf: Salida de ``construir_universo``.
        salones: Los salones por AGEB con que se construyó.

    Raises:
        ValueError: Si hay ``agebkey`` duplicadas, ``n_salones`` nulos, o si los salones del
            universo más los de fuera no suman los de la DENUE.
    """
    total_denue = int(salones["n_salones"].sum())
    total_tabla = int(gdf["n_salones"].sum()) + _salones_fuera(gdf, salones)
    fallas = {
        "agebkey duplicadas": int(gdf["agebkey"].duplicated().sum()),
        "n_salones nulos": int(gdf["n_salones"].isna().sum()),
        "salones del DENUE que no cuadran": abs(total_tabla - total_denue),
    }
    fallas = {regla: n for regla, n in fallas.items() if n}
    if fallas:
        logger.error("La tabla por AGEB no pasa las reglas DQ: %s", fallas)
        raise ValueError(f"La tabla por AGEB no pasa las reglas DQ: {fallas}")


def cifras_control(
    gdf: gpd.GeoDataFrame,
    salones: pd.DataFrame,
    censo: pd.DataFrame,
    marco: gpd.GeoDataFrame,
) -> dict[str, int | float]:
    """Cifras control: tamaño del universo, AGEBs excluidas y salones que quedan dentro.

    Args:
        gdf: Salida de ``construir_universo``.
        salones: Salones por AGEB de la DENUE.
        censo: Indicadores por AGEB del Censo.
        marco: Polígonos de las AGEBs urbanas.

    Returns:
        Una fila de cifras control.
    """
    censo_sin_poligono = censo[~censo["agebkey"].isin(marco["agebkey"])]
    salones_denue = int(salones["n_salones"].sum())
    salones_universo = int(gdf["n_salones"].sum())
    return {
        "agebs_censo": censo["agebkey"].nunique(),
        "agebs_marco": marco["agebkey"].nunique(),
        "agebs_universo": len(gdf),
        "agebs_censo_sin_poligono": len(censo_sin_poligono),
        "pobtot_excluida": int(censo_sin_poligono["pobtot"].sum()),
        "agebs_con_salones": int(gdf["n_salones"].gt(0).sum()),
        "agebs_sin_salones": int(gdf["n_salones"].eq(0).sum()),
        "agebs_sin_poblacion": int(gdf["sin_poblacion"].sum()),
        "agebs_con_suprimidos": int(gdf["con_suprimidos"].sum()),
        "salones_denue": salones_denue,
        "salones_universo": salones_universo,
        "salones_fuera_del_universo": _salones_fuera(gdf, salones),
        "salones_universo_pct": (
            round(100 * salones_universo / salones_denue, 2) if salones_denue else 0.0
        ),
    }


def _leer(ruta, modulo: str, geo: bool = False) -> pd.DataFrame | gpd.GeoDataFrame:
    """Lee una salida de otro ETL; si no existe, dice qué módulo correr."""
    if not ruta.exists():
        logger.error("No existe %s", ruta)
        raise FileNotFoundError(f"No existe {ruta}; corre antes {modulo}")
    return gpd.read_parquet(ruta) if geo else pd.read_parquet(ruta)


def procesar_universo(cfg: dict) -> dict[str, int | float]:
    """Construye la tabla por AGEB de la edición de referencia y guarda sus cifras control.

    Args:
        cfg: Configuración del proyecto, como la devuelve ``load_config()``.

    Returns:
        Las cifras control de la tabla.

    Raises:
        FileNotFoundError: Si falta la salida de ``etl.denue``, ``etl.censo`` o ``etl.ageb``.
        ValueError: Si la tabla no pasa las reglas DQ.
    """
    edicion = cfg["denue"]["edicion_referencia"]
    anio, version = cfg["censo"]["anio"], cfg["marco"]["version"]
    procesados = cfg["paths"]["processed"]
    salones = _leer(procesados / f"ageb_salones_{edicion}.parquet", "etl.denue")
    censo = _leer(procesados / f"censo_ageb_{anio}.parquet", "etl.censo")
    marco = _leer(procesados / f"marco_ageb_{version}.parquet", "etl.ageb", geo=True)

    gdf = construir_universo(salones, censo, marco)
    validar(gdf, salones)
    cifras = cifras_control(gdf, salones, censo, marco)

    ruta_salida = procesados / f"universo_agebs_{edicion}.parquet"
    gdf.to_parquet(ruta_salida, index=False)
    ruta_cifras = cfg["paths"]["reports"] / "tablas" / ARCHIVO_CIFRAS
    ruta_cifras.parent.mkdir(parents=True, exist_ok=True)
    fila = {"edicion_denue": edicion, "anio_censo": anio, "version_marco": version, **cifras}
    pd.DataFrame([fila]).to_csv(ruta_cifras, index=False)
    if cifras["salones_fuera_del_universo"]:
        logger.warning(
            "%d salones de la DENUE %s quedan fuera del universo (AGEBs rurales o sin Censo)",
            cifras["salones_fuera_del_universo"],
            edicion,
        )
    logger.info("Universo %s: %d AGEBs en %s", edicion, len(gdf), ruta_salida)
    logger.info("Cifras control en %s: %s", ruta_cifras, cifras)
    return cifras


def main(argv: list[str] | None = None) -> None:
    """Construye la tabla por AGEB con la edición de referencia de config.yaml."""
    parser = argparse.ArgumentParser(description="Tabla por AGEB: universo del modelo.")
    parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    procesar_universo(load_config())


if __name__ == "__main__":
    main()
