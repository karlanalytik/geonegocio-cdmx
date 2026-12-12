"""Mapas de la brecha por AGEB: figura estática para el reporte y mapa web autocontenido.

Entradas: polígonos de AGEB urbana (Marco Geoestadístico de INEGI, capa ``09a``) y la tabla
``brecha_agebs.csv`` que genera ``evaluation.brecha``. Salidas, todas en ``reports/mapa/``:

- ``mapa_brecha.png``: dos paneles (brecha y candidatas robustas) para el reporte.
- ``mapa_brecha.html``: mapa interactivo en un solo archivo (Leaflet por CDN, datos incrustados),
  listo para abrir con doble clic o para incrustar como ``<iframe>`` en la presentación.

Uso::

    uv run python -m geonegocio_cdmx.evaluation.mapa --poligonos data/raw/marco/09a.shp
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)
CRS_WEB = "EPSG:4326"
TOLERANCIA_M = 15  # simplificación de geometrías, en metros (basta para ver AGEBs en pantalla)


# --------------------------------------------------------------------------- lectura y unión
def leer_poligonos(ruta: Path) -> gpd.GeoDataFrame:
    """Lee polígonos de AGEB urbana (.parquet de ``etl.ageb``, .shp, .gpkg, .geojson o carpeta).

    Devuelve un GeoDataFrame con ``ageb_key`` (13 caracteres, igual que el cruce DENUE y Censo)
    y geometría en EPSG:4326.
    """
    ruta = Path(ruta)
    if ruta.is_dir():
        hallados = sorted(ruta.rglob("*09a.shp")) or sorted(ruta.rglob("*09a.gpkg"))
        if not hallados:
            raise FileNotFoundError(f"No encontré una capa 09a (AGEB urbana) dentro de {ruta}")
        ruta = hallados[0]
    gdf = gpd.read_parquet(ruta) if ruta.suffix == ".parquet" else gpd.read_file(ruta)
    gdf.columns = [c.lower() for c in gdf.columns]
    if "agebkey" in gdf.columns:  # parquet de etl.ageb (marco_ageb_2020.parquet)
        clave = gdf["agebkey"].astype(str).str.strip()
    elif "ageb_key" in gdf.columns:
        clave = gdf["ageb_key"].astype(str).str.strip()
    elif "cvegeo" in gdf.columns:
        clave = gdf["cvegeo"].astype(str).str.strip()
    else:
        partes = ["cve_ent", "cve_mun", "cve_loc", "cve_ageb"]
        faltan = [c for c in partes if c not in gdf.columns]
        if faltan:
            raise ValueError(f"Faltan columnas de clave en {ruta.name}: {faltan}")
        clave = gdf[partes].astype(str).agg("".join, axis=1)
    gdf = gdf.assign(ageb_key=clave.str.upper())[["ageb_key", "geometry"]]
    gdf = gdf[gdf["ageb_key"].str.startswith("09") & (gdf["ageb_key"].str.len() == 13)]
    if gdf.crs is None:
        raise ValueError("La capa no trae CRS (.prj); no puedo reproyectar con seguridad.")
    return gdf.drop_duplicates("ageb_key").reset_index(drop=True)


def unir(poligonos: gpd.GeoDataFrame, ranking: pd.DataFrame) -> gpd.GeoDataFrame:
    """Une polígonos con el ranking de brecha y simplifica la geometría para la web."""
    ranking = ranking.assign(ageb_key=ranking["ageb_key"].astype(str).str.upper())
    gdf = poligonos.merge(ranking, on="ageb_key", how="inner", validate="one_to_one")
    perdidas = len(ranking) - len(gdf)
    if perdidas:
        LOGGER.warning("%d AGEB del modelo no tienen polígono (no salen en el mapa)", perdidas)
    gdf["mun"] = gdf["ageb_key"].str[2:5]
    metrico = gdf.to_crs(gdf.estimate_utm_crs())
    metrico["geometry"] = metrico.geometry.simplify(TOLERANCIA_M, preserve_topology=True)
    return metrico.to_crs(CRS_WEB)


# --------------------------------------------------------------------------- figura estática
def figura_estatica(gdf: gpd.GeoDataFrame, salida: Path) -> Path:
    """Dos paneles: brecha continua y candidatas robustas, con contorno por alcaldía."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lim = float(np.nanpercentile(np.abs(gdf["brecha"]), 95))
    contorno = gdf.dissolve(by="mun").boundary
    fig, ejes = plt.subplots(1, 2, figsize=(13, 6.5))

    gdf.plot(
        column="brecha",
        cmap="RdBu_r",
        vmin=-lim,
        vmax=lim,
        linewidth=0,
        ax=ejes[0],
        legend=True,
        legend_kwds={
            "shrink": 0.5,
            "orientation": "horizontal",
            "pad": 0.01,
            "label": "esperado - observado (salones)",
        },
    )
    ejes[0].set_title("Brecha: dónde el modelo esperaba más salones")

    gdf.plot(color="#e6e6e6", linewidth=0, ax=ejes[1])
    cand = gdf[gdf["candidata"] & ~gdf["robusta"]]
    rob = gdf[gdf["robusta"]]
    cand.plot(color="#f4a582", linewidth=0, ax=ejes[1])
    rob.plot(color="#b2182b", linewidth=0, ax=ejes[1])
    ejes[1].set_title(f"Candidatas: {len(rob)} robustas (rojo) de {int(gdf['candidata'].sum())}")

    for ax in ejes:
        contorno.plot(ax=ax, color="#555555", linewidth=0.5)
        ax.set_axis_off()
        ax.set_aspect(1 / np.cos(np.deg2rad(19.4)))  # corrige la deformación de lat/lon
    fig.text(0.5, 0.02, "Fuente: DENUE 2026-05 (INEGI), Censo 2020 y Marco Geoestadístico. "
             "Intervalo conformal al 80 %.", ha="center", fontsize=8, color="#555555")  # fmt: skip
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    salida.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(salida, dpi=200)
    plt.close(fig)
    return salida


# --------------------------------------------------------------------------- mapa web
def a_geojson(gdf: gpd.GeoDataFrame) -> dict:
    """GeoJSON compacto: coordenadas a 5 decimales (~1 m) y solo las propiedades que se usan."""
    campos = {"ageb_key": "id", "alcaldia": "alc", "n_salones": "obs", "esperado": "esp",
              "lo": "lo", "hi": "hi", "brecha": "br", "candidata": "cand", "robusta": "rob",
              "pobtot": "pob"}  # fmt: skip

    def redondea(c):
        return (
            [redondea(x) for x in c]
            if isinstance(c[0], (list, tuple))
            else [round(c[0], 5), round(c[1], 5)]
        )

    feats = []
    for fila in gdf.itertuples(index=False):
        geom = fila.geometry.__geo_interface__
        geom = {"type": geom["type"], "coordinates": redondea(geom["coordinates"])}
        props = {}
        for col, corto in campos.items():
            v = getattr(fila, col)
            props[corto] = bool(v) if isinstance(v, (bool, np.bool_)) else (
                round(float(v), 1) if isinstance(v, (float, np.floating)) else
                int(v) if isinstance(v, (int, np.integer)) else v)  # fmt: skip
        feats.append({"type": "Feature", "properties": props, "geometry": geom})
    return {"type": "FeatureCollection", "features": feats}


def mapa_web(gdf: gpd.GeoDataFrame, salida: Path) -> Path:
    """Escribe un HTML autocontenido (Leaflet por CDN, datos incrustados)."""
    lim = round(float(np.nanpercentile(np.abs(gdf["brecha"]), 95)), 1)
    top = (gdf[gdf["robusta"]].nlargest(15, "brecha")
           [["ageb_key", "alcaldia", "n_salones", "esperado", "brecha"]])  # fmt: skip
    html = (
        PLANTILLA.replace(
            "__DATA__", json.dumps(a_geojson(gdf), ensure_ascii=False, separators=(",", ":"))
        )
        .replace("__LIM__", str(lim))
        .replace("__TOP__", json.dumps(top.round(1).to_dict("records"), ensure_ascii=False))
        .replace("__NCAND__", str(int(gdf["candidata"].sum())))
        .replace("__NROB__", str(int(gdf["robusta"].sum())))
        .replace("__NAGEB__", f"{len(gdf):,}")
    )
    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(html, encoding="utf-8")
    return salida


PLANTILLA = (Path(__file__).parent / "mapa_plantilla.html").read_text(encoding="utf-8")


# --------------------------------------------------------------------------- CLI
def main() -> None:
    from geonegocio_cdmx.config import load_config

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--poligonos", type=Path, required=True,
                    help="capa 09a (.shp/.gpkg) o carpeta del Marco Geoestadístico")  # fmt: skip
    ap.add_argument(
        "--ranking", type=Path, default=None, help="default reports/tablas/brecha_agebs.csv"
    )
    ap.add_argument("--salida", type=Path, default=None, help="default reports/mapa/")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    raiz = load_config()["paths"]["processed"].parent.parent
    ranking = pd.read_csv(args.ranking or raiz / "reports" / "tablas" / "brecha_agebs.csv",
                          dtype={"ageb_key": str})  # fmt: skip
    salida = args.salida or raiz / "reports" / "mapa"

    gdf = unir(leer_poligonos(args.poligonos), ranking)
    LOGGER.info("AGEB en el mapa: %d de %d del modelo", len(gdf), len(ranking))
    LOGGER.info("Figura: %s", figura_estatica(gdf, salida / "mapa_brecha.png"))
    web = mapa_web(gdf, salida / "mapa_brecha.html")
    LOGGER.info("Mapa web: %s (%.1f MB)", web, web.stat().st_size / 1e6)


if __name__ == "__main__":
    main()