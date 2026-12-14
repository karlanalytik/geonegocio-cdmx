import json
import re

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from geonegocio_cdmx.evaluation import mapa


@pytest.fixture
def capa_sintetica(tmp_path):
    """Cuadrícula de 60 AGEB ficticias en CDMX, guardada en un CRS proyectado como el Marco."""
    claves, geoms = [], []
    for i in range(60):
        x0 = -99.25 + (i % 10) * 0.02
        y0 = 19.30 + (i // 10) * 0.02
        mun = 2 + i % 16
        claves.append(f"09{mun:03d}0001{i:04d}")
        geoms.append(box(x0, y0, x0 + 0.018, y0 + 0.018))
    g = gpd.GeoDataFrame({"CVEGEO": claves}, geometry=geoms, crs="EPSG:4326").to_crs(6372)
    ruta = tmp_path / "09a.gpkg"
    g.to_file(ruta, driver="GPKG")
    return ruta, claves


@pytest.fixture
def ranking(capa_sintetica):
    _, claves = capa_sintetica
    rng = np.random.default_rng(1)
    esp = rng.uniform(2, 20, len(claves))
    obs = rng.poisson(esp)
    df = pd.DataFrame(
        {
            "ageb_key": claves,
            "alcaldia": "X",
            "n_salones": obs,
            "esperado": esp,
            "lo": esp - 3,
            "hi": esp + 3,
            "brecha": esp - obs,
            "pobtot": 3000.0,
        }
    )
    df["candidata"] = obs < df["lo"]
    df["robusta"] = df["candidata"] & (df.index % 2 == 0)
    return df


def test_leer_poligonos_reproyecta_y_forma_clave(capa_sintetica):
    ruta, claves = capa_sintetica
    g = mapa.leer_poligonos(ruta)
    assert g.crs.to_epsg() == 6372  # se lee tal cual; la reproyección ocurre en unir()
    assert set(g["ageb_key"]) == set(claves)
    assert g["ageb_key"].str.len().eq(13).all()


def test_unir_y_salidas(capa_sintetica, ranking, tmp_path):
    ruta, _ = capa_sintetica
    gdf = mapa.unir(mapa.leer_poligonos(ruta), ranking)
    assert gdf.crs.to_epsg() == 4326
    assert len(gdf) == len(ranking)
    b = gdf.total_bounds
    assert -99.4 < b[0] < b[2] < -98.9 and 19.0 < b[1] < b[3] < 19.7

    png = mapa.figura_estatica(gdf, tmp_path / "f.png")
    assert png.stat().st_size > 5_000

    html = mapa.mapa_web(gdf, tmp_path / "m.html").read_text(encoding="utf-8")
    assert "__DATA__" not in html and "__LIM__" not in html
    inicio = re.search(r"const DATA\s*=\s*", html)
    assert inicio, "la plantilla no define const DATA"
    datos, _ = json.JSONDecoder().raw_decode(html[inicio.end() :])
    assert len(datos["features"]) == len(gdf)


def test_unir_avisa_si_faltan_poligonos(capa_sintetica, ranking, caplog):
    ruta, _ = capa_sintetica
    extra = pd.concat([ranking, ranking.head(1).assign(ageb_key="0900200019999")])
    with caplog.at_level("WARNING"):
        gdf = mapa.unir(mapa.leer_poligonos(ruta), extra)
    assert len(gdf) == len(ranking)
    assert "no tienen polígono" in caplog.text


def test_leer_poligonos_desde_parquet_de_etl_ageb(capa_sintetica, tmp_path):
    ruta, claves = capa_sintetica
    g = gpd.read_file(ruta).rename(columns={"CVEGEO": "agebkey"})
    destino = tmp_path / "marco_ageb_2020.parquet"
    g.to_parquet(destino)
    leido = mapa.leer_poligonos(destino)
    assert set(leido["ageb_key"]) == set(claves)