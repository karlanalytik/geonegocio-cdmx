"""Pruebas de la tabla por AGEB (universo del modelo) con entradas sintéticas."""

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import box

from geonegocio_cdmx.etl import universo

A, B, C, D = "0900700010123", "0900700010456", "0901500010789", "0900700019999"


def _salones() -> pd.DataFrame:
    """Salones por AGEB (salida de etl.denue): A tiene 3, D no tiene polígono (rural)."""
    return pd.DataFrame(
        {"edicion": "2026-05", "agebkey": [A, D], "n_salones": [3, 2], "n_micro": [2, 2]}
    )


def _censo() -> pd.DataFrame:
    """Censo por AGEB: B sin población; C con un valor suprimido; E sin polígono."""
    return pd.DataFrame(
        {
            "agebkey": [A, B, C, "0900700018888"],
            "pobtot": [1500, 0, 800, 50],
            "vph_autom": [10.0, 0.0, None, 1.0],
        }
    )


def _marco() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {"agebkey": [A, B, C], "area_km2": [1.0, 0.5, 2.0]},
        geometry=[
            box(-99.2, 19.4, -99.19, 19.41),
            box(-99.19, 19.4, -99.18, 19.41),
            box(-99.18, 19.4, -99.17, 19.41),
        ],
        crs="EPSG:4326",
    )


def test_construir_universo_une_las_fuentes_y_rellena_ceros():
    gdf = universo.construir_universo(_salones(), _censo(), _marco())

    assert gdf["agebkey"].tolist() == [A, B, C]
    assert gdf["cve_mun"].tolist() == ["007", "007", "015"]
    assert gdf["n_salones"].tolist() == [3, 0, 0]
    assert gdf["n_micro"].tolist() == [2, 0, 0]
    assert gdf["sin_poblacion"].tolist() == [False, True, False]
    assert gdf["con_suprimidos"].tolist() == [False, False, True]
    assert gdf.crs.to_epsg() == 4326
    columnas = ["agebkey", "cve_mun", "n_salones", "n_micro", "area_km2", "pobtot", "vph_autom"]
    assert list(gdf.columns) == [*columnas, "sin_poblacion", "con_suprimidos", "geometry"]


def test_cifras_control_cuadran_salones_y_agebs():
    gdf = universo.construir_universo(_salones(), _censo(), _marco())

    assert universo.cifras_control(gdf, _salones(), _censo(), _marco()) == {
        "agebs_censo": 4,
        "agebs_marco": 3,
        "agebs_universo": 3,
        "agebs_censo_sin_poligono": 1,
        "pobtot_excluida": 50,
        "agebs_con_salones": 1,
        "agebs_sin_salones": 2,
        "agebs_sin_poblacion": 1,
        "agebs_con_suprimidos": 1,
        "salones_denue": 5,
        "salones_universo": 3,
        "salones_fuera_del_universo": 2,
        "salones_universo_pct": 60.0,
    }


def test_validar_detecta_claves_repetidas_y_conteos_nulos():
    gdf = universo.construir_universo(_salones(), _censo(), _marco())
    repetida = pd.concat([gdf, gdf.iloc[[0]]], ignore_index=True)
    nulos = gdf.assign(n_salones=gdf["n_salones"].astype("Int64"))
    nulos.loc[0, "n_salones"] = pd.NA

    with pytest.raises(ValueError, match="agebkey duplicadas"):
        universo.validar(repetida, _salones())
    with pytest.raises(ValueError, match="n_salones nulos"):
        universo.validar(nulos, _salones())


def test_validar_detecta_salones_que_no_cuadran():
    gdf = universo.construir_universo(_salones(), _censo(), _marco())
    gdf.loc[0, "n_salones"] = 99

    with pytest.raises(ValueError, match="no cuadran"):
        universo.validar(gdf, _salones())


def _cfg(tmp_path):
    return {
        "paths": {n: tmp_path / n for n in ("processed", "reports")},
        "denue": {"edicion_referencia": "2026-05"},
        "censo": {"anio": "2020"},
        "marco": {"version": "2020"},
    }


def test_procesar_universo_escribe_geoparquet_y_cifras(tmp_path):
    cfg = _cfg(tmp_path)
    p = cfg["paths"]["processed"]
    p.mkdir()
    _salones().to_parquet(p / "ageb_salones_2026-05.parquet")
    _censo().to_parquet(p / "censo_ageb_2020.parquet")
    _marco().to_parquet(p / "marco_ageb_2020.parquet")

    cifras = universo.procesar_universo(cfg)

    salida = gpd.read_parquet(p / "universo_agebs_2026-05.parquet")
    assert len(salida) == 3 and salida.crs.to_epsg() == 4326
    tabla = pd.read_csv(tmp_path / "reports" / "tablas" / "cifras_control_universo_agebs.csv")
    assert tabla.loc[0, "edicion_denue"] == "2026-05" and tabla.loc[0, "agebs_universo"] == 3
    assert cifras["salones_universo"] == 3


def test_procesar_universo_dice_que_etl_falta(tmp_path):
    cfg = _cfg(tmp_path)
    cfg["paths"]["processed"].mkdir()
    _salones().to_parquet(cfg["paths"]["processed"] / "ageb_salones_2026-05.parquet")

    with pytest.raises(FileNotFoundError, match="etl.censo"):
        universo.procesar_universo(cfg)
