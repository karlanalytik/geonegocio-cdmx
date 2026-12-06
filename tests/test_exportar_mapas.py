"""Pruebas de la exportación de capas para Kepler.gl con datos sintéticos."""

import geopandas as gpd
import pandas as pd
from shapely.geometry import box

from geonegocio_cdmx.utils import exportar_mapas as em


def _denue() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": ["1", "2", "3", "4"],
            "nom_estab": ["Estética Uno", "Salón Dos", "Abarrotes", "Sin coordenadas"],
            "codigo_act": ["812110", "812110", "461110", "812110"],
            "per_ocu": ["0 a 5 personas"] * 4,
            "agebkey": ["0900700010123"] * 4,
            "latitud": [19.35, 19.36, 19.35, None],
            "longitud": [-99.05, -99.06, -99.05, None],
        }
    )


def test_capa_salones_solo_salones_con_coordenadas_y_celdas_h3():
    capa = em.capa_salones(_denue())

    assert capa["id"].tolist() == ["1", "2"]
    assert {"lat", "lng", "h3_8", "h3_9", "alcaldia"} <= set(capa.columns)
    assert capa["alcaldia"].eq("Iztapalapa").all()
    assert capa["h3_8"].str.len().eq(15).all()


def test_capa_agebs_simplifica_sin_perder_agebs_ni_validez():
    universo = gpd.GeoDataFrame(
        {
            "agebkey": ["0900700010123", "0901500010456"],
            "cve_mun": ["007", "015"],
            "n_salones": [5, 0],
            "pobtot": [2500, 40],
            "sin_poblacion": [False, False],
            "con_suprimidos": [False, True],
        },
        geometry=[box(-99.06, 19.35, -99.05, 19.36), box(-99.13, 19.42, -99.12, 19.43)],
        crs="EPSG:4326",
    )

    capa = em.capa_agebs(universo)

    assert len(capa) == 2 and capa.is_valid.all() and capa.crs.to_epsg() == 4326
    assert capa["salones_10mil"].iloc[0] == 20.0
    assert pd.isna(capa["salones_10mil"].iloc[1])  # menos de 100 habitantes: sin tasa
    assert capa["alcaldia"].tolist() == ["Iztapalapa", "Cuauhtémoc"]
