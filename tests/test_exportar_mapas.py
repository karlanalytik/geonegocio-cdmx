"""Pruebas de la exportación de capas para Kepler.gl con datos sintéticos."""

import geopandas as gpd
import pandas as pd
import pytest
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


def test_capa_h3_salones_cuenta_salones_por_celda():
    capa = em.capa_h3_salones(em.capa_salones(_denue()))

    assert list(capa.columns) == ["hex_id", "salones"]
    assert capa["salones"].sum() == 2


def _zonas_sinteticas() -> tuple[gpd.GeoDataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    claves = ["0901000010001", "0901000010002", "0901000010003", "0901000010004"]
    universo = gpd.GeoDataFrame(
        {"agebkey": claves},
        geometry=[box(-99.20 + 0.01 * i, 19.35, -99.19 + 0.01 * i, 19.36) for i in range(4)],
        crs="EPSG:4326",
    )
    ranking = pd.DataFrame(
        {
            "ageb_key": claves[:3],  # la cuarta queda fuera del modelo
            "alcaldia": ["Álvaro Obregón"] * 3,
            "n_salones": [1, 2, 9],
            "esperado": [10.04, 8.0, 7.0],
            "brecha": [9.04, 6.0, -2.0],
            "candidata": [True, True, False],
        }
    )
    membresia = pd.DataFrame({"ageb_key": claves[:2], "zona": ["Z01", "Z01"], "c95": [True, True]})
    zonas = pd.DataFrame(
        {"zona": ["Z01"], "alcaldia": ["Álvaro Obregón"], "agebs": [2], "c95": [2],
         "brecha_total": [15.0]}
    )  # fmt: skip
    return universo, ranking, membresia, zonas


def test_capa_brecha_zonas_extruye_solo_candidatas_y_numera_clases():
    universo, ranking, membresia, _ = _zonas_sinteticas()

    capa = em.capa_brecha_zonas(universo, ranking, membresia)

    assert capa["altura"].tolist() == [9.0, 6.0, 0.0, 0.0]
    assert capa["clase"].tolist() == [
        "1 · En zona, también al 95 %",
        "1 · En zona, también al 95 %",
        "4 · Resto de las AGEB",
        "5 · Fuera del modelo",
    ]
    assert capa["zona"].tolist() == ["Z01", "Z01", "", ""]
    assert capa.is_valid.all() and capa.crs.to_epsg() == 4326


def test_capa_rotulos_zonas_un_punto_por_zona_con_altitud():
    universo, ranking, membresia, zonas = _zonas_sinteticas()
    capa = em.capa_brecha_zonas(universo, ranking, membresia)

    rotulos = em.capa_rotulos_zonas(capa, zonas)

    assert rotulos["zona"].tolist() == ["Z01"]
    assert bool(rotulos["completa_95"].iloc[0])
    assert rotulos["altitud"].iloc[0] == em.ALTITUD_ROTULOS_M
    assert -99.20 < rotulos["lng"].iloc[0] < -99.18


def test_capa_rotulos_zonas_falla_si_una_zona_no_tiene_agebs():
    universo, ranking, membresia, zonas = _zonas_sinteticas()
    capa = em.capa_brecha_zonas(universo, ranking, membresia)
    zonas = pd.concat([zonas, zonas.assign(zona="Z99", c95=0)], ignore_index=True)

    with pytest.raises(ValueError, match="Z99"):
        em.capa_rotulos_zonas(capa, zonas)
