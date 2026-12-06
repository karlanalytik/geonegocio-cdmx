"""Pruebas del ETL de la DENUE de CDMX con CSV sintéticos (esquema viejo y nuevo)."""

import pandas as pd
import pytest

from geonegocio_cdmx.etl import denue

LIMITES = {"lat_min": 19.04, "lat_max": 19.60, "lon_min": -99.37, "lon_max": -98.94}


def _fila(id_, nombre="Estética Ñandú", ageb="0417", ent="09", act="812110",
          per="0 a 5 personas", lat="19.4", lon="-99.1", fecha="2024-11"):  # fmt: skip
    return {
        "id": id_,
        "clee": f"C{id_}",
        "nom_estab": nombre,
        "codigo_act": act,
        "per_ocu": per,
        "cve_ent": ent,
        "cve_mun": "005",
        "cve_loc": "0001",
        "ageb_col": ageb,
        "latitud": lat,
        "longitud": lon,
        "fecha_alta": fecha,
    }


def _csv(carpeta, filas, nuevo_esquema=False):
    df = pd.DataFrame(filas).rename(columns={"ageb_col": "cve_ageb" if nuevo_esquema else "ageb"})
    df[" CVE_MZA " if nuevo_esquema else "manzana"] = "001"  # nombres con mayúsculas/espacios
    carpeta.mkdir(parents=True, exist_ok=True)
    df.to_csv(carpeta / "denue_inegi_09_.csv", index=False, encoding="latin-1")


def _edicion(filas):
    df = pd.DataFrame(filas).rename(columns={"ageb_col": "ageb"})
    return denue.normalizar(df, "2026-05")


@pytest.mark.parametrize("nuevo_esquema", [False, True])
def test_leer_edicion_homologa_esquema(tmp_path, nuevo_esquema):
    _csv(tmp_path / "2026-05", [_fila("1"), _fila("2")], nuevo_esquema)

    df = denue.leer_edicion(tmp_path, "2026-05")

    assert {"ageb", "manzana"} <= set(df.columns)
    assert not {"cve_ageb", "cve_mza"} & set(df.columns)
    assert df["nom_estab"].iloc[0] == "Estética Ñandú"  # acento: prueba de latin-1
    assert df["agebkey"].iloc[0] == "0900500010417"
    assert df["edicion"].eq("2026-05").all()
    assert df["latitud"].dtype == "float64"


def test_normalizar_fecha_alta_con_espacio_guion_o_basura():
    fechas = _edicion([_fila("1", fecha="2013 07"), _fila("2"), _fila("3", fecha="x")])

    assert fechas["fecha_alta"].tolist() == ["2013-07", "2024-11", ""]


@pytest.mark.parametrize(
    ("filas", "regla"),
    [
        ([_fila("1"), _fila("1")], "id duplicados"),
        ([_fila("1"), {**_fila("2"), "clee": "C1"}], "clee duplicadas"),
        ([_fila("1"), _fila("2", ent="15")], "otra entidad"),
        ([_fila("1"), _fila("2", ageb="41")], "agebkey incompletas"),
    ],
)
def test_validar_falla_con_reglas_estructurales(tmp_path, filas, regla):
    _csv(tmp_path / "2026-05", filas)
    with pytest.raises(ValueError, match=regla):
        denue.leer_edicion(tmp_path, "2026-05")


def test_cifras_control_cuentan_sin_borrar():
    filas = [
        _fila("1"),
        _fila("2", lat="25.0"),
        _fila("3", lon=""),
        _fila("4", fecha="sin fecha", act="461110"),
    ]

    assert denue.cifras_control(_edicion(filas), LIMITES) == {
        "edicion": "2026-05",
        "registros": 4,
        "coordenadas_invalidas": 2,
        "fecha_alta_invalida": 1,
        "salones": 3,
    }


def test_agregar_ageb():
    filas = [
        _fila("1"),
        _fila("2", "Salón Lupita", per="6 a 10 personas"),
        _fila("3", "Salón Lupita", ageb="0130"),
        _fila("4", "Salón Lupita", ageb="0130"),
        _fila("5", "Abarrotes", act="461110"),  # otra clase: no cuenta
    ]

    agg = denue.agregar_ageb(_edicion(filas)).set_index("agebkey")

    k1, k2 = "0900500010417", "0900500010130"
    assert agg.loc[k1, "n_salones"] == 2 and agg.loc[k2, "n_salones"] == 2
    assert agg.loc[k1, "n_micro"] == 1 and agg.loc[k1, "share_micro"] == 0.5
    assert agg["n_salones"].sum() == 4


def test_cargar_edicion_crea_y_reutiliza_el_parquet(tmp_path):
    cfg = {
        "paths": {"raw": tmp_path / "raw", "interim": tmp_path / "interim"},
        "denue": {"clave_entidad_cdmx": "09"},
    }
    carpeta = tmp_path / "raw" / "denue_cdmx" / "2026-05"
    _csv(carpeta, [_fila("1"), _fila("2")])

    df = denue.cargar_edicion("2026-05", columnas=["id", "agebkey"], cfg=cfg)
    (carpeta / "denue_inegi_09_.csv").unlink()
    de_cache = denue.cargar_edicion("2026-05", cfg=cfg)

    assert list(df.columns) == ["id", "agebkey"]
    assert len(de_cache) == 2


def test_edicion_sin_csv_falla(tmp_path):
    with pytest.raises(FileNotFoundError):
        denue.leer_edicion(tmp_path, "2020-05")
