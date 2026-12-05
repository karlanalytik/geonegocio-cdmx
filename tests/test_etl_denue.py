"""Pruebas del ETL de la DENUE con CSV sintéticos (esquema viejo y nuevo)."""

import pandas as pd
import pytest

from geonegocio_cdmx.etl import denue


def _fila(clee, nombre, mun="005", ageb="0417", ent="09", act="812110", per="0 a 5 personas"):
    return {
        "id": clee,
        "clee": clee,
        "nom_estab": nombre,
        "codigo_act": act,
        "per_ocu": per,
        "cve_ent": ent,
        "cve_mun": mun,
        "cve_loc": "0001",
        "ageb_col": ageb,
        "latitud": "19.4",
        "longitud": "-99.1",
        "fecha_alta": "2024-11",
    }


def _csv(path, filas, nuevo_esquema=False):
    df = pd.DataFrame(filas).rename(columns={"ageb_col": "cve_ageb" if nuevo_esquema else "ageb"})
    if nuevo_esquema:
        df["cve_mza"] = "001"
        df["cvegeo"] = "x"
    else:
        df["manzana"] = "001"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="latin-1")


FILAS = [
    _fila("A1", "Estética Ñandú"),  # acento: prueba de latin-1
    _fila("A2", "Salón Lupita", per="6 a 10 personas"),
    _fila("A3", "Salón Lupita", ageb="0130"),
    _fila("A4", "Salón Lupita", ageb="0130"),
    _fila("B1", "Otro giro", act="812130"),  # otra clase: se filtra
    _fila("C1", "Salón fuera", ent="15"),  # otra entidad: se filtra
]


@pytest.mark.parametrize("nuevo", [False, True])
def test_leer_edicion_normaliza_esquemas(tmp_path, nuevo):
    _csv(tmp_path / "2026-05" / "denue_inegi_81_1.csv", FILAS, nuevo_esquema=nuevo)
    _csv(tmp_path / "2026-05" / "denue_inegi_81_2.csv", [_fila("Z1", "Sin CDMX", ent="30")], nuevo)
    df = denue.leer_edicion(tmp_path, "2026-05")
    assert set(df["clee"]) == {"A1", "A2", "A3", "A4"}
    assert {"ageb", "manzana", "agebkey"} <= set(df.columns)
    assert "cve_ageb" not in df.columns
    assert (df["agebkey"].str.len() == 13).all()
    assert "Estética Ñandú" in set(df["nom_estab"])


def test_agregar_ageb(tmp_path):
    _csv(tmp_path / "2026-05" / "denue_inegi_81_1.csv", FILAS)
    agg = denue.agregar_ageb(denue.leer_edicion(tmp_path, "2026-05")).set_index("agebkey")
    k1, k2 = "0900500010417", "0900500010130"
    assert agg.loc[k1, "n_salones"] == 2 and agg.loc[k2, "n_salones"] == 2
    assert agg.loc[k1, "n_micro"] == 1 and agg.loc[k1, "share_micro"] == 0.5
    assert agg.loc[k1, "n_nombre_repetido"] == 1  # 'Salón Lupita' aparece 3 veces en total
    assert agg["n_salones"].sum() == 4


def test_clee_duplicada_falla(tmp_path):
    _csv(tmp_path / "2026-05" / "denue_inegi_81_1.csv", [_fila("A1", "x"), _fila("A1", "y")])
    with pytest.raises(ValueError, match="duplicadas"):
        denue.leer_edicion(tmp_path, "2026-05")


def test_edicion_sin_archivos(tmp_path):
    with pytest.raises(FileNotFoundError):
        denue.leer_edicion(tmp_path, "2020-05")
