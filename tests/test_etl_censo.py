"""Pruebas del ETL del Censo 2020 por AGEB con CSV sintéticos (no tocan la red del INEGI)."""

import json
import zipfile

import pandas as pd
import pytest

from geonegocio_cdmx.etl import censo

INDICADORES = ["pobtot", "vph_autom"]


def _fila(mun, loc, ageb, mza, nom_loc, pobtot, autos="10", ent="09"):
    return {
        "ENTIDAD": ent,
        "NOM_ENT": "Ciudad de México",
        "MUN": mun,
        "NOM_MUN": "Iztapalapa",
        "LOC": loc,
        "NOM_LOC": nom_loc,
        "AGEB": ageb,
        "MZA": mza,
        "POBTOT": pobtot,
        "VPH_AUTOM": autos,
    }


def _filas_censo():
    """Totales de entidad, municipio y localidad, dos AGEBs con su resumen y manzanas."""
    return [
        _fila("000", "0000", "0000", "000", "Total de la entidad", "2000"),
        _fila("007", "0000", "0000", "000", "Total del municipio", "2000"),
        _fila("007", "0001", "0000", "000", "Total de la localidad urbana", "1900"),
        _fila("007", "0001", "0123", "000", "Total AGEB urbana", "1500", autos="*"),
        _fila("007", "0001", "0123", "001", "Iztapalapa", "1500", autos="*"),
        _fila("007", "0001", "0456", "000", "Total AGEB urbana", "0", autos="0"),
    ]


def _csv(ruta, filas):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(filas).to_csv(ruta, index=False, encoding="utf-8-sig")
    return ruta


def test_extraer_agebs_deja_una_fila_por_ageb_con_clave_e_indicadores(tmp_path):
    df = censo.leer_csv_censo(_csv(tmp_path / "censo.csv", _filas_censo()))

    agebs = censo.extraer_agebs(df, INDICADORES)

    assert agebs["agebkey"].tolist() == ["0900700010123", "0900700010456"]
    assert list(agebs.columns) == ["agebkey", *INDICADORES]
    assert agebs["pobtot"].tolist() == [1500, 0]
    assert pd.isna(agebs.loc[0, "vph_autom"])  # "*": suprimido por confidencialidad


def test_extraer_agebs_falla_si_falta_un_indicador(tmp_path):
    df = censo.leer_csv_censo(_csv(tmp_path / "censo.csv", _filas_censo()))

    with pytest.raises(ValueError, match="no_existe"):
        censo.extraer_agebs(df, ["pobtot", "no_existe"])


@pytest.mark.parametrize(
    ("filas", "regla"),
    [
        (
            _filas_censo() + [_fila("007", "0001", "0123", "000", "Total AGEB urbana", "1")],
            "agebkey duplicadas",
        ),
        (
            _filas_censo() + [_fila("007", "0001", "41", "000", "Total AGEB urbana", "1")],
            "agebkey incompletas",
        ),
        (
            _filas_censo()
            + [_fila("015", "0001", "0789", "000", "Total AGEB urbana", "1", ent="15")],
            "otra entidad",
        ),
        ([_fila("000", "0000", "0000", "000", "Total de la entidad", "2000")], "sin AGEBs"),
    ],
)
def test_validar_falla_con_reglas_estructurales(tmp_path, filas, regla):
    df = censo.leer_csv_censo(_csv(tmp_path / "censo.csv", filas))
    agebs = censo.extraer_agebs(df, INDICADORES)

    with pytest.raises(ValueError, match=regla):
        censo.validar(agebs, clave_entidad="09")


def test_cifras_control_cuentan_cobertura_y_suprimidos(tmp_path):
    df = censo.leer_csv_censo(_csv(tmp_path / "censo.csv", _filas_censo()))
    agebs = censo.extraer_agebs(df, INDICADORES)

    assert censo.cifras_control(df, agebs) == {
        "filas_leidas": 6,
        "agebs": 2,
        "pobtot_agebs": 1500,
        "pobtot_entidad": 2000,
        "cobertura_pobtot_pct": 75.0,
        "valores_suprimidos": 1,
        "agebs_con_suprimidos": 1,
        "agebs_sin_poblacion": 1,
    }


def _fake_zip(path):
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("conjunto_de_datos/conjunto_de_datos_ageb_urbana_09_cpv2020.csv", "a\n1\n")
        zf.writestr("diccionario_de_datos/diccionario.csv", "a,b\n")  # no debe extraerse


def test_descargar_censo_es_idempotente_y_escribe_manifiesto(tmp_path, monkeypatch):
    llamadas = []

    def fake_download(url, dest):
        llamadas.append(url)
        _fake_zip(dest)
        return "abc123"

    monkeypatch.setattr(censo, "_download", fake_download)
    url = "https://x/ageb_mza_urbana_09_cpv2020_csv.zip"

    censo.descargar_censo(tmp_path, url, anio="2020")
    censo.descargar_censo(tmp_path, url, anio="2020")  # segunda corrida: no baja nada

    assert llamadas == [url]
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest[0]["edicion"] == "2020" and manifest[0]["zip_sha256"] == "abc123"
    assert [p.name for p in (tmp_path / "2020").iterdir()] == [
        "conjunto_de_datos_ageb_urbana_09_cpv2020.csv"
    ]


def test_procesar_censo_escribe_parquet_y_cifras_control(tmp_path):
    cfg = {
        "paths": {n: tmp_path / n for n in ("raw", "processed", "reports")},
        "denue": {"clave_entidad_cdmx": "09"},
        "censo": {"anio": "2020", "indicadores": INDICADORES},
    }
    _csv(tmp_path / "raw" / "censo" / "2020" / "conjunto_de_datos_ageb.csv", _filas_censo())

    cifras = censo.procesar_censo(cfg)

    agebs = pd.read_parquet(tmp_path / "processed" / "censo_ageb_2020.parquet")
    assert len(agebs) == 2 and cifras["agebs"] == 2
    tabla = pd.read_csv(tmp_path / "reports" / "tablas" / "cifras_control_censo_ageb.csv")
    assert tabla.loc[0, "anio"] == 2020 and tabla.loc[0, "pobtot_entidad"] == 2000


def test_procesar_censo_falla_si_no_hay_csv(tmp_path):
    cfg = {
        "paths": {n: tmp_path / n for n in ("raw", "processed", "reports")},
        "denue": {"clave_entidad_cdmx": "09"},
        "censo": {"anio": "2020", "indicadores": INDICADORES},
    }

    with pytest.raises(FileNotFoundError, match="censo"):
        censo.procesar_censo(cfg)
