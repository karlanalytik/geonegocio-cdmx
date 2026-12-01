from pathlib import Path

import pandas as pd
import pytest

from geonegocio_cdmx.etl.transformar_denue import (
    leer_csv_entidad,
    procesar_ediciones,
    transformar_edicion,
)

# Mismo formato que los CSV del INEGI: encabezados en mayúsculas y todo entre comillas.
ENCABEZADO = '"ID","NOM_ESTAB","CODIGO_ACT","CVE_ENT","LATITUD","LONGITUD"\n'
FILAS_NACIONALES = (
    '"1","Peluquería Uno","812110","09","19.43","-99.13"\n'
    '"2","Estética Dos","812110","15","19.30","-99.60"\n'
    '"3","Barbería Tres","812110","09","19.50","-99.10"\n'
)
LIMITES_CDMX = {"lat_min": 19.04, "lat_max": 19.60, "lon_min": -99.37, "lon_max": -98.94}


def escribir_csv(ruta: Path, contenido: str, encoding: str) -> Path:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_bytes(contenido.encode(encoding))
    return ruta


def test_leer_csv_entidad_conserva_solo_la_entidad_y_cuenta_todo_lo_leido(tmp_path):
    ruta = escribir_csv(tmp_path / "denue.csv", ENCABEZADO + FILAS_NACIONALES, "latin-1")

    df, n_leidos = leer_csv_entidad(ruta, clave_entidad="09", tamano_bloque=1)

    assert n_leidos == 3
    assert df["id"].tolist() == ["1", "3"]
    assert df["cve_ent"].tolist() == ["09", "09"]
    assert df["nom_estab"].tolist() == ["Peluquería Uno", "Barbería Tres"]


def test_leer_csv_entidad_lee_archivos_en_utf8(tmp_path):
    ruta = escribir_csv(tmp_path / "denue.csv", ENCABEZADO + FILAS_NACIONALES, "utf-8")

    df, _ = leer_csv_entidad(ruta, clave_entidad="09")

    assert df["nom_estab"].tolist() == ["Peluquería Uno", "Barbería Tres"]


def test_leer_csv_entidad_falla_si_falta_una_columna_requerida(tmp_path):
    ruta = escribir_csv(tmp_path / "denue.csv", '"ID","CVE_ENT"\n"1","09"\n', "utf-8")

    with pytest.raises(ValueError, match="codigo_act"):
        leer_csv_entidad(ruta, clave_entidad="09")


def test_transformar_edicion_aplica_reglas_dq_y_reporta_cifras_control():
    df = pd.DataFrame(
        {
            "id": ["1", "2", "3", "4", "5", "1", "6"],
            "codigo_act": ["812110", "461110", "812110", "812110", "812110", "812110", "812120"],
            "cve_ent": ["09"] * 7,
            "latitud": ["19.43", "19.40", "", "19.45", "abc", "19.43", "19.35"],
            "longitud": ["-99.13", "-99.10", "-99.12", "-99.80", "-99.10", "-99.13", "-99.05"],
        }
    )

    df_limpio, cifras = transformar_edicion(df, sector="81", limites=LIMITES_CDMX)

    assert df_limpio["id"].tolist() == ["1", "6"]
    assert df_limpio["latitud"].tolist() == [19.43, 19.35]
    assert df_limpio["longitud"].tolist() == [-99.13, -99.05]
    assert cifras == {
        "registros_entidad": 7,
        "fuera_de_sector": 1,
        "coordenadas_invalidas": 3,
        "duplicados": 1,
        "registros_finales": 2,
    }


def crear_cfg(tmp_path: Path) -> dict:
    rutas = {nombre: tmp_path / nombre for nombre in ("raw", "interim", "reports")}
    for ruta in rutas.values():
        ruta.mkdir()
    return {
        "paths": rutas,
        "denue": {
            "ediciones": ["2026-11"],
            "sector": "81",
            "clave_entidad_cdmx": "09",
            "limites_cdmx": LIMITES_CDMX,
        },
    }


def test_procesar_ediciones_escribe_parquet_y_cifras_control(tmp_path):
    cfg = crear_cfg(tmp_path)
    escribir_csv(
        cfg["paths"]["raw"] / "denue" / "2026-11" / "denue_inegi_81_1.csv",
        ENCABEZADO + FILAS_NACIONALES,
        "latin-1",
    )
    escribir_csv(
        cfg["paths"]["raw"] / "denue" / "2026-11" / "denue_inegi_81_2.csv",
        ENCABEZADO + '"7","Spa Siete","812110","09","19.20","-99.00"\n',
        "latin-1",
    )

    cifras = procesar_ediciones(cfg)

    df_cdmx = pd.read_parquet(cfg["paths"]["interim"] / "denue_cdmx_2026-11.parquet")
    assert sorted(df_cdmx["id"]) == ["1", "3", "7"]
    df_cifras = pd.read_csv(cfg["paths"]["reports"] / "cifras_control_denue.csv", dtype=str)
    assert df_cifras.to_dict("records") == cifras.astype(str).to_dict("records")
    fila = cifras.iloc[0]
    assert fila["edicion"] == "2026-11"
    assert fila["registros_leidos"] == 4
    assert fila["registros_entidad"] == 3
    assert fila["registros_finales"] == 3


def test_procesar_ediciones_falla_si_la_edicion_no_tiene_csv(tmp_path):
    cfg = crear_cfg(tmp_path)

    with pytest.raises(FileNotFoundError, match="2026-11"):
        procesar_ediciones(cfg)
