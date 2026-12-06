"""Lectura del Censo 2020 por AGEB urbana (INEGI) para CDMX.

Fuente: INEGI, Censo de Población y Vivienda 2020, Principales resultados por AGEB y
manzana urbana (CSV de la entidad 09). El archivo trae una fila por manzana y una fila
resumen por AGEB; aquí nos quedamos con la fila resumen.
"""

from pathlib import Path

import pandas as pd

# Indicadores de partida. Los nombres son los mnemónicos del diccionario de datos del INEGI
# (en minúsculas). Si alguno no existe en el archivo se avisa y se omite: verifica contra
# `diccionario_datos_ageb_urbana_09_cpv2020.csv` antes de congelar el conjunto de variables.
COLUMNAS_DEFAULT = [
    "pobtot",
    "pobfem",
    "pobmas",
    "p_18ymas",
    "p_60ymas",
    "graproes",
    "pea",
    "pocupada",
    "vivpar_hab",
    "vph_autom",
    "vph_inter",
]


def clave_ageb(df: pd.DataFrame) -> pd.Series:
    """Clave de 13 caracteres: entidad(2) + municipio(3) + localidad(4) + AGEB(4)."""
    return (
        df["entidad"].astype(str).str.zfill(2)
        + df["mun"].astype(str).str.zfill(3)
        + df["loc"].astype(str).str.zfill(4)
        + df["ageb"].astype(str).str.zfill(4)
    )


def leer_censo_ageb(ruta: Path, columnas: list[str] | None = None) -> pd.DataFrame:
    """Devuelve una fila por AGEB urbana con `ageb_key` y los indicadores pedidos.

    Los valores suprimidos por confidencialidad ("*", "N/D") quedan como NaN.
    """
    columnas = columnas or COLUMNAS_DEFAULT
    try:
        df = pd.read_csv(ruta, dtype=str, encoding="utf-8-sig", low_memory=False)
    except UnicodeDecodeError:  # algunos CSV del INEGI vienen en latin-1
        df = pd.read_csv(ruta, dtype=str, encoding="latin-1", low_memory=False)
    df.columns = df.columns.str.lower()
    df = df[df["nom_loc"].str.strip().str.lower() == "total ageb urbana"].copy()
    df["ageb_key"] = clave_ageb(df)

    presentes = [c for c in columnas if c in df.columns]
    faltan = sorted(set(columnas) - set(presentes))
    if faltan:
        print(f"[censo] columnas no encontradas, se omiten: {faltan}")

    out = df[["ageb_key", *presentes]].copy()
    for c in presentes:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out.drop_duplicates("ageb_key").reset_index(drop=True)
