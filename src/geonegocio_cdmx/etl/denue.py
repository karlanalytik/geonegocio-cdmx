"""ETL de la DENUE: de los CSV crudos a salones de CDMX y conteos por AGEB.

Lee ``data/raw/denue/<edicion>/*.csv`` (ver ``download.py``), conserva solo los
establecimientos de la clase SCIAN 812110 (salones y clínicas de belleza y peluquerías) en
CDMX (``cve_ent == "09"``) y escribe:

- ``<interim>/denue_salones_<edicion>.parquet``: un renglón por establecimiento.
- ``<processed>/ageb_salones_<edicion>.parquet``: conteos y features de oferta por AGEB.

Uso (desde la raíz del repo)::

    uv run python -m geonegocio_cdmx.etl.denue
    uv run python -m geonegocio_cdmx.etl.denue --ediciones 2026-05

Notas de diseño (hallazgos del EDA del 29-nov-2026):

- La edición 11/2026 renombró ``ageb`` → ``cve_ageb`` y ``manzana`` → ``cve_mza``; aquí se
  normalizan al esquema anterior.
- La CLEE **no** es una identidad estable entre ediciones (en 05/2026 se reasignaron ~1,700 CLEE
  de salones), por lo que este módulo no compara ediciones por CLEE: solo agrega por AGEB dentro
  de cada edición.
- ``fecha_alta`` es la fecha de incorporación al directorio (por lote), no de apertura.
- Las AGEBs sin salones no aparecen en la salida; el universo de AGEBs debe venir del marco
  geoestadístico o del Censo.

Fuente: INEGI, Directorio Estadístico Nacional de Unidades Económicas (DENUE).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

LOGGER = logging.getLogger(__name__)

SCIAN_CLASE = "812110"
CVE_ENT_CDMX = "09"
CHUNKSIZE = 200_000
MICRO = "0 a 5 personas"
MIN_REPETIDOS_CADENA = 3

COLUMNAS = {
    "id",
    "clee",
    "nom_estab",
    "codigo_act",
    "per_ocu",
    "tipounieco",
    "cod_postal",
    "cve_ent",
    "entidad",
    "cve_mun",
    "municipio",
    "cve_loc",
    "localidad",
    "ageb",
    "cve_ageb",
    "manzana",
    "cve_mza",
    "latitud",
    "longitud",
    "fecha_alta",
}
RENOMBRAR = {"cve_ageb": "ageb", "cve_mza": "manzana"}  # esquema de la edición 11/2026


def _leer_csv(path: Path) -> pd.DataFrame:
    """Lee un CSV del INEGI por bloques, normaliza columnas y filtra CDMX y la clase SCIAN."""
    bloques = []
    for chunk in pd.read_csv(
        path,
        encoding="latin-1",
        dtype=str,
        usecols=lambda c: c.strip().lower() in COLUMNAS,
        chunksize=CHUNKSIZE,
    ):
        chunk.columns = chunk.columns.str.strip().str.lower()
        chunk = chunk.rename(columns=RENOMBRAR)
        filtro = (chunk["cve_ent"] == CVE_ENT_CDMX) & (chunk["codigo_act"] == SCIAN_CLASE)
        bloques.append(chunk[filtro])
    return pd.concat(bloques, ignore_index=True)


def leer_edicion(raw_dir: Path, edicion: str) -> pd.DataFrame:
    """Salones de CDMX de una edición ('AAAA-MM'), con ``agebkey`` y tipos numéricos."""
    archivos = sorted((raw_dir / edicion).glob("*.csv"))
    if not archivos:
        raise FileNotFoundError(f"No hay CSV en {raw_dir / edicion}; corre el módulo download.")
    df = pd.concat([_leer_csv(a) for a in archivos], ignore_index=True)
    df["agebkey"] = df["cve_ent"] + df["cve_mun"] + df["cve_loc"] + df["ageb"]
    df["latitud"] = pd.to_numeric(df["latitud"], errors="coerce")
    df["longitud"] = pd.to_numeric(df["longitud"], errors="coerce")
    df.insert(0, "edicion", edicion)
    validar(df)
    return df


def validar(df: pd.DataFrame) -> None:
    """Chequeos mínimos que fallan fuerte en lugar de producir resultados silenciosos."""
    if df.empty:
        raise ValueError("La edición no tiene salones de CDMX: revisa el filtro o los archivos.")
    if df["clee"].duplicated().any():
        raise ValueError("Hay CLEE duplicadas dentro de una misma edición.")
    if df["agebkey"].str.len().ne(13).any():
        raise ValueError("Hay claves de AGEB con longitud distinta de 13 (ent+mun+loc+ageb).")


def agregar_ageb(df: pd.DataFrame) -> pd.DataFrame:
    """Conteos y features de oferta por AGEB dentro de una edición."""
    nombre = df["nom_estab"].str.lower().str.strip()
    repetido = nombre.map(nombre.value_counts()) >= MIN_REPETIDOS_CADENA
    out = (
        df.assign(micro=df["per_ocu"].eq(MICRO), nombre_repetido=repetido)
        .groupby("agebkey")
        .agg(
            n_salones=("clee", "size"),
            n_micro=("micro", "sum"),
            n_nombre_repetido=("nombre_repetido", "sum"),
        )
        .reset_index()
    )
    out["share_micro"] = out["n_micro"] / out["n_salones"]
    out.insert(0, "edicion", df["edicion"].iloc[0])
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="ETL de salones de belleza de la DENUE (CDMX).")
    parser.add_argument(
        "--ediciones", nargs="+", default=["2024-05", "2025-05", "2026-05", "2026-11"]
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    from geonegocio_cdmx.config import load_config

    paths = load_config()["paths"]
    for edicion in args.ediciones:
        df = leer_edicion(paths["raw"] / "denue", edicion)
        agg = agregar_ageb(df)
        df.to_parquet(paths["interim"] / f"denue_salones_{edicion}.parquet", index=False)
        agg.to_parquet(paths["processed"] / f"ageb_salones_{edicion}.parquet", index=False)
        LOGGER.info("%s: %d salones en %d AGEBs", edicion, len(df), len(agg))


if __name__ == "__main__":
    main()
