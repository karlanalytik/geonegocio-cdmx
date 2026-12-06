"""ETL de la DENUE de CDMX: de los CSV crudos a ediciones homologadas y salones por AGEB.

Lee ``<paths.raw>/denue_cdmx/<edicion>/*.csv`` (``download``: la CDMX completa,
todos los sectores) y escribe:

- ``<paths.interim>/denue_cdmx_completo_<edicion>.parquet``: la edición homologada, para no
  releer el CSV (~250 MB) en cada notebook.
- ``<paths.processed>/ageb_salones_<edicion>.parquet``: conteos de la clase SCIAN 812110
  (salones y clínicas de belleza y peluquerías) por AGEB.
- ``<paths.reports>/tablas/cifras_control_denue_cdmx.csv``: cifras control por edición.

Uso (desde la raíz del repo)::

    uv run python -m geonegocio_cdmx.etl.denue                     # denue.ediciones
    uv run python -m geonegocio_cdmx.etl.denue --ediciones 2026-05

Hallazgos del EDA (``notebooks/eda/01_calidad_denue``) que se aplican aquí:

- La edición 11/2026 renombró ``ageb`` → ``cve_ageb`` y ``manzana`` → ``cve_mza``; se regresan
  al nombre anterior.
- ``fecha_alta`` mezcla "AAAA MM" y "AAAA-MM"; se normaliza a "AAAA-MM". Es la fecha de
  incorporación al directorio (por lote), no de apertura.
- El identificador estable entre ediciones es ``id``; la CLEE se reasignó en 05/2026. Dentro
  de una edición la CLEE sí es única, y se valida como regla DQ.
- Las AGEBs sin salones no aparecen en la salida; el universo de AGEBs viene del Censo.

Fuente: INEGI, Directorio Estadístico Nacional de Unidades Económicas (DENUE).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from geonegocio_cdmx.config import load_config

logger = logging.getLogger(__name__)

SUBCARPETA_RAW = "denue_cdmx"
SCIAN_SALONES = "812110"
MICRO = "0 a 5 personas"
RENOMBRAR = {"cve_ageb": "ageb", "cve_mza": "manzana"}  # esquema de la edición 11/2026
PATRON_FECHA = r"^\s*(\d{4})\D?(\d{2})\s*$"
LONGITUD_AGEBKEY = 13  # entidad (2) + municipio (3) + localidad (4) + AGEB (4)


def _leer_csv(ruta_csv: Path) -> pd.DataFrame:
    """Lee un CSV del INEGI (latin-1) como texto, con columnas en minúsculas y homologadas."""
    df = pd.read_csv(ruta_csv, dtype=str, encoding="latin-1")
    df.columns = df.columns.str.strip().str.lower()
    return df.rename(columns=RENOMBRAR)


def normalizar(df: pd.DataFrame, edicion: str) -> pd.DataFrame:
    """Homologa una edición: fecha ``AAAA-MM``, coordenadas numéricas y clave de AGEB.

    Args:
        df: Registros de una edición tal como salen de ``_leer_csv``.
        edicion: Edición ``AAAA-MM``; se agrega como primera columna.

    Returns:
        Copia con ``fecha_alta`` normalizada (vacía si no tiene formato de fecha),
        ``latitud``/``longitud`` como ``float`` y ``agebkey``.
    """
    df = df.copy()
    partes = df["fecha_alta"].fillna("").str.extract(PATRON_FECHA)
    df["fecha_alta"] = (partes[0] + "-" + partes[1]).fillna("")
    df["latitud"] = pd.to_numeric(df["latitud"], errors="coerce")
    df["longitud"] = pd.to_numeric(df["longitud"], errors="coerce")
    df["agebkey"] = df["cve_ent"] + df["cve_mun"] + df["cve_loc"] + df["ageb"]
    df.insert(0, "edicion", edicion)
    return df


def validar(df: pd.DataFrame, clave_entidad: str) -> None:
    """Reglas DQ estructurales: si alguna falla, el archivo está mal y no se sigue.

    Args:
        df: Edición homologada (``normalizar``).
        clave_entidad: Clave de entidad esperada (``"09"``).

    Raises:
        ValueError: Si la edición está vacía, trae otra entidad, repite ``id`` o ``clee``
            (una ``clee`` vacía no cuenta) o tiene claves de AGEB incompletas.
    """
    if df.empty:
        raise ValueError("La edición no tiene registros: revisa los archivos descargados.")
    fallas = {
        "registros de otra entidad": df["cve_ent"].ne(clave_entidad).sum(),
        "id duplicados": df["id"].duplicated().sum(),
        "clee duplicadas": (df["clee"].notna() & df["clee"].duplicated()).sum(),
        "agebkey incompletas": df["agebkey"].str.len().ne(LONGITUD_AGEBKEY).fillna(True).sum(),
    }
    fallas = {regla: int(n) for regla, n in fallas.items() if n}
    if fallas:
        logger.error("%s no pasa las reglas DQ: %s", df["edicion"].iloc[0], fallas)
        raise ValueError(f"La edición no pasa las reglas DQ: {fallas}")


def leer_edicion(raw_dir: Path, edicion: str, clave_entidad: str = "09") -> pd.DataFrame:
    """Lee, homologa y valida una edición desde los CSV crudos.

    Args:
        raw_dir: Carpeta ``<paths.raw>/denue_cdmx``.
        edicion: Edición ``AAAA-MM``.
        clave_entidad: Clave de entidad esperada en todos los registros.

    Returns:
        Un renglón por establecimiento, ya homologado.

    Raises:
        FileNotFoundError: Si la edición no tiene CSV descargados.
    """
    archivos = sorted((raw_dir / edicion).glob("*.csv"))
    if not archivos:
        raise FileNotFoundError(f"No hay CSV en {raw_dir / edicion}; corre etl.download")
    df = normalizar(pd.concat([_leer_csv(a) for a in archivos], ignore_index=True), edicion)
    validar(df, clave_entidad)
    logger.info("%s: %d registros leídos de %d archivo(s)", edicion, len(df), len(archivos))
    return df


def cargar_edicion(
    edicion: str,
    columnas: list[str] | None = None,
    cfg: dict | None = None,
    reconstruir: bool = False,
) -> pd.DataFrame:
    """Devuelve una edición homologada, leyendo el parquet o creándolo si no existe.

    Args:
        edicion: Edición ``AAAA-MM``.
        columnas: Columnas a leer (todas si es ``None``); leer pocas ahorra memoria.
        cfg: Configuración del proyecto; por defecto ``load_config()``.
        reconstruir: Si es ``True``, vuelve a leer los CSV aunque exista el parquet.

    Returns:
        Registros de la edición con las columnas pedidas.
    """
    cfg = cfg or load_config()
    ruta = cfg["paths"]["interim"] / f"denue_cdmx_completo_{edicion}.parquet"
    if reconstruir or not ruta.exists():
        df = leer_edicion(
            cfg["paths"]["raw"] / SUBCARPETA_RAW, edicion, cfg["denue"]["clave_entidad_cdmx"]
        )
        ruta.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(ruta, index=False)
        logger.info("Parquet homologado en %s", ruta)
    return pd.read_parquet(ruta, columns=columnas)


def cifras_control(df: pd.DataFrame, limites: dict[str, float]) -> dict[str, int | str]:
    """Cifras control de una edición: registros, fallas DQ que no detienen el ETL y salones.

    Las coordenadas fuera del rectángulo de la CDMX y las ``fecha_alta`` sin formato se cuentan
    pero no se borran: el conteo por AGEB usa ``agebkey``, no las coordenadas.

    Args:
        df: Edición homologada (con ``edicion``, ``latitud``, ``longitud``, ``fecha_alta`` y
            ``codigo_act``).
        limites: ``lat_min``, ``lat_max``, ``lon_min`` y ``lon_max`` del rectángulo de la CDMX.

    Returns:
        Una fila de cifras control.
    """
    dentro = df["latitud"].between(limites["lat_min"], limites["lat_max"]) & df["longitud"].between(
        limites["lon_min"], limites["lon_max"]
    )
    return {
        "edicion": df["edicion"].iloc[0],
        "registros": len(df),
        "coordenadas_invalidas": int((~dentro).sum()),
        "fecha_alta_invalida": int(df["fecha_alta"].eq("").sum()),
        "salones": int(df["codigo_act"].eq(SCIAN_SALONES).sum()),
    }


def agregar_ageb(df: pd.DataFrame) -> pd.DataFrame:
    """Conteos de salones por AGEB dentro de una edición.

    Args:
        df: Edición homologada; se filtra a la clase ``SCIAN_SALONES``.

    Returns:
        Por AGEB con salones: ``n_salones``, ``n_micro`` (0 a 5 personas) y ``share_micro``.
        No se agrega un indicador de cadenas: los nombres repetidos son genéricos ("estetica
        sin nombre") y las razones sociales con 5 o más salones suman 0.4 % del giro (EDA 03).
    """
    salones = df[df["codigo_act"] == SCIAN_SALONES]
    out = (
        salones.assign(micro=salones["per_ocu"].eq(MICRO))
        .groupby("agebkey")
        .agg(n_salones=("id", "size"), n_micro=("micro", "sum"))
        .reset_index()
    )
    out["share_micro"] = out["n_micro"] / out["n_salones"]
    out.insert(0, "edicion", df["edicion"].iloc[0])
    return out


def main(argv: list[str] | None = None) -> None:
    """Construye los parquet homologados, los conteos por AGEB y las cifras control."""
    parser = argparse.ArgumentParser(description="ETL de la DENUE de CDMX.")
    parser.add_argument(
        "--ediciones", nargs="+", metavar="AAAA-MM", help="Por defecto: denue.ediciones"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg = load_config()
    paths = cfg["paths"]
    filas = []
    for edicion in args.ediciones or cfg["denue"]["ediciones"]:
        df = cargar_edicion(edicion, cfg=cfg, reconstruir=True)
        cifras = cifras_control(df, cfg["denue"]["limites_cdmx"])
        agg = agregar_ageb(df)
        paths["processed"].mkdir(parents=True, exist_ok=True)
        agg.to_parquet(paths["processed"] / f"ageb_salones_{edicion}.parquet", index=False)
        filas.append(cifras | {"agebs_con_salones": len(agg)})
        logger.info("%s: %s", edicion, filas[-1])
        del df

    ruta = paths["reports"] / "tablas" / "cifras_control_denue_cdmx.csv"
    ruta.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(filas).to_csv(ruta, index=False)
    logger.info("Cifras control en %s", ruta)


if __name__ == "__main__":
    main()
