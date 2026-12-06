"""ETL del Censo de Población y Vivienda 2020 por AGEB urbana de la CDMX (INEGI).

Descarga los "Principales resultados por AGEB y manzana urbana" de la entidad 09 a
``<paths.raw>/censo/<anio>/`` (con el mismo manifiesto que la DENUE: URL, fecha y sha256) y
escribe:

- ``<paths.processed>/censo_ageb_<anio>.parquet``: una fila por AGEB urbana con ``agebkey``
  (misma clave de 13 caracteres que ``etl.denue``) y los indicadores de ``censo.indicadores``.
- ``<paths.reports>/tablas/cifras_control_censo_ageb.csv``: cifras control.

Uso (desde la raíz del repo)::

    uv run python -m geonegocio_cdmx.etl.censo            # descarga (si falta) y procesa
    uv run python -m geonegocio_cdmx.etl.censo --force    # vuelve a descargar

El CSV trae una fila por manzana, una fila resumen por AGEB (``nom_loc`` = "Total AGEB
urbana", ``mza`` = "000") y totales de entidad, municipio y localidad; aquí se conservan las
filas resumen de AGEB. Los valores suprimidos por confidencialidad ("*", "N/D") quedan como
nulos y se cuentan en las cifras control.

Lógica de lectura basada en el trabajo de Gustavo (``feature/gustavo-eda``).

Fuente: INEGI, Censo de Población y Vivienda 2020.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from geonegocio_cdmx.config import load_config
from geonegocio_cdmx.etl.denue import LONGITUD_AGEBKEY
from geonegocio_cdmx.etl.download import MANIFEST, _download, _extract_csv, _load_manifest

logger = logging.getLogger(__name__)

SUBCARPETA_RAW = "censo"
FILA_AGEB = "total ageb urbana"  # valor de nom_loc en la fila resumen de cada AGEB
FILA_ENTIDAD = "total de la entidad"
ARCHIVO_CIFRAS = "cifras_control_censo_ageb.csv"


def descargar_censo(
    destino: Path, url: str, anio: str, force: bool = False, keep_zip: bool = False
) -> list[dict]:
    """Descarga y extrae el CSV del Censo en ``destino/<anio>/`` y actualiza el manifiesto.

    Args:
        destino: Carpeta de salida (``<paths.raw>/censo``).
        url: URL del zip del INEGI (``censo.url`` en config.yaml).
        anio: Año del levantamiento; nombra la subcarpeta y la entrada del manifiesto.
        force: Si es ``True``, vuelve a descargar aunque ya esté registrado.
        keep_zip: Si es ``True``, conserva el zip original.

    Returns:
        El manifiesto actualizado.
    """
    out_dir = destino / anio
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = destino / MANIFEST
    manifest = _load_manifest(manifest_path)
    if any(e["edicion"] == anio for e in manifest) and not force:
        logger.info("Censo %s ya descargado; se omite", anio)
        return manifest

    zip_path = out_dir / Path(url).name
    logger.info("Descargando %s", url)
    sha = _download(url, zip_path)
    archivos = _extract_csv(zip_path, out_dir)
    if not keep_zip:
        zip_path.unlink()
    manifest = [e for e in manifest if e["edicion"] != anio]
    manifest.append(
        {
            "edicion": anio,
            "url": url,
            "descargado_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "zip_sha256": sha,
            "archivos": archivos,
            "fuente": "INEGI, Censo de Población y Vivienda 2020",
        }
    )
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def leer_csv_censo(ruta_csv: Path) -> pd.DataFrame:
    """Lee el CSV del Censo (UTF-8 con BOM) como texto y con columnas en minúsculas.

    Args:
        ruta_csv: Ruta a ``conjunto_de_datos_ageb_urbana_09_cpv2020.csv``.

    Returns:
        Todas las filas del archivo (totales, AGEBs y manzanas).
    """
    df = pd.read_csv(ruta_csv, dtype=str, encoding="utf-8-sig")
    df.columns = df.columns.str.strip().str.lower()
    return df


def extraer_agebs(df: pd.DataFrame, indicadores: list[str]) -> pd.DataFrame:
    """Conserva las filas resumen de AGEB, arma ``agebkey`` y convierte los indicadores a número.

    La clave se arma sin rellenar con ceros: una clave incompleta es un error del archivo y la
    detecta ``validar``. ``pobtot`` se incluye siempre porque lo usan las cifras control.

    Args:
        df: Salida de ``leer_csv_censo``.
        indicadores: Mnemónicos del INEGI en minúsculas (ej. ``"pobtot"``).

    Returns:
        Una fila por AGEB con ``agebkey`` y los indicadores (nulos si estaban suprimidos).

    Raises:
        ValueError: Si algún indicador no existe en el archivo.
    """
    columnas = list(dict.fromkeys(["pobtot", *indicadores]))
    faltantes = [c for c in columnas if c not in df.columns]
    if faltantes:
        logger.error("Indicadores que no existen en el Censo: %s", faltantes)
        raise ValueError(f"Indicadores que no existen en el Censo: {faltantes}")

    resumen = df[df["nom_loc"].str.strip().str.lower() == FILA_AGEB]
    agebs = pd.DataFrame({"agebkey": resumen["entidad"] + resumen["mun"] + resumen["loc"]})
    agebs["agebkey"] += resumen["ageb"]
    for columna in columnas:
        agebs[columna] = pd.to_numeric(resumen[columna], errors="coerce")
    return agebs.reset_index(drop=True)


def validar(agebs: pd.DataFrame, clave_entidad: str) -> None:
    """Reglas DQ estructurales: si alguna falla, el archivo está mal y no se sigue.

    Args:
        agebs: Salida de ``extraer_agebs``.
        clave_entidad: Clave de entidad esperada (``"09"``).

    Raises:
        ValueError: Si no hay AGEBs, alguna es de otra entidad o hay ``agebkey`` duplicadas o
            incompletas.
    """
    if agebs.empty:
        logger.error("El Censo no tiene filas resumen de AGEB")
        raise ValueError("El Censo no pasa las reglas DQ: sin AGEBs (filas 'Total AGEB urbana')")
    fallas = {
        "registros de otra entidad": agebs["agebkey"].str[:2].ne(clave_entidad).sum(),
        "agebkey duplicadas": agebs["agebkey"].duplicated().sum(),
        "agebkey incompletas": agebs["agebkey"].str.len().ne(LONGITUD_AGEBKEY).fillna(True).sum(),
    }
    fallas = {regla: int(n) for regla, n in fallas.items() if n}
    if fallas:
        logger.error("El Censo no pasa las reglas DQ: %s", fallas)
        raise ValueError(f"El Censo no pasa las reglas DQ: {fallas}")


def cifras_control(df: pd.DataFrame, agebs: pd.DataFrame) -> dict[str, int | float | None]:
    """Cifras control: cobertura de población, valores suprimidos y AGEBs sin población.

    Args:
        df: Salida de ``leer_csv_censo`` (todas las filas, para el total de la entidad).
        agebs: Salida de ``extraer_agebs``.

    Returns:
        Una fila de cifras control. ``cobertura_pobtot_pct`` es la población de las AGEBs
        urbanas como % de la población total de la entidad (el resto es rural).
    """
    total = df.loc[df["nom_loc"].str.strip().str.lower() == FILA_ENTIDAD, "pobtot"]
    pobtot_entidad = int(total.iloc[0]) if len(total) else None
    if pobtot_entidad is None:
        logger.warning("El Censo no trae la fila 'Total de la entidad'; sin cobertura")
    pobtot_agebs = int(agebs["pobtot"].sum())
    indicadores = agebs.drop(columns="agebkey")
    return {
        "filas_leidas": len(df),
        "agebs": len(agebs),
        "pobtot_agebs": pobtot_agebs,
        "pobtot_entidad": pobtot_entidad,
        "cobertura_pobtot_pct": (
            round(100 * pobtot_agebs / pobtot_entidad, 2) if pobtot_entidad else None
        ),
        "valores_suprimidos": int(indicadores.isna().sum().sum()),
        "agebs_con_suprimidos": int(indicadores.isna().any(axis=1).sum()),
        "agebs_sin_poblacion": int(agebs["pobtot"].eq(0).sum()),
    }


def procesar_censo(cfg: dict) -> dict[str, int | float | None]:
    """Lee el CSV descargado, aplica las reglas DQ y escribe el parquet y las cifras control.

    Args:
        cfg: Configuración del proyecto, como la devuelve ``load_config()``.

    Returns:
        Las cifras control del Censo.

    Raises:
        FileNotFoundError: Si no hay CSV del Censo descargado.
        ValueError: Si hay más de un CSV o el archivo no pasa las reglas DQ.
    """
    anio = cfg["censo"]["anio"]
    carpeta = cfg["paths"]["raw"] / SUBCARPETA_RAW / anio
    archivos = sorted(carpeta.glob("*.csv"))
    if not archivos:
        logger.error("No hay CSV del censo en %s", carpeta)
        raise FileNotFoundError(f"No hay CSV del censo en {carpeta}; corre etl.censo")
    if len(archivos) > 1:
        raise ValueError(f"Se esperaba un solo CSV del Censo en {carpeta}: {archivos}")

    df = leer_csv_censo(archivos[0])
    agebs = extraer_agebs(df, cfg["censo"]["indicadores"])
    validar(agebs, cfg["denue"]["clave_entidad_cdmx"])
    cifras = cifras_control(df, agebs)

    ruta_parquet = cfg["paths"]["processed"] / f"censo_ageb_{anio}.parquet"
    ruta_parquet.parent.mkdir(parents=True, exist_ok=True)
    agebs.to_parquet(ruta_parquet, index=False)
    ruta_cifras = cfg["paths"]["reports"] / "tablas" / ARCHIVO_CIFRAS
    ruta_cifras.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"anio": anio, **cifras}]).to_csv(ruta_cifras, index=False)
    logger.info("Censo %s: %s", anio, cifras)
    logger.info("AGEBs en %s; cifras control en %s", ruta_parquet, ruta_cifras)
    return cifras


def main(argv: list[str] | None = None) -> None:
    """Descarga el Censo (si falta) y construye la tabla por AGEB con sus cifras control."""
    parser = argparse.ArgumentParser(description="ETL del Censo 2020 por AGEB de la CDMX.")
    parser.add_argument("--force", action="store_true", help="Vuelve a descargar el Censo")
    parser.add_argument("--keep-zip", action="store_true", help="Conserva el .zip original")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg = load_config()
    descargar_censo(
        cfg["paths"]["raw"] / SUBCARPETA_RAW,
        cfg["censo"]["url"],
        cfg["censo"]["anio"],
        force=args.force,
        keep_zip=args.keep_zip,
    )
    procesar_censo(cfg)


if __name__ == "__main__":
    main()
