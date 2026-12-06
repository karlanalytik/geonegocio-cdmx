"""ETL del Censo de Población y Vivienda 2020 por AGEB urbana de la CDMX (INEGI).

Descarga los "Principales resultados por AGEB y manzana urbana" de la entidad 09 a
``<paths.raw>/censo/<anio>/`` (con el mismo manifiesto que la DENUE: URL, fecha y sha256) y
escribe:

- ``<paths.processed>/censo_ageb_<anio>.parquet``: una fila por AGEB urbana con ``agebkey``
  (misma clave de 13 caracteres que ``etl.denue``) y los indicadores de ``censo.indicadores``.
- ``<paths.reports>/tablas/cifras_control_censo_ageb.csv``: cifras control del Censo.
- ``<paths.reports>/tablas/cifras_control_cruce_denue_censo.csv``: completitud del cruce con
  la edición de referencia de la DENUE (``denue.edicion_referencia``), en ambos sentidos.

Uso (desde la raíz del repo)::

    uv run python -m geonegocio_cdmx.etl.censo            # descarga (si falta), procesa y cruza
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
from geonegocio_cdmx.etl.denue import LONGITUD_AGEBKEY, SCIAN_SALONES, cargar_edicion
from geonegocio_cdmx.etl.download import MANIFEST, _download, _extract_csv, _load_manifest

logger = logging.getLogger(__name__)

SUBCARPETA_RAW = "censo"
FILA_AGEB = "total ageb urbana"  # valor de nom_loc en la fila resumen de cada AGEB
FILA_ENTIDAD = "total de la entidad"
ARCHIVO_CIFRAS = "cifras_control_censo_ageb.csv"
ARCHIVO_CRUCE = "cifras_control_cruce_denue_censo.csv"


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


def _pct(parte: int, total: int) -> float:
    return round(100 * parte / total, 2) if total else 0.0


def cruzar_con_denue(agebs: pd.DataFrame, df_denue: pd.DataFrame) -> dict[str, int | float]:
    """Cifras control de completitud del cruce DENUE–Censo por ``agebkey``, en ambos sentidos.

    - DENUE → Censo: establecimientos (y salones) en AGEBs que no tienen datos del Censo; el
      modelo no podrá explicarlos con variables de demanda.
    - Censo → DENUE: AGEBs del Censo con población que no tienen ningún establecimiento en la
      DENUE; son ceros reales del universo, no faltantes.

    Args:
        agebs: Salida de ``extraer_agebs`` (``agebkey`` y ``pobtot``).
        df_denue: Una edición de la DENUE con ``agebkey`` y ``codigo_act``.

    Returns:
        Una fila de cifras control.
    """
    claves_censo = set(agebs["agebkey"])
    claves_denue = set(df_denue["agebkey"])
    solo_censo = agebs[~agebs["agebkey"].isin(claves_denue)]
    sin_censo = ~df_denue["agebkey"].isin(claves_censo)
    salones = df_denue["codigo_act"].eq(SCIAN_SALONES)
    claves_salones = set(df_denue.loc[salones, "agebkey"])
    return {
        "agebs_denue": len(claves_denue),
        "agebs_censo": len(claves_censo),
        "agebs_en_ambos": len(claves_denue & claves_censo),
        "agebs_solo_denue": len(claves_denue - claves_censo),
        "agebs_solo_censo": len(solo_censo),
        "agebs_solo_censo_con_poblacion": int(solo_censo["pobtot"].gt(0).sum()),
        "establecimientos": len(df_denue),
        "establecimientos_sin_censo": int(sin_censo.sum()),
        "establecimientos_sin_censo_pct": _pct(int(sin_censo.sum()), len(df_denue)),
        "agebs_con_salones": len(claves_salones),
        "agebs_con_salones_sin_censo": len(claves_salones - claves_censo),
        "salones": int(salones.sum()),
        "salones_sin_censo": int((salones & sin_censo).sum()),
        "salones_sin_censo_pct": _pct(int((salones & sin_censo).sum()), int(salones.sum())),
    }


def procesar_cruce(cfg: dict) -> dict[str, int | float]:
    """Cruza el Censo procesado con la edición de referencia de la DENUE y guarda las cifras.

    Args:
        cfg: Configuración del proyecto, como la devuelve ``load_config()``.

    Returns:
        Las cifras control del cruce.

    Raises:
        FileNotFoundError: Si falta el parquet del Censo o los CSV de la edición de la DENUE.
    """
    anio = cfg["censo"]["anio"]
    edicion = cfg["denue"]["edicion_referencia"]
    ruta_censo = cfg["paths"]["processed"] / f"censo_ageb_{anio}.parquet"
    if not ruta_censo.exists():
        logger.error("No existe %s", ruta_censo)
        raise FileNotFoundError(f"No existe {ruta_censo}; corre antes procesar_censo")
    agebs = pd.read_parquet(ruta_censo, columns=["agebkey", "pobtot"])
    df_denue = cargar_edicion(edicion, columnas=["agebkey", "codigo_act"], cfg=cfg)

    cifras = cruzar_con_denue(agebs, df_denue)
    if cifras["agebs_solo_denue"]:
        logger.warning(
            "%d AGEBs de la DENUE %s sin Censo: %d establecimientos (%.2f %%), %d salones",
            cifras["agebs_solo_denue"],
            edicion,
            cifras["establecimientos_sin_censo"],
            cifras["establecimientos_sin_censo_pct"],
            cifras["salones_sin_censo"],
        )
    ruta = cfg["paths"]["reports"] / "tablas" / ARCHIVO_CRUCE
    ruta.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"edicion_denue": edicion, "anio_censo": anio, **cifras}]).to_csv(
        ruta, index=False
    )
    logger.info("Cruce DENUE %s – Censo %s: %s", edicion, anio, cifras)
    return cifras


def main(argv: list[str] | None = None) -> None:
    """Descarga el Censo (si falta), construye la tabla por AGEB y la cruza con la DENUE."""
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
    procesar_cruce(cfg)


if __name__ == "__main__":
    main()
