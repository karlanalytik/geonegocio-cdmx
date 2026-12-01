"""Transformación del DENUE descargado: filtro a la CDMX, reglas DQ y cifras control.

Lee los CSV nacionales que deja la descarga en ``<paths.raw>/denue/<edicion>/``, conserva
solo los establecimientos de la entidad y el sector configurados en ``config.yaml``
(sección ``denue``) y aplica las reglas de calidad de datos:

1. ``codigo_act`` pertenece al sector SCIAN configurado.
2. ``latitud`` y ``longitud`` son numéricas y caen dentro de ``limites_cdmx``.
3. ``id`` no se repite (se conserva la primera aparición).

Por cada edición escribe ``<paths.interim>/denue_cdmx_<edicion>.parquet`` y, para todas,
las cifras control en ``<paths.reports>/cifras_control_denue.csv``.

Uso (desde la raíz del repo)::

    uv run python -m geonegocio_cdmx.etl.transformar_denue                 # ediciones de config
    uv run python -m geonegocio_cdmx.etl.transformar_denue --ediciones 2026-11

Fuente: INEGI, Directorio Estadístico Nacional de Unidades Económicas (DENUE).
"""

import argparse
import logging
from pathlib import Path

import pandas as pd

from geonegocio_cdmx.config import load_config

logger = logging.getLogger(__name__)

SUBCARPETA_DENUE = "denue"  # la misma carpeta en la que escribe el módulo de descarga
COLUMNAS_REQUERIDAS = ("id", "codigo_act", "cve_ent", "latitud", "longitud")
TAMANO_BLOQUE = 100_000
# Los CSV recientes del INEGI vienen en latin-1; se intenta UTF-8 primero porque latin-1
# nunca falla al decodificar y convertiría en basura un archivo que sí fuera UTF-8.
CODIFICACIONES = ("utf-8", "latin-1")
ARCHIVO_CIFRAS_CONTROL = "cifras_control_denue.csv"


def _leer_bloques_entidad(
    ruta_csv: Path, clave_entidad: str, tamano_bloque: int, codificacion: str
) -> tuple[pd.DataFrame, int]:
    """Lee el CSV por bloques con una codificación y filtra a la entidad."""
    bloques = []
    n_leidos = 0
    with pd.read_csv(ruta_csv, dtype=str, encoding=codificacion, chunksize=tamano_bloque) as lector:
        for bloque in lector:
            bloque.columns = bloque.columns.str.lower()
            faltantes = [c for c in COLUMNAS_REQUERIDAS if c not in bloque.columns]
            if faltantes:
                raise ValueError(f"{ruta_csv.name} no tiene las columnas requeridas: {faltantes}")
            n_leidos += len(bloque)
            bloques.append(bloque[bloque["cve_ent"] == clave_entidad])
    return pd.concat(bloques, ignore_index=True), n_leidos


def leer_csv_entidad(
    ruta_csv: Path, clave_entidad: str, tamano_bloque: int = TAMANO_BLOQUE
) -> tuple[pd.DataFrame, int]:
    """Lee un CSV nacional del DENUE y conserva solo una entidad federativa.

    Lee por bloques para no cargar el archivo nacional completo en memoria. Todas las
    columnas se leen como texto (así ``cve_ent`` conserva el cero a la izquierda) y sus
    nombres se pasan a minúsculas, porque el INEGI los ha publicado en ambos formatos.

    Args:
        ruta_csv: Ruta al CSV de datos del DENUE.
        clave_entidad: Clave de la entidad a conservar (ej. ``"09"`` para la CDMX).
        tamano_bloque: Filas por bloque de lectura.

    Returns:
        Tupla con los registros de la entidad y el total de filas leídas del archivo.

    Raises:
        ValueError: Si al archivo le falta alguna de ``COLUMNAS_REQUERIDAS``.
        UnicodeDecodeError: Si el archivo no se puede leer con ninguna codificación.
    """
    for codificacion in CODIFICACIONES:
        try:
            df, n_leidos = _leer_bloques_entidad(
                ruta_csv, clave_entidad, tamano_bloque, codificacion
            )
        except UnicodeDecodeError:
            if codificacion == CODIFICACIONES[-1]:
                logger.error("No se pudo decodificar %s", ruta_csv)
                raise
            logger.info("%s no está en %s; se reintenta", ruta_csv.name, codificacion)
            continue
        logger.info(
            "%s (%s): %d filas leídas, %d de la entidad %s",
            ruta_csv.name,
            codificacion,
            n_leidos,
            len(df),
            clave_entidad,
        )
        return df, n_leidos
    raise RuntimeError("inalcanzable")


def transformar_edicion(
    df: pd.DataFrame, sector: str, limites: dict[str, float]
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Aplica las reglas DQ a los registros de una entidad y calcula cifras control.

    Args:
        df: Registros del DENUE de una entidad, con columnas en minúsculas y como texto.
        sector: Prefijo SCIAN que debe tener ``codigo_act`` (ej. ``"81"``).
        limites: ``lat_min``, ``lat_max``, ``lon_min`` y ``lon_max`` válidos.

    Returns:
        Tupla con los registros que pasan todas las reglas (``latitud`` y ``longitud``
        como ``float``) y las cifras control de cada regla.
    """
    n_entidad = len(df)

    df = df[df["codigo_act"].str.startswith(sector, na=False)].copy()
    n_fuera_sector = n_entidad - len(df)

    df["latitud"] = pd.to_numeric(df["latitud"], errors="coerce")
    df["longitud"] = pd.to_numeric(df["longitud"], errors="coerce")
    dentro = df["latitud"].between(limites["lat_min"], limites["lat_max"]) & df["longitud"].between(
        limites["lon_min"], limites["lon_max"]
    )
    n_coordenadas_invalidas = int((~dentro).sum())
    df = df[dentro]

    duplicado = df["id"].duplicated()
    n_duplicados = int(duplicado.sum())
    df = df[~duplicado].reset_index(drop=True)

    cifras = {
        "registros_entidad": n_entidad,
        "fuera_de_sector": n_fuera_sector,
        "coordenadas_invalidas": n_coordenadas_invalidas,
        "duplicados": n_duplicados,
        "registros_finales": len(df),
    }
    for regla in ("fuera_de_sector", "coordenadas_invalidas", "duplicados"):
        if cifras[regla]:
            logger.warning("Regla DQ %s: %d de %d registros", regla, cifras[regla], n_entidad)
    return df, cifras


def procesar_ediciones(cfg: dict, ediciones: list[str] | None = None) -> pd.DataFrame:
    """Transforma cada edición descargada y guarda el resultado y sus cifras control.

    Args:
        cfg: Configuración del proyecto, como la devuelve ``load_config()``.
        ediciones: Ediciones ``AAAA-MM`` a procesar; por defecto ``cfg["denue"]["ediciones"]``.

    Returns:
        Cifras control, una fila por edición.

    Raises:
        FileNotFoundError: Si una edición no tiene CSV descargados.
    """
    parametros = cfg["denue"]
    ediciones = ediciones or parametros["ediciones"]
    filas_cifras = []

    for edicion in ediciones:
        carpeta = cfg["paths"]["raw"] / SUBCARPETA_DENUE / edicion
        rutas_csv = sorted(carpeta.glob("*.csv"))
        if not rutas_csv:
            logger.error("No hay CSV de la edición %s en %s", edicion, carpeta)
            raise FileNotFoundError(
                f"No hay CSV de la edición {edicion} en {carpeta}; ejecuta antes la descarga"
            )

        lecturas = [leer_csv_entidad(ruta, parametros["clave_entidad_cdmx"]) for ruta in rutas_csv]
        df_entidad = pd.concat([df for df, _ in lecturas], ignore_index=True)
        n_leidos = sum(n for _, n in lecturas)

        df_limpio, cifras = transformar_edicion(
            df_entidad, parametros["sector"], parametros["limites_cdmx"]
        )
        ruta_salida = cfg["paths"]["interim"] / f"denue_cdmx_{edicion}.parquet"
        df_limpio.to_parquet(ruta_salida, index=False)
        logger.info("Edición %s: %d registros finales en %s", edicion, len(df_limpio), ruta_salida)
        filas_cifras.append({"edicion": edicion, "registros_leidos": n_leidos, **cifras})

    df_cifras = pd.DataFrame(filas_cifras)
    ruta_cifras = cfg["paths"]["reports"] / ARCHIVO_CIFRAS_CONTROL
    df_cifras.to_csv(ruta_cifras, index=False)
    logger.info("Cifras control en %s", ruta_cifras)
    return df_cifras


def main(argv: list[str] | None = None) -> None:
    """Punto de entrada de línea de comandos."""
    parser = argparse.ArgumentParser(description="Filtra el DENUE a la CDMX y aplica reglas DQ.")
    parser.add_argument(
        "--ediciones", nargs="+", metavar="AAAA-MM", help="Por defecto: denue.ediciones"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    procesar_ediciones(load_config(), args.ediciones)


if __name__ == "__main__":
    main()
