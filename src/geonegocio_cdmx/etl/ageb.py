"""ETL del Marco Geoestadístico (INEGI): polígonos de las AGEB urbanas de la CDMX.

Descarga el marco de la entidad 09 (versión ``marco.version`` de config.yaml), extrae solo la
capa de AGEB urbanas (``marco.capa``, ``09a``) y la del límite estatal (``marco.capa_entidad``,
``09ent``) a ``<paths.raw>/marco/<version>/`` con el mismo manifiesto que la DENUE y el Censo
(URL, fecha, sha256) y escribe:

- ``<paths.processed>/marco_ageb_<version>.parquet``: GeoParquet en WGS84 (``EPSG:4326``) con
  ``agebkey`` (la clave de 13 caracteres de ``etl.denue`` y ``etl.censo``), ``area_km2`` y la
  geometría.
- ``<paths.processed>/marco_entidad_<version>.parquet``: el polígono de la CDMX en
  ``EPSG:4326``, para medir la distancia de cada AGEB al límite estatal.
- ``<paths.reports>/tablas/cifras_control_marco_ageb.csv``: área total y el cruce con el Censo
  y con la edición de referencia de la DENUE, incluida la verificación de que el punto de cada
  establecimiento cae dentro de la AGEB que indica su clave.

Uso (desde la raíz del repo; requiere haber corrido ``etl.denue`` y ``etl.censo``)::

    uv run python -m geonegocio_cdmx.etl.ageb            # descarga (si falta), procesa y cruza
    uv run python -m geonegocio_cdmx.etl.ageb --force    # vuelve a descargar

Decisiones (ver el commit que introduce este módulo):

- Versión 2020: es la del Censo 2020 y cruza con 2,431 de sus 2,433 AGEBs; la versión 2024
  tiene 2,430 y no recupera ninguna AGEB de la DENUE que falte.
- Solo AGEB urbanas: las AGEBs de la DENUE sin polígono urbano son localidades rurales (capa
  ``09ar``), para las que el Censo urbano no tiene datos; se cuentan en las cifras control.
- El INEGI publica en Lambert conforme (ITRF2008); se guarda en ``EPSG:4326`` y el área se
  calcula en UTM 14N (``EPSG:32614``).

Fuente: INEGI, Marco Geoestadístico. Censo de Población y Vivienda 2020.
"""

from __future__ import annotations

import argparse
import json
import logging
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import geopandas as gpd
import pandas as pd

from geonegocio_cdmx.config import load_config
from geonegocio_cdmx.etl.denue import LONGITUD_AGEBKEY, SCIAN_SALONES, cargar_edicion
from geonegocio_cdmx.etl.download import CHUNK, MANIFEST, _download, _load_manifest

logger = logging.getLogger(__name__)

SUBCARPETA_RAW = "marco"
CRS_GUARDADO = "EPSG:4326"  # WGS84: así se guardan las geometrías (CLAUDE.md)
CRS_METRICO = "EPSG:32614"  # UTM 14N: para áreas y distancias
EXTENSIONES_CAPA = (".shp", ".shx", ".dbf", ".prj", ".cpg")
EXTENSIONES_REQUERIDAS = (".shp", ".shx", ".dbf", ".prj")
ARCHIVO_CIFRAS = "cifras_control_marco_ageb.csv"


def _extraer_capa(zip_path: Path, out_dir: Path, capa: str) -> list[dict]:
    """Extrae de ``conjunto_de_datos/`` solo los archivos de la capa (``09a.shp``, ...)."""
    extraidos = []
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            ruta = Path(info.filename)
            if (
                info.is_dir()
                or "conjunto_de_datos" not in ruta.parts
                or ruta.stem != capa
                or ruta.suffix.lower() not in EXTENSIONES_CAPA
            ):
                continue
            destino = out_dir / ruta.name  # solo el nombre: evita rutas fuera de out_dir
            with zf.open(info) as src, destino.open("wb") as dst:
                while chunk := src.read(CHUNK):
                    dst.write(chunk)
            extraidos.append({"archivo": destino.name, "bytes": destino.stat().st_size})
    faltantes = [e for e in EXTENSIONES_REQUERIDAS if not (out_dir / f"{capa}{e}").exists()]
    if faltantes:
        raise ValueError(f"{zip_path.name} no trae la capa {capa} completa: faltan {faltantes}")
    return extraidos


def descargar_marco(
    destino: Path,
    url: str,
    version: str,
    capas: list[str],
    force: bool = False,
    keep_zip: bool = False,
) -> list[dict]:
    """Descarga el marco de la entidad y extrae las capas pedidas en ``destino/<version>/``.

    Args:
        destino: Carpeta de salida (``<paths.raw>/marco``).
        url: URL del zip del INEGI (``marco.url`` en config.yaml).
        version: Versión del marco; nombra la subcarpeta y la entrada del manifiesto.
        capas: Capas a extraer (``"09a"``: AGEB urbanas; ``"09ent"``: límite estatal).
        force: Si es ``True``, vuelve a descargar aunque ya esté registrado.
        keep_zip: Si es ``True``, conserva el zip original.

    Returns:
        El manifiesto actualizado.
    """
    out_dir = destino / version
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = destino / MANIFEST
    manifest = _load_manifest(manifest_path)
    if any(e["edicion"] == version for e in manifest) and not force:
        logger.info("Marco %s ya descargado; se omite", version)
        return manifest

    zip_path = out_dir / Path(url).name
    logger.info("Descargando %s", url)
    sha = _download(url, zip_path)
    archivos = [a for capa in capas for a in _extraer_capa(zip_path, out_dir, capa)]
    if not keep_zip:
        zip_path.unlink()
    manifest = [e for e in manifest if e["edicion"] != version]
    manifest.append(
        {
            "edicion": version,
            "url": url,
            "descargado_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "zip_sha256": sha,
            "archivos": archivos,
            "fuente": f"INEGI, Marco Geoestadístico {version}",
        }
    )
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def leer_marco(ruta_shp: Path) -> gpd.GeoDataFrame:
    """Lee la capa de AGEB urbanas, la reproyecta a WGS84 y calcula el área.

    Args:
        ruta_shp: Ruta a ``09a.shp``.

    Returns:
        ``agebkey``, ``area_km2`` (calculada en ``CRS_METRICO``) y la geometría en
        ``CRS_GUARDADO``.
    """
    gdf = gpd.read_file(ruta_shp)
    gdf = gdf.rename(columns={"CVEGEO": "agebkey"})[["agebkey", "geometry"]]
    if gdf.crs is None:
        return gdf  # validar() lo rechaza: no se puede reproyectar sin CRS
    gdf["area_km2"] = gdf.to_crs(CRS_METRICO).area / 1e6
    return gdf.to_crs(CRS_GUARDADO)[["agebkey", "area_km2", "geometry"]]


def leer_limite_estatal(entidad: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Valida la capa del límite estatal y la reproyecta a WGS84.

    Args:
        entidad: Capa ``09ent`` del marco, tal como la lee ``geopandas.read_file``.

    Returns:
        ``cve_ent`` y el polígono de la entidad en ``CRS_GUARDADO``.

    Raises:
        ValueError: Si la capa no tiene CRS, no trae un solo polígono o es inválido.
    """
    if entidad.crs is None:
        raise ValueError("La capa del límite estatal no declara su CRS")
    if len(entidad) != 1:
        raise ValueError(f"La capa del límite estatal debe traer un solo polígono: {len(entidad)}")
    if not entidad.is_valid.all():
        raise ValueError("El polígono del límite estatal no es válido")
    limite = entidad.rename(columns={"CVE_ENT": "cve_ent"})[["cve_ent", "geometry"]]
    return limite.to_crs(CRS_GUARDADO).reset_index(drop=True)


def validar(gdf: gpd.GeoDataFrame, clave_entidad: str) -> None:
    """Reglas DQ estructurales: si alguna falla, la capa está mal y no se sigue.

    Args:
        gdf: Salida de ``leer_marco``.
        clave_entidad: Clave de entidad esperada (``"09"``).

    Raises:
        ValueError: Si no hay AGEBs, la capa no tiene CRS, alguna AGEB es de otra entidad, hay
            ``agebkey`` duplicadas o incompletas, o geometrías inválidas o vacías.
    """
    if gdf.empty:
        logger.error("El marco no tiene AGEBs")
        raise ValueError("El marco no pasa las reglas DQ: sin AGEBs")
    if gdf.crs is None:
        logger.error("El marco no declara su CRS")
        raise ValueError("El marco no pasa las reglas DQ: la capa no declara su CRS")
    fallas = {
        "registros de otra entidad": gdf["agebkey"].str[:2].ne(clave_entidad).sum(),
        "agebkey duplicadas": gdf["agebkey"].duplicated().sum(),
        "agebkey incompletas": gdf["agebkey"].str.len().ne(LONGITUD_AGEBKEY).fillna(True).sum(),
        "geometrías inválidas o vacías": (~gdf.is_valid | gdf.is_empty).sum(),
    }
    fallas = {regla: int(n) for regla, n in fallas.items() if n}
    if fallas:
        logger.error("El marco no pasa las reglas DQ: %s", fallas)
        raise ValueError(f"El marco no pasa las reglas DQ: {fallas}")


def _pct(parte: int, total: int) -> float:
    return round(100 * parte / total, 2) if total else 0.0


def cruzar(
    gdf: gpd.GeoDataFrame, censo: pd.DataFrame, df_denue: pd.DataFrame
) -> dict[str, int | float]:
    """Cifras control del cruce del marco con el Censo y la DENUE.

    - Por clave: AGEBs del Censo sin polígono (y su población), AGEBs del marco sin Censo, y
      establecimientos y salones de la DENUE cuya AGEB no tiene polígono urbano (rurales).
    - Punto en polígono: entre los establecimientos con polígono y coordenadas, cuántos caen
      dentro de su AGEB, en otra AGEB urbana o fuera de todas.

    Args:
        gdf: Salida de ``leer_marco`` (en ``CRS_GUARDADO``).
        censo: ``agebkey`` y ``pobtot`` (salida de ``etl.censo``).
        df_denue: Una edición de la DENUE con ``agebkey``, ``codigo_act``, ``latitud`` y
            ``longitud``.

    Returns:
        Una fila de cifras control.
    """
    claves = set(gdf["agebkey"])
    censo_sin = censo[~censo["agebkey"].isin(claves)]
    con_poligono = df_denue["agebkey"].isin(claves)
    sin_poligono = df_denue[~con_poligono]

    urbanos = df_denue[con_poligono].dropna(subset=["latitud", "longitud"])
    puntos = gpd.GeoDataFrame(
        {"agebkey": urbanos["agebkey"].to_numpy()},
        geometry=gpd.points_from_xy(urbanos["longitud"], urbanos["latitud"]),
        crs=CRS_GUARDADO,
    )
    unidos = gpd.sjoin(puntos, gdf[["agebkey", "geometry"]], how="left", predicate="within")
    unidos = unidos[~unidos.index.duplicated()]  # un punto en el borde de dos AGEBs
    en_su_ageb = int(unidos["agebkey_left"].eq(unidos["agebkey_right"]).sum())
    fuera = int(unidos["agebkey_right"].isna().sum())

    return {
        "agebs_marco": len(claves),
        "agebs_censo": censo["agebkey"].nunique(),
        "agebs_censo_sin_poligono": len(censo_sin),
        "pobtot_sin_poligono": int(censo_sin["pobtot"].sum()),
        "agebs_marco_sin_censo": len(claves - set(censo["agebkey"])),
        "establecimientos": len(df_denue),
        "establecimientos_sin_poligono": len(sin_poligono),
        "salones_sin_poligono": int(sin_poligono["codigo_act"].eq(SCIAN_SALONES).sum()),
        "establecimientos_con_coordenadas": len(unidos),
        "punto_en_su_ageb": en_su_ageb,
        "punto_en_otra_ageb": len(unidos) - en_su_ageb - fuera,
        "punto_fuera_de_agebs_urbanas": fuera,
        "punto_en_su_ageb_pct": _pct(en_su_ageb, len(unidos)),
    }


def procesar_marco(cfg: dict) -> dict[str, int | float]:
    """Lee la capa descargada, aplica las reglas DQ, escribe el GeoParquet y las cifras control.

    Args:
        cfg: Configuración del proyecto, como la devuelve ``load_config()``.

    Returns:
        Las cifras control (área total y cruce con el Censo y la DENUE).

    Raises:
        FileNotFoundError: Si falta una capa, el parquet del Censo o la edición de la DENUE.
        ValueError: Si la capa no pasa las reglas DQ.
    """
    version, capa = cfg["marco"]["version"], cfg["marco"]["capa"]
    ruta_shp = cfg["paths"]["raw"] / SUBCARPETA_RAW / version / f"{capa}.shp"
    if not ruta_shp.exists():
        logger.error("No existe la capa %s", ruta_shp)
        raise FileNotFoundError(f"No existe la capa {ruta_shp}; corre etl.ageb")
    gdf = leer_marco(ruta_shp)
    validar(gdf, cfg["denue"]["clave_entidad_cdmx"])

    ruta_entidad = ruta_shp.with_name(f"{cfg['marco']['capa_entidad']}.shp")
    if not ruta_entidad.exists():
        logger.error("No existe la capa del límite estatal %s", ruta_entidad)
        raise FileNotFoundError(
            f"No existe {ruta_entidad}; corre etl.ageb --force para extraer el límite estatal"
        )
    limite = leer_limite_estatal(gpd.read_file(ruta_entidad))
    ruta_limite = cfg["paths"]["processed"] / f"marco_entidad_{version}.parquet"
    ruta_limite.parent.mkdir(parents=True, exist_ok=True)
    limite.to_parquet(ruta_limite, index=False)
    logger.info("Límite estatal en %s", ruta_limite)

    ruta_salida = cfg["paths"]["processed"] / f"marco_ageb_{version}.parquet"
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_parquet(ruta_salida, index=False)
    logger.info("Marco %s: %d AGEBs en %s", version, len(gdf), ruta_salida)

    ruta_censo = cfg["paths"]["processed"] / f"censo_ageb_{cfg['censo']['anio']}.parquet"
    if not ruta_censo.exists():
        logger.error("No existe %s", ruta_censo)
        raise FileNotFoundError(f"No existe {ruta_censo}; corre antes etl.censo")
    censo = pd.read_parquet(ruta_censo, columns=["agebkey", "pobtot"])
    edicion = cfg["denue"]["edicion_referencia"]
    df_denue = cargar_edicion(
        edicion, columnas=["agebkey", "codigo_act", "latitud", "longitud"], cfg=cfg
    )

    cifras = {"area_km2": round(float(gdf["area_km2"].sum()), 2), **cruzar(gdf, censo, df_denue)}
    if cifras["punto_en_otra_ageb"] or cifras["punto_fuera_de_agebs_urbanas"]:
        logger.warning(
            "DENUE %s: %d establecimientos en otra AGEB y %d fuera de las AGEBs urbanas",
            edicion,
            cifras["punto_en_otra_ageb"],
            cifras["punto_fuera_de_agebs_urbanas"],
        )
    ruta = cfg["paths"]["reports"] / "tablas" / ARCHIVO_CIFRAS
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fila = {"version_marco": version, "edicion_denue": edicion, **cifras}
    pd.DataFrame([fila]).to_csv(ruta, index=False)
    logger.info("Cifras control del marco en %s: %s", ruta, cifras)
    return cifras


def main(argv: list[str] | None = None) -> None:
    """Descarga el marco (si falta), construye las AGEBs urbanas y las cruza con las fuentes."""
    parser = argparse.ArgumentParser(description="ETL del marco geoestadístico (AGEB urbanas).")
    parser.add_argument("--force", action="store_true", help="Vuelve a descargar el marco")
    parser.add_argument("--keep-zip", action="store_true", help="Conserva el .zip original")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg = load_config()
    marco = cfg["marco"]
    descargar_marco(
        cfg["paths"]["raw"] / SUBCARPETA_RAW,
        marco["url"],
        marco["version"],
        [marco["capa"], marco["capa_entidad"]],
        force=args.force,
        keep_zip=args.keep_zip,
    )
    procesar_marco(cfg)


if __name__ == "__main__":
    main()
