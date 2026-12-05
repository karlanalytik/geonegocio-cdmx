"""Descarga de la DENUE (INEGI) al directorio ``data/raw`` del repo.

Baja **toda la DENUE de la CDMX** (todos los sectores, un archivo por edición, publicado por
el INEGI desde 2016-01) a ``<paths.raw>/denue_cdmx/<edicion>/``, la descomprime y registra un
manifiesto con la URL, la fecha de descarga y el hash de cada archivo.

Uso (desde la raíz del repo)::

    uv run python -m geonegocio_cdmx.etl.download                         # denue.ediciones
    uv run python -m geonegocio_cdmx.etl.download --ediciones 2022-05 2022-11
    uv run python -m geonegocio_cdmx.etl.download --dry-run               # solo muestra URLs

La homologación, las reglas DQ y el filtro a la clase SCIAN corresponden al ETL
(``geonegocio_cdmx.etl.denue``), no a este módulo.

Fuente: INEGI, Directorio Estadístico Nacional de Unidades Económicas (DENUE).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from geonegocio_cdmx.config import load_config

LOGGER = logging.getLogger(__name__)

BASE_URL = "https://www.inegi.org.mx/contenidos/masiva/denue"

# Ediciones y edición vigente se configuran en la sección ``denue`` de config.yaml.
_DENUE = load_config()["denue"]
EDICIONES_DEFAULT = tuple(_DENUE["ediciones"])

# La edición vigente vive en la raíz de /denue/ (sin carpeta ni sufijo de fecha). Cuando el
# INEGI publique la siguiente, esa URL pasará a apuntar a la nueva edición: por eso se
# descarga cuanto antes y se guarda la fecha de descarga en el manifiesto.
EDICION_VIGENTE = _DENUE["edicion_vigente"]

CHUNK = 1024 * 1024
RETRIES = 3
MANIFEST = "manifest.json"


PRIMERA_EDICION_CDMX = "2016-01"  # el patrón de URL se verificó desde esta edición


def build_url_cdmx(edicion: str, formato: str = "csv") -> str:
    """URL del zip con toda la DENUE de CDMX (entidad 09) de una edición ('AAAA-MM')."""
    if edicion < PRIMERA_EDICION_CDMX:
        raise ValueError(f"Patrón de URL verificado solo desde {PRIMERA_EDICION_CDMX}: {edicion}")
    anio, mes = edicion.split("-")
    if edicion == EDICION_VIGENTE:
        return f"{BASE_URL}/denue_09_{formato}.zip"
    return f"{BASE_URL}/{anio}_{mes}/denue_09_{mes}{anio[2:]}_{formato}.zip"


def _download(url: str, dest: Path) -> str:
    """Descarga ``url`` a ``dest`` en streaming y devuelve el sha256 del archivo."""
    req = Request(url, headers={"User-Agent": "geonegocio-cdmx/0.1 (proyecto academico ITAM)"})
    for intento in range(1, RETRIES + 1):
        tmp = dest.with_suffix(dest.suffix + ".part")
        digest = hashlib.sha256()
        try:
            with urlopen(req, timeout=60) as resp, tmp.open("wb") as fh:
                while chunk := resp.read(CHUNK):
                    fh.write(chunk)
                    digest.update(chunk)
            if not zipfile.is_zipfile(tmp):
                raise ValueError(f"La respuesta de {url} no es un zip válido")
            tmp.replace(dest)
            return digest.hexdigest()
        except (URLError, OSError, ValueError) as exc:
            tmp.unlink(missing_ok=True)
            LOGGER.warning("Intento %d/%d falló para %s: %s", intento, RETRIES, url, exc)
            if intento == RETRIES:
                raise
            time.sleep(2**intento)
    raise RuntimeError("inalcanzable")


def _extract_csv(zip_path: Path, out_dir: Path) -> list[dict]:
    """Extrae solo los CSV de datos (sin diccionarios ni metadatos) y los lista."""
    extraidos = []
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            ruta = Path(info.filename)
            if (
                info.is_dir()
                or ruta.suffix.lower() != ".csv"
                or "conjunto_de_datos" not in ruta.parts
            ):
                continue
            destino = out_dir / ruta.name  # solo el nombre: evita rutas fuera de out_dir
            with zf.open(info) as src, destino.open("wb") as dst:
                while chunk := src.read(CHUNK):
                    dst.write(chunk)
            extraidos.append({"archivo": destino.name, "bytes": destino.stat().st_size})
    if not extraidos:
        raise ValueError(f"{zip_path.name} no contiene CSV en 'conjunto_de_datos'")
    return extraidos


def _load_manifest(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def download_denue(
    destino: Path,
    ediciones: tuple[str, ...] = EDICIONES_DEFAULT,
    force: bool = False,
    keep_zip: bool = False,
) -> list[dict]:
    """Descarga y extrae las ediciones pedidas en ``destino/<edicion>/``.

    Args:
        destino: Carpeta de salida (``<paths.raw>/denue_cdmx``).
        ediciones: Ediciones ``AAAA-MM`` a descargar.
        force: Si es ``True``, vuelve a descargar las ediciones ya registradas.
        keep_zip: Si es ``True``, conserva los zip originales.

    Returns:
        El manifiesto actualizado: una entrada por edición con URL, fecha y sha256.
    """
    destino.mkdir(parents=True, exist_ok=True)
    manifest_path = destino / MANIFEST
    manifest = _load_manifest(manifest_path)

    for edicion in ediciones:
        out_dir = destino / edicion
        out_dir.mkdir(parents=True, exist_ok=True)
        if any(e["edicion"] == edicion for e in manifest) and not force:
            LOGGER.info("Edición %s ya descargada; se omite", edicion)
            continue
        url = build_url_cdmx(edicion)
        zip_path = out_dir / Path(url).name
        LOGGER.info("Descargando %s", url)
        sha = _download(url, zip_path)
        archivos = _extract_csv(zip_path, out_dir)
        if not keep_zip:
            zip_path.unlink()
        manifest = [e for e in manifest if e["edicion"] != edicion]
        manifest.append(
            {
                "edicion": edicion,
                "url": url,
                "descargado_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                "zip_sha256": sha,
                "archivos": archivos,
                "fuente": "INEGI, DENUE",
            }
        )
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return manifest


def main(argv: list[str] | None = None) -> None:
    """Descarga las ediciones de la línea de comandos o las de ``denue.ediciones``."""
    parser = argparse.ArgumentParser(description="Descarga la DENUE de la CDMX del INEGI.")
    parser.add_argument(
        "--ediciones", nargs="+", metavar="AAAA-MM", help="Por defecto: denue.ediciones"
    )
    parser.add_argument("--destino", type=Path, help="Por defecto: <paths.raw>/denue_cdmx")
    parser.add_argument("--force", action="store_true", help="Vuelve a descargar lo ya registrado")
    parser.add_argument("--keep-zip", action="store_true", help="Conserva los .zip originales")
    parser.add_argument("--dry-run", action="store_true", help="Solo imprime las URLs")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    ediciones = tuple(args.ediciones or EDICIONES_DEFAULT)
    if args.dry_run:
        for edicion in ediciones:
            print(build_url_cdmx(edicion))
        return

    destino = args.destino or load_config()["paths"]["raw"] / "denue_cdmx"
    download_denue(destino, ediciones, force=args.force, keep_zip=args.keep_zip)
    LOGGER.info("Listo. Fuente: INEGI, DENUE. Manifiesto en %s", destino / MANIFEST)


if __name__ == "__main__":
    main()
