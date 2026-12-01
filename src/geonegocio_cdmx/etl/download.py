"""Descarga de la DENUE (INEGI) al directorio ``data/raw`` del repo.

Baja los archivos CSV del sector SCIAN 81 (Otros servicios, que incluye salones de
belleza y peluquerías) de las ediciones indicadas, los descomprime y registra un
manifiesto con la URL, la fecha de descarga y el hash de cada archivo.

Uso (desde la raíz del repo)::

    uv run python -m geonegocio_cdmx.etl.download                    # ediciones de config
    uv run python -m geonegocio_cdmx.etl.download --ediciones 2026-05
    uv run python -m geonegocio_cdmx.etl.download --dry-run          # solo muestra URLs

Los archivos del INEGI son nacionales (clave de entidad ``00``); el filtro a CDMX
(``cve_ent == "09"``) y a la clase SCIAN corresponde al paso de ETL, no a este.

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

# Sector, partes, ediciones y edición vigente se configuran en la sección ``denue`` de
# config.yaml (comentarios ahí).
_DENUE = load_config()["denue"]
SECTOR = _DENUE["sector"]
PARTES = tuple(_DENUE["partes"])
EDICIONES_DEFAULT = tuple(_DENUE["ediciones"])

# La edición vigente vive en la raíz de /denue/ (sin carpeta ni sufijo de fecha). Cuando el
# INEGI publique la siguiente, esa URL pasará a apuntar a la nueva edición: por eso se
# descarga cuanto antes y se guarda la fecha de descarga en el manifiesto.
EDICION_VIGENTE = _DENUE["edicion_vigente"]

CHUNK = 1024 * 1024
RETRIES = 3
MANIFEST = "manifest.json"


def build_url(edicion: str, parte: int, formato: str = "csv") -> str:
    """URL del zip de una edición ('AAAA-MM') y parte del sector 81."""
    anio, mes = edicion.split("-")
    nombre = f"denue_00_{SECTOR}_{parte}"
    if edicion == EDICION_VIGENTE:
        return f"{BASE_URL}/{nombre}_{formato}.zip"
    return f"{BASE_URL}/{anio}_{mes}/{nombre}_{mes}{anio[2:]}_{formato}.zip"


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
    """Descarga y extrae las ediciones pedidas en ``destino/<edicion>/``."""
    destino.mkdir(parents=True, exist_ok=True)
    manifest_path = destino / MANIFEST
    manifest = _load_manifest(manifest_path)

    for edicion in ediciones:
        out_dir = destino / edicion
        out_dir.mkdir(parents=True, exist_ok=True)
        for parte in PARTES:
            ya_hay = [e for e in manifest if e["edicion"] == edicion and e["parte"] == parte]
            if ya_hay and not force:
                LOGGER.info("Edición %s parte %d ya descargada; se omite", edicion, parte)
                continue
            url = build_url(edicion, parte)
            zip_path = out_dir / Path(url).name
            LOGGER.info("Descargando %s", url)
            sha = _download(url, zip_path)
            archivos = _extract_csv(zip_path, out_dir)
            if not keep_zip:
                zip_path.unlink()
            manifest = [
                e for e in manifest if not (e["edicion"] == edicion and e["parte"] == parte)
            ]
            manifest.append(
                {
                    "edicion": edicion,
                    "parte": parte,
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
    parser = argparse.ArgumentParser(description="Descarga la DENUE (sector 81) del INEGI.")
    parser.add_argument(
        "--ediciones", nargs="+", default=list(EDICIONES_DEFAULT), metavar="AAAA-MM"
    )
    parser.add_argument(
        "--destino", type=Path, help="Por defecto: <paths.raw>/denue de config.yaml"
    )
    parser.add_argument("--force", action="store_true", help="Vuelve a descargar lo ya registrado")
    parser.add_argument("--keep-zip", action="store_true", help="Conserva los .zip originales")
    parser.add_argument("--dry-run", action="store_true", help="Solo imprime las URLs")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.dry_run:
        for edicion in args.ediciones:
            for parte in PARTES:
                print(build_url(edicion, parte))
        return

    destino = args.destino
    if destino is None:
        destino = load_config()["paths"]["raw"] / "denue"
    download_denue(destino, tuple(args.ediciones), force=args.force, keep_zip=args.keep_zip)
    LOGGER.info("Listo. Fuente: INEGI, DENUE. Manifiesto en %s", destino / MANIFEST)


if __name__ == "__main__":
    main()
