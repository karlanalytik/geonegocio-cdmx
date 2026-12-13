"""Prepara para la presentación las dos imágenes 3D exportadas desde Kepler.gl.

Las imágenes se hacen a mano en https://kepler.gl/demo con las capas de
``utils.exportar_mapas`` y la configuración de ``reports/mapa/kepler_portada.json`` y
``reports/mapa/kepler_zonas.json`` (Exportar imagen: 16:9, sin leyenda). Este módulo las lleva
a ``docs/presentacion/assets/``:

- ``portada_kepler_h3.jpg``: fondo de la portada de 1920 × 1080, con la ciudad a la derecha y un
  degradado oscuro a la izquierda para que el texto se lea.
- ``mapa_zonas_kepler.jpg``: recorte de la zona urbana del mapa de zonas (página de zonas).

Uso (desde la raíz del repo)::

    uv run python -m geonegocio_cdmx.utils.imagenes_kepler \\
        --portada ~/Downloads/kepler.gl.png --zonas "~/Downloads/kepler.gl (1).png"

Los recortes se expresan como fracciones de la imagen, así que sirven para cualquier resolución
de exportación con la misma vista (la cámara guardada en los JSON).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
from PIL import Image

from geonegocio_cdmx.config import PROJECT_ROOT

logger = logging.getLogger(__name__)

ASSETS = PROJECT_ROOT / "docs" / "presentacion" / "assets"
TAMANO_PORTADA = (1920, 1080)
FONDO = (14, 14, 14)  # color del mapa base Dark Matter
LIMITE_BYTES = 1_000_000  # pre-commit: check-added-large-files
# Centro de la ciudad (con su contorno) en la exportación de la portada, como fracción
CENTRO_CIUDAD = (1290 / 2560, 717 / 1440)
# La ciudad se dibuja al tamaño que tiene en una exportación de 2560 px de ancho reducida al 95 %
ANCHO_REFERENCIA, ESCALA_REFERENCIA = 2560, 0.95
CENTRO_DESTINO = (1420, 470)  # dónde queda el centro de la ciudad en la portada
DEGRADADO_X = (760, 1060, 0.88)  # opacidad máxima hasta x=760, transparente desde x=1060
DEGRADADO_Y = (880, 0.75)  # oscurece la franja inferior (pie de la portada)
RECORTE_ZONAS = (360 / 1280, 120 / 720, 850 / 1280, 530 / 720)  # zona urbana, sin la interfaz


def _validar_16_9(img: Image.Image, nombre: str) -> None:
    """Las dos imágenes se exportan en 16:9; otra proporción indica una exportación distinta."""
    if abs(img.width / img.height - 16 / 9) > 0.01:
        logger.error("%s no es 16:9: %d × %d", nombre, img.width, img.height)
        raise ValueError(f"{nombre} debe exportarse en 16:9 (es {img.width} × {img.height})")


def componer_portada(exportada: Image.Image) -> Image.Image:
    """Fondo de la portada: la ciudad a la derecha y un degradado oscuro bajo el texto.

    Args:
        exportada: Imagen de la portada exportada desde Kepler.gl (16:9, cualquier resolución).

    Returns:
        Imagen RGB de ``TAMANO_PORTADA``.

    Raises:
        ValueError: Si la imagen no es 16:9.
    """
    _validar_16_9(exportada, "La imagen de la portada")
    escala = ESCALA_REFERENCIA * ANCHO_REFERENCIA / exportada.width
    escalada = exportada.convert("RGB").resize(
        (round(exportada.width * escala), round(exportada.height * escala)), Image.LANCZOS
    )
    cx, cy = CENTRO_CIUDAD[0] * escalada.width, CENTRO_CIUDAD[1] * escalada.height
    lienzo = Image.new("RGB", TAMANO_PORTADA, FONDO)
    lienzo.paste(escalada, (round(CENTRO_DESTINO[0] - cx), round(CENTRO_DESTINO[1] - cy)))

    ancho, alto = TAMANO_PORTADA
    x0, x1, maximo_x = DEGRADADO_X
    y0, maximo_y = DEGRADADO_Y
    alfa_x = np.clip((x1 - np.arange(ancho)) / (x1 - x0), 0, 1) * maximo_x
    alfa_y = np.clip((np.arange(alto) - y0) / (alto - y0), 0, 1) * maximo_y
    alfa = np.maximum(alfa_x[None, :], alfa_y[:, None])[..., None]
    pixeles = np.asarray(lienzo, dtype=float) * (1 - alfa) + np.array(FONDO) * alfa
    return Image.fromarray(pixeles.round().astype("uint8"))


def recortar_zonas(exportada: Image.Image) -> Image.Image:
    """Recorte de la zona urbana del mapa de zonas, sin la interfaz de Kepler en las orillas.

    Args:
        exportada: Imagen del mapa de zonas exportada desde Kepler.gl (16:9).

    Returns:
        Imagen RGB recortada.

    Raises:
        ValueError: Si la imagen no es 16:9.
    """
    _validar_16_9(exportada, "La imagen de zonas")
    ancho, alto = exportada.size
    x0, y0, x1, y1 = RECORTE_ZONAS
    caja = (round(x0 * ancho), round(y0 * alto), round(x1 * ancho), round(y1 * alto))
    return exportada.convert("RGB").crop(caja)


def guardar_jpg(img: Image.Image, ruta: Path, calidad: int) -> Path:
    """Guarda en JPG y verifica que no pase el límite de tamaño del repo.

    Raises:
        ValueError: Si el archivo pasa de ``LIMITE_BYTES``.
    """
    img.save(ruta, quality=calidad, optimize=True, progressive=True)
    tamano = ruta.stat().st_size
    if tamano > LIMITE_BYTES:
        logger.error("%s pesa %d bytes (límite %d)", ruta.name, tamano, LIMITE_BYTES)
        raise ValueError(f"{ruta.name} pesa más de {LIMITE_BYTES} bytes; baja la calidad")
    logger.info("%s: %d × %d, %d KB", ruta.name, img.width, img.height, tamano // 1024)
    return ruta


def main() -> None:
    """Punto de entrada de línea de comandos."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--portada", type=Path, help="PNG de la portada exportado de Kepler.gl")
    parser.add_argument("--zonas", type=Path, help="PNG del mapa de zonas exportado de Kepler.gl")
    args = parser.parse_args()
    if not args.portada and not args.zonas:
        parser.error("indica --portada, --zonas o ambas")
    for ruta in (args.portada, args.zonas):
        if ruta and not ruta.expanduser().exists():
            logger.error("No existe %s", ruta)
            raise FileNotFoundError(ruta)
    if args.portada:
        portada = componer_portada(Image.open(args.portada.expanduser()))
        guardar_jpg(portada, ASSETS / "portada_kepler_h3.jpg", calidad=86)
    if args.zonas:
        zonas = recortar_zonas(Image.open(args.zonas.expanduser()))
        guardar_jpg(zonas, ASSETS / "mapa_zonas_kepler.jpg", calidad=92)


if __name__ == "__main__":
    main()
