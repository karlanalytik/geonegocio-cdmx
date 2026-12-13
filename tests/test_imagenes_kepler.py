"""Pruebas de la preparación de las imágenes de Kepler.gl con imágenes sintéticas."""

import pytest
from PIL import Image

from geonegocio_cdmx.utils import imagenes_kepler as ik


def test_componer_portada_da_1920x1080_y_oscurece_el_lado_del_texto():
    exportada = Image.new("RGB", (1280, 720), (200, 200, 200))

    portada = ik.componer_portada(exportada)

    assert portada.size == ik.TAMANO_PORTADA
    izquierda, derecha = portada.getpixel((300, 400)), portada.getpixel((1500, 400))
    assert sum(izquierda) < sum(derecha)  # el degradado oscurece la columna del texto


def test_recortar_zonas_usa_fracciones_de_la_imagen():
    chica = ik.recortar_zonas(Image.new("RGB", (1280, 720)))
    grande = ik.recortar_zonas(Image.new("RGB", (2560, 1440)))

    assert chica.size == (490, 520)
    assert grande.size == (980, 1040)


def test_rechaza_imagenes_que_no_son_16_9():
    with pytest.raises(ValueError, match="16:9"):
        ik.recortar_zonas(Image.new("RGB", (1000, 1000)))


def test_guardar_jpg_respeta_el_limite_del_repo(tmp_path):
    ruta = ik.guardar_jpg(Image.new("RGB", (100, 100)), tmp_path / "x.jpg", calidad=80)

    assert ruta.stat().st_size < ik.LIMITE_BYTES
