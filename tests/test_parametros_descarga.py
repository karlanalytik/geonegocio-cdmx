"""La descarga toma las ediciones y la edición vigente de config.yaml."""

import importlib

import pytest

from geonegocio_cdmx import config
from geonegocio_cdmx.etl import download as dl


@pytest.fixture
def descarga_con_config(monkeypatch):
    """Recarga el módulo de descarga con una sección ``denue`` modificada."""
    load_config_original = config.load_config

    def recargar(**cambios):
        def load_config_modificado():
            cfg = load_config_original()
            cfg["denue"].update(cambios)
            return cfg

        monkeypatch.setattr(config, "load_config", load_config_modificado)
        return importlib.reload(dl)

    yield recargar
    monkeypatch.undo()
    importlib.reload(dl)


def test_url_usa_edicion_vigente_de_config(descarga_con_config):
    modulo = descarga_con_config(edicion_vigente="2027-05")

    base = "https://www.inegi.org.mx/contenidos/masiva/denue"
    assert modulo.build_url_cdmx("2027-05") == f"{base}/denue_09_csv.zip"
    assert modulo.build_url_cdmx("2026-11") == f"{base}/2026_11/denue_09_1126_csv.zip"


def test_dry_run_lista_ediciones_de_config(descarga_con_config, capsys):
    modulo = descarga_con_config(ediciones=["2025-05", "2026-05"])

    modulo.main(["--dry-run"])

    base = "https://www.inegi.org.mx/contenidos/masiva/denue"
    assert capsys.readouterr().out.split() == [
        f"{base}/2025_05/denue_09_0525_csv.zip",
        f"{base}/2026_05/denue_09_0526_csv.zip",
    ]
