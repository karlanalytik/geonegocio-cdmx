"""La descarga toma sector, partes, ediciones y edición vigente de config.yaml."""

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


def test_url_usa_sector_y_edicion_vigente_de_config(descarga_con_config):
    modulo = descarga_con_config(sector="46", edicion_vigente="2027-05")

    assert modulo.build_url("2027-05", 1) == (
        "https://www.inegi.org.mx/contenidos/masiva/denue/denue_00_46_1_csv.zip"
    )
    assert modulo.build_url("2026-11", 1) == (
        "https://www.inegi.org.mx/contenidos/masiva/denue/2026_11/denue_00_46_1_1126_csv.zip"
    )


def test_dry_run_lista_ediciones_y_partes_de_config(descarga_con_config, capsys):
    modulo = descarga_con_config(ediciones=["2025-05", "2026-05"], partes=[1, 2, 3])

    modulo.main(["--dry-run"])

    base = "https://www.inegi.org.mx/contenidos/masiva/denue"
    assert capsys.readouterr().out.split() == [
        f"{base}/2025_05/denue_00_81_1_0525_csv.zip",
        f"{base}/2025_05/denue_00_81_2_0525_csv.zip",
        f"{base}/2025_05/denue_00_81_3_0525_csv.zip",
        f"{base}/2026_05/denue_00_81_1_0526_csv.zip",
        f"{base}/2026_05/denue_00_81_2_0526_csv.zip",
        f"{base}/2026_05/denue_00_81_3_0526_csv.zip",
    ]
