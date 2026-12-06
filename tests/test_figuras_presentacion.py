"""Pruebas de las figuras de la presentación con tablas sintéticas (sin datos reales)."""

import pandas as pd
import pytest

from geonegocio_cdmx.utils import figuras_presentacion as fp


def _cfg(tmp_path):
    tablas = tmp_path / "reports" / "tablas" / "eda"
    tablas.mkdir(parents=True)
    pd.DataFrame(
        {
            "indicador": [
                "Ceros observados en la muestra",
                "Ceros esperados: Poisson con población",
                "Ceros esperados: binomial negativa con población",
                "Ceros esperados: binomial negativa con población, área y perfil",
            ],
            "valor": [231, 39, 138, 142],
        }
    ).to_csv(tablas / "04_ceros_y_dispersion.csv", index=False)
    pd.DataFrame(
        {
            "habitantes_en_la_ageb": ["0", "1 a 99", "100 a 999", "1,000 a 4,999"],
            "salones_por_10mil_hab": [None, 245.8, 41.3, 27.6],
        }
    ).to_csv(tablas / "04_poblacion_por_tamano.csv", index=False)
    return {"paths": {"reports": tmp_path / "reports"}}


def test_figuras_desde_tablas_se_escriben_y_pesan_menos_del_limite(tmp_path):
    cfg = _cfg(tmp_path)
    fp.aplicar_estilo()

    rutas = [fp.figura_ceros(cfg, tmp_path), fp.figura_tasa_tamano(cfg, tmp_path)]

    for ruta in rutas:
        assert ruta.exists() and ruta.stat().st_size / 1024 < fp.LIMITE_KB


def test_guardar_falla_si_la_figura_pasa_el_limite(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    monkeypatch.setattr(fp, "LIMITE_KB", 0)

    with pytest.raises(ValueError, match="límite"):
        fp.figura_ceros(cfg, tmp_path)


def test_tabla_faltante_dice_que_la_genera(tmp_path):
    cfg = {"paths": {"reports": tmp_path / "reports"}}

    with pytest.raises(FileNotFoundError, match="EDA o el ETL"):
        fp.figura_ceros(cfg, tmp_path)
