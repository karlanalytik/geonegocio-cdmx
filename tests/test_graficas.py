"""Pruebas del guardado de figuras y tablas en reports/."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from geonegocio_cdmx.utils import graficas


def test_guardar_figura_y_tabla_en_subcarpeta(tmp_path):
    cfg = {"paths": {"reports": tmp_path}}
    graficas.aplicar_estilo()
    fig, ax = plt.subplots()
    ax.plot([1, 2], [1000, 2000])
    graficas.formato_miles(ax)

    ruta_fig = graficas.guardar_figura(fig, "prueba", "eda", cfg)
    ruta_tab = graficas.guardar_tabla(pd.DataFrame({"a": [1]}), "prueba", "eda", cfg)

    assert ruta_fig == tmp_path / "figures" / "eda" / "prueba.png" and ruta_fig.exists()
    assert ruta_tab == tmp_path / "tablas" / "eda" / "prueba.csv"
    assert ruta_tab.read_text().splitlines() == ["a", "1"]
