import matplotlib
import pandas as pd

matplotlib.use("Agg")

from geonegocio_cdmx.evaluation import figuras
from geonegocio_cdmx.evaluation.brecha import construir
from geonegocio_cdmx.evaluation.interpretacion import (
    efectos_nb,
    importancia_permutacion,
)
from geonegocio_cdmx.evaluation.robustez_brecha import concentracion, por_cuartil
from geonegocio_cdmx.features.build import build_features
from geonegocio_cdmx.training.baseline import cv_por_alcaldia, resumen


def test_todas_las_figuras_se_dibujan_con_las_tablas_del_pipeline(universo_sintetico, tmp_path):
    df = build_features(universo_sintetico(n=1200, seed=7))
    oof, por_fold = cv_por_alcaldia(df)
    base = df[["ageb_key", "mun", "n_salones", "pobtot"]].join(oof.add_prefix("esperado_"))
    ranking, cob = construir(base)
    cuart, _ = por_cuartil(ranking, df)
    figs = {
        "modelos": figuras.fig_modelos(resumen(df, oof), por_fold),
        "esperado_observado": figuras.fig_esperado_observado(ranking),
        "cobertura": figuras.fig_cobertura(cob),
        "importancia": figuras.fig_importancia(
            importancia_permutacion(df, repeticiones=1), efectos_nb(df)
        ),
        "concentracion": figuras.fig_concentracion(concentracion(base)),
        "cuartiles": figuras.fig_cuartiles(cuart),
    }
    for nombre, fig in figs.items():
        ruta = tmp_path / f"{nombre}.png"
        fig.savefig(ruta, dpi=60)
        assert ruta.stat().st_size > 5_000, nombre
    assert isinstance(pd.DataFrame(), pd.DataFrame)