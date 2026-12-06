import numpy as np
import pandas as pd

from geonegocio_cdmx.features.build import FEATURES, build_features
from geonegocio_cdmx.training.baseline import cv_por_alcaldia, resumen


def _universo_sintetico(n=600, seed=0):
    rng = np.random.default_rng(seed)
    mun = rng.integers(2, 18, n)
    pob = rng.integers(500, 12000, n)
    grap = rng.normal(10, 2, n)
    mu = pob / 400 * np.exp(0.15 * (grap - 10))
    y = rng.negative_binomial(5, 5 / (5 + mu))
    return pd.DataFrame(
        {
            "ageb_key": [f"09{m:03d}0001{i:04d}" for i, m in enumerate(mun)],
            "n_salones": y, "pobtot": pob.astype(float), "pobfem": pob * 0.52,
            "p_18ymas": pob * 0.78, "p_60ymas": pob * 0.15, "graproes": grap,
            "pea": pob * 0.45, "pocupada": pob * 0.43, "vivpar_hab": pob / 3.2,
            "vph_autom": pob / 3.2 * 0.4, "vph_inter": pob / 3.2 * 0.6,
        }
    )  # fmt: skip


def test_features_sin_columnas_del_denue():
    df = build_features(_universo_sintetico())
    assert set(FEATURES) <= set(df.columns)
    assert df[FEATURES].isna().sum().sum() == 0


def test_modelos_superan_la_linea_base_fuera_de_muestra():
    df = build_features(_universo_sintetico())
    oof, _ = cv_por_alcaldia(df)
    res = resumen(df, oof).set_index("modelo")
    base = res.loc["tasa_por_habitante", "deviance_poisson"]
    assert res.loc["binomial_negativa", "deviance_poisson"] < base
    assert res.loc["gradient_boosting", "deviance_poisson"] < base * 1.05
    assert not oof.isna().any().any()
