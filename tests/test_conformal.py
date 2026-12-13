import numpy as np
import pandas as pd

from geonegocio_cdmx.evaluation.conformal import brecha, cobertura, intervalos
from geonegocio_cdmx.features.build import build_features
from geonegocio_cdmx.training.baseline import cv_por_alcaldia


def test_cobertura_cercana_a_la_nominal_y_brecha_consistente(universo_sintetico):
    df = build_features(universo_sintetico(n=1500, seed=1))
    oof, _ = cv_por_alcaldia(df)
    base = df[["ageb_key", "mun", "n_salones"]].join(oof.add_prefix("esperado_"))
    res = brecha(intervalos(base, "esperado_gradient_boosting", alpha=0.2), "esperado_gradient_boosting")
    total = cobertura(res).set_index("mun").loc["TOTAL", "cobertura"]
    assert 0.72 <= total <= 0.92
    assert (res["lo"] <= res["hi"]).all() and (res["lo"] >= 0).all()
    assert np.allclose(res["brecha"], res["esperado"] - res["n_salones"])
    assert (res.loc[res["candidata"], "n_salones"] < res.loc[res["candidata"], "lo"]).all()
    assert isinstance(res, pd.DataFrame)


def test_construir_marca_robustas_como_subconjunto(universo_sintetico):
    from geonegocio_cdmx.evaluation.brecha import construir

    df = build_features(universo_sintetico(n=1500, seed=2))
    oof, _ = cv_por_alcaldia(df)
    base = df[["ageb_key", "mun", "n_salones", "pobtot"]].join(oof.add_prefix("esperado_"))
    ranking, cob = construir(base)
    assert (ranking["robusta"] <= ranking["candidata"]).all()
    assert ranking["pct_brecha_en_alcaldia"].between(0, 1).all()
    assert ranking["brecha"].is_monotonic_decreasing
    assert "TOTAL" in set(cob["mun"])


def test_interpretacion_identifica_la_poblacion_como_variable_clave(universo_sintetico):
    from geonegocio_cdmx.evaluation.interpretacion import efectos_nb, importancia_permutacion
    from geonegocio_cdmx.features.build import FEATURES

    df = build_features(universo_sintetico(n=800, seed=3))
    ef = efectos_nb(df)
    assert set(ef["variable"]) == set(FEATURES)
    assert ef["factor"].gt(0).all()
    imp = importancia_permutacion(df, repeticiones=2)
    assert imp.iloc[0]["variable"] == "log_pob"


def test_hurdle_entra_en_la_validacion_y_cobertura_h2_devuelve_metricas(universo_sintetico):
    from geonegocio_cdmx.evaluation.cobertura_h2 import evaluar

    uni = universo_sintetico(n=700, seed=4)
    df = build_features(uni)
    oof, _ = cv_por_alcaldia(df)
    assert "hurdle" in oof.columns and not oof["hurdle"].isna().any()

    n0 = uni.set_index("ageb_key")["n_salones"]
    n1 = n0 + np.random.default_rng(0).poisson(1.0, len(n0))
    res = evaluar(uni, n0, n1)
    assert res["n_agebs"] == len(uni)
    assert -1 <= res["spearman_brecha_vs_cambio"] <= 1