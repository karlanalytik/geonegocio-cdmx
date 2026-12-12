from geonegocio_cdmx.features.build import FEATURES, build_features
from geonegocio_cdmx.training.baseline import cv_por_alcaldia, resumen


def test_features_sin_columnas_del_denue(universo_sintetico):
    df = build_features(universo_sintetico())
    assert set(FEATURES) <= set(df.columns)
    assert df[FEATURES].isna().sum().sum() == 0


def test_modelos_superan_la_linea_base_fuera_de_muestra(universo_sintetico):
    df = build_features(universo_sintetico())
    oof, _ = cv_por_alcaldia(df)
    res = resumen(df, oof).set_index("modelo")
    base = res.loc["tasa_por_habitante", "deviance_poisson"]
    assert res.loc["binomial_negativa", "deviance_poisson"] < base
    assert res.loc["gradient_boosting", "deviance_poisson"] < base * 1.05
    assert not oof.isna().any().any()


def test_sensibilidad_devuelve_toda_la_malla(universo_sintetico):
    from geonegocio_cdmx.evaluation.sensibilidad import ITERACIONES, PROFUNDIDAD, sensibilidad

    res = sensibilidad(build_features(universo_sintetico(n=300)))
    assert len(res) == len(PROFUNDIDAD) * len(ITERACIONES)
    assert res["deviance_poisson"].notna().all() and (res["deviance_poisson"] > 0).all()