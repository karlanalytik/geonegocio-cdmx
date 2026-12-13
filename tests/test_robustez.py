import numpy as np

from geonegocio_cdmx.evaluation.brecha import construir
from geonegocio_cdmx.evaluation.conformal import ALCALDIAS
from geonegocio_cdmx.evaluation.robustez_brecha import (
    concentracion,
    por_cuartil,
    por_nivel,
)
from geonegocio_cdmx.features.build import build_features
from geonegocio_cdmx.training.baseline import cv_por_alcaldia


def _oof(universo_sintetico, n=1500, seed=5, deficit_mun=None):
    u = universo_sintetico(n=n, seed=seed)
    if deficit_mun is not None:
        marca = u["ageb_key"].str[2:5] == deficit_mun
        u.loc[marca, "n_salones"] = (u.loc[marca, "n_salones"] * 0.3).astype(int)
    df = build_features(u)
    oof, _ = cv_por_alcaldia(df)
    return df, df[["ageb_key", "mun", "n_salones", "pobtot"]].join(oof.add_prefix("esperado_"))


def test_por_nivel_cae_al_subir_la_confianza_y_trae_lo_esperado_por_azar(universo_sintetico):
    _, oof = _oof(universo_sintetico)
    t = por_nivel(oof)
    assert list(t["nivel"]) == [0.8, 0.9, 0.95]
    assert t["candidatas"].is_monotonic_decreasing
    assert np.allclose(t["esperadas_azar"], t["agebs"] * (1 - t["nivel"]) / 2, atol=0.06)
    assert (t["robustas"] <= t["candidatas"]).all()


def test_concentracion_detecta_una_alcaldia_con_deficit_sembrado(universo_sintetico):
    _, oof = _oof(universo_sintetico, deficit_mun="010")
    c = concentracion(oof)
    c80 = c[c["nivel"] == 0.8].set_index("alcaldia")
    assert c80["razon"].idxmax() == ALCALDIAS["010"]
    assert c80.loc[ALCALDIAS["010"], "q_valor"] < 0.01
    assert c["p_valor"].between(0, 1).all()
    assert (c["q_valor"] >= c["p_valor"] - 1e-12).all()


def test_por_cuartil_cubre_todas_las_agebs(universo_sintetico):
    df, oof = _oof(universo_sintetico)
    ranking, _ = construir(oof)
    df = df.assign(pct_internet=np.random.default_rng(0).uniform(0.2, 0.9, len(df)))
    cuart, corr = por_cuartil(ranking, df)
    assert len(cuart) == 12 and len(corr) == 3
    for _, g in cuart.groupby("variable"):
        assert g["agebs"].sum() == len(ranking)
        assert g["pct_candidatas"].between(0, 100).all()
    assert corr["spearman"].between(-1, 1).all()


def test_por_cuartil_usa_superficie_y_densidad_si_estan_disponibles(universo_sintetico):
    df, oof = _oof(universo_sintetico)
    ranking, _ = construir(oof)
    rng = np.random.default_rng(1)
    df = df.assign(
        pct_internet=rng.uniform(0.2, 0.9, len(df)), area_km2=rng.uniform(0.05, 2.0, len(df))
    )
    df["densidad"] = df["pobtot"] / df["area_km2"]
    cuart, corr = por_cuartil(ranking, df)
    assert len(cuart) == 20 and len(corr) == 5
    assert {"Superficie (km²)", "Densidad (hab/km²)"} <= set(cuart["variable"])