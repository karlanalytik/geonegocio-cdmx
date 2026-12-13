import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

from geonegocio_cdmx.evaluation.espacial import (
    diagnostico,
    moran,
    pares_vecinos,
    vecinos,
)


def _cuadricula(n):
    """n x n AGEB cuadradas de 100 m, contiguas, en UTM 14N."""
    geoms = [
        box(480000 + c * 100, 2140000 + r * 100, 480000 + (c + 1) * 100, 2140000 + (r + 1) * 100)
        for r in range(n)
        for c in range(n)
    ]
    return gpd.GeoDataFrame(geometry=geoms, crs=32614)


def test_vecinos_reina_en_una_cuadricula_de_3x3():
    a = vecinos(_cuadricula(3))
    assert sorted(np.asarray(a.sum(axis=1)).ravel()) == [3, 3, 3, 3, 5, 5, 5, 5, 8]
    assert (a != a.T).nnz == 0  # simétrica


def test_moran_distingue_un_campo_suave_de_ruido_independiente():
    n = 20
    a = vecinos(_cuadricula(n))
    r, c = np.divmod(np.arange(n * n), n)
    rng = np.random.default_rng(0)
    assert moran(np.sin(r / 4) + np.cos(c / 4) + rng.normal(0, 0.1, n * n), a) > 0.7
    assert abs(moran(rng.normal(size=n * n), a)) < 0.15


def test_pares_vecinos_cuenta_uniones_entre_marcadas():
    a = vecinos(_cuadricula(3))
    x = np.zeros(9, dtype=bool)
    x[[0, 1, 3]] = True  # esquina y sus dos vecinos ortogonales; 0-4 no está marcada
    assert pares_vecinos(x, a) == 3  # 0-1, 0-3 y 1-3 (diagonal, cuenta en reina)


def _df(n, shift_cuadrante=0.0, agrupar=False, seed=0):
    rng = np.random.default_rng(seed)
    r, c = np.divmod(np.arange(n * n), n)
    arriba = np.where(c < n // 2, "002", "003")
    abajo = np.where(c < n // 2, "004", "005")
    mun = np.where(r < n // 2, arriba, abajo)
    resid = rng.normal(size=n * n) + shift_cuadrante * (mun == "002")
    cand = resid < -1.28
    if agrupar:  # candidatas pegadas en un bloque dentro de una alcaldía
        cand = (r >= n - 5) & (c >= n - 5) & (rng.random(n * n) < 0.9)
        resid = resid - 2.0 * cand
    return pd.DataFrame({"mun": mun, "residuo": resid, "candidata": cand, "robusta": cand})


def _corre(d):
    res = diagnostico(d, vecinos(_cuadricula(20)), n_perm=199)
    return res.set_index(["estadistico", "referencia"])


def test_sin_estructura_espacial_no_hay_senal():
    d = _df(20)
    res = _corre(d)
    assert (res["p_valor"] > 0.01).all()


def test_un_desplazamiento_por_alcaldia_se_ve_solo_en_el_nulo_global():
    d = _df(20, shift_cuadrante=1.5)
    res = _corre(d)
    assert res.loc[("moran_residuos", "todas las AGEB"), "p_valor"] < 0.01
    assert res.loc[("moran_residuos", "dentro de alcaldía"), "p_valor"] > 0.01


def test_candidatas_agrupadas_se_detectan_incluso_dentro_de_la_alcaldia():
    d = _df(20, agrupar=True)
    res = _corre(d)
    assert res.loc[("pares_candidatas_vecinas", "dentro de alcaldía"), "p_valor"] < 0.01
    assert res.loc[("pares_candidatas_vecinas", "todas las AGEB"), "valor"] > 10


def test_sufijo_de_archivo_solo_para_niveles_distintos_del_80():
    from geonegocio_cdmx.evaluation.espacial import sufijo

    assert sufijo(0.8) == "" and sufijo(0.9) == "_n90" and sufijo(0.95) == "_n95"