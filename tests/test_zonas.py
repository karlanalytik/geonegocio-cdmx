import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

from geonegocio_cdmx.evaluation.espacial import vecinos
from geonegocio_cdmx.evaluation.zonas import asignar_zonas, contra_azar, figura_zonas


def _cuadricula(n):
    geoms = [
        box(480000 + c * 100, 2140000 + r * 100, 480000 + (c + 1) * 100, 2140000 + (r + 1) * 100)
        for r in range(n)
        for c in range(n)
    ]
    return gpd.GeoDataFrame(geometry=geoms, crs=32614)


def _df(n=12):
    """Cuadrícula n x n con un bloque 3x3 de candidatas, un par y dos candidatas aisladas."""
    r, c = np.divmod(np.arange(n * n), n)
    cand = np.zeros(n * n, dtype=bool)
    cand[(r < 3) & (c < 3)] = True  # bloque de 9
    cand[(r == 8) & (c >= 8) & (c <= 9)] = True  # par
    cand[(r == 6) & (c == 3)] = True  # aisladas
    cand[(r == 10) & (c == 0)] = True
    esperado = np.full(n * n, 10.0)
    obs = np.where(cand, 2, 10)
    return pd.DataFrame({
        "ageb_key": [f"09002{i:08d}" for i in range(n * n)],
        "mun": np.where(r < n // 2, "002", "003"),
        "alcaldia": np.where(r < n // 2, "Azcapotzalco", "Coyoacán"),
        "n_salones": obs, "esperado": esperado, "brecha": esperado - obs,
        "candidata": cand, "robusta": cand & (c < 3), "pobtot": np.full(n * n, 1000.0),
    })  # fmt: skip


def test_zonas_ordenadas_por_brecha_y_sin_aisladas():
    d = _df()
    tabla, mem = asignar_zonas(d, vecinos(_cuadricula(12)))
    assert list(tabla["agebs"]) == [9, 2]
    assert list(tabla["zona"]) == ["Z01", "Z02"]
    assert tabla["brecha_total"].is_monotonic_decreasing
    assert tabla.loc[0, "brecha_total"] == 72 and tabla.loc[0, "robustas"] == 9
    assert tabla.loc[1, "alcaldia"] == "Coyoacán"
    assert len(mem) == 11 and set(mem["zona"]) == {"Z01", "Z02"}


def test_el_bloque_sembrado_es_mas_grande_que_el_azar():
    d = _df()
    res = contra_azar(d, vecinos(_cuadricula(12)), n_perm=199).set_index("estadistico")
    assert res.loc["zona_mas_grande", "observado"] == 9
    assert res.loc["zona_mas_grande", "p_valor"] < 0.01
    assert res["p_valor"].between(0, 1).all()


def test_figura_de_zonas_se_dibuja(tmp_path):
    d = _df()
    pol = _cuadricula(12)
    pol.index = d["ageb_key"]
    tabla, mem = asignar_zonas(d, vecinos(pol.reset_index(drop=True)))
    fig = figura_zonas(pol, mem, tabla)
    ruta = tmp_path / "z.png"
    fig.savefig(ruta, dpi=50)
    assert ruta.stat().st_size > 3_000


def test_la_tabla_cuenta_la_confianza_adicional_y_la_brecha_por_ageb():
    d = _df()
    d["c90"] = d["candidata"] & (d["ageb_key"].str[-3:].astype(int) % 2 == 0)
    d["c95"] = False
    tabla, _ = asignar_zonas(d, vecinos(_cuadricula(12)))
    assert {"c90", "c95", "brecha_por_ageb"} <= set(tabla.columns)
    assert tabla.loc[0, "brecha_por_ageb"] == 8.0 and (tabla["c95"] == 0).all()
    assert tabla["c90"].le(tabla["agebs"]).all()