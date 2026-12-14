"""Diagnóstico espacial: ¿los residuos y las candidatas se agrupan más de lo que haría el azar?

El modelo no usa información espacial. Si sus residuos están autocorrelacionados, o si las AGEB
candidatas son vecinas entre sí más de lo esperable, hay estructura local que el Censo no explica
(déficits reales de oferta o factores omitidos); si no, la lista de candidatas es compatible con
ruido. Se calculan dos estadísticos con pruebas de permutación (sin supuestos distribucionales):

- *I de Moran* de los residuos escalados de la conformal, ``(y - mu) / sqrt(mu + 1)``.
- *Pares de candidatas vecinas* (conteo de uniones entre AGEB candidatas contiguas).

Cada uno se evalúa con dos hipótesis nulas: permutar entre todas las AGEB, y permutar dentro de
cada alcaldía (centrando antes los residuos por alcaldía). La segunda descuenta que una alcaldía
completa tenga residuos altos, como Álvaro Obregón, y mide solo agrupamiento *local*.

Vecindad: AGEB contiguas (reina, con tolerancia de 1 m). Solo se usan las AGEB del modelo; las
que no tienen vecinos quedan fuera del cálculo.

Uso (después de ``training.baseline`` y ``evaluation.brecha``)::

    uv run python -m geonegocio_cdmx.evaluation.espacial            # candidatas al 80 %
    uv run python -m geonegocio_cdmx.evaluation.espacial --nivel 0.9  # sensibilidad al 90 %
"""

from __future__ import annotations

import logging

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import sparse

from geonegocio_cdmx.evaluation.brecha import MODELO, construir
from geonegocio_cdmx.evaluation.conformal import puntaje
from geonegocio_cdmx.features.build import UNIVERSO

LOGGER = logging.getLogger(__name__)
CRS_METROS = 32614  # UTM 14N, cubre la Ciudad de México
PERMUTACIONES = 999


def vecinos(poligonos: gpd.GeoDataFrame, tolerancia_m: float = 1.0) -> sparse.csr_matrix:
    """Matriz de adyacencia binaria y simétrica (reina) alineada con el orden de ``poligonos``."""
    if poligonos.crs is None:
        raise ValueError("Los polígonos necesitan CRS para medir la tolerancia en metros")
    geoms = poligonos.geometry.to_crs(CRS_METROS).buffer(tolerancia_m / 2)
    i, j = geoms.sindex.query(geoms.values, predicate="intersects")
    mascara = i != j
    n = len(poligonos)
    a = sparse.coo_matrix((np.ones(mascara.sum()), (i[mascara], j[mascara])), shape=(n, n))
    a = a.tocsr()
    a.data[:] = 1.0
    return a


def _indices_por_grupo(grupos: np.ndarray) -> list[np.ndarray]:
    return [np.flatnonzero(grupos == g) for g in np.unique(grupos)]


def _permutaciones(n, grupos, indices, rng, dentro):
    if not dentro:
        return rng.permutation(n)
    perm = np.arange(n)
    for idx in indices:
        perm[idx] = rng.permutation(idx)
    return perm


def _prueba(estadistico, x, grupos, dentro, n_perm, seed):
    """Valor observado, media del nulo, z y p unilateral (mayor) por permutación."""
    rng = np.random.default_rng(seed)
    indices = _indices_por_grupo(grupos) if dentro else None
    obs = estadistico(x)
    nulo = np.array(
        [
            estadistico(x[_permutaciones(len(x), grupos, indices, rng, dentro)])
            for _ in range(n_perm)
        ]
    )
    p = (1 + np.sum(nulo >= obs)) / (1 + n_perm)
    return obs, float(nulo.mean()), float((obs - nulo.mean()) / nulo.std(ddof=1)), float(p)


def moran(z: np.ndarray, adyacencia: sparse.csr_matrix) -> float:
    """I de Moran con pesos estandarizados por fila (cada AGEB con vecinos suma 1)."""
    grado = np.asarray(adyacencia.sum(axis=1)).ravel()
    w = sparse.diags(1.0 / np.where(grado > 0, grado, 1.0)) @ adyacencia
    z = z - z.mean()
    return float(len(z) / w.sum() * (z @ (w @ z)) / (z @ z))


def pares_vecinos(x: np.ndarray, adyacencia: sparse.csr_matrix) -> float:
    """Número de pares de AGEB contiguas con ``x`` verdadero en ambas."""
    x = x.astype(float)
    return float(x @ (adyacencia @ x) / 2)


def diagnostico(
    df: pd.DataFrame, adyacencia: sparse.csr_matrix, n_perm: int = PERMUTACIONES, seed: int = 42
) -> pd.DataFrame:
    """Moran de los residuos y pares de candidatas/robustas vecinas, con dos nulos.

    ``df`` trae ``mun``, ``residuo``, ``candidata`` y ``robusta``, en el mismo orden que la matriz.
    """
    grado = np.asarray(adyacencia.sum(axis=1)).ravel()
    con_vecinos = grado > 0
    a = adyacencia[con_vecinos][:, con_vecinos]
    d = df.loc[con_vecinos].reset_index(drop=True)
    grupos = d["mun"].to_numpy()
    resid = d["residuo"].to_numpy(dtype=float)
    centrado = resid - d.groupby("mun")["residuo"].transform("mean").to_numpy()

    filas = []

    def agregar(nombre, referencia, x, estadistico, dentro, **extra):
        obs, esperado, z, p = _prueba(estadistico, x, grupos, dentro, n_perm, seed)
        filas.append({"estadistico": nombre, "referencia": referencia, "valor": obs,
                      "esperado_nulo": esperado, "z": z, "p_valor": p, "agebs": len(d),
                      **extra})  # fmt: skip

    def mor(v):
        return moran(v, a)

    def par(v):
        return pares_vecinos(v, a)

    agregar("moran_residuos", "todas las AGEB", resid, mor, False)
    agregar("moran_residuos", "dentro de alcaldía", centrado, mor, True)
    for col in ("candidata", "robusta"):
        x = d[col].to_numpy(dtype=bool)
        agregar(f"pares_{col}s_vecinas", "todas las AGEB", x, par, False, positivas=int(x.sum()))
        agregar(f"pares_{col}s_vecinas", "dentro de alcaldía", x, par, True,
                positivas=int(x.sum()))  # fmt: skip
    return pd.DataFrame(filas)


def preparar(
    cfg, alpha: float = 0.2
) -> tuple[pd.DataFrame, gpd.GeoDataFrame, sparse.csr_matrix]:
    """AGEB del modelo con su brecha, polígonos alineados y matriz de vecindad (compartido con
    ``zonas``), con candidatas definidas por el intervalo de nivel ``1 - alpha``. El orden de filas
    del DataFrame, de los polígonos y de la matriz es el mismo."""
    pred_dir = cfg["paths"]["models"].parent / "predictions"
    oof = pd.read_parquet(pred_dir / "oof_2026-05.parquet")
    ranking, _ = construir(oof, alpha)
    cols = ["ageb_key", "alcaldia", "esperado", "brecha", "candidata", "robusta", "pobtot"]
    df = oof[["ageb_key", "mun", "n_salones", MODELO]].merge(ranking[cols], on="ageb_key")
    df["residuo"] = puntaje(df["n_salones"].to_numpy(), df[MODELO].to_numpy())
    for alfa in (0.1, 0.05):  # confianza adicional: candidata también al 90 % y al 95 %
        r, _ = construir(oof, alfa)
        marca = r.set_index("ageb_key")["candidata"]
        df[f"c{round(100 * (1 - alfa))}"] = df["ageb_key"].map(marca).fillna(False).astype(bool)

    pol = gpd.read_parquet(cfg["paths"]["processed"] / UNIVERSO)[["agebkey", "geometry"]]
    pol = pol.rename(columns={"agebkey": "ageb_key"}).set_index("ageb_key")
    faltan = ~df["ageb_key"].isin(pol.index)
    if faltan.any():
        LOGGER.warning("%d AGEB del modelo sin polígono; se omiten", int(faltan.sum()))
        df = df[~faltan].reset_index(drop=True)
    pol = pol.loc[df["ageb_key"]]
    a = vecinos(pol)
    grado = np.asarray(a.sum(axis=1)).ravel()
    LOGGER.info("AGEB: %d; vecinos promedio: %.2f; sin vecinos: %d", len(df), grado.mean(),
                int((grado == 0).sum()))  # fmt: skip
    return df, pol, a


def sufijo(nivel: float) -> str:
    """Sufijo de archivo para niveles distintos del 80 % (por ejemplo ``_n90``)."""
    return "" if abs(nivel - 0.8) < 1e-9 else f"_n{round(100 * nivel)}"


def main() -> None:
    import argparse

    from geonegocio_cdmx.config import load_config

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--nivel", type=float, default=0.8, help="nivel del intervalo (0.8, 0.9, 0.95)")
    nivel = ap.parse_args().nivel
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config()
    raiz = cfg["paths"]["processed"].parent.parent
    df, _, a = preparar(cfg, alpha=1 - nivel)
    LOGGER.info("Nivel %.0f%%: %d candidatas, %d robustas", 100 * nivel,
                int(df["candidata"].sum()), int(df["robusta"].sum()))  # fmt: skip
    res = diagnostico(df, a, seed=cfg["seed"])
    tablas = raiz / "reports" / "tablas"
    tablas.mkdir(parents=True, exist_ok=True)
    res.to_csv(tablas / f"autocorrelacion_espacial{sufijo(nivel)}.csv", index=False)
    LOGGER.info("\n%s", res.round(4).to_string(index=False))


if __name__ == "__main__":
    main()