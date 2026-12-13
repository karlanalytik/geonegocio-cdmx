"""Robustez de la brecha: qué tan defendible es la lista de candidatas.

Con intervalos simétricos al 80 %, cerca de 10 % de las AGEB queda bajo el límite inferior por
puro azar, así que el número de candidatas por sí solo no dice cuántas zonas tienen déficit.
Aquí se contrasta contra lo esperado por azar y se revisa si la brecha se confunde con otra cosa:

1. ``por_nivel``: candidatas y robustas al 80, 90 y 95 % frente a las esperadas por azar.
2. ``concentracion``: candidatas por alcaldía frente a las esperadas por azar (prueba binomial
   unilateral, con corrección de Benjamini-Hochberg entre las 16 alcaldías).
3. ``por_cuartil``: candidatas por cuartil de escolaridad, acceso a internet, población,
   superficie y densidad. Si se concentran donde el directorio registra peor (menor escolaridad,
   menor acceso), la brecha puede reflejar sub-registro; si se concentran en AGEB extensas o poco
   densas, la superficie sería un factor omitido por el modelo (que solo ve población).

Referencia de azar: con intervalos de nivel 1 - alpha, la cola inferior tiene masa nominal
alpha / 2, así que se esperan n * alpha / 2 candidatas. La prueba binomial supone independencia
entre AGEB; con vecindad espacial es optimista, por lo que se lee como orden de magnitud.

Uso (después de ``training.baseline``)::

    uv run python -m geonegocio_cdmx.evaluation.robustez_brecha
"""

from __future__ import annotations

import logging

import pandas as pd
from scipy.stats import binomtest, spearmanr
from statsmodels.stats.multitest import multipletests

from geonegocio_cdmx.evaluation.brecha import construir
from geonegocio_cdmx.features.build import UNIVERSO, cargar_base

LOGGER = logging.getLogger(__name__)
NIVELES = (0.2, 0.1, 0.05)  # alpha: intervalos al 80, 90 y 95 %
VARIABLES = {"graproes": "Escolaridad (años)", "pct_internet": "Viviendas con internet (%)",
             "pobtot": "Población", "area_km2": "Superficie (km²)",
             "densidad": "Densidad (hab/km²)"}  # fmt: skip
ETIQUETAS = ["Q1 (más bajo)", "Q2", "Q3", "Q4 (más alto)"]


def por_nivel(oof: pd.DataFrame, niveles: tuple[float, ...] = NIVELES) -> pd.DataFrame:
    """Candidatas y robustas a distintos niveles, frente a las esperadas por azar."""
    filas = []
    for alpha in niveles:
        ranking, _ = construir(oof, alpha)
        n = len(ranking)
        azar = n * alpha / 2
        filas.append({
            "nivel": round(1 - alpha, 2), "agebs": n,
            "candidatas": int(ranking["candidata"].sum()),
            "robustas": int(ranking["robusta"].sum()),
            "esperadas_azar": round(azar, 1),
            "exceso": round(ranking["candidata"].sum() - azar, 1),
        })  # fmt: skip
    return pd.DataFrame(filas)


def concentracion(oof: pd.DataFrame, niveles: tuple[float, ...] = (0.2, 0.05)) -> pd.DataFrame:
    """Candidatas por alcaldía frente a las esperadas por azar, con prueba binomial unilateral."""
    tablas = []
    for alpha in niveles:
        ranking, _ = construir(oof, alpha)
        g = ranking.groupby("alcaldia")["candidata"].agg(candidatas="sum", agebs="size")
        g["nivel"] = round(1 - alpha, 2)
        g["esperadas_azar"] = (g["agebs"] * alpha / 2).round(1)
        g["razon"] = (g["candidatas"] / g["esperadas_azar"]).round(2)
        g["p_valor"] = [
            binomtest(int(k), int(n), alpha / 2, alternative="greater").pvalue
            for k, n in zip(g["candidatas"], g["agebs"], strict=True)
        ]
        g["q_valor"] = multipletests(g["p_valor"], method="fdr_bh")[1]
        tablas.append(g.reset_index())
    cols = ["nivel", "alcaldia", "agebs", "candidatas", "esperadas_azar", "razon", "p_valor",
            "q_valor"]  # fmt: skip
    out = pd.concat(tablas, ignore_index=True)[cols]
    return out.sort_values(["nivel", "razon"], ascending=[True, False]).reset_index(drop=True)


def por_cuartil(
    ranking: pd.DataFrame, base: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Candidatas por cuartil de cada variable y correlación de Spearman con la brecha relativa."""
    variables = {k: v for k, v in VARIABLES.items() if k in base.columns}
    df = ranking[["ageb_key", "n_salones", "esperado", "candidata", "robusta"]].merge(
        base[["ageb_key", *variables]], on="ageb_key", how="inner"
    )
    df["brecha_relativa"] = (df["esperado"] - df["n_salones"]) / df["esperado"].clip(lower=0.5)
    filas, corr = [], []
    for var, nombre in variables.items():
        q = pd.qcut(df[var].rank(method="first"), 4, labels=False)
        for i, grupo in df.groupby(q):
            filas.append({
                "variable": nombre, "cuartil": ETIQUETAS[int(i)], "agebs": len(grupo),
                "desde": grupo[var].min(), "hasta": grupo[var].max(),
                "pct_candidatas": 100 * grupo["candidata"].mean(),
                "pct_robustas": 100 * grupo["robusta"].mean(),
                "brecha_relativa_media": grupo["brecha_relativa"].mean(),
            })  # fmt: skip
        rho, p = spearmanr(df[var], df["brecha_relativa"])
        corr.append({"variable": nombre, "spearman": rho, "p_valor": p})
    return pd.DataFrame(filas).round(3), pd.DataFrame(corr).round(4)


def main() -> None:
    from geonegocio_cdmx.config import load_config

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config()
    raiz = cfg["paths"]["processed"].parent.parent
    pred_dir = cfg["paths"]["models"].parent / "predictions"
    oof = pd.read_parquet(pred_dir / "oof_2026-05.parquet")
    base = cargar_base(cfg["paths"]["processed"] / UNIVERSO)
    area = pd.read_parquet(cfg["paths"]["processed"] / UNIVERSO, columns=["agebkey", "area_km2"])
    base = base.merge(area.rename(columns={"agebkey": "ageb_key"}), on="ageb_key", how="left")
    base["densidad"] = base["pobtot"] / base["area_km2"]

    niv = por_nivel(oof)
    con = concentracion(oof)
    ranking, _ = construir(oof)
    cuart, corr = por_cuartil(ranking, base)

    tablas = raiz / "reports" / "tablas"
    tablas.mkdir(parents=True, exist_ok=True)
    niv.to_csv(tablas / "candidatas_por_nivel.csv", index=False)
    con.to_csv(tablas / "concentracion_alcaldias.csv", index=False)
    cuart.to_csv(tablas / "candidatas_por_cuartil.csv", index=False)
    corr.to_csv(tablas / "candidatas_correlacion.csv", index=False)
    LOGGER.info("\n%s", niv.to_string(index=False))
    LOGGER.info("\n%s", con.round(4).to_string(index=False))
    LOGGER.info("\n%s", cuart.to_string(index=False))
    LOGGER.info("\n%s", corr.to_string(index=False))


if __name__ == "__main__":
    main()