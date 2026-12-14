"""Tabla de brecha por AGEB con intervalos conformales.

El modelo principal es el gradient boosting. Una AGEB es *candidata* si lo observado queda bajo
el límite inferior de su intervalo, y *robusta* si además la binomial negativa coincide.

Uso (después de ``training.baseline``)::

    uv run python -m geonegocio_cdmx.evaluation.brecha
"""

from __future__ import annotations

import logging

import pandas as pd

from geonegocio_cdmx.evaluation.conformal import ALCALDIAS, brecha, cobertura, intervalos

LOGGER = logging.getLogger(__name__)
MODELO = "esperado_gradient_boosting"
MODELO_REF = "esperado_binomial_negativa"
ALPHA = 0.2  # intervalos al 80 %


def construir(oof: pd.DataFrame, alpha: float = ALPHA) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Devuelve (ranking por AGEB, cobertura del intervalo) a partir de las predicciones OOF."""
    df = brecha(intervalos(oof, MODELO, alpha=alpha), MODELO)
    ref = brecha(intervalos(oof, MODELO_REF, alpha=alpha), MODELO_REF)
    df["candidata_ref"] = ref["candidata"].to_numpy()
    df["robusta"] = df["candidata"] & df["candidata_ref"]
    df["alcaldia"] = df["mun"].map(ALCALDIAS)
    df["pct_brecha_en_alcaldia"] = df.groupby("mun")["brecha"].rank(pct=True).round(3)
    cols = ["ageb_key", "alcaldia", "n_salones", "esperado", "lo", "hi", "brecha", "candidata",
            "robusta", "pct_brecha_en_alcaldia", "pobtot"]  # fmt: skip
    ranking = df[cols].sort_values("brecha", ascending=False).reset_index(drop=True)
    cob = cobertura(df)
    cob["alcaldia"] = cob["mun"].map(ALCALDIAS).fillna("TOTAL")
    return ranking, cob


def main() -> None:
    from geonegocio_cdmx.config import load_config

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config()
    raiz = cfg["paths"]["processed"].parent.parent
    pred_dir = cfg["paths"]["models"].parent / "predictions"
    oof = pd.read_parquet(pred_dir / "oof_2026-05.parquet")

    ranking, cob = construir(oof)
    tablas = raiz / "reports" / "tablas"
    tablas.mkdir(parents=True, exist_ok=True)
    ranking.to_csv(tablas / "brecha_agebs.csv", index=False)
    cob.to_csv(tablas / "cobertura_conformal.csv", index=False)
    ranking.to_parquet(pred_dir / "brecha_2026-05.parquet", index=False)

    LOGGER.info("Cobertura nominal %.0f%%; empírica %.1f%%", 100 * (1 - ALPHA),
                100 * cob.loc[cob["mun"] == "TOTAL", "cobertura"].iloc[0])  # fmt: skip
    LOGGER.info("Candidatas (boosting): %d; robustas (boosting y binomial negativa): %d",
                ranking["candidata"].sum(), ranking["robusta"].sum())  # fmt: skip
    LOGGER.info("\n%s", ranking[ranking["robusta"]].head(15).to_string(index=False))


if __name__ == "__main__":
    main()