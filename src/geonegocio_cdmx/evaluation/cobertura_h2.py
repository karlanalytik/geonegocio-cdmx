"""Validación de cobertura de H2 con la carga de 2024-11 del DENUE (Censo Económico 2024).

Se entrena con la edición 05/2024 (antes de la carga) y se pregunta si las AGEBs con mayor
brecha en 05/2024 son las que más salones ganaron hasta 05/2025. Mide qué tan incompleto estaba
el directorio, no si hay oportunidad de negocio.

Para que la brecha no gane solo por regresión a la media (las AGEBs con pocos salones suben en
cualquier recarga), se compara contra el ranking ingenuo "menos salones observados" y se mide
también la relación con el cambio *después* de descontar el efecto lineal del nivel inicial.

Uso (después de ``training.baseline``)::

    uv run python -m geonegocio_cdmx.evaluation.cobertura_h2
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from geonegocio_cdmx.features.build import (
    FEATURES,
    TARGET,
    UNIVERSO,
    build_features,
    cargar_universo,
)
from geonegocio_cdmx.training.baseline import ModeloGB, cv_por_alcaldia  # noqa: F401

LOGGER = logging.getLogger(__name__)


def evaluar(universo: pd.DataFrame, n_antes: pd.Series, n_despues: pd.Series, seed: int = 42):
    """Brecha en la edición previa vs. cambio en el conteo de salones por AGEB.

    ``n_antes`` y ``n_despues`` están indexados por ``ageb_key``; las AGEBs ausentes cuentan 0.
    """
    u = universo.copy()
    u[TARGET] = u["ageb_key"].map(n_antes).fillna(0).astype(int)
    df = build_features(u)
    df = df[df[FEATURES].notna().all(axis=1)].reset_index(drop=True)
    oof, _ = cv_por_alcaldia(df, seed)
    mu = oof["gradient_boosting"].to_numpy()
    n0 = df[TARGET].to_numpy()
    n1 = df["ageb_key"].map(n_despues).fillna(0).to_numpy()
    delta = n1 - n0
    brecha = mu - n0
    # cambio residual: lo que cambió más allá de lo que explica linealmente el nivel inicial
    resid = delta - np.polyval(np.polyfit(n0, delta, 1), n0)
    cuartil = brecha >= np.quantile(brecha, 0.75)
    ingenuo = n0 <= np.quantile(n0, 0.25)
    return {
        "n_agebs": len(df),
        "delta_total": float(delta.sum()),
        "spearman_brecha_vs_cambio": float(spearmanr(brecha, delta)[0]),
        "spearman_ingenuo_vs_cambio": float(spearmanr(-n0, delta)[0]),
        "spearman_brecha_vs_cambio_residual": float(spearmanr(brecha, resid)[0]),
        "cambio_medio_cuartil_brecha": float(delta[cuartil].mean()),
        "cambio_medio_cuartil_ingenuo": float(delta[ingenuo].mean()),
        "cambio_medio_resto": float(delta[~cuartil].mean()),
    }


def main() -> None:
    from geonegocio_cdmx.config import load_config

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config()
    proc = cfg["paths"]["processed"]
    raiz = proc.parent.parent
    universo = cargar_universo(proc / UNIVERSO)
    n24 = pd.read_parquet(proc / "ageb_salones_2024-05.parquet").set_index("agebkey")[TARGET]
    n25 = pd.read_parquet(proc / "ageb_salones_2025-05.parquet").set_index("agebkey")[TARGET]
    res = evaluar(universo, n24, n25, cfg["seed"])
    out = pd.DataFrame([res]).T.rename(columns={0: "valor"})
    tablas = raiz / "reports" / "tablas"
    tablas.mkdir(parents=True, exist_ok=True)
    out.to_csv(tablas / "validacion_cobertura_h2.csv")
    LOGGER.info("\n%s", out.round(3).to_string())
    _ = FEATURES  # las variables son las mismas que en el modelo principal


if __name__ == "__main__":
    main()