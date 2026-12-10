"""Interpretación de los modelos: efectos de la binomial negativa e importancia por permutación.

- Binomial negativa: coeficientes sobre variables estandarizadas; exp(coef) es el factor por el
  que se multiplica el conteo esperado al subir esa variable una desviación estándar.
- Gradient boosting: importancia por permutación en la validación leave-one-alcaldía-out, es
  decir, cuánto empeora la deviance en zonas no vistas al barajar cada variable.

Uso (después de ``training.baseline``)::

    uv run python -m geonegocio_cdmx.evaluation.interpretacion
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.metrics import mean_poisson_deviance

from geonegocio_cdmx.features.build import FEATURES, GRUPO, TARGET, build_features
from geonegocio_cdmx.training.baseline import EPS, ModeloGB, ModeloNB

LOGGER = logging.getLogger(__name__)


def efectos_nb(df: pd.DataFrame) -> pd.DataFrame:
    """Efecto multiplicativo por desviación estándar de cada variable (ajuste con todos los AGEBs)."""
    m = ModeloNB().fit(df[FEATURES], df[TARGET].to_numpy(), df["pobtot"].to_numpy())
    k = len(FEATURES) + 1
    params = np.asarray(m.res_.params)[:k]
    ic = np.asarray(m.res_.conf_int())[:k]
    out = pd.DataFrame(
        {
            "variable": ["constante", *FEATURES],
            "factor": np.exp(params),
            "factor_ic95_inf": np.exp(ic[:, 0]),
            "factor_ic95_sup": np.exp(ic[:, 1]),
            "familia": m.familia_,
        }
    )
    return out[out["variable"] != "constante"].sort_values("factor", ascending=False)


def importancia_permutacion(
    df: pd.DataFrame, repeticiones: int = 5, seed: int = 42
) -> pd.DataFrame:
    """Aumento medio de la deviance (fuera de muestra) al barajar cada variable."""
    rng = np.random.default_rng(seed)
    X, y, pob = df[FEATURES], df[TARGET].to_numpy(), df["pobtot"].to_numpy(dtype=float)
    aumentos = {f: [] for f in FEATURES}
    for mun in sorted(df[GRUPO].unique()):
        test = (df[GRUPO] == mun).to_numpy()
        m = ModeloGB(seed).fit(X[~test], y[~test], pob[~test])
        base = mean_poisson_deviance(y[test], np.clip(m.predict(X[test], pob[test]), EPS, None))
        for f in FEATURES:
            for _ in range(repeticiones):
                Xp = X[test].copy()
                Xp[f] = rng.permutation(Xp[f].to_numpy())
                mu = np.clip(m.predict(Xp, pob[test]), EPS, None)
                aumentos[f].append(mean_poisson_deviance(y[test], mu) - base)
    out = pd.DataFrame(
        {"variable": FEATURES,
         "aumento_deviance": [np.mean(aumentos[f]) for f in FEATURES],
         "desv_est": [np.std(aumentos[f]) for f in FEATURES]}  # fmt: skip
    )
    return out.sort_values("aumento_deviance", ascending=False).reset_index(drop=True)


def main() -> None:
    from geonegocio_cdmx.config import load_config

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config()
    raiz = cfg["paths"]["processed"].parent.parent
    universo = pd.read_parquet(cfg["paths"]["processed"] / "universo_modelo_2026-05.parquet")
    df = build_features(universo)

    tablas = raiz / "reports" / "tablas"
    tablas.mkdir(parents=True, exist_ok=True)
    ef = efectos_nb(df)
    imp = importancia_permutacion(df, seed=cfg["seed"])
    ef.to_csv(tablas / "efectos_binomial_negativa.csv", index=False)
    imp.to_csv(tablas / "importancia_permutacion_gb.csv", index=False)
    LOGGER.info("\n%s", ef.round(3).to_string(index=False))
    LOGGER.info("\n%s", imp.round(4).to_string(index=False))


if __name__ == "__main__":
    main()