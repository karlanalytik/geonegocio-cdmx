"""Sensibilidad del boosting a sus hiperparámetros (no es una búsqueda para elegir el modelo).

El modelo final usa hiperparámetros fijos (profundidad 3, tasa de aprendizaje 0.05, 300
iteraciones). Aquí se repite la validación dejando fuera una alcaldía con una malla pequeña para
mostrar que el resultado no depende de esa elección. Como la malla se evalúa con la misma
validación que se reporta, no se usa para escoger la mejor combinación: eso sería ajustar contra
el conjunto de evaluación.

Uso (desde la raíz del repo; requiere ``etl.universo``)::

    uv run python -m geonegocio_cdmx.evaluation.sensibilidad

Escribe ``reports/tablas/sensibilidad_boosting.csv``.
"""

from __future__ import annotations

import itertools
import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from geonegocio_cdmx.features.build import FEATURES, GRUPO, TARGET, UNIVERSO, cargar_base
from geonegocio_cdmx.training.baseline import _metricas

LOGGER = logging.getLogger(__name__)

PROFUNDIDAD = (2, 3, 4)
ITERACIONES = (150, 300, 500)
TASA = 0.05
MIN_HOJA = 20


def sensibilidad(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Deviance y MAE fuera de muestra del boosting para cada combinación de la malla."""
    y = df[TARGET].to_numpy()
    X = df[FEATURES]
    filas = []
    for prof, iters in itertools.product(PROFUNDIDAD, ITERACIONES):
        oof = np.empty(len(df))
        for mun in sorted(df[GRUPO].unique()):
            test = (df[GRUPO] == mun).to_numpy()
            m = HistGradientBoostingRegressor(
                loss="poisson", max_depth=prof, learning_rate=TASA, max_iter=iters,
                min_samples_leaf=MIN_HOJA, random_state=seed,
            ).fit(X[~test], y[~test])  # fmt: skip
            oof[test] = m.predict(X[test])
        filas.append({"max_depth": prof, "max_iter": iters, **_metricas(y, oof)})
    return pd.DataFrame(filas)


def main() -> None:
    from geonegocio_cdmx.config import load_config

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config()
    proc = cfg["paths"]["processed"]
    df = cargar_base(proc / UNIVERSO)
    res = sensibilidad(df, cfg["seed"])
    tablas = proc.parent.parent / "reports" / "tablas"
    tablas.mkdir(parents=True, exist_ok=True)
    res.to_csv(tablas / "sensibilidad_boosting.csv", index=False)
    LOGGER.info("\n%s", res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()