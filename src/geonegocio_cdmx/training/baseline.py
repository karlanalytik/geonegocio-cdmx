"""Línea base y modelos de conteo de salones por AGEB, con validación cruzada espacial.

Validación: se deja fuera una alcaldía completa en cada pliegue (leave-one-alcaldía-out), de modo
que el modelo se evalúa en zonas que no vio. Las predicciones fuera de muestra sirven también
para calcular la brecha (esperado - observado) sin sobreajuste.

Uso (desde la raíz del repo)::

    uv run python -m geonegocio_cdmx.training.baseline
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error, mean_poisson_deviance

from geonegocio_cdmx.features.build import FEATURES, GRUPO, TARGET, build_features

LOGGER = logging.getLogger(__name__)
EPS = 1e-6


class ModeloTasa:
    """Línea base: salones por habitante de la ciudad (en entrenamiento) × población del AGEB."""

    def fit(self, X: pd.DataFrame, y: np.ndarray, pob: np.ndarray) -> ModeloTasa:
        self.tasa_ = y.sum() / pob.sum()
        return self

    def predict(self, X: pd.DataFrame, pob: np.ndarray) -> np.ndarray:
        return self.tasa_ * pob


class ModeloNB:
    """Binomial negativa (estima la dispersión); si no converge, cae a Poisson."""

    def fit(self, X: pd.DataFrame, y: np.ndarray, pob: np.ndarray) -> ModeloNB:
        self.mediana_ = X.median()
        self.media_ = X.fillna(self.mediana_).mean()
        self.std_ = X.fillna(self.mediana_).std().replace(0, 1)
        Z = self._z(X)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                res = sm.NegativeBinomial(y, Z).fit(method="bfgs", maxiter=300, disp=0)
                if not np.all(np.isfinite(res.params)):
                    raise ValueError("parámetros no finitos")
                self.familia_ = "binomial_negativa"
            except Exception:  # noqa: BLE001
                res = sm.GLM(y, Z, family=sm.families.Poisson()).fit()
                self.familia_ = "poisson"
        self.res_ = res
        return self

    def _z(self, X: pd.DataFrame) -> np.ndarray:
        # Se acotan las variables estandarizadas a ±3 desviaciones: con enlace log, un AGEB con
        # una variable extrema en una alcaldía no vista puede disparar la predicción (visto:
        # 273 salones esperados contra un máximo observado de 67).
        Z = ((X.fillna(self.mediana_) - self.media_) / self.std_).clip(-3, 3)
        return sm.add_constant(Z, has_constant="add").to_numpy(dtype=float)

    def predict(self, X: pd.DataFrame, pob: np.ndarray) -> np.ndarray:
        n = self._z(X).shape[1]
        params = np.asarray(self.res_.params)[:n]  # descarta el parámetro de dispersión
        return np.exp(np.clip(self._z(X) @ params, -20, 20))


class ModeloGB:
    """Gradient boosting con pérdida de Poisson (maneja nulos de forma nativa)."""

    def __init__(self, seed: int = 42):
        self.seed = seed

    def fit(self, X: pd.DataFrame, y: np.ndarray, pob: np.ndarray) -> ModeloGB:
        self.m_ = HistGradientBoostingRegressor(
            loss="poisson", max_depth=3, learning_rate=0.05, max_iter=300,
            min_samples_leaf=20, random_state=self.seed,
        ).fit(X, y)  # fmt: skip
        return self

    def predict(self, X: pd.DataFrame, pob: np.ndarray) -> np.ndarray:
        return self.m_.predict(X)


class ModeloHurdle:
    """Dos partes: P(y > 0) con regresión logística y E[y | y > 0] con boosting de Poisson.

    La media esperada es p * m. Se prueba porque la binomial negativa espera menos ceros de los
    que hay (142 esperados contra 231 observados en 05/2026).
    """

    def __init__(self, seed: int = 42):
        self.seed = seed

    def fit(self, X: pd.DataFrame, y: np.ndarray, pob: np.ndarray) -> ModeloHurdle:
        self.mediana_ = X.median()
        self.media_ = X.fillna(self.mediana_).mean()
        self.std_ = X.fillna(self.mediana_).std().replace(0, 1)
        self.clf_ = LogisticRegression(max_iter=1000).fit(self._z(X), (y > 0).astype(int))
        pos = y > 0
        self.pos_ = HistGradientBoostingRegressor(
            loss="poisson", max_depth=3, learning_rate=0.05, max_iter=300,
            min_samples_leaf=20, random_state=self.seed,
        ).fit(X[pos], y[pos])  # fmt: skip
        return self

    def _z(self, X: pd.DataFrame) -> np.ndarray:
        return ((X.fillna(self.mediana_) - self.media_) / self.std_).clip(-3, 3).to_numpy()

    def predict(self, X: pd.DataFrame, pob: np.ndarray) -> np.ndarray:
        return self.clf_.predict_proba(self._z(X))[:, 1] * self.pos_.predict(X)


def modelos(seed: int = 42) -> dict:
    return {"tasa_por_habitante": ModeloTasa, "binomial_negativa": ModeloNB,
            "gradient_boosting": lambda: ModeloGB(seed),
            "hurdle": lambda: ModeloHurdle(seed)}  # fmt: skip


def _metricas(y: np.ndarray, mu: np.ndarray) -> dict:
    mu = np.clip(mu, EPS, None)
    return {
        "deviance_poisson": mean_poisson_deviance(y, mu),
        "mae": mean_absolute_error(y, mu),
    }


def cv_por_alcaldia(df: pd.DataFrame, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Devuelve (predicciones fuera de muestra por modelo, métricas por pliegue)."""
    y = df[TARGET].to_numpy()
    pob = df["pobtot"].to_numpy(dtype=float)
    X = df[FEATURES]
    oof = pd.DataFrame(index=df.index, columns=list(modelos(seed)), dtype=float)
    filas = []
    for mun in sorted(df[GRUPO].unique()):
        test = (df[GRUPO] == mun).to_numpy()
        for nombre, fabrica in modelos(seed).items():
            m = fabrica().fit(X[~test], y[~test], pob[~test])
            mu = m.predict(X[test], pob[test])
            oof.loc[test, nombre] = mu
            filas.append({"alcaldia": mun, "modelo": nombre, "n": int(test.sum()),
                          **_metricas(y[test], mu)})  # fmt: skip
    return oof, pd.DataFrame(filas)


def resumen(df: pd.DataFrame, oof: pd.DataFrame) -> pd.DataFrame:
    """Métricas globales fuera de muestra, sobre todos los AGEBs."""
    y = df[TARGET].to_numpy()
    filas = [{"modelo": c, **_metricas(y, oof[c].to_numpy())} for c in oof.columns]
    return pd.DataFrame(filas).sort_values("deviance_poisson").reset_index(drop=True)


def main() -> None:
    from geonegocio_cdmx.config import load_config

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config()
    raiz = cfg["paths"]["processed"].parent.parent
    universo = pd.read_parquet(cfg["paths"]["processed"] / "universo_modelo_2026-05.parquet")
    df = build_features(universo)
    oof, por_fold = cv_por_alcaldia(df, cfg["seed"])
    res = resumen(df, oof)

    tablas = raiz / "reports" / "tablas"
    tablas.mkdir(parents=True, exist_ok=True)
    res.to_csv(tablas / "cv_modelos.csv", index=False)
    por_fold.to_csv(tablas / "cv_por_alcaldia.csv", index=False)

    pred_dir = cfg["paths"]["models"].parent / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    out = df[["ageb_key", GRUPO, TARGET, "pobtot"]].join(oof.add_prefix("esperado_"))
    out.to_parquet(pred_dir / "oof_2026-05.parquet", index=False)
    LOGGER.info("\n%s", res.to_string(index=False))


if __name__ == "__main__":
    main()