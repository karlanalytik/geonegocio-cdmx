"""Intervalos conformales y brecha por AGEB.

Se usa *split conformal* con calibración leave-one-alcaldía-out: los cuantiles con los que se
arma el intervalo de una alcaldía salen solo de los residuos de las otras 15, que a su vez son
predicciones fuera de muestra. Así la cobertura que se reporta es honesta (ninguna alcaldía
participa en su propia calibración).

Puntaje de no conformidad: s = (y - mu) / sqrt(mu + 1), un residuo escalado que crece con el
nivel esperado (en conteos, la varianza crece con la media). El intervalo para y es
[mu + q_lo * sqrt(mu + 1), mu + q_hi * sqrt(mu + 1)], recortado en 0.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ALCALDIAS = {
    "002": "Azcapotzalco", "003": "Coyoacán", "004": "Cuajimalpa", "005": "Gustavo A. Madero",
    "006": "Iztacalco", "007": "Iztapalapa", "008": "Magdalena Contreras", "009": "Milpa Alta",
    "010": "Álvaro Obregón", "011": "Tláhuac", "012": "Tlalpan", "013": "Xochimilco",
    "014": "Benito Juárez", "015": "Cuauhtémoc", "016": "Miguel Hidalgo",
    "017": "Venustiano Carranza",
}  # fmt: skip


def puntaje(y: np.ndarray, mu: np.ndarray) -> np.ndarray:
    return (y - mu) / np.sqrt(mu + 1.0)


def _cuantil(s: np.ndarray, q: float) -> float:
    """Cuantil con la corrección de muestra finita de conformal."""
    n = len(s)
    nivel = min(1.0, np.ceil((n + 1) * q) / n)
    return float(np.quantile(s, nivel, method="higher"))


def intervalos(
    df: pd.DataFrame, col_mu: str, alpha: float = 0.2, grupo: str = "mun", y: str = "n_salones"
) -> pd.DataFrame:
    """Agrega ``lo`` y ``hi`` (intervalo al 1 - alpha) con calibración leave-one-alcaldía-out."""
    out = df.copy()
    s = puntaje(df[y].to_numpy(), df[col_mu].to_numpy())
    lo = np.empty(len(df))
    hi = np.empty(len(df))
    for g in df[grupo].unique():
        test = (df[grupo] == g).to_numpy()
        cal = s[~test]
        q_lo = -_cuantil(-cal, 1 - alpha / 2)  # cola inferior (cuantil alpha/2 de cal)
        q_hi = _cuantil(cal, 1 - alpha / 2)  # cola superior
        mu = df.loc[test, col_mu].to_numpy()
        sd = np.sqrt(mu + 1.0)
        lo[test] = np.clip(mu + q_lo * sd, 0, None)
        hi[test] = mu + q_hi * sd
    out["lo"], out["hi"] = lo, hi
    return out


def brecha(df: pd.DataFrame, col_mu: str, y: str = "n_salones") -> pd.DataFrame:
    """Brecha = esperado - observado; ``candidata`` si lo observado queda bajo el límite inferior."""
    out = df.copy()
    out["esperado"] = out[col_mu]
    out["brecha"] = out["esperado"] - out[y]
    out["candidata"] = out[y] < out["lo"]
    return out


def cobertura(df: pd.DataFrame, grupo: str = "mun", y: str = "n_salones") -> pd.DataFrame:
    """Cobertura empírica del intervalo, global y por alcaldía."""
    dentro = (df[y] >= df["lo"]) & (df[y] <= df["hi"])
    por = dentro.groupby(df[grupo]).agg(cobertura="mean", n="size").reset_index()
    total = pd.DataFrame({grupo: ["TOTAL"], "cobertura": [dentro.mean()], "n": [len(df)]})
    return pd.concat([por, total], ignore_index=True)
