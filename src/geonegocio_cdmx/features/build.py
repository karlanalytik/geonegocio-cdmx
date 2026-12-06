"""Variables por AGEB: composición de la población (Censo 2020) y conteo de salones (DENUE)."""

import numpy as np
import pandas as pd

TARGET = "n_salones"
GRUPO = "mun"  # municipio/alcaldía (caracteres 3 a 5 de la clave de AGEB)

FEATURES = [
    "log_pob",
    "pct_fem",
    "pct_18ymas",
    "pct_60ymas",
    "graproes",
    "tasa_pea",
    "pct_ocupada",
    "pct_auto",
    "pct_internet",
]


def _div(num: pd.Series, den: pd.Series) -> pd.Series:
    """División segura: denominador 0 o nulo -> NaN."""
    return num / den.where(den > 0)


def build_features(universo: pd.DataFrame) -> pd.DataFrame:
    """Devuelve ageb_key, mun, n_salones y las variables del modelo (sin imputar).

    Solo usa el Censo 2020 (demanda) como explicativas: nada del DENUE entra como feature, así
    que el conteo de salones no puede filtrarse hacia las variables.
    """
    u = universo
    out = pd.DataFrame(
        {
            "ageb_key": u["ageb_key"],
            GRUPO: u["ageb_key"].str[2:5],
            TARGET: u[TARGET].astype(int),
            "pobtot": u["pobtot"],
        }
    )
    out["log_pob"] = np.log1p(u["pobtot"])
    out["pct_fem"] = _div(u["pobfem"], u["pobtot"])
    out["pct_18ymas"] = _div(u["p_18ymas"], u["pobtot"])
    out["pct_60ymas"] = _div(u["p_60ymas"], u["pobtot"])
    out["graproes"] = u["graproes"]
    out["tasa_pea"] = _div(u["pea"], u["p_18ymas"])
    out["pct_ocupada"] = _div(u["pocupada"], u["pea"])
    out["pct_auto"] = _div(u["vph_autom"], u["vivpar_hab"])
    out["pct_internet"] = _div(u["vph_inter"], u["vivpar_hab"])
    return out.reset_index(drop=True)
