"""Variables por AGEB: composición de la población (Censo 2020) y conteo de salones (DENUE)."""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)

UNIVERSO = "universo_agebs_2026-05.parquet"  # salida de etl.universo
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
    # denominador de los vph_*: total de viviendas particulares habitadas (``tvivparhab``);
    # ``vivpar_hab`` excluye las que no tienen información de ocupantes
    viv = u["tvivparhab"] if "tvivparhab" in u.columns else u["vivpar_hab"]
    out["pct_auto"] = _div(u["vph_autom"], viv)
    out["pct_internet"] = _div(u["vph_inter"], viv)
    return out.reset_index(drop=True)


def cargar_universo(ruta: Path) -> pd.DataFrame:
    """Lee el universo por AGEB de ``etl.universo`` (GeoParquet) sin geometría y sin las AGEB
    sin población, con la clave renombrada a ``ageb_key``."""
    u = pd.read_parquet(ruta)
    u = u.drop(columns=[c for c in ("geometry",) if c in u.columns])
    u = u.rename(columns={"agebkey": "ageb_key"})
    if "sin_poblacion" in u.columns:
        u = u[~u["sin_poblacion"].astype(bool)]
    return u.reset_index(drop=True)


def cargar_base(ruta: Path) -> pd.DataFrame:
    """Universo -> variables del modelo, sin AGEB con alguna variable faltante (se reportan)."""
    df = build_features(cargar_universo(ruta))
    completas = df[FEATURES].notna().all(axis=1)
    if not completas.all():
        LOGGER.warning("Se excluyen %d AGEB con variables faltantes", int((~completas).sum()))
    LOGGER.info("Base del modelo: %d AGEB (%.1f%% sin salones)", int(completas.sum()),
                100 * float((df.loc[completas, TARGET] == 0).mean()))  # fmt: skip
    return df[completas].reset_index(drop=True)