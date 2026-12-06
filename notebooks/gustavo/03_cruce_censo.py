# %% [markdown]
# # 03. Cruce DENUE (salones) × Censo 2020 por AGEB
# Objetivo: definir el universo de AGEBs (con ceros) y medir la cobertura del cruce.

# %%
from pathlib import Path

import pandas as pd

from geonegocio_cdmx.config import load_config
from geonegocio_cdmx.etl.censo import leer_censo_ageb

cfg = load_config()
RAW_CENSO = cfg["paths"]["raw"] / "censo" / "2020" / "conjunto_de_datos_ageb_urbana_09_cpv2020.csv"
DENUE = cfg["paths"]["processed"] / "ageb_salones_2026-05.parquet"
assert RAW_CENSO.exists(), "Falta el Censo: uv run python -m geonegocio_cdmx.etl.download --alcance censo"

# %%
salones = pd.read_parquet(DENUE)
print(salones.columns.tolist())  # <- revisa cómo se llaman la clave de AGEB y el conteo
print(salones.head(3))

# %% Ajusta estos dos nombres según la salida anterior
KEY_DENUE = "agebkey"  # clave de 13 caracteres en el parquet del DENUE
COL_N = "n_salones"  # conteo de salones por AGEB

# %%
censo = leer_censo_ageb(RAW_CENSO)
print(f"AGEBs urbanas en el Censo: {len(censo):,}")

# %% [markdown]
# ## Universo y cobertura del cruce

# %%
cruce = censo.merge(
    salones[[KEY_DENUE, COL_N]].rename(columns={KEY_DENUE: "ageb_key"}),
    on="ageb_key",
    how="outer",
    indicator=True,
)
print(cruce["_merge"].value_counts())  # both / left_only (Censo sin salones) / right_only (DENUE sin Censo)

# %% [markdown]
# - `left_only`: AGEBs del Censo sin salones -> son los ceros que decidimos incluir.
# - `right_only`: AGEBs del DENUE sin pareja en el Censo (marco 2024 vs Censo 2020): cuántos salones
#   quedan fuera y en qué alcaldías.

# %%
universo = cruce[cruce["_merge"] != "right_only"].copy()
universo[COL_N] = universo[COL_N].fillna(0).astype(int)
universo["mun"] = universo["ageb_key"].str[2:5]

huerfanos = cruce[cruce["_merge"] == "right_only"]
print(f"Salones en AGEBs sin pareja en el Censo: {huerfanos[COL_N].sum():,.0f}")
print(f"Universo del modelo: {len(universo):,} AGEBs, {(universo[COL_N] == 0).mean():.1%} con cero salones")
print(f"AGEBs con pobtot nula (suprimida): {universo['pobtot'].isna().sum()}")
print(universo["pobtot"].describe())

# %%
out = Path(cfg["paths"]["processed"]) / "universo_agebs_2026-05.parquet"
universo.drop(columns="_merge").to_parquet(out, index=False)
print("Guardado:", out)

z = universo[universo["n_salones"] == 0]
print(len(z), (z["pobtot"] == 0).sum(), (z["pobtot"] < 500).sum())
print(universo.loc[universo["pobtot"] == 0].shape[0])