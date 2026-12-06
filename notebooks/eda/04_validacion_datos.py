# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # EDA 04 · Validación de los datos: de las descargas a la tabla por AGEB
#
# **Pregunta.** ¿De dónde viene cada dato que usará el modelo, qué reglas de calidad pasó y
# cuánto se pierde al unir las fuentes? Antes de modelar hay que poder responder, con cifras,
# qué contiene la tabla por AGEB y qué quedó fuera.
#
# **Datos.** Tres fuentes del INEGI unidas por `agebkey` (entidad + municipio + localidad +
# AGEB, 13 caracteres):
#
# | Fuente | Aporta | Módulo |
# |---|---|---|
# | DENUE (CDMX completa, 8 ediciones) | la oferta: salones observados | `etl.download`, `etl.denue` |
# | Censo de Población y Vivienda 2020 | la demanda: perfil de la población | `etl.censo` |
# | Marco Geoestadístico 2020 | el polígono de cada AGEB | `etl.ageb` |
#
# Las cifras de corte transversal usan la edición de referencia de la DENUE
# (`denue.edicion_referencia` en `config.yaml`).
#
# **Cómo reproducir** (desde la raíz del repo):
#
# ```bash
# uv run python -m geonegocio_cdmx.etl.download
# uv run python -m geonegocio_cdmx.etl.denue
# uv run python -m geonegocio_cdmx.etl.censo
# uv run python -m geonegocio_cdmx.etl.ageb
# uv run python -m geonegocio_cdmx.etl.universo
# ```
#
# Este notebook no transforma datos: lee los manifiestos de descarga, las cifras control que
# escribe cada ETL en `reports/tablas/` y sus salidas en `data/processed/`. Las figuras se
# guardan en `reports/figures/eda/` y las tablas en `reports/tablas/eda/`.
#
# **Estructura.**
# 1. Inventario de descargas
# 2. DENUE: cifras control por edición
# 3. Censo 2020: cobertura y valores suprimidos
# 4. Marco geoestadístico: polígonos y punto en polígono
# 5. Cruce entre fuentes: qué tiene pareja
# 6. Tabla por AGEB: el universo del modelo
# 7. Conclusiones e implicaciones para el modelo

# %%
import json

import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import Markdown, display
from matplotlib.ticker import MaxNLocator

from geonegocio_cdmx.config import load_config
from geonegocio_cdmx.etl.denue import SCIAN_SALONES, cargar_edicion
from geonegocio_cdmx.utils.graficas import (
    COLORES,
    aplicar_estilo,
    formato_miles,
    guardar_figura,
    guardar_tabla,
)

cfg = load_config()
REF = cfg["denue"]["edicion_referencia"]
ANIO_CENSO = cfg["censo"]["anio"]
VERSION_MARCO = cfg["marco"]["version"]
RAW, PROCESADOS = cfg["paths"]["raw"], cfg["paths"]["processed"]
TABLAS = cfg["paths"]["reports"] / "tablas"

aplicar_estilo()
pd.set_option("display.max_colwidth", 90)


def md(texto: str) -> None:
    """Muestra texto Markdown generado con los datos."""
    display(Markdown(texto))


def con_miles(df: pd.DataFrame, decimales: int = 0):
    """Tabla con separador de miles; solo cambia la presentación."""
    return df.style.format(precision=decimales, thousands=",")


def cifras(nombre: str) -> pd.Series:
    """Primera fila de una tabla de cifras control de ``reports/tablas/`` (enteros como enteros)."""
    tabla = pd.read_csv(TABLAS / f"{nombre}.csv", dtype={"edicion_denue": str})
    return tabla.astype(object).iloc[0]


# %% [markdown]
# ## 1. Inventario de descargas
#
# Cada descarga deja un `manifest.json` con la URL, la fecha y el sha256 del zip. Es la
# evidencia de qué edición exacta de cada fuente usa el proyecto: si el INEGI reemplaza un
# archivo, el hash deja de coincidir.

# %%
MANIFIESTOS = {
    "DENUE": RAW / "denue_cdmx" / "manifest.json",
    "Censo 2020": RAW / "censo" / "manifest.json",
    "Marco geoestadístico": RAW / "marco" / "manifest.json",
}

filas = []
for fuente, ruta in MANIFIESTOS.items():
    for entrada in json.loads(ruta.read_text(encoding="utf-8")):
        filas.append(
            {
                "fuente": fuente,
                "edicion": entrada["edicion"],
                "descargado_utc": entrada["descargado_utc"][:10],
                "archivos": len(entrada["archivos"]),
                "mb": sum(a["bytes"] for a in entrada["archivos"]) / 1e6,
                "sha256_zip": entrada["zip_sha256"][:12] + "…",
                "url": entrada["url"],
            }
        )
inventario = pd.DataFrame(filas).sort_values(["fuente", "edicion"]).reset_index(drop=True)
guardar_tabla(inventario, "04_inventario_descargas")
con_miles(inventario.drop(columns="url"), decimales=1)

# %%
por_fuente = inventario.groupby("fuente").agg(descargas=("edicion", "size"), mb=("mb", "sum"))
md(
    f"Se hicieron **{len(inventario)} descargas** del INEGI "
    f"(**{inventario['mb'].sum() / 1e3:.1f} GB** de archivos extraídos): "
    + "; ".join(
        f"{fuente}: {int(fila['descargas'])} ({fila['mb']:,.0f} MB)"
        for fuente, fila in por_fuente.iterrows()
    )
    + "."
)

# %% [markdown]
# **Conclusión 1.** Todas las fuentes vienen de descargas registradas con URL, fecha y hash.
# Las URLs se generan desde `config.yaml`, así que otra persona puede reproducir exactamente
# los mismos archivos y comprobarlos contra el manifiesto.
#
# ## 2. DENUE: cifras control por edición
#
# `etl.denue` homologa cada edición y la detiene si trae otra entidad, `id` o `clee`
# repetidos o claves de AGEB incompletas. Las coordenadas fuera de la CDMX y las `fecha_alta`
# sin formato se cuentan, pero no se borran: el conteo por AGEB usa `agebkey`. El detalle de la
# calidad del directorio está en el EDA 01.

# %%
denue = pd.read_csv(TABLAS / "cifras_control_denue_cdmx.csv", dtype={"edicion": str})
denue = denue.set_index("edicion")
con_miles(denue)

# %%
fig, ax = plt.subplots(1, 2, figsize=(13, 3.6))
ax[0].bar(denue.index, denue["registros"], color=COLORES["gris"])
ax[0].set_title("Establecimientos por edición (CDMX, todos los sectores)")
ax[1].bar(denue.index, denue["salones"], color=COLORES["acento"])
ax[1].set_title("Salones de belleza (SCIAN 812110) por edición")
for a in ax:
    formato_miles(a)
    a.tick_params(axis="x", rotation=45)
plt.tight_layout()
guardar_figura(fig, "04_denue_ediciones")
plt.show()

# %%
ref = denue.loc[REF]
md(
    f"En la edición de referencia **{REF}** hay **{ref['registros']:,} establecimientos** y "
    f"**{ref['salones']:,} salones** en {ref['agebs_con_salones']:,} AGEBs. En las "
    f"{len(denue)} ediciones, las coordenadas fuera del rectángulo de la CDMX suman "
    f"{denue['coordenadas_invalidas'].sum():,} y las `fecha_alta` sin formato "
    f"{denue['fecha_alta_invalida'].sum():,}: ninguna edición se detuvo por las reglas DQ."
)

# %% [markdown]
# **Conclusión 2.** Las ocho ediciones pasan las reglas estructurales y las fallas que solo se
# cuentan son mínimas. El salto de salones entre 05/2024 y 05/2025 es un cambio de cobertura
# del directorio (lote del Censo Económico 2024, EDA 01), no un auge de aperturas; por eso el
# modelo usa una sola edición de referencia.
#
# ## 3. Censo 2020: cobertura y valores suprimidos
#
# `etl.censo` conserva la fila resumen de cada AGEB urbana y la detiene si no hay AGEBs, si
# trae otra entidad o si `agebkey` se repite o viene incompleta. El INEGI suprime con `*` los
# valores que podrían identificar a pocas personas; quedan nulos y se cuentan.

# %%
c_censo = cifras("cifras_control_censo_ageb")
censo = pd.read_parquet(PROCESADOS / f"censo_ageb_{ANIO_CENSO}.parquet")
indicadores = [c for c in censo.columns if c != "agebkey"]
suprimidos = (
    censo[indicadores].isna().sum().rename("agebs_con_valor_suprimido").rename_axis("indicador")
)
guardar_tabla(suprimidos.to_frame(), "04_censo_suprimidos")

fig, ax = plt.subplots(figsize=(8, 3.8))
orden = suprimidos.sort_values()
ax.barh(orden.index, orden.values, color=COLORES["secundario"])
for i, v in enumerate(orden.values):
    ax.text(v, i, f" {v}", va="center", fontsize=9)
ax.set_title(f"AGEBs con el indicador suprimido (de {len(censo):,})")
ax.xaxis.set_major_locator(MaxNLocator(integer=True))
ax.grid(axis="y", visible=False)
plt.tight_layout()
guardar_figura(fig, "04_censo_suprimidos")
plt.show()

md(
    f"El Censo trae **{c_censo['agebs']:,} AGEBs urbanas** con "
    f"**{c_censo['pobtot_agebs']:,} habitantes**, el **{c_censo['cobertura_pobtot_pct']} %** de "
    f"la población de la CDMX ({c_censo['pobtot_entidad']:,}); el resto vive en localidades "
    f"rurales. Hay {c_censo['valores_suprimidos']} valores suprimidos en "
    f"{c_censo['agebs_con_suprimidos']} AGEBs y {c_censo['agebs_sin_poblacion']} AGEBs sin "
    "población."
)

con_suprimido = censo[indicadores].isna().any(axis=1)
md(
    f"Las AGEBs con algún valor suprimido tienen una mediana de "
    f"**{censo.loc[con_suprimido, 'pobtot'].median():,.0f} habitantes**, contra "
    f"{censo.loc[~con_suprimido, 'pobtot'].median():,.0f} en el resto; `pobtot` tiene "
    f"{censo['pobtot'].isna().sum()} valores suprimidos."
)

# %% [markdown]
# **Conclusión 3.** El Censo urbano cubre prácticamente a toda la población, así que las
# variables de demanda describen a casi toda la ciudad. Los valores suprimidos se concentran
# en pocas AGEBs casi sin habitantes y `pobtot` nunca se suprime: el modelo puede usar la
# población como exposición en todas las AGEBs.
#
# ## 4. Marco geoestadístico: polígonos y punto en polígono
#
# `etl.ageb` usa la versión 2020 del marco (la del Censo) y conserva la capa de AGEBs urbanas.
# Se guarda en WGS84 (`EPSG:4326`) y el área se calcula en UTM 14N (`EPSG:32614`). Con los
# polígonos se puede comprobar algo que las claves solas no dicen: si las coordenadas de cada
# establecimiento caen dentro de la AGEB que indica su `agebkey`.

# %%
c_marco = cifras("cifras_control_marco_ageb")
punto = pd.Series(
    {
        "Dentro de su AGEB": c_marco["punto_en_su_ageb"],
        "En otra AGEB urbana": c_marco["punto_en_otra_ageb"],
        "Fuera de las AGEBs urbanas": c_marco["punto_fuera_de_agebs_urbanas"],
    },
    name="establecimientos",
).rename_axis("resultado")
guardar_tabla(punto.to_frame(), "04_punto_en_poligono")

fig, ax = plt.subplots(figsize=(9, 2.6))
colores = [COLORES["secundario"], COLORES["terciario"], COLORES["acento"]]
ax.barh(punto.index[::-1], punto.values[::-1], color=colores[::-1])
for i, v in enumerate(punto.values[::-1]):
    pct = 100 * v / punto.sum()
    ax.text(v, i, f" {v:,} ({pct:.2f} %)" if pct >= 0.01 else f" {v:,} (<0.01 %)", va="center")
ax.set_xscale("log")
ax.set_title(f"¿El punto del establecimiento cae en la AGEB de su clave? (DENUE {REF})")
ax.set_xlabel("Establecimientos (escala logarítmica)")
ax.grid(axis="y", visible=False)
plt.tight_layout()
guardar_figura(fig, "04_punto_en_poligono")
plt.show()

md(
    f"El marco tiene **{c_marco['agebs_marco']:,} AGEBs urbanas** ({c_marco['area_km2']:,.0f} km²). "
    f"De {c_marco['establecimientos_con_coordenadas']:,} establecimientos con polígono y "
    f"coordenadas, el **{c_marco['punto_en_su_ageb_pct']} %** cae dentro de la AGEB de su clave."
)

# %% [markdown]
# ¿Qué tan lejos de su AGEB quedan los que caen en otra? Se mide la distancia del punto al
# polígono de su propia AGEB en UTM 14N (metros).

# %%
marco = gpd.read_parquet(PROCESADOS / f"marco_ageb_{VERSION_MARCO}.parquet")
denue_ref = cargar_edicion(REF, ["agebkey", "codigo_act", "latitud", "longitud"], cfg)
urbanos = denue_ref[denue_ref["agebkey"].isin(marco["agebkey"])].dropna(
    subset=["latitud", "longitud"]
)
puntos = gpd.GeoDataFrame(
    {"agebkey": urbanos["agebkey"].to_numpy()},
    geometry=gpd.points_from_xy(urbanos["longitud"], urbanos["latitud"]),
    crs="EPSG:4326",
)
unidos = gpd.sjoin(puntos, marco[["agebkey", "geometry"]], how="left", predicate="within")
unidos = unidos[~unidos.index.duplicated()]
en_otra = unidos[
    unidos["agebkey_right"].notna() & unidos["agebkey_left"].ne(unidos["agebkey_right"])
]
poligonos = marco.set_index("agebkey").to_crs("EPSG:32614").geometry
distancia = en_otra.to_crs("EPSG:32614").apply(
    lambda r: r.geometry.distance(poligonos[r["agebkey_left"]]), axis=1
)
md(
    f"De los {len(en_otra):,} establecimientos en otra AGEB, la mitad está a "
    f"**{distancia.median():.0f} m o menos** del polígono de su AGEB y el "
    f"**{100 * distancia.le(50).mean():.0f} %** a menos de 50 m: son puntos en el borde."
)

# %% [markdown]
# **Conclusión 4.** Clave y coordenadas del DENUE son consistentes: casi todos los pocos
# puntos en otra AGEB están en el borde con su propia AGEB. Como el conteo por AGEB usa `agebkey` y no las
# coordenadas, esos casos no cambian la variable respuesta.
#
# ## 5. Cruce entre fuentes: qué tiene pareja
#
# Las tres fuentes no tienen exactamente las mismas AGEBs. La DENUE registra negocios también
# en localidades rurales; el Censo urbano y la capa urbana del marco, no.

# %%
c_cruce = cifras("cifras_control_cruce_denue_censo")
c_univ = cifras("cifras_control_universo_agebs")
agebs = pd.Series(
    {
        f"DENUE {REF} (AGEBs con algún establecimiento)": c_cruce["agebs_denue"],
        f"Censo {ANIO_CENSO} (AGEBs urbanas)": c_cruce["agebs_censo"],
        f"Marco {VERSION_MARCO} (AGEBs urbanas con polígono)": c_marco["agebs_marco"],
        "DENUE y Censo": c_cruce["agebs_en_ambos"],
        "Universo: Censo y polígono": c_univ["agebs_universo"],
    },
    name="agebs",
).rename_axis("conjunto")
salones = pd.Series(
    {
        f"Salones en la DENUE {REF}": c_univ["salones_denue"],
        "En AGEBs sin Censo (rurales)": c_cruce["salones_sin_censo"],
        "En AGEBs con Censo sin polígono": c_univ["salones_fuera_del_universo"]
        - c_cruce["salones_sin_censo"],
        "Dentro del universo": c_univ["salones_universo"],
    },
    name="salones",
).rename_axis("concepto")
guardar_tabla(agebs.to_frame(), "04_cruce_agebs")
guardar_tabla(salones.to_frame(), "04_cruce_salones")

fig, ax = plt.subplots(1, 2, figsize=(14, 3.8), gridspec_kw={"width_ratios": [1.2, 1]})
color_agebs = [COLORES["gris"]] * 4 + [COLORES["acento"]]
ax[0].barh(agebs.index[::-1], agebs.values[::-1], color=color_agebs[::-1])
for i, v in enumerate(agebs.values[::-1]):
    ax[0].text(v, i, f" {v:,}", va="center", fontsize=9)
ax[0].set_xlim(0, agebs.max() * 1.15)
ax[0].set_title("AGEBs por fuente y en el cruce")
color_salones = [COLORES["gris"], COLORES["terciario"], COLORES["terciario"], COLORES["acento"]]
ax[1].barh(salones.index[::-1], salones.values[::-1], color=color_salones[::-1])
for i, v in enumerate(salones.values[::-1]):
    ax[1].text(v, i, f" {v:,}", va="center", fontsize=9)
ax[1].set_xscale("log")
ax[1].set_title("¿Dónde quedan los salones? (escala logarítmica)")
for a in ax:
    a.grid(axis="y", visible=False)
plt.tight_layout()
guardar_figura(fig, "04_cruce_fuentes")
plt.show()

md(
    f"{c_cruce['agebs_solo_denue']} AGEBs de la DENUE no tienen Censo urbano: concentran "
    f"{c_cruce['establecimientos_sin_censo']:,} establecimientos "
    f"({c_cruce['establecimientos_sin_censo_pct']} %). En sentido inverso, "
    f"{c_cruce['agebs_solo_censo_con_poblacion']} AGEBs del Censo con población no tienen "
    f"ningún establecimiento en la DENUE, y {c_univ['agebs_censo_sin_poligono']} AGEBs del "
    f"Censo ({c_univ['pobtot_excluida']:,} habitantes) no tienen polígono urbano."
)

# %% [markdown]
# **Conclusión 5.** Las AGEBs sin pareja son pocas y explicables. Las de la DENUE sin Censo
# son todas de localidades rurales del sur y el poniente (sobre todo Milpa Alta, Tlalpan y
# Xochimilco; también Tláhuac, Magdalena Contreras, Cuajimalpa y Álvaro Obregón), y las dos del
# Censo sin polígono son AGEBs urbanas que el marco clasifica como rurales. El universo conserva
# el 99.84 % de los salones; el modelo no dirá nada de las zonas rurales y así se declara en el
# reporte.
#
# ## 6. Tabla por AGEB: el universo del modelo
#
# `etl.universo` une las tres fuentes: una fila por AGEB urbana con Censo y polígono,
# `n_salones = 0` donde no hay salones (ceros reales), los indicadores del Censo y dos marcas
# que no descartan AGEBs (`sin_poblacion`, `con_suprimidos`). Aquí se verifican de nuevo sus
# reglas DQ sobre el archivo final.

# %%
universo = gpd.read_parquet(PROCESADOS / f"universo_agebs_{REF}.parquet")
salones_ageb = pd.read_parquet(PROCESADOS / f"ageb_salones_{REF}.parquet")
fuera = salones_ageb.loc[~salones_ageb["agebkey"].isin(universo["agebkey"]), "n_salones"].sum()
verificaciones = pd.Series(
    {
        "agebkey única": universo["agebkey"].is_unique,
        "agebkey de 13 caracteres": universo["agebkey"].str.len().eq(13).all(),
        "CRS = EPSG:4326": universo.crs.to_epsg() == 4326,
        "geometrías válidas": bool(universo.is_valid.all()),
        "n_salones sin nulos ni negativos": bool(universo["n_salones"].ge(0).all()),
        "salones dentro + fuera = DENUE": universo["n_salones"].sum() + fuera
        == salones_ageb["n_salones"].sum(),
    },
    name="cumple",
).rename_axis("regla")
assert verificaciones.all(), verificaciones[~verificaciones]
verificaciones.to_frame()

# %%
columnas = universo.drop(columns="geometry")
resumen = pd.DataFrame(
    {
        "tipo": columnas.dtypes.astype(str),
        "nulos": columnas.isna().sum(),
        "min": columnas.select_dtypes("number").min(),
        "mediana": columnas.select_dtypes("number").median(),
        "max": columnas.select_dtypes("number").max(),
    }
).rename_axis("columna")
guardar_tabla(resumen, "04_resumen_universo")
con_miles(resumen, decimales=2)

# %%
universo["grupo"] = "Con salones"
universo.loc[universo["n_salones"].eq(0), "grupo"] = "Sin salones (cero real)"
universo.loc[universo["sin_poblacion"], "grupo"] = "Sin población"
colores_grupo = {
    "Con salones": COLORES["gris_claro"],
    "Sin salones (cero real)": COLORES["acento"],
    "Sin población": COLORES["tinta"],
}
excluidos = denue_ref[
    denue_ref["codigo_act"].eq(SCIAN_SALONES) & ~denue_ref["agebkey"].isin(universo["agebkey"])
]

fig, ax = plt.subplots(figsize=(8, 9))
for grupo, color in colores_grupo.items():
    universo[universo["grupo"].eq(grupo)].plot(ax=ax, color=color, edgecolor="white", linewidth=0.1)
ax.scatter(excluidos["longitud"], excluidos["latitud"], s=12, color=COLORES["terciario"], zorder=3)
etiquetas = [f"{g} ({universo['grupo'].eq(g).sum():,} AGEBs)" for g in colores_grupo]
etiquetas.append(f"Salones fuera del universo ({len(excluidos)})")
marcas = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colores_grupo.values()]
marcas.append(plt.Line2D([], [], marker="o", ls="", color=COLORES["terciario"]))
ax.legend(marcas, etiquetas, loc="lower left", fontsize=9)
ax.set_title(f"Universo del modelo: {len(universo):,} AGEBs urbanas (DENUE {REF})")
ax.set_axis_off()
plt.tight_layout()
guardar_figura(fig, "04_mapa_universo")
plt.show()

ALCALDIAS = {
    "002": "Azcapotzalco", "003": "Coyoacán", "004": "Cuajimalpa", "005": "Gustavo A. Madero",
    "006": "Iztacalco", "007": "Iztapalapa", "008": "Magdalena Contreras", "009": "Milpa Alta",
    "010": "Álvaro Obregón", "011": "Tláhuac", "012": "Tlalpan", "013": "Xochimilco",
    "014": "Benito Juárez", "015": "Cuauhtémoc", "016": "Miguel Hidalgo",
    "017": "Venustiano Carranza",
}  # fmt: skip
ceros = (
    universo.assign(alcaldia=universo["cve_mun"].map(ALCALDIAS), cero=universo["n_salones"].eq(0))
    .groupby("alcaldia")
    .agg(agebs=("cero", "size"), agebs_sin_salones=("cero", "sum"))
    .assign(pct_sin_salones=lambda d: (100 * d["agebs_sin_salones"] / d["agebs"]).round(1))
    .sort_values("pct_sin_salones", ascending=False)
)
guardar_tabla(ceros, "04_ceros_por_alcaldia")
display(con_miles(ceros, decimales=1))

sin_poblacion_con_salones = int((universo["sin_poblacion"] & universo["n_salones"].gt(0)).sum())
md(
    f"El universo tiene **{len(universo):,} AGEBs**: {c_univ['agebs_con_salones']:,} con "
    f"salones y {c_univ['agebs_sin_salones']} sin salones. Aparte, "
    f"{c_univ['agebs_sin_poblacion']} AGEBs no tienen población (en el mapa van en su propio "
    f"grupo); {sin_poblacion_con_salones} de ellas sí tienen salones. En promedio hay "
    f"{universo['n_salones'].mean():.1f} salones por AGEB, con "
    f"varianza {universo['n_salones'].var() / universo['n_salones'].mean():.1f} veces la media."
)

# %% [markdown]
# **Conclusión 6.** La tabla final pasa todas sus reglas DQ y cuadra con la DENUE salón por
# salón. Hay AGEBs sin salones en 15 de las 16 alcaldías: pesan más en las del sur (Milpa
# Alta, Xochimilco, Tlalpan), pero también en zonas céntricas como Miguel Hidalgo, y no hay
# ninguna en Benito Juárez. Son parte del fenómeno que hay que modelar, no un defecto de los
# datos. Las AGEBs sin población son pocas y deben tratarse aparte (exposición cero).
#
# ## 7. Conclusiones e implicaciones para el modelo
#
# 1. **Trazabilidad.** Cada fuente tiene URL, fecha y hash registrados; el pipeline completo se
#    reproduce con cinco comandos y cada paso deja cifras control en `reports/tablas/`.
# 2. **Calidad.** Ninguna fuente rompió las reglas estructurales (claves únicas y completas,
#    entidad correcta, geometrías válidas). Las fallas que solo se cuentan son marginales.
# 3. **Cobertura.** El universo conserva el 99.84 % de los salones y el 99.3 % de la población
#    del Censo vive en AGEBs urbanas. Lo que queda fuera es rural y se declara como límite.
# 4. **Consistencia espacial.** El 99.86 % de los establecimientos cae dentro de la AGEB de su
#    clave: `agebkey` es una llave confiable para contar oferta por AGEB.
# 5. **Para el modelado.** La variable respuesta (`n_salones`) es un conteo sobredisperso con
#    ceros reales; `pobtot` sirve como exposición; las AGEBs `sin_poblacion` y
#    `con_suprimidos` necesitan una decisión explícita (excluir, imputar o modelar aparte);
#    `cve_mun` permite la validación cruzada por alcaldía.
