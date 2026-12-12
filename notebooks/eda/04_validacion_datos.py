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
# 4. Marco geoestadístico: punto en polígono, validación visual, coordenadas repetidas y
#    efecto de borde
# 5. Cruce entre fuentes: qué tiene pareja
# 6. Tabla por AGEB: el universo del modelo, semejanza entre AGEBs, AGEB contra población y
#    ceros y dispersión
# 7. Propuesta: H3 como malla complementaria
# 8. Conclusiones e implicaciones para el modelo

# %%
import json

import geopandas as gpd
import h3
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from IPython.display import Markdown, display
from matplotlib.ticker import MaxNLocator
from shapely.geometry import Polygon
from sklearn.linear_model import PoissonRegressor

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
denue_ref = cargar_edicion(
    REF, ["agebkey", "codigo_act", "latitud", "longitud", "tipocencom", "nom_cencom"], cfg
)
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
# ### 4.1 Validación visual de los polígonos
#
# Las reglas DQ de `etl.ageb` revisan cada polígono por separado (clave y geometría válida).
# Aquí se revisa la capa completa: que los polígonos no se traslapen, que no tengan huecos ni
# varias partes, cómo se distribuye su área y cómo se ven contra los puntos de la DENUE.

# %%
metrico = marco.to_crs("EPSG:32614")
area_km2 = metrico.area / 1e6
partes = metrico.geometry.apply(lambda g: len(getattr(g, "geoms", [g])))
huecos = metrico.geometry.apply(lambda g: sum(len(p.interiors) for p in getattr(g, "geoms", [g])))
traslape_m2 = max(0.0, metrico.area.sum() - metrico.union_all().area)
topologia = pd.Series(
    {
        "polígonos": len(metrico),
        "polígonos con varias partes": int(partes.gt(1).sum()),
        "polígonos con huecos": int(huecos.gt(0).sum()),
        "área traslapada entre polígonos (m²)": round(traslape_m2, 1),
        "área mínima (km²)": round(area_km2.min(), 4),
        "área mediana (km²)": round(area_km2.median(), 3),
        "área máxima (km²)": round(area_km2.max(), 2),
        "coeficiente de variación del área": round(area_km2.std() / area_km2.mean(), 2),
    },
    name="valor",
).rename_axis("prueba")
guardar_tabla(topologia.to_frame(), "04_topologia_marco")
topologia.to_frame()

# %%
# Acercamiento: la AGEB que recibe más puntos de otras AGEBs, con 700 m alrededor.
foco = en_otra["agebkey_right"].value_counts().index[0]
centro = metrico.loc[marco["agebkey"].eq(foco)].centroid.iloc[0]
xmin, ymin, xmax, ymax = (
    gpd.GeoSeries([centro.buffer(700)], crs="EPSG:32614").to_crs("EPSG:4326").total_bounds
)
alcaldias_contorno = marco.assign(cve_mun=marco["agebkey"].str[2:5]).dissolve("cve_mun").boundary

fig, ax = plt.subplots(1, 3, figsize=(16, 6), gridspec_kw={"width_ratios": [1, 1, 0.9]})
marco.plot(ax=ax[0], facecolor=COLORES["gris_claro"], edgecolor="white", linewidth=0.15)
alcaldias_contorno.plot(ax=ax[0], color=COLORES["tinta"], linewidth=0.5)
ax[0].add_patch(
    plt.Rectangle((xmin, ymin), xmax - xmin, ymax - ymin, fill=False, color=COLORES["acento"])
)
ax[0].set_title(f"{len(marco):,} AGEBs urbanas y alcaldías")
ax[0].set_axis_off()

marco.cx[xmin:xmax, ymin:ymax].boundary.plot(ax=ax[1], color=COLORES["gris"], linewidth=0.8)
cerca = puntos.cx[xmin:xmax, ymin:ymax]
ax[1].scatter(cerca.geometry.x, cerca.geometry.y, s=2, color=COLORES["secundario"], alpha=0.5)
otros = en_otra.cx[xmin:xmax, ymin:ymax]
ax[1].scatter(otros.geometry.x, otros.geometry.y, s=25, color=COLORES["terciario"], zorder=3)
ax[1].set_xlim(xmin, xmax)
ax[1].set_ylim(ymin, ymax)
ax[1].set_title(f"Acercamiento: {len(cerca):,} establecimientos, {len(otros)} en otra AGEB")
ax[1].set_axis_off()

limites = np.logspace(np.log10(area_km2.min()), np.log10(area_km2.max()), 40)
ax[2].hist(area_km2, bins=limites, color=COLORES["secundario"])
ax[2].set_xscale("log")
ax[2].set_title("Área de las AGEBs (km², escala logarítmica)")
ax[2].set_ylabel("AGEBs")
plt.tight_layout()
guardar_figura(fig, "04_poligonos_ageb")
plt.show()

md(
    f"Los {len(marco):,} polígonos son simples (sin varias partes ni huecos) y no se traslapan: "
    f"la suma de sus áreas es igual al área de su unión. El área va de "
    f"{area_km2.min():.3f} a {area_km2.max():.1f} km² (**{area_km2.max() / area_km2.min():,.0f} "
    f"veces**) con una mediana de {area_km2.median():.2f} km². En el acercamiento, los puntos "
    "en otra AGEB (naranja) quedan justo sobre los límites entre AGEBs."
)

# %% [markdown]
# ### 4.2 Coordenadas repetidas
#
# Varias unidades económicas pueden compartir exactamente la misma coordenada. Es legítimo en
# mercados y plazas comerciales (varios locales en un mismo predio), pero también puede indicar
# que el INEGI ubicó el negocio en un punto de referencia y no en su local. Importa para las
# variables de competencia por distancia y para H3 en resolución fina: puntos repetidos se
# tratan como si estuvieran exactamente en el mismo lugar. La columna `tipocencom` de la DENUE
# indica si el establecimiento está en un mercado, plaza o centro comercial.

# %%
coords = denue_ref.dropna(subset=["latitud", "longitud"]).copy()
coords["punto"] = (
    coords["latitud"].round(6).astype(str) + "," + coords["longitud"].round(6).astype(str)
)
coords["en_el_punto"] = coords.groupby("punto")["punto"].transform("size")
coords["compartido"] = coords["en_el_punto"].gt(1)
coords["en_centro_comercial"] = coords["tipocencom"].notna()


def resumen_coordenadas(df: pd.DataFrame) -> dict[str, float]:
    """Cuántos registros comparten coordenada y cuántos de ellos están en centros comerciales."""
    compartidos = df[df["compartido"]]
    return {
        "registros": len(df),
        "puntos_distintos": df["punto"].nunique(),
        "pct_en_coordenada_compartida": 100 * df["compartido"].mean(),
        "pct_compartidos_en_centro_comercial": 100 * compartidos["en_centro_comercial"].mean(),
        "compartidos_fuera_de_centro_comercial": int((~compartidos["en_centro_comercial"]).sum()),
        "max_en_un_punto": int(df["en_el_punto"].max()),
    }


es_salon = coords["codigo_act"].eq(SCIAN_SALONES)
# Para competencia importa si un salón comparte punto con otro salón (no con cualquier negocio).
solo_salones = coords[es_salon].copy()
solo_salones["en_el_punto"] = solo_salones.groupby("punto")["punto"].transform("size")
solo_salones["compartido"] = solo_salones["en_el_punto"].gt(1)
repetidas = pd.DataFrame(
    {
        "Todos los establecimientos": resumen_coordenadas(coords),
        "Salones (con cualquier establecimiento)": resumen_coordenadas(coords[es_salon]),
        "Salones (con otro salón)": resumen_coordenadas(solo_salones),
    }
).T.rename_axis("conjunto")
guardar_tabla(repetidas, "04_coordenadas_repetidas")
display(con_miles(repetidas, decimales=1))

mas_poblados = (
    coords.groupby("punto")
    .agg(
        establecimientos=("punto", "size"),
        salones=("codigo_act", lambda x: int(x.eq(SCIAN_SALONES).sum())),
        pct_en_centro_comercial=("en_centro_comercial", lambda x: 100 * x.mean()),
        tipo=("tipocencom", lambda x: x.mode().iat[0] if x.notna().any() else "(sin dato)"),
        nombre=("nom_cencom", lambda x: x.mode().iat[0] if x.notna().any() else "(sin dato)"),
    )
    .nlargest(10, "establecimientos")
)
guardar_tabla(mas_poblados, "04_coordenadas_mas_repetidas")
con_miles(mas_poblados, decimales=1)

# %%
por_punto = coords.drop_duplicates("punto")["en_el_punto"]
salones_coord = coords[es_salon]
partes_salones = pd.Series(
    {
        "Coordenada propia": int((~salones_coord["compartido"]).sum()),
        "Compartida, en centro comercial o mercado": int(
            (salones_coord["compartido"] & salones_coord["en_centro_comercial"]).sum()
        ),
        "Compartida, fuera de centros comerciales": int(
            (salones_coord["compartido"] & ~salones_coord["en_centro_comercial"]).sum()
        ),
    }
)
fig, ax = plt.subplots(1, 2, figsize=(14, 3.8), gridspec_kw={"width_ratios": [1, 1.1]})
limites = np.logspace(0, np.log10(por_punto.max() + 1), 30)
ax[0].hist(por_punto[por_punto > 1], bins=limites, color=COLORES["secundario"])
ax[0].set_xscale("log")
ax[0].set_yscale("log")
ax[0].set_title("Establecimientos por coordenada compartida")
ax[0].set_xlabel("Establecimientos en el mismo punto (escala logarítmica)")
ax[0].set_ylabel("Puntos (escala logarítmica)")
colores_partes = [COLORES["gris_claro"], COLORES["secundario"], COLORES["terciario"]]
ax[1].barh(partes_salones.index[::-1], partes_salones.values[::-1], color=colores_partes[::-1])
for i, v in enumerate(partes_salones.values[::-1]):
    ax[1].text(v, i, f" {v:,} ({100 * v / partes_salones.sum():.1f} %)", va="center", fontsize=9)
ax[1].set_xlim(0, partes_salones.max() * 1.3)
ax[1].set_title(f"Salones: ¿comparten coordenada con algún negocio? (DENUE {REF})")
ax[1].grid(axis="y", visible=False)
plt.tight_layout()
guardar_figura(fig, "04_coordenadas_repetidas")
plt.show()

todos = repetidas.loc["Todos los establecimientos"]
sal = repetidas.loc["Salones (con cualquier establecimiento)"]
entre_salones = repetidas.loc["Salones (con otro salón)"]
md(
    f"El **{todos['pct_en_coordenada_compartida']:.1f} %** de los establecimientos comparte "
    f"coordenada con otro (hasta {todos['max_en_un_punto']:,.0f} en un mismo punto); de ellos, "
    f"el {todos['pct_compartidos_en_centro_comercial']:.0f} % está en un centro comercial o "
    f"mercado, y los diez puntos con más registros son mercados, plazas comerciales y la Central "
    "de Abasto. De los "
    f"salones, el {sal['pct_en_coordenada_compartida']:.1f} % comparte coordenada con algún "
    f"negocio y **{sal['compartidos_fuera_de_centro_comercial']:,.0f}** lo hacen fuera de "
    "centros comerciales: son candidatos a una ubicación aproximada. Para la competencia importa "
    f"otra cifra: solo el **{entre_salones['pct_en_coordenada_compartida']:.1f} %** de los salones "
    f"comparte punto con otro salón (hasta {entre_salones['max_en_un_punto']:.0f} en un mismo "
    "punto)."
)

# %% [markdown]
# ### 4.3 Efecto de borde con los estados vecinos
#
# La DENUE del proyecto solo cubre la CDMX, pero la competencia y la clientela de una AGEB
# cercana al límite estatal (Estado de México y, al sur, Morelos) cruzan ese límite. Para cada
# AGEB se mide la distancia al límite estatal y qué parte de su entorno a 1 km queda fuera de la
# CDMX: esa parte es competencia que el proyecto no observa.

# %%
limite_estatal = gpd.read_parquet(PROCESADOS / f"marco_entidad_{VERSION_MARCO}.parquet")
limite_metrico = limite_estatal.to_crs("EPSG:32614").geometry.iloc[0]
RADIO_ENTORNO_M = 1_000
entorno = metrico.geometry.buffer(RADIO_ENTORNO_M)
borde = pd.DataFrame(
    {
        "agebkey": marco["agebkey"],
        "distancia_km": metrico.geometry.distance(limite_metrico.boundary) / 1000,
        "pct_entorno_fuera": 100 * entorno.difference(limite_metrico).area / entorno.area,
    }
)
salones_por_ageb = denue_ref.loc[
    denue_ref["codigo_act"].eq(SCIAN_SALONES), "agebkey"
].value_counts()
borde["n_salones"] = borde["agebkey"].map(salones_por_ageb).fillna(0).astype(int)
bandas_km = [-0.001, 0.5, 1, 2, np.inf]
nombres_bandas = ["0 a 0.5 km", "0.5 a 1 km", "1 a 2 km", "más de 2 km"]
borde["banda"] = pd.cut(borde["distancia_km"], bandas_km, labels=nombres_bandas)
por_banda = borde.groupby("banda", observed=False).agg(
    agebs=("agebkey", "size"),
    salones=("n_salones", "sum"),
    pct_entorno_fuera_promedio=("pct_entorno_fuera", "mean"),
    agebs_con_25pct_o_mas_fuera=("pct_entorno_fuera", lambda x: int(x.ge(25).sum())),
)
por_banda["pct_salones"] = 100 * por_banda["salones"] / por_banda["salones"].sum()
guardar_tabla(por_banda.rename_axis("distancia_al_limite_estatal"), "04_efecto_borde")
display(con_miles(por_banda, decimales=1))

mapa_borde = marco.merge(borde[["agebkey", "pct_entorno_fuera"]], on="agebkey")
fig, ax = plt.subplots(figsize=(8, 8.5))
mapa_borde.plot(
    ax=ax,
    column="pct_entorno_fuera",
    cmap="RdPu",
    vmin=0,
    vmax=50,
    linewidth=0,
    legend=True,
    legend_kwds={"shrink": 0.6, "label": "% del entorno a 1 km fuera de la CDMX"},
)
limite_estatal.boundary.plot(ax=ax, color=COLORES["tinta"], linewidth=0.8)
ax.set_title("Efecto de borde: entorno de cada AGEB fuera de la CDMX")
ax.set_axis_off()
plt.tight_layout()
guardar_figura(fig, "04_efecto_borde")
plt.show()

cerca = borde["distancia_km"].le(1)
md(
    f"**{int(cerca.sum()):,} AGEBs ({100 * cerca.mean():.0f} %)** están a 1 km o menos del límite "
    f"estatal y concentran **{int(borde.loc[cerca, 'n_salones'].sum()):,} salones** "
    f"({100 * borde.loc[cerca, 'n_salones'].sum() / borde['n_salones'].sum():.0f} %). En "
    f"**{int(borde['pct_entorno_fuera'].ge(25).sum())} AGEBs** al menos una cuarta parte del "
    "entorno a 1 km queda fuera de la CDMX: ahí la competencia observada subestima la real."
)

# %% [markdown]
# **Conclusión 4.** Clave y coordenadas del DENUE son consistentes: casi todos los pocos
# puntos en otra AGEB están en el borde con su propia AGEB. Como el conteo por AGEB usa
# `agebkey` y no las coordenadas, esos casos no cambian la variable respuesta. La capa del
# marco es topológicamente limpia, pero las AGEBs tienen tamaños muy distintos: el conteo de
# salones depende en parte del área, y eso motiva la propuesta de H3 (sección 7).
#
# Dos cuidados antes de construir variables de competencia: (1) los establecimientos con
# coordenada compartida fuera de centros comerciales pueden tener una ubicación aproximada y
# conviene marcarlos o contarlos por punto, no por distancia exacta; (2) en las AGEBs cercanas
# al límite estatal la competencia observada está incompleta: hay que marcarlas (por ejemplo
# con `pct_entorno_fuera`) o sumar la DENUE del Estado de México en una franja alrededor del
# límite, y comprobar si cambia el ranking de oportunidad ahí.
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
# ### 6.1 ¿Qué tan semejantes son las AGEBs?
#
# Dos preguntas para el modelado: (1) ¿las AGEBs son unidades comparables entre sí? y (2) ¿las
# AGEBs vecinas se parecen más que las lejanas? Si son muy distintas, el conteo de salones
# necesita una exposición (población) y variables de perfil; si las vecinas se parecen, la
# validación cruzada al azar daría métricas optimistas y hay que validar por bloques.
#
# Se excluyen las AGEBs sin población. Los porcentajes de vivienda (`vph_*`) se dividen entre
# `tvivparhab`, el total de viviendas particulares habitadas: según el diccionario del INEGI,
# los `vph_*` incluyen las viviendas sin información de ocupantes, que `vivpar_hab` excluye.

# %%
habitadas = universo[~universo["sin_poblacion"]].copy()
area_hab = habitadas.to_crs("EPSG:32614").area / 1e6
perfil = pd.DataFrame(
    {
        "area_km2": area_hab,
        "pobtot": habitadas["pobtot"],
        "hab_por_km2": habitadas["pobtot"] / area_hab,
        "tvivparhab": habitadas["tvivparhab"],
        "pct_60ymas": 100 * habitadas["p_60ymas"] / habitadas["pobtot"],
        "graproes": habitadas["graproes"],
        "pct_auto": 100 * habitadas["vph_autom"] / habitadas["tvivparhab"],
        "pct_internet": 100 * habitadas["vph_inter"] / habitadas["tvivparhab"],
        "n_salones": habitadas["n_salones"],
    }
)
semejanza = pd.DataFrame(
    {
        "p5": perfil.quantile(0.05),
        "mediana": perfil.median(),
        "p95": perfil.quantile(0.95),
        "cv": perfil.std() / perfil.mean(),
    }
)
semejanza["p95_entre_p5"] = semejanza["p95"] / semejanza["p5"].where(semejanza["p5"] > 0)
mal_denominador = int((habitadas["vph_inter"] > habitadas["vivpar_hab"]).sum())

# Vecindad: AGEBs cuyos polígonos se tocan; pesos estandarizados por fila.
pares = gpd.sjoin(habitadas[["geometry"]], habitadas[["geometry"]], predicate="intersects")
pares = pares[pares.index != pares["index_right"]]
posicion = pd.Series(range(len(habitadas)), index=habitadas.index)
i_ = posicion[pares.index].to_numpy()
j_ = posicion[pares["index_right"]].to_numpy()
generador = np.random.default_rng(cfg["seed"])


def moran(valores: pd.Series, permutaciones: int = 499) -> tuple[float, float]:
    """I de Moran con pesos estandarizados por fila y valor p por permutaciones."""
    x = valores.to_numpy(dtype=float)
    validos = ~np.isnan(x)
    z = np.where(validos, x - np.nanmean(x), 0.0)
    usar = validos[i_] & validos[j_]
    i, j = i_[usar], j_[usar]
    peso = 1 / np.bincount(i, minlength=len(x))[i]

    def indice(zz: np.ndarray) -> float:
        return validos.sum() / peso.sum() * (peso * zz[i] * zz[j]).sum() / (zz[validos] ** 2).sum()

    observado = indice(z)
    simulados = []
    for _ in range(permutaciones):
        zz = z.copy()
        zz[validos] = generador.permutation(z[validos])
        simulados.append(indice(zz))
    return observado, (1 + np.sum(np.array(simulados) >= observado)) / (permutaciones + 1)


alcaldia = habitadas["cve_mun"]
for columna in perfil.columns:
    datos = perfil[columna].dropna()
    grupos = alcaldia[datos.index]
    entre = datos.groupby(grupos).agg(["size", "mean"])
    semejanza.loc[columna, "pct_varianza_por_alcaldia"] = (
        100
        * (entre["size"] * (entre["mean"] - datos.mean()) ** 2).sum()
        / ((datos - datos.mean()) ** 2).sum()
    )
    semejanza.loc[columna, "moran_vecinos"], semejanza.loc[columna, "moran_p"] = moran(
        perfil[columna]
    )
semejanza = semejanza.rename_axis("variable")
guardar_tabla(semejanza.round(3), "04_semejanza_agebs")
con_miles(semejanza, decimales=2)

# %%
graficas = {
    "area_km2": ("Área (km²)", True),
    "pobtot": ("Población", True),
    "hab_por_km2": ("Habitantes por km²", True),
    "graproes": ("Grado promedio de escolaridad", False),
    "pct_auto": ("% de viviendas con automóvil", False),
    "n_salones": ("Salones", False),
}
fig, ax = plt.subplots(2, 3, figsize=(14, 6.5))
for a, (columna, (titulo, logaritmica)) in zip(ax.flat, graficas.items(), strict=True):
    datos = perfil[columna].dropna()
    datos = datos[datos > 0] if logaritmica else datos
    if logaritmica:
        limites = np.logspace(np.log10(datos.min()), np.log10(datos.max()), 40)
    elif columna == "n_salones":
        limites = np.arange(0, datos.max() + 2) - 0.5  # un intervalo por conteo entero
    else:
        limites = 40
    a.hist(datos, bins=limites, color=COLORES["secundario"])
    if logaritmica:
        a.set_xscale("log")
    fila = semejanza.loc[columna]
    a.set_title(f"{titulo}\nI de Moran = {fila['moran_vecinos']:.2f}", fontsize=10)
    a.set_ylabel("AGEBs")
plt.tight_layout()
guardar_figura(fig, "04_semejanza_agebs")
plt.show()

md(
    f"Entre AGEBs habitadas, el área varía **{semejanza.loc['area_km2', 'p95_entre_p5']:.0f} "
    f"veces** entre el percentil 5 y el 95 y la población **"
    f"{semejanza.loc['pobtot', 'p95_entre_p5']:.0f} veces**; el perfil (escolaridad, % con "
    f"automóvil) varía mucho menos ({semejanza.loc['graproes', 'p95_entre_p5']:.1f} y "
    f"{semejanza.loc['pct_auto', 'p95_entre_p5']:.1f} veces). Las alcaldías explican poco de "
    f"esas diferencias (entre {semejanza['pct_varianza_por_alcaldia'].min():.0f} % y "
    f"{semejanza['pct_varianza_por_alcaldia'].max():.0f} % de la varianza), pero las AGEBs "
    f"vecinas sí se parecen: el I de Moran va de "
    f"{semejanza.loc['n_salones', 'moran_vecinos']:.2f} (salones) a "
    f"{semejanza['moran_vecinos'].max():.2f}, todos con p ≤ "
    f"{semejanza['moran_p'].max():.3f}. Con `vivpar_hab` como denominador, {mal_denominador} "
    "AGEBs tendrían más del 100 % de viviendas con internet."
)

# %% [markdown]
# ### 6.2 AGEB contra población
#
# `pobtot` es la exposición del modelo: la cantidad de personas que pueden demandar el
# servicio. Se valida en cuatro frentes: (1) la consistencia interna del Censo, (2) cuántos
# habitantes hay por vivienda, (3) cómo se reparten población y salones por tamaño de AGEB y
# (4) qué tan proporcionales son los salones a la población. Según el diccionario del INEGI,
# `pobtot` cuenta a todas las personas que residen en la AGEB, incluidas las de viviendas
# colectivas (asilos, reclusorios, cuarteles), que `tvivhab` incluye y `tvivparhab` no.

# %%
completos = universo.dropna(subset=["pobfem", "pobmas", "p_18ymas", "p_60ymas"])
habitadas_viv = universo[universo["pobtot"].gt(0)].copy()
habitadas_viv["hab_por_vivienda"] = habitadas_viv["pobtot"] / habitadas_viv["tvivparhab"].where(
    habitadas_viv["tvivparhab"] > 0
)
consistencia = pd.Series(
    {
        "mujeres + hombres ≠ población total": int(
            (completos["pobfem"] + completos["pobmas"]).ne(completos["pobtot"]).sum()
        ),
        "18 años y más > población total": int(completos["p_18ymas"].gt(completos["pobtot"]).sum()),
        "60 años y más > 18 años y más": int(completos["p_60ymas"].gt(completos["p_18ymas"]).sum()),
        "viviendas particulares > viviendas habitadas": int(
            universo["tvivparhab"].gt(universo["tvivhab"]).sum()
        ),
        "con población y 0 viviendas particulares": int(habitadas_viv["tvivparhab"].eq(0).sum()),
        "con viviendas particulares suprimidas": int(habitadas_viv["tvivparhab"].isna().sum()),
        "más de 6 habitantes por vivienda particular": int(
            habitadas_viv["hab_por_vivienda"].gt(6).sum()
        ),
    },
    name="agebs",
).rename_axis("prueba")
guardar_tabla(consistencia.to_frame(), "04_poblacion_consistencia")
md(
    f"Pruebas sobre {len(completos):,} AGEBs sin valores suprimidos (las de vivienda, sobre las "
    f"{len(universo):,}). Habitantes por vivienda particular: mediana "
    f"{habitadas_viv['hab_por_vivienda'].median():.1f}, el 98 % entre "
    f"{habitadas_viv['hab_por_vivienda'].quantile(0.01):.1f} y "
    f"{habitadas_viv['hab_por_vivienda'].quantile(0.99):.1f}."
)
consistencia.to_frame()

# %%
extremos = (
    habitadas_viv[habitadas_viv["tvivparhab"].eq(0) | habitadas_viv["hab_por_vivienda"].gt(6)]
    .assign(
        alcaldia=lambda d: d["cve_mun"].map(ALCALDIAS),
        viviendas_colectivas=lambda d: d["tvivhab"] - d["tvivparhab"],
    )[
        [
            "agebkey",
            "alcaldia",
            "pobtot",
            "tvivhab",
            "tvivparhab",
            "viviendas_colectivas",
            "hab_por_vivienda",
            "n_salones",
        ]
    ]
    .sort_values("pobtot", ascending=False)
)
guardar_tabla(extremos, "04_poblacion_casos_extremos")
con_miles(extremos.set_index("agebkey"), decimales=1)

# %%
cortes = [-1, 0, 99, 999, 4_999, 9_999, np.inf]
etiquetas = ["0", "1 a 99", "100 a 999", "1,000 a 4,999", "5,000 a 9,999", "10,000 o más"]
por_tamano = (
    universo.assign(rango=pd.cut(universo["pobtot"], cortes, labels=etiquetas))
    .groupby("rango", observed=False)
    .agg(
        agebs=("agebkey", "size"),
        poblacion=("pobtot", "sum"),
        salones=("n_salones", "sum"),
        agebs_sin_salones=("n_salones", lambda x: int(x.eq(0).sum())),
    )
)
por_tamano["pct_poblacion"] = 100 * por_tamano["poblacion"] / por_tamano["poblacion"].sum()
por_tamano["pct_salones"] = 100 * por_tamano["salones"] / por_tamano["salones"].sum()
por_tamano["salones_por_10mil_hab"] = (
    1e4 * por_tamano["salones"] / por_tamano["poblacion"].where(por_tamano["poblacion"] > 0)
)
guardar_tabla(por_tamano.rename_axis("habitantes_en_la_ageb"), "04_poblacion_por_tamano")
con_miles(por_tamano, decimales=1)

# %%
con_pob = universo[universo["pobtot"].gt(0)]
# Se ajusta y se predice con arreglos de numpy (sin nombres de columna) para que coincidan.
log_pob = np.log(con_pob["pobtot"].to_numpy()).reshape(-1, 1)
poisson = PoissonRegressor(alpha=0, max_iter=1000).fit(log_pob, con_pob["n_salones"])
elasticidad = poisson.coef_[0]
spearman = con_pob["pobtot"].corr(con_pob["n_salones"], method="spearman")
relacion_poblacion = pd.Series(
    {
        "AGEBs habitadas": len(con_pob),
        "Correlación de Spearman (población, salones)": spearman,
        "Elasticidad de los salones a la población (Poisson)": elasticidad,
        "Aumento de salones al duplicar la población (%)": 100 * (2**elasticidad - 1),
    },
    name="valor",
).rename_axis("indicador")
guardar_tabla(relacion_poblacion.round(3).to_frame(), "04_salones_vs_poblacion")

fig, ax = plt.subplots(1, 2, figsize=(14, 4.5), gridspec_kw={"width_ratios": [1.2, 1]})
ax[0].scatter(con_pob["pobtot"], con_pob["n_salones"], s=6, alpha=0.35, color=COLORES["gris"])
malla_pob = np.logspace(np.log10(con_pob["pobtot"].min()), np.log10(con_pob["pobtot"].max()), 100)
ax[0].plot(
    malla_pob,
    poisson.predict(np.log(malla_pob).reshape(-1, 1)),
    color=COLORES["acento"],
    label=f"Poisson: salones ∝ población^{elasticidad:.2f}",
)
ax[0].plot(
    malla_pob,
    malla_pob * con_pob["n_salones"].sum() / con_pob["pobtot"].sum(),
    color=COLORES["tinta"],
    linestyle="--",
    label="Proporcional (tasa de la ciudad)",
)
ax[0].set_xscale("log")
ax[0].set_xlabel("Habitantes en la AGEB (escala logarítmica)")
ax[0].set_ylabel("Salones")
ax[0].set_ylim(0, con_pob["n_salones"].quantile(0.995))
ax[0].legend(loc="upper left")
ax[0].set_title("Salones contra población por AGEB")
# Sin las AGEBs de menos de 100 habitantes: su tasa sale de muy poca población (ver la tabla).
tasas = por_tamano["salones_por_10mil_hab"].drop(["0", "1 a 99"])
ax[1].bar(tasas.index.astype(str), tasas.values, color=COLORES["secundario"])
for i, v in enumerate(tasas.values):
    ax[1].text(i, v, f"{v:.0f}", ha="center", va="bottom", fontsize=9)
ax[1].set_title("Salones por cada 10 mil habitantes (AGEBs con 100 o más)")
ax[1].set_xlabel("Habitantes en la AGEB")
ax[1].tick_params(axis="x", rotation=20)
plt.tight_layout()
guardar_figura(fig, "04_salones_vs_poblacion")
plt.show()

md(
    f"La población y los salones se relacionan (Spearman **{spearman:.2f}**), pero no en "
    f"proporción: en una regresión Poisson con todas las AGEBs habitadas, los salones crecen "
    f"como la población elevada a **{elasticidad:.2f}**. Duplicar la población se asocia con "
    f"{100 * (2**elasticidad - 1):.0f} % más salones, no con el doble. Por eso la tasa por cada "
    f"10 mil habitantes cae de {tasas['100 a 999']:.0f} en las AGEBs de 100 a 999 habitantes a "
    f"{tasas['10,000 o más']:.0f} en las de 10 mil o más."
)

# %% [markdown]
# **Salones por población en cada alcaldía.** Misma tasa, agregada por alcaldía: salones del
# universo entre la población urbana del Censo 2020. No incluye población ni salones rurales.

# %%
por_alcaldia = (
    universo.assign(alcaldia=universo["cve_mun"].map(ALCALDIAS))
    .groupby("alcaldia")
    .agg(agebs=("agebkey", "size"), poblacion=("pobtot", "sum"), salones=("n_salones", "sum"))
)
por_alcaldia["salones_por_10mil_hab"] = 1e4 * por_alcaldia["salones"] / por_alcaldia["poblacion"]
por_alcaldia["habitantes_por_salon"] = por_alcaldia["poblacion"] / por_alcaldia["salones"]
por_alcaldia = por_alcaldia.sort_values("salones_por_10mil_hab", ascending=False)
tasa_cdmx = 1e4 * por_alcaldia["salones"].sum() / por_alcaldia["poblacion"].sum()
guardar_tabla(por_alcaldia, "04_salones_por_alcaldia_poblacion")
display(con_miles(por_alcaldia, decimales=1))

fig, ax = plt.subplots(figsize=(9, 5.5))
orden = por_alcaldia["salones_por_10mil_hab"].sort_values()
ax.barh(orden.index, orden.values, color=COLORES["secundario"])
for i, v in enumerate(orden.values):
    ax.text(v, i, f" {v:.1f}", va="center", fontsize=9)
ax.axvline(tasa_cdmx, color=COLORES["acento"], linestyle="--", linewidth=1.2)
ax.text(tasa_cdmx, len(orden) - 0.4, f" CDMX: {tasa_cdmx:.1f}", color=COLORES["acento"], fontsize=9)
ax.set_title(f"Salones por cada 10 mil habitantes, por alcaldía (DENUE {REF}, Censo {ANIO_CENSO})")
ax.set_xlabel("Salones por cada 10 mil habitantes")
ax.grid(axis="y", visible=False)
plt.tight_layout()
guardar_figura(fig, "04_salones_por_alcaldia_poblacion")
plt.show()

alta, baja = por_alcaldia.iloc[0], por_alcaldia.iloc[-1]
md(
    f"En la CDMX hay **{tasa_cdmx:.1f} salones por cada 10 mil habitantes** (uno por cada "
    f"{1e4 / tasa_cdmx:,.0f} personas). La tasa va de **{baja['salones_por_10mil_hab']:.1f}** "
    f"en {baja.name} a **{alta['salones_por_10mil_hab']:.1f}** en {alta.name} "
    f"({alta['salones_por_10mil_hab'] / baja['salones_por_10mil_hab']:.1f} veces). Cuauhtémoc "
    "y Benito Juárez encabezan la lista; una hipótesis por probar es que reciben población que "
    "trabaja o transita ahí y que el Censo, que cuenta residentes, no registra. La ubicación "
    "no lo explica todo: Iztapalapa y Tláhuac también quedan arriba del promedio y Miguel "
    "Hidalgo, céntrica, queda abajo."
)

# %% [markdown]
# ### 6.3 Ceros y dispersión del universo
#
# Resumen de la variable respuesta en el universo vigente (2,431 AGEBs del Censo con polígono)
# y prueba de si sus ceros son más de los que explica una binomial negativa. Los ceros esperados
# se calculan con tres modelos ajustados sobre las mismas AGEBs (habitadas y con datos
# completos): Poisson con `log(pobtot)`, binomial negativa con `log(pobtot)` y binomial negativa
# con población, área y perfil del Censo. Se cuenta también la actividad comercial de las AGEBs
# sin salones (negocios de otros giros en la DENUE), que distingue zonas sin vida comercial de
# zonas con demanda y sin oferta.

# %%
otros_negocios = denue_ref.loc[~denue_ref["codigo_act"].eq(SCIAN_SALONES), "agebkey"].value_counts()
uni = universo.assign(otros_negocios=universo["agebkey"].map(otros_negocios).fillna(0).astype(int))
sin_salon = uni[uni["n_salones"].eq(0)]
muestra = uni[uni["pobtot"].gt(0) & uni["tvivparhab"].gt(0)].dropna(
    subset=["graproes", "vph_autom", "p_60ymas"]
)
explicativas = pd.DataFrame(
    {
        "log_pob": np.log(muestra["pobtot"]),
        "log_area": np.log(muestra["area_km2"]),
        "graproes": muestra["graproes"],
        "pct_auto": muestra["vph_autom"] / muestra["tvivparhab"],
        "pct_60ymas": muestra["p_60ymas"] / muestra["pobtot"],
    }
)
y_conteo = muestra["n_salones"]


def ceros_esperados_bn(columnas: list[str]) -> float:
    """Ceros esperados por una binomial negativa (NB2) con las columnas dadas."""
    x = sm.add_constant(explicativas[columnas])
    ajuste = sm.NegativeBinomial(y_conteo, x).fit(disp=0, maxiter=200)
    r = 1 / ajuste.params["alpha"]
    return float(((r / (r + ajuste.predict(x))) ** r).sum())


poisson_glm = sm.GLM(
    y_conteo, sm.add_constant(explicativas[["log_pob"]]), family=sm.families.Poisson()
).fit()
n_resp = uni["n_salones"]
ceros_dispersion = pd.Series(
    {
        "AGEBs en el universo": len(uni),
        "Salones por AGEB: media": n_resp.mean(),
        "Salones por AGEB: varianza": n_resp.var(),
        "Salones por AGEB: varianza / media": n_resp.var() / n_resp.mean(),
        "Salones por AGEB: mediana": n_resp.median(),
        "Salones por AGEB: máximo": n_resp.max(),
        "AGEBs sin salones": len(sin_salon),
        "AGEBs sin salones (%)": 100 * len(sin_salon) / len(uni),
        "Sin salones y sin población": int(sin_salon["sin_poblacion"].sum()),
        "Sin salones con menos de 20 negocios de otros giros": int(
            sin_salon["otros_negocios"].lt(20).sum()
        ),
        "Sin salones con menos de 20 negocios de otros giros (%)": 100
        * sin_salon["otros_negocios"].lt(20).mean(),
        "Sin salones con 100 o más negocios de otros giros": int(
            sin_salon["otros_negocios"].ge(100).sum()
        ),
        "Sin salones con 1,000 habitantes o más": int(sin_salon["pobtot"].ge(1_000).sum()),
        "Sin salones con 1,000 habitantes o más y 50 o más negocios de otros giros": int(
            (sin_salon["pobtot"].ge(1_000) & sin_salon["otros_negocios"].ge(50)).sum()
        ),
        "Muestra del ajuste (AGEBs habitadas con datos completos)": len(muestra),
        "Ceros observados en la muestra": int(y_conteo.eq(0).sum()),
        "Ceros esperados: Poisson con población": float(np.exp(-poisson_glm.mu).sum()),
        "Ceros esperados: binomial negativa con población": ceros_esperados_bn(["log_pob"]),
        "Ceros esperados: binomial negativa con población, área y perfil": ceros_esperados_bn(
            list(explicativas.columns)
        ),
    },
    name="valor",
).rename_axis("indicador")
guardar_tabla(ceros_dispersion.round(2).to_frame(), "04_ceros_y_dispersion")
display(ceros_dispersion.round(2).to_frame())

esperados = ceros_dispersion[
    [
        "Ceros observados en la muestra",
        "Ceros esperados: Poisson con población",
        "Ceros esperados: binomial negativa con población",
        "Ceros esperados: binomial negativa con población, área y perfil",
    ]
]
etiquetas_ceros = [
    "Observados",
    "Poisson\n(población)",
    "Binomial negativa\n(población)",
    "Binomial negativa\n(población, área y perfil)",
]
fig, ax = plt.subplots(figsize=(10, 4))
colores_ceros = [COLORES["acento"], COLORES["gris"], COLORES["gris"], COLORES["gris"]]
ax.bar(etiquetas_ceros, esperados.values, color=colores_ceros)
for i, v in enumerate(esperados.values):
    ax.text(i, v, f"{v:,.0f}", ha="center", va="bottom", fontsize=10)
ax.set_title(f"AGEBs sin salones: observadas contra esperadas ({len(muestra):,} AGEBs habitadas)")
ax.set_ylabel("AGEBs sin salones")
plt.tight_layout()
guardar_figura(fig, "04_ceros_esperados")
plt.show()

cd = ceros_dispersion
observados = ceros_dispersion["Ceros observados en la muestra"]
bn_completa = ceros_dispersion["Ceros esperados: binomial negativa con población, área y perfil"]
md(
    f"La varianza de los salones por AGEB es **{cd['Salones por AGEB: varianza / media']:.1f} veces la media**. "
    f"Hay {observados:,.0f} AGEBs habitadas sin salones; una Poisson espera "
    f"{cd['Ceros esperados: Poisson con población']:,.0f} y una binomial negativa entre "
    f"{cd['Ceros esperados: binomial negativa con población']:,.0f} y {bn_completa:,.0f}: faltan unos "
    f"**{observados - bn_completa:,.0f} ceros** que ni la población ni el perfil del Censo "
    f"explican. De las {len(sin_salon)} AGEBs sin salones, el "
    f"{cd['Sin salones con menos de 20 negocios de otros giros (%)']:.0f} % tiene menos de 20 negocios de otros giros (zonas casi "
    f"sin vida comercial) y {cd['Sin salones con 1,000 habitantes o más y 50 o más negocios de otros giros']:,.0f} tienen 1,000 habitantes o más y "
    "50 o más negocios: esas son las candidatas reales a falta de oferta."
)

# %% [markdown]
# **Conclusión 6.** La tabla final pasa todas sus reglas DQ y cuadra con la DENUE salón por
# salón. Hay AGEBs sin salones en 15 de las 16 alcaldías: pesan más en las del sur (Milpa
# Alta, Xochimilco, Tlalpan), pero también en zonas céntricas como Miguel Hidalgo, y no hay
# ninguna en Benito Juárez. Son parte del fenómeno que hay que modelar, no un defecto de los
# datos. Las AGEBs sin población son pocas y deben tratarse aparte (exposición cero).
#
# Las AGEBs **no son unidades semejantes en tamaño**: área y población varían más de diez
# veces entre los percentiles 5 y 95, así que el conteo de salones debe modelarse con la
# población como exposición, no compararse en bruto. En perfil se parecen más. La alcaldía
# explica poco de sus diferencias, pero **las AGEBs vecinas sí se parecen entre sí** (I de
# Moran significativo en todas las variables): la dependencia espacial es local. Eso pide validación cruzada por bloques pequeños (por ejemplo, los H3 de
# la sección 7), no solo por alcaldía. Los porcentajes de vivienda deben dividirse entre
# `tvivparhab`, no entre `vivpar_hab`.
#
# La población del Censo es **internamente consistente** y sirve como exposición, con dos
# matices. (1) Los salones no son proporcionales a los residentes (elasticidad menor a 1):
# conviene usar `log(pobtot)` como variable con coeficiente libre, no como *offset* fijo. (2) En
# unas pocas AGEBs la población vive sobre todo en viviendas colectivas o hay más de 6
# habitantes por vivienda particular: ahí `pobtot` sobrestima la demanda y deben marcarse en el
# modelado.
#
# Los conteos tienen **más ceros de los que explica una binomial negativa**, aun con el perfil
# del Censo (sección 6.3): hay que compararla contra un modelo de dos partes (*hurdle*), que
# separa "¿hay salones?" de "¿cuántos?". La mayoría de esos ceros está en zonas casi sin vida
# comercial; solo unas decenas son AGEBs pobladas y comerciales sin salones.
#
# ## 7. Propuesta: H3 como malla complementaria
#
# [H3](https://h3geo.org) divide el mapa en hexágonos de área casi igual, en niveles de
# resolución (la 8 tiene celdas de ~0.74 km²; la 9, de ~0.1 km²). La pregunta es si conviene
# sumarla al proyecto y para qué. Se prueba con los salones del universo, sin cambiar nada del
# pipeline: `h3` está instalada solo como dependencia de desarrollo (`uv add --dev h3`).
#
# Se comparan tres cosas: (1) la AGEB contra celdas H3 como unidad de conteo, (2) cuánto
# habría que repartir el Censo si la unidad fuera H3 y (3) bloques H3 contra alcaldías como
# grupos para la validación cruzada espacial.

# %%
RESOLUCIONES_H3 = (8, 9)
salones_pts = denue_ref[
    denue_ref["codigo_act"].eq(SCIAN_SALONES) & denue_ref["agebkey"].isin(universo["agebkey"])
].dropna(subset=["latitud", "longitud"])


def celdas_del_universo(resolucion: int) -> list[str]:
    """Celdas H3 cuyo centro cae dentro de alguna AGEB del universo."""
    celdas = set()
    for geometria in universo.geometry:
        celdas |= set(h3.geo_to_cells(geometria.__geo_interface__, resolucion))
    return sorted(celdas)


def hexagonos(celdas: list[str]) -> gpd.GeoDataFrame:
    """Polígonos de las celdas H3 en EPSG:4326."""
    poligonos = [Polygon([(lon, lat) for lat, lon in h3.cell_to_boundary(c)]) for c in celdas]
    return gpd.GeoDataFrame({"h3": celdas}, geometry=poligonos, crs="EPSG:4326")


area_ageb = universo.to_crs("EPSG:32614").area / 1e6
n = universo["n_salones"]
filas = [
    {
        "unidad": "AGEB",
        "unidades": len(universo),
        "area_media_km2": area_ageb.mean(),
        "cv_area": area_ageb.std() / area_ageb.mean(),
        "salones_por_unidad": n.mean(),
        "varianza_entre_media": n.var() / n.mean(),
        "pct_ceros": 100 * n.eq(0).mean(),
        "pct_salones_cubiertos": 100.0,
        "agebs_por_unidad_mediana": 1,
    }
]
malla = {}
for res in RESOLUCIONES_H3:
    celdas = celdas_del_universo(res)
    celda_salon = [
        h3.latlng_to_cell(lat, lon, res)
        for lat, lon in zip(salones_pts["latitud"], salones_pts["longitud"], strict=True)
    ]
    conteo = pd.Series(celda_salon).value_counts().reindex(celdas, fill_value=0)
    hx = hexagonos(celdas).assign(n_salones=conteo.to_numpy())
    area_hx = hx.to_crs("EPSG:32614").area / 1e6
    agebs_por_celda = (
        gpd.sjoin(hx, universo[["agebkey", "geometry"]], predicate="intersects")
        .groupby("h3")["agebkey"]
        .nunique()
    )
    malla[res] = hx
    filas.append(
        {
            "unidad": f"H3 resolución {res}",
            "unidades": len(hx),
            "area_media_km2": area_hx.mean(),
            "cv_area": area_hx.std() / area_hx.mean(),
            "salones_por_unidad": conteo.mean(),
            "varianza_entre_media": conteo.var() / conteo.mean(),
            "pct_ceros": 100 * conteo.eq(0).mean(),
            "pct_salones_cubiertos": 100 * conteo.sum() / len(salones_pts),
            "agebs_por_unidad_mediana": agebs_por_celda.median(),
        }
    )
comparacion = pd.DataFrame(filas).set_index("unidad")
guardar_tabla(comparacion, "04_h3_comparacion_unidades")
con_miles(comparacion, decimales=2)

# %%
centroides = universo.to_crs("EPSG:32614").centroid.to_crs("EPSG:4326")
agrupaciones = {"Alcaldía (cve_mun)": universo["cve_mun"]}
for res in (5, 6):
    agrupaciones[f"Bloque H3 resolución {res}"] = pd.Series(
        [h3.latlng_to_cell(p.y, p.x, res) for p in centroides], index=universo.index
    )
bloques = pd.DataFrame(
    [
        {
            "agrupacion": nombre,
            "grupos": grupo.nunique(),
            "agebs_min": grupo.value_counts().min(),
            "agebs_mediana": grupo.value_counts().median(),
            "agebs_max": grupo.value_counts().max(),
        }
        for nombre, grupo in agrupaciones.items()
    ]
).set_index("agrupacion")
guardar_tabla(bloques, "04_h3_bloques_validacion")
display(bloques)

# %%
universo["salones_km2"] = universo["n_salones"] / area_ageb
bloque6 = agrupaciones["Bloque H3 resolución 6"]
hx6 = hexagonos(sorted(bloque6.unique()))
fig, ax = plt.subplots(1, 3, figsize=(17, 6.5))
tope = universo["salones_km2"].quantile(0.95)
escala = {"legend": True, "legend_kwds": {"shrink": 0.6, "orientation": "horizontal"}}
universo.plot(ax=ax[0], column="salones_km2", cmap="RdPu", vmin=0, vmax=tope, linewidth=0, **escala)
ax[0].set_title("AGEB: salones por km²")
r8 = malla[8]
r8.plot(
    ax=ax[1], column="n_salones", cmap="RdPu", vmin=0, vmax=r8["n_salones"].quantile(0.95), **escala
)
ax[1].set_title("H3 res 8: salones por celda")
universo.plot(ax=ax[2], facecolor=COLORES["gris_claro"], edgecolor="white", linewidth=0.1)
hx6.boundary.plot(ax=ax[2], color=COLORES["acento"], linewidth=0.8)
alcaldias_contorno.plot(ax=ax[2], color=COLORES["tinta"], linewidth=0.5)
ax[2].set_title(f"{len(hx6)} bloques H3 res 6 y 16 alcaldías")
for a in ax:
    a.set_axis_off()
plt.tight_layout()
guardar_figura(fig, "04_h3_comparacion")
plt.show()

r8_fila, r9_fila = comparacion.loc["H3 resolución 8"], comparacion.loc["H3 resolución 9"]
md(
    f"Las celdas H3 tienen área casi constante (CV de {r8_fila['cv_area']:.3f} contra "
    f"{comparacion.loc['AGEB', 'cv_area']:.2f} de las AGEBs). Pero cada celda de resolución 8 "
    f"toca una mediana de **{r8_fila['agebs_por_unidad_mediana']:.0f} AGEBs** y cada una de "
    f"resolución 9, **{r9_fila['agebs_por_unidad_mediana']:.0f}**: para usar H3 como unidad "
    "habría que repartir el Censo entre celdas en casi todos los casos. La resolución 9 deja "
    f"{r9_fila['pct_ceros']:.0f} % de celdas sin salones. Los bloques de resolución 6 dan "
    f"{int(bloques.iloc[2]['grupos'])} grupos para la validación cruzada, contra "
    f"{int(bloques.iloc[0]['grupos'])} alcaldías; algunos bloques de la orilla tienen muy "
    f"pocas AGEBs (mínimo {int(bloques.iloc[2]['agebs_min'])}). En los mapas, la escala de "
    "color se corta en el percentil 95; en el tercero, los bloques H3 van en rojo y las "
    "alcaldías en negro."
)

# %% [markdown]
# **Propuesta.**
#
# 1. **La AGEB sigue siendo la unidad del modelo.** Es la unidad en la que el INEGI publica la
#    demanda (Censo); pasar a H3 obliga a repartir la población entre celdas y mete error justo
#    en las variables explicativas.
# 2. **H3 se suma donde aporta:**
#    - *Validación cruzada espacial:* bloques de resolución 6 como alternativa a las alcaldías
#      (más grupos y de tamaño más parejo). Los bloques con muy pocas AGEBs se fusionan con un
#      vecino antes de usarlos.
#    - *Variables de competencia* (`features`): salones en el anillo de celdas de resolución 9
#      (`h3.grid_disk`) alrededor de cada AGEB, una medida que no depende de la forma ni del
#      tamaño de la AGEB.
#    - *Mapas y robustez:* presentar el mapa de oportunidad también en resolución 8 y comprobar
#      que las zonas de oportunidad no cambian por cómo se trazaron las AGEBs.
# 3. **Cómo se valida antes de adoptarla:**
#    - Mientras solo la use este EDA, `h3` se queda como dependencia de desarrollo.
#    - Pasa a dependencia del paquete cuando un módulo de `src/` la use, con pruebas.
#    - Bloques H3: se adoptan si, con la misma línea base, la métrica por pliegue varía menos
#      que con alcaldías; ambas se reportan en `reports/`.
#    - Variables de competencia: se adoptan si mejoran la devianza fuera de muestra frente al
#      modelo sin ellas.
#
# **Conclusión 7.** H3 no reemplaza a la AGEB, pero resuelve dos problemas que la AGEB sí
# tiene: tamaños muy distintos (para medir competencia y presentar mapas) y pocos grupos
# desiguales para validar (las 16 alcaldías). Vale la pena sumarla, de forma gradual y con los
# criterios de arriba.
#
# ## 8. Conclusiones e implicaciones para el modelo
#
# 1. **Trazabilidad.** Cada fuente tiene URL, fecha y hash registrados; el pipeline completo se
#    reproduce con cinco comandos y cada paso deja cifras control en `reports/tablas/`.
# 2. **Calidad.** Ninguna fuente rompió las reglas estructurales (claves únicas y completas,
#    entidad correcta, geometrías válidas). Las fallas que solo se cuentan son marginales.
# 3. **Cobertura.** El universo conserva el 99.84 % de los salones y el 99.3 % de la población
#    del Censo vive en AGEBs urbanas. Lo que queda fuera es rural y se declara como límite.
# 4. **Consistencia espacial.** El 99.86 % de los establecimientos cae dentro de la AGEB de su
#    clave: `agebkey` es una llave confiable para contar oferta por AGEB. Para medir
#    competencia por distancia hay que cuidar las coordenadas compartidas y el efecto de borde
#    con los estados vecinos (secciones 4.2 y 4.3).
# 5. **Para el modelado.** La variable respuesta (`n_salones`) es un conteo sobredisperso con
#    ceros reales; `log(pobtot)` entra como variable (elasticidad ≈ 0.76, no 1); las AGEBs
#    `sin_poblacion`, las de viviendas colectivas y las
#    `con_suprimidos` necesitan una decisión explícita (excluir, imputar o modelar aparte);
#    `cve_mun` permite la validación cruzada por alcaldía. Hay exceso de ceros respecto a la
#    binomial negativa: comparar contra un modelo de dos partes (*hurdle*).
# 6. **Semejanza.** Las AGEBs difieren mucho en tamaño y población (exposición necesaria) y
#    las vecinas se parecen entre sí (I de Moran significativo): validar por bloques espaciales
#    y usar `tvivparhab` como denominador de los porcentajes de vivienda.
# 7. **H3.** Se propone como complemento (bloques de validación, competencia y mapas), no como
#    unidad del modelo; su adopción se valida con los criterios de la sección 7.
