# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # EDA 02 · Elección del giro: ¿por qué salones de belleza?
#
# **Pregunta.** ¿Qué giro conviene para un modelo de "dónde falta oferta" en la CDMX? El giro
# (salones de belleza, SCIAN 812110) se propuso antes de ver los datos; este notebook lo
# contrasta con las 931 clases SCIAN de la CDMX y deja una decisión justificada.
#
# **Parte de las conclusiones del EDA 01**: el DENUE es confiable como foto de una edición, pero
# sus altas y bajas siguen lotes del Censo Económico. Eso define primero qué se modela
# (sección 1) y, con eso, qué se le pide al giro.
#
# **Datos.** DENUE completo de la CDMX, edición de referencia **05/2026**; para los flujos de
# altas, también 05/2021, 05/2022 y 05/2025. Requiere haber corrido
# `uv run python -m geonegocio_cdmx.etl.denue` (ver EDA 01).
#
# **Estructura.**
# 1. Qué se modela: tres planteamientos y por qué se elige uno
# 2. Panorama: dónde está la economía registrada
# 3. Las altas no sirven para elegir giro
# 4. Embudo de criterios sobre todas las clases
# 5. Finalistas
# 6. Decisión y riesgos

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display

from geonegocio_cdmx.config import load_config
from geonegocio_cdmx.etl.denue import MICRO, SCIAN_SALONES, cargar_edicion
from geonegocio_cdmx.utils.graficas import (
    COLORES,
    aplicar_estilo,
    formato_miles,
    guardar_figura,
    guardar_tabla,
)

cfg = load_config()
REF = cfg["denue"]["edicion_referencia"]
LIMITES = cfg["denue"]["limites_cdmx"]
VENTANAS = [("2021-05", "2022-05"), ("2025-05", REF)]  # sin el lote del Censo 2024 en medio

# Sectores SCIAN (2 dígitos). Los de consumo final con demanda local son criterio de juicio.
SECTORES = {
    "11": "Agricultura y pesca", "21": "Minería", "22": "Energía y agua", "23": "Construcción",
    "31": "Manufacturas", "32": "Manufacturas", "33": "Manufacturas",
    "43": "Comercio al por mayor", "46": "Comercio al por menor",
    "48": "Transportes y almacenamiento", "49": "Transportes y almacenamiento",
    "51": "Medios masivos", "52": "Finanzas y seguros", "53": "Inmobiliarios",
    "54": "Serv. profesionales y técnicos", "55": "Corporativos", "56": "Apoyo a negocios",
    "61": "Educación", "62": "Salud y asistencia social", "71": "Esparcimiento y deportes",
    "72": "Alojamiento y alimentos", "81": "Otros servicios", "93": "Gobierno y organismos",
}  # fmt: skip
SECTORES_CONSUMIDOR = {"46", "61", "62", "71", "72", "81"}
UMBRAL = {"establecimientos": 3000, "cobertura_pct": 40}

# Giros comparados en la sección 5: giros de consumo local frecuentes, los tres más grandes del
# sector 81 con perfil micro y los más grandes que pasan el embudo.
CANDIDATOS = {
    "812110": "Salones de belleza",
    "812210": "Lavanderías y tintorerías",
    "811111": "Talleres mecánicos",
    "465311": "Papelerías",
    "722514": "Taquerías",
    "461110": "Abarrotes",
    "621211": "Consultorios dentales",
    "464111": "Farmacias",
    "722511": "Restaurantes a la carta",
    "462112": "Minisúper",
    "461212": "Cerveza (menudeo)",
}

aplicar_estilo()
pd.set_option("display.max_colwidth", 60)


def md(texto: str) -> None:
    """Muestra texto Markdown generado con los datos."""
    display(Markdown(texto))


def con_miles(df: pd.DataFrame, decimales: int = 0):
    """Tabla con separador de miles; solo cambia la presentación."""
    return df.style.format(precision=decimales, thousands=",")


# %% [markdown]
# ## 1. Qué se modela: tres planteamientos y por qué se elige uno
#
# Antes de elegir el giro hay que fijar la pregunta que responde el modelo, porque cada
# planteamiento pide cosas distintas a los datos.
#
# | Planteamiento | Variable respuesta | Qué necesita del DENUE | Decisión |
# |---|---|---|---|
# | **Predecir aperturas** | Altas de un giro por zona entre dos ediciones | Que las altas sean aperturas fechadas | **Descartado.** Las altas llegan en lotes del Censo Económico y `fecha_alta` es la fecha de incorporación (EDA 01, sección 5) |
# | **Supervivencia entre censos** | Si un establecimiento sigue en la edición posterior al siguiente censo | Ediciones 2015 y 2020 alrededor de los Censos 2014 y 2019; que una baja sea un cierre | **Descartado** (ver abajo) |
# | **Brecha de oferta** | Conteo de establecimientos del giro por AGEB en una edición | Una foto confiable de una edición | **Elegido.** Es lo que el DENUE mide bien (EDA 01, secciones 2 y 6) |
#
# **Por qué se descarta supervivencia entre censos:**
# - *Una baja no es un cierre.* En la única ventana con actualización censal que tenemos
#   (05/2024 → 05/2025), 20,877 registros conservaron el `id` y cambiaron de clase SCIAN, y el
#   cambio de SCIAN 2018 a 2023 ocurrió al mismo tiempo (EDA 01, sección 4). Una "baja" del giro
#   mezcla cierres, reclasificaciones y depuración del directorio, sin forma de separarlos.
# - *La resolución temporal es de cinco años.* Los cierres solo se registran con cada censo, así
#   que la duración de un negocio queda censurada en intervalos de cinco años.
# - *Responde otra pregunta.* La unidad es el establecimiento ("¿este negocio sobrevive?"), no la
#   zona ("¿dónde falta oferta?"), que es la pregunta del producto.
# - *Costo.* Exige descargar y homologar dos ediciones más antiguas y verificar que el `id` se
#   conserve desde 2015, algo que no hemos comprobado.
#
# **Lo que el planteamiento elegido le pide al giro:**
# 1. **Tamaño**: suficientes establecimientos para un modelo de conteos por AGEB.
# 2. **Cobertura**: presencia en muchas AGEBs, para que los ceros sean la excepción.
# 3. **Demanda local**: clientes que viven cerca, para que el Censo 2020 (población, hogares)
#    explique la oferta. Se aproxima con el sector SCIAN: comercio al por menor, educación,
#    salud, esparcimiento, alimentos y otros servicios.
# 4. **Relación con el entorno**: que su conteo por AGEB siga la actividad económica de la
#    zona, señal de que hay estructura que modelar.
# 5. **No trivial**: si el conteo fuera casi proporcional a la población, la brecha no
#    agregaría información.
#
# El **flujo de altas** no es criterio: la sección 3 muestra que no distingue giros.
#
# ## 2. Panorama: dónde está la economía registrada

# %%
COLUMNAS = ["id", "codigo_act", "nombre_act", "per_ocu", "agebkey", "municipio",
            "latitud", "longitud", "raz_social", "tipocencom", "fecha_alta"]  # fmt: skip
ref = cargar_edicion(REF, COLUMNAS, cfg)
N_AGEBS = ref["agebkey"].nunique()

clases = (
    ref.assign(micro=ref["per_ocu"].eq(MICRO))
    .groupby("codigo_act")
    .agg(
        giro=("nombre_act", "first"),
        establecimientos=("id", "size"),
        agebs=("agebkey", "nunique"),
        micro_pct=("micro", "mean"),
    )
)
clases["micro_pct"] *= 100
clases["cobertura_pct"] = 100 * clases["agebs"] / N_AGEBS
clases["sector"] = clases.index.str[:2]
clases["sector_nombre"] = clases["sector"].map(SECTORES)
clases["consumidor"] = clases["sector"].isin(SECTORES_CONSUMIDOR)
assert clases["sector_nombre"].notna().all(), "Hay sectores SCIAN sin nombre"

md(
    f"Edición {REF}: **{len(ref):,}** establecimientos en **{len(clases):,}** clases SCIAN y "
    f"{N_AGEBS:,} AGEBs."
)

# %%
sectores = (
    clases.assign(micro_n=clases["micro_pct"] * clases["establecimientos"] / 100)
    .groupby("sector_nombre")
    .agg(establecimientos=("establecimientos", "sum"), micro_n=("micro_n", "sum"))
    .assign(micro_pct=lambda d: 100 * d["micro_n"] / d["establecimientos"])
    .drop(columns="micro_n")
    .sort_values("establecimientos")
)
consumo = set(clases.loc[clases["consumidor"], "sector_nombre"])

fig, ax = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1, 1.15]})
ax[0].barh(
    sectores.index,
    sectores["establecimientos"],
    color=[
        COLORES["secundario"] if s in consumo else COLORES["gris_claro"] for s in sectores.index
    ],
)
for y, (v, m) in enumerate(zip(sectores["establecimientos"], sectores["micro_pct"])):
    ax[0].text(v, y, f"  {v:,.0f} · {m:.0f} % micro", va="center", fontsize=8)
ax[0].set_xlim(0, sectores["establecimientos"].max() * 1.45)
ax[0].set_title(f"Establecimientos por sector ({REF}; azul = consumo local)")
ax[0].grid(axis="y", visible=False)
formato_miles(ax[0], "x")

cons = clases["consumidor"]
ax[1].scatter(clases.loc[~cons, "cobertura_pct"], clases.loc[~cons, "establecimientos"], s=12,
              color=COLORES["gris_claro"], label="otros sectores")  # fmt: skip
ax[1].scatter(clases.loc[cons, "cobertura_pct"], clases.loc[cons, "establecimientos"], s=16,
              color=COLORES["secundario"], alpha=0.6, label="consumo local")  # fmt: skip
for codigo in ["812110", "461110", "465311", "722514", "812210"]:
    x, y = clases.loc[codigo, ["cobertura_pct", "establecimientos"]]
    es_salon = codigo == SCIAN_SALONES
    ax[1].scatter(x, y, s=70, color=COLORES["acento"] if es_salon else COLORES["tinta"], zorder=3)
    ax[1].annotate(CANDIDATOS[codigo], (x, y), textcoords="offset points", xytext=(-6, 5),
                   ha="right", fontsize=8, fontweight="bold" if es_salon else None)  # fmt: skip
ax[1].axvline(UMBRAL["cobertura_pct"], color=COLORES["tinta"], ls="--", lw=0.8)
ax[1].axhline(UMBRAL["establecimientos"], color=COLORES["tinta"], ls="--", lw=0.8)
ax[1].set_yscale("log")
ax[1].set_xlabel("% de AGEBs con al menos un establecimiento de la clase")
ax[1].set_ylabel("Establecimientos (escala log)")
ax[1].set_title(f"Las {len(clases)} clases: tamaño contra cobertura (líneas = umbrales)")
ax[1].grid(axis="x", color=COLORES["gris_claro"])
ax[1].legend(loc="lower right")
plt.tight_layout()
guardar_figura(fig, "02_panorama_clases")
plt.show()

sector_81 = clases[clases["sector"] == "81"].sort_values("establecimientos", ascending=False)
salones, segunda = sector_81.iloc[0], sector_81.iloc[1]
md(
    f"En el sector 81 (otros servicios), salones es la clase más grande: "
    f"**{salones['establecimientos']:,}** establecimientos, "
    f"{100 * salones['establecimientos'] / sector_81['establecimientos'].sum():.0f} % del sector y "
    f"{salones['establecimientos'] / segunda['establecimientos']:.1f} veces la segunda clase "
    f"({segunda['giro'].lower()}, {segunda['establecimientos']:,})."
)

# %% [markdown]
# **Conclusión 2.**
# - La economía registrada de la CDMX es de consumo local: comercio al por menor (46 %), otros
#   servicios (15 %) y alimentos (13 %) suman casi tres cuartos de los establecimientos, y los
#   sectores de consumo local, el 81 %.
# - Pocas clases son a la vez grandes y extendidas por la ciudad: solo dos están en más del 80 %
#   de las AGEBs, abarrotes (92 %) y salones (82 %).
# - Salones domina el sector 81: 35 % del sector y 4.5 veces la segunda clase (lavanderías).
#
# ## 3. Las altas no sirven para elegir giro
#
# Un giro "dinámico" (con muchas aperturas) sería atractivo si las altas midieran aperturas.
# Con `id` como identificador (EDA 01, sección 4) se cuentan las altas por cada 100
# establecimientos de cada clase en dos ventanas de un año sin lote censal de por medio. Si
# las altas reflejaran el dinamismo del giro, las clases dinámicas en 2021-22 lo serían
# también en 2025-26.

# %%
ED = {e: cargar_edicion(e, ["id", "codigo_act"], cfg) for e in {e for v in VENTANAS for e in v}}


def altas_por_clase(e0: str, e1: str) -> pd.DataFrame:
    """Altas por `id` entre dos ediciones, por clase de la edición final."""
    nuevas = ED[e1].loc[~ED[e1]["id"].isin(ED[e0]["id"]), "codigo_act"].value_counts()
    stock = ED[e1]["codigo_act"].value_counts()
    return pd.DataFrame(
        {"establecimientos": stock, "altas": nuevas.reindex(stock.index, fill_value=0)}
    ).assign(altas_x100=lambda d: 100 * d["altas"] / d["establecimientos"])


(v0, v1), (n0, n1) = VENTANAS
flujos = altas_por_clase(v0, v1).join(
    altas_por_clase(n0, n1), how="inner", suffixes=(f"_{v0[:4]}", f"_{n0[:4]}")
)
col_v, col_n = f"altas_x100_{v0[:4]}", f"altas_x100_{n0[:4]}"
flujos = flujos[flujos.filter(like="establecimientos").min(axis=1) >= 300]
rho = flujos[[col_v, col_n]].corr(method="spearman").iloc[0, 1]

fig, ax = plt.subplots(figsize=(7.5, 5.5))
ax.scatter(flujos[col_v], flujos[col_n], s=16, alpha=0.5, color=COLORES["gris"])
# Se etiquetan pocos giros para que no se encimen: salones, dos finalistas y los dos extremos.
ETIQUETAS = {"812110": (6, -10), "812210": (6, 4), "465311": (-6, 6), "461212": (6, 3),
             "462112": (6, 3)}  # fmt: skip
for codigo, desplazamiento in ETIQUETAS.items():
    es_salon = codigo == SCIAN_SALONES
    x, y = flujos.loc[codigo, [col_v, col_n]]
    ax.scatter(x, y, s=50, color=COLORES["acento"] if es_salon else COLORES["tinta"], zorder=3)
    ax.annotate(CANDIDATOS[codigo], (x, y), textcoords="offset points", xytext=desplazamiento,
                ha="right" if desplazamiento[0] < 0 else "left", fontsize=8,
                fontweight="bold" if es_salon else None)  # fmt: skip
ax.set_xscale("symlog", linthresh=0.1)
ax.set_yscale("symlog", linthresh=0.1)
for eje in (ax.xaxis, ax.yaxis):
    eje.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
ax.set_xlabel(f"Altas por 100 establecimientos, {v0} → {v1}")
ax.set_ylabel(f"Altas por 100 establecimientos, {n0} → {n1}")
ax.set_title(f"Altas por clase en dos años sin censo (Spearman = {rho:.2f})")
ax.grid(axis="x", color=COLORES["gris_claro"])
plt.tight_layout()
guardar_figura(fig, "02_altas_por_clase")
plt.show()

top = flujos.nlargest(5, col_n)[[col_v, col_n]].join(clases["giro"])
md(
    f"{len(flujos)} clases con ≥ 300 establecimientos en las cuatro ediciones. Mediana de altas "
    f"por 100 establecimientos: {flujos[col_v].median():.2f} en {v0[:4]}-{v1[2:4]} y "
    f"{flujos[col_n].median():.2f} en {n0[:4]}-{n1[2:4]}. Las cinco clases con más altas en "
    f"{n0[:4]}-{n1[2:4]}: "
    + "; ".join(
        f"{r['giro'][:45]} ({r[col_n]:.1f} y {r[col_v]:.1f} antes)" for _, r in top.iterrows()
    )
    + "."
)

# %% [markdown]
# **Conclusión 3.**
# - **Las altas no miden el dinamismo de un giro.** La correlación de Spearman entre las altas
#   por clase de 2021-22 y las de 2025-26 es −0.18: las clases con más altas en un periodo no
#   son las de más altas en el otro.
# - En 2021-22 el directorio estaba casi congelado (mediana de 0.03 altas por 100
#   establecimientos; 99 % de las clases con menos de 1). En 2025-26 las clases con más altas
#   son de comercio al por mayor y suministro de agua, sin altas en 2021-22: es la huella de
#   campañas de actualización del INEGI (como la de 2026-04, EDA 01), no de aperturas.
# - Los finalistas de consumo local tienen tasas casi iguales y mínimas en 2025-26 (salones
#   0.29, lavanderías 0.33, papelerías 0.31, abarrotes 0.26 por 100). **Elegir el giro por su
#   flujo de altas premiaría a las clases que el INEGI actualizó**, así que no es criterio.
#
# ## 4. Embudo de criterios sobre todas las clases
#
# Se aplican, en orden, los tres criterios que se pueden medir para todas las clases: tamaño
# (≥ 3,000 establecimientos), cobertura (≥ 40 % de las AGEBs) y demanda local (sector de
# consumo). Los umbrales son de juicio; al final se prueba qué tanto cambia el resultado si se
# mueven. La persistencia del conteo entre ediciones no se usa como filtro: el EDA 01
# (sección 6) mostró que las ediciones recientes son casi idénticas para todas las clases, así
# que no separa ninguna.


# %%
def embudo(establecimientos_min: int, cobertura_min: float) -> pd.DataFrame:
    """Clases que pasan cada criterio, acumulado (una columna booleana por paso)."""
    tamano = clases["establecimientos"] >= establecimientos_min
    cobertura = tamano & (clases["cobertura_pct"] >= cobertura_min)
    return pd.DataFrame(
        {
            "todas las clases": True,
            f"≥ {establecimientos_min:,} establecimientos": tamano,
            f"cobertura ≥ {cobertura_min:.0f} % de AGEBs": cobertura,
            "sector de consumo local": cobertura & clases["consumidor"],
        },
        index=clases.index,
    )


pasos = embudo(UMBRAL["establecimientos"], UMBRAL["cobertura_pct"])
pasan = pasos.iloc[:, -1]

# Relación con el entorno: correlación de Spearman, por AGEB, entre el conteo de la clase y el
# del resto de la DENUE (sin la clase).
evaluadas = sorted(set(clases.index[pasan]) | set(CANDIDATOS))
total_ageb = ref["agebkey"].value_counts()
conteo_ageb = (
    ref[ref["codigo_act"].isin(evaluadas)]
    .groupby(["codigo_act", "agebkey"])
    .size()
    .unstack(fill_value=0)
    .reindex(columns=total_ageb.index, fill_value=0)
)
clases["corr_entorno"] = pd.Series(
    {
        c: conteo_ageb.loc[c].corr(total_ageb - conteo_ageb.loc[c], method="spearman")
        for c in evaluadas
    }
)

fig, ax = plt.subplots(figsize=(8, 3))
cuenta = pasos.sum()
ax.barh(cuenta.index[::-1], cuenta.values[::-1], color=COLORES["secundario"])
for y, v in enumerate(cuenta.values[::-1]):
    ax.text(v, y, f"  {v:,}", va="center", fontsize=9)
ax.set_xscale("log")
ax.set_xlim(1, cuenta.max() * 4)
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
ax.set_title("Embudo: clases que pasan cada criterio (acumulado)")
ax.grid(axis="y", visible=False)
plt.tight_layout()
guardar_figura(fig, "02_embudo")
plt.show()

sobreviven = clases[pasan].sort_values("establecimientos", ascending=False)
COLS_EMBUDO = ["giro", "sector_nombre", "establecimientos", "cobertura_pct", "micro_pct",
               "corr_entorno"]  # fmt: skip
guardar_tabla(clases.sort_values("establecimientos", ascending=False), "02_clases_scian")
con_miles(sobreviven[COLS_EMBUDO], 2)

# %% [markdown]
# **Sensibilidad.** Número de clases que pasan los tres criterios con otros umbrales, y si
# salones sigue dentro (✓) o queda fuera (✗).


# %%
def resultado_embudo(establecimientos_min: int, cobertura_min: float) -> str:
    """'N ✓' si salones pasa con esos umbrales, 'N ✗' si no (N = clases que pasan)."""
    pasa = embudo(establecimientos_min, cobertura_min).iloc[:, -1]
    return f"{pasa.sum()} {'✓' if pasa[SCIAN_SALONES] else '✗'}"


sensibilidad = pd.DataFrame(
    {
        f"cobertura ≥ {c} %": {
            f"≥ {n:,}": resultado_embudo(n, c) for n in [1000, 2000, 3000, 5000, 10000]
        }
        for c in [30, 40, 50, 60, 80]
    }
).rename_axis("establecimientos")
display(sensibilidad)

# %% [markdown]
# **Conclusión 4.**
# - De las 931 clases, 35 tienen ≥ 3,000 establecimientos, 31 cubren además ≥ 40 % de las AGEBs
#   y **28 son de consumo local**. El filtro por sector es grueso: deja pasar asociaciones
#   religiosas, que no son un negocio; la lectura de negocio de la sección 6 lo corrige.
# - **Salones pasa el embudo en las 25 combinaciones de umbrales** (de 1,000 a 10,000
#   establecimientos y de 30 % a 80 % de cobertura). Con cobertura ≥ 80 % solo quedan dos
#   clases: salones y abarrotes.
# - **Salones es la clase cuyo conteo sigue más de cerca la actividad del entorno**: la
#   correlación de Spearman por AGEB con el resto de la DENUE es 0.86, la más alta de las 28
#   (mediana 0.67), seguida de taquerías (0.81) y antojitos (0.78). Abarrotes, en cambio, queda
#   en 0.65: se reparte por toda la ciudad con menos relación con la actividad económica, más
#   ligado a dónde vive la gente.
#
# ## 5. Finalistas
#
# Se comparan giros de consumo local frecuentes (dentistas, farmacias, restaurantes, minisúper,
# cerveza), las tres clases más grandes del sector 81 con perfil micro (salones, lavanderías y
# talleres mecánicos) y las clases más grandes que pasan el embudo. Los
# indicadores agregan a los del embudo el perfil del negocio y el efecto del lote censal:
#
# - **persona física**: sin razón social (micronegocio independiente, no empresa ni cadena).
# - **en plaza o mercado**: con tipo de centro comercial registrado (mercado público, plaza...).
# - **lote 2024-11**: registros con `fecha_alta` 2024-11, es decir, incorporados con el Censo
#   Económico 2024. No mide aperturas ni rotación (EDA 01, sección 5): mide cuánto del giro no
#   estaba en el directorio antes del censo.


# %%
def indicadores(codigo: str) -> pd.Series:
    """Indicadores de un giro en la edición de referencia."""
    giro = ref[ref["codigo_act"] == codigo]
    por_ageb = conteo_ageb.loc[codigo]
    return pd.Series(
        {
            "giro": CANDIDATOS[codigo],
            "establecimientos": len(giro),
            "cobertura_pct": 100 * (por_ageb > 0).mean(),
            "media_por_ageb": por_ageb.mean(),
            "micro_pct": 100 * giro["per_ocu"].eq(MICRO).mean(),
            "persona_fisica_pct": 100 * giro["raz_social"].isna().mean(),
            "plaza_o_mercado_pct": 100 * giro["tipocencom"].notna().mean(),
            "lote_2024_11_pct": 100 * giro["fecha_alta"].eq("2024-11").mean(),
            "corr_entorno": clases.loc[codigo, "corr_entorno"],
            "pasa_embudo": bool(pasan[codigo]),
        },
        name=codigo,
    )


finalistas = pd.DataFrame([indicadores(c) for c in CANDIDATOS]).rename_axis("codigo_act")
guardar_tabla(finalistas, "02_finalistas")
con_miles(finalistas, 1).format(precision=2, subset=["corr_entorno"])

# %% [markdown]
# **¿Dónde está cada uno?** Los tres giros de servicio local con más establecimientos que
# pasan el embudo sin ser casi proporcionales a la población: salones, papelerías y
# lavanderías.

# %%
MAPA = {"812110": "Reds", "465311": "Oranges", "812210": "Blues"}
aspecto = 1 / np.cos(np.deg2rad((LIMITES["lat_min"] + LIMITES["lat_max"]) / 2))
extension = (LIMITES["lon_min"], LIMITES["lon_max"], LIMITES["lat_min"], LIMITES["lat_max"])
fig, ax = plt.subplots(1, 3, figsize=(15, 5.6))
for a, (codigo, mapa_color) in zip(ax, MAPA.items()):
    giro = ref[ref["codigo_act"] == codigo]
    hb = a.hexbin(giro["longitud"], giro["latitud"], gridsize=40, mincnt=1, cmap=mapa_color,
                  extent=extension, bins="log")  # fmt: skip
    a.set_title(f"{CANDIDATOS[codigo]} ({len(giro):,})")
    a.set_aspect(aspecto)
    a.set_xticks([])
    a.set_yticks([])
    a.grid(False)
    for borde in a.spines.values():
        borde.set_visible(False)
    fig.colorbar(hb, ax=a, shrink=0.6, label="establecimientos por hexágono (log)")
plt.tight_layout()
guardar_figura(fig, "02_mapas_finalistas")
plt.show()

# %% [markdown]
# **¿En qué alcaldías pesa más cada uno?** Para comparar giros de tamaño distinto, cada punto
# es el % de los establecimientos del giro en la CDMX que está en esa alcaldía.

# %%
reparto = (
    ref[ref["codigo_act"].isin(MAPA)]
    .assign(giro=lambda d: d["codigo_act"].map(CANDIDATOS))
    .groupby("giro")["municipio"]
    .value_counts(normalize=True)
    .mul(100)
    .unstack("giro")
)
reparto = reparto.loc[
    (reparto["Lavanderías y tintorerías"] - reparto["Salones de belleza"]).sort_values().index
]

fig, ax = plt.subplots(figsize=(9, 6))
y = np.arange(len(reparto))
ax.hlines(y, reparto.min(axis=1), reparto.max(axis=1), color=COLORES["gris_claro"], lw=2)
for giro, color in zip(
    ["Salones de belleza", "Papelerías", "Lavanderías y tintorerías"],
    [COLORES["acento"], COLORES["terciario"], COLORES["secundario"]],
):
    ax.scatter(reparto[giro], y, s=40, color=color, label=giro, zorder=3)
ax.set_yticks(y, reparto.index)
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f} %"))
ax.set_xlabel("% de los establecimientos del giro en la CDMX")
ax.set_title("Reparto por alcaldía (arriba, donde lavanderías pesa más que salones)")
ax.grid(axis="x", color=COLORES["gris_claro"])
ax.grid(axis="y", visible=False)
ax.legend(loc="center right")
plt.tight_layout()
guardar_figura(fig, "02_reparto_alcaldias")
plt.show()

con_sal = conteo_ageb.loc["812110"] > 0
con_lav = conteo_ageb.loc["812210"] > 0
md(
    f"AGEBs con salones y sin lavanderías: **{(con_sal & ~con_lav).sum():,}**; con lavanderías y "
    f"sin salones: {(~con_sal & con_lav).sum():,}; sin ninguno de los dos: "
    f"{(~con_sal & ~con_lav).sum():,} (de {N_AGEBS:,})."
)

# %% [markdown]
# **Conclusión 5.**
# - **Salones combina volumen y estructura**: 8.8 establecimientos por AGEB en promedio (entre
#   los de servicio solo lo supera abarrotes, con 14.6), cobertura de 82 % y la relación más
#   fuerte con el entorno (0.86).
# - **Es un micronegocio independiente**: 97 % con 0 a 5 personas y 86 % personas físicas.
#   Minisúper (10 % micro, 1 % persona física) y, en menor grado, farmacias (77 % persona
#   física) y restaurantes a la carta (54 % micro) son giros donde la ubicación la deciden
#   cadenas, no la demanda local.
# - **Salones es el giro con más registros del lote 2024-11** (41 %, contra 21–31 % de los
#   demás): antes del Censo Económico 2024 era el giro más sub-registrado. Es un riesgo para el
#   modelo, no una señal de rotación (sección 6).
# - **Lavanderías es un mercado distinto**: menos volumen (2.0 por AGEB), 66 % de cobertura y
#   458 AGEBs con salones pero sin lavanderías (solo 27 al revés). Pesa más en el centro y sur
#   (Coyoacán, Benito Juárez, Tlalpan), mientras salones y papelerías pesan más en el oriente y
#   norte (Iztapalapa, Gustavo A. Madero).
# - Papelerías se parece a salones en reparto y perfil (98 % micro, 79 % de cobertura) pero con
#   la mitad de establecimientos y menor relación con el entorno (0.72).
#
# ## 6. Decisión y riesgos
#
# Lectura de negocio de los candidatos. Las cifras vienen de las secciones 4 y 5; los
# argumentos sobre cómo se decide la ubicación de cada giro son juicio de dominio.
#
# | Candidato | Datos 05/2026 | Lectura |
# |---|---|---|
# | **Salones de belleza (812110)** | 23,535; 82 % de cobertura; 97 % micro; entorno 0.86 | **Elegido.** Servicio personal de demanda local, mucho volumen, sin cadenas que decidan la ubicación |
# | Papelerías (465311) | 12,213; 79 %; 98 % micro; entorno 0.72 | Mejor alternativa por datos: demanda ligada a población en edad escolar. Mitad de volumen y ticket bajo |
# | Lavanderías y tintorerías (812210) | 5,229; 66 %; 97 % micro; entorno 0.65 | Mercado con huecos literales (25 % de AGEBs sin ninguna) y un indicador de demanda casi directo en el Censo (viviendas sin lavadora). Cuatro veces menos volumen |
# | Taquerías y antojitos (722514, 722513) | 10,295 y 9,550; 72 %; entorno 0.81 y 0.78 | La demanda depende del flujo de personas (trabajo, tránsito), que el Censo residencial no mide |
# | Abarrotes (461110) | 38,996; 92 %; entorno 0.65 | Conteo casi proporcional a la población: la brecha no agregaría información sobre el Censo |
# | Consultorios dentales (621211) | 7,420; 68 % | Un tercio del volumen; la oferta depende de ingreso y seguridad social, que el Censo mide con ruido |
# | Farmacias (464111), minisúper (462112) | 6,572 y 3,065 | Ubicación decidida por cadenas: minisúper es 10 % micro y 1 % persona física |
# | Restaurantes a la carta (722511) | 7,781; 54 % micro | Demanda de población flotante y negocios más grandes |
# | Talleres mecánicos (811111) | 5,153; 60 %; entorno 0.59 | Demanda ligada a vehículos y vialidades, no a residentes |
# | Cerveza (461212) | 1,033; 28 % | Sale del embudo por tamaño y cobertura; regulación de alcohol que no se modela |
#
# **Por qué salones:**
# 1. **Volumen y cobertura**: segunda clase de la CDMX en ambos, solo detrás de abarrotes, y
#    dentro del embudo con cualquier umbral razonable.
# 2. **Estructura que modelar**: es la clase cuyo conteo por AGEB sigue más de cerca la
#    actividad de la zona, así que hay señal para estimar cuántos *debería* haber.
# 3. **Demanda local**: el cliente suele vivir o trabajar cerca y la ubicación la decide un
#    micronegocio independiente; las variables del Censo 2020 (población por edad y sexo,
#    hogares) tienen sentido como demanda.
# 4. **No depende de lo que el DENUE mide mal**: el modelo usa el conteo por AGEB de una sola
#    edición, sin altas, bajas ni `fecha_alta`.
#
# **Riesgos y limitaciones:**
# - **Sub-registro**: 41 % de los salones vigentes entró con el lote del Censo Económico 2024 y
#   el 97 % son micronegocios, el segmento que el directorio actualiza con menos frecuencia.
#   Parte de una "brecha" estimada puede ser sub-registro y no falta de oferta.
# - **La clase mezcla negocios distintos**: salones, peluquerías y clínicas de belleza.
# - **Una sola edición**: el modelo es un corte transversal; no se valida contra aperturas
#   futuras (EDA 01).
