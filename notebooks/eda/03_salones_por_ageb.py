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
# # EDA 03 · Salones por AGEB: la variable respuesta
#
# **Pregunta.** ¿Cómo se comporta el número de salones de belleza por AGEB, la variable que el
# modelo va a explicar? Su distribución, dónde están los ceros, cómo se reparte en la ciudad y
# qué tipo de negocio es definen la familia del modelo, las variables explicativas que hacen
# falta y cómo validar.
#
# **Datos.** DENUE completo de la CDMX, edición de referencia **05/2026**, clase SCIAN 812110
# (salones y clínicas de belleza y peluquerías). El conteo por AGEB lo calcula
# `geonegocio_cdmx.etl.denue.agregar_ageb`. Requiere haber corrido
# `uv run python -m geonegocio_cdmx.etl.denue` (ver EDA 01).
#
# **Universo de AGEBs.** Aquí se usan las 2,665 AGEBs con al menos un establecimiento en la
# DENUE. Es un universo provisional: el definitivo son las AGEBs urbanas con población del Censo
# 2020 (EDA 01, sección 7), que agrega AGEBs residenciales sin ningún negocio registrado.
#
# **Estructura.**
# 1. Distribución del conteo
# 2. ¿Dónde están los ceros?
# 3. Concentración y mapa
# 4. Salones por alcaldía
# 5. Perfil del negocio
# 6. Conclusiones e implicaciones para el modelo

# %%
from math import lgamma

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display

from geonegocio_cdmx.config import load_config
from geonegocio_cdmx.etl.denue import MICRO, SCIAN_SALONES, agregar_ageb, cargar_edicion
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

aplicar_estilo()
pd.set_option("display.max_colwidth", 60)


def md(texto: str) -> None:
    """Muestra texto Markdown generado con los datos."""
    display(Markdown(texto))


def con_miles(df: pd.DataFrame, decimales: int = 0):
    """Tabla con separador de miles; solo cambia la presentación."""
    return df.style.format(precision=decimales, thousands=",")


COLUMNAS = ["edicion", "id", "codigo_act", "nom_estab", "per_ocu", "agebkey", "municipio",
            "nomb_asent", "raz_social", "tipocencom", "tipounieco", "latitud", "longitud"]  # fmt: skip
ref = cargar_edicion(REF, COLUMNAS, cfg)
salones = ref[ref["codigo_act"] == SCIAN_SALONES]

# Una fila por AGEB del universo, con su conteo de salones (0 si no tiene) y el resto de la
# actividad económica registrada. La ubicación es la mediana de las coordenadas de sus
# establecimientos: un centro aproximado, solo para dibujar.
por_ageb = (
    ref.groupby("agebkey")
    .agg(
        alcaldia=("municipio", "first"),
        establecimientos=("id", "size"),
        latitud=("latitud", "median"),
        longitud=("longitud", "median"),
    )
    .join(agregar_ageb(ref).set_index("agebkey")["n_salones"])
    .fillna({"n_salones": 0})
    .astype({"n_salones": int})
)
por_ageb["otros_establecimientos"] = por_ageb["establecimientos"] - por_ageb["n_salones"]
assert por_ageb["n_salones"].sum() == len(salones), "El conteo por AGEB no cuadra con el total"
md(
    f"Edición {REF}: **{len(salones):,}** salones en {por_ageb['n_salones'].gt(0).sum():,} de "
    f"{len(por_ageb):,} AGEBs."
)

# %% [markdown]
# ## 1. Distribución del conteo
#
# Se compara la distribución observada con dos distribuciones de conteo con la misma media:
# Poisson (varianza igual a la media) y binomial negativa (varianza mayor que la media; el
# parámetro de dispersión se estima por momentos). Sin variables explicativas, esta comparación
# solo describe la forma de la variable; el modelo condiciona en las características de cada
# AGEB.


# %%
def pmf_poisson(k: np.ndarray, media: float) -> np.ndarray:
    """Probabilidad de k bajo una Poisson con la media dada."""
    return np.exp([ki * np.log(media) - media - lgamma(ki + 1) for ki in k])


def pmf_binomial_negativa(k: np.ndarray, media: float, varianza: float) -> np.ndarray:
    """Probabilidad de k bajo una binomial negativa con la media y la varianza dadas."""
    r = media**2 / (varianza - media)  # dispersión por momentos
    p = r / (r + media)
    return np.exp(
        [
            lgamma(ki + r) - lgamma(r) - lgamma(ki + 1) + r * np.log(p) + ki * np.log(1 - p)
            for ki in k
        ]
    )


y = por_ageb["n_salones"]
media, varianza = y.mean(), y.var()
k = np.arange(0, 46)
observado = y.value_counts().reindex(k, fill_value=0) / len(y)

fig, ax = plt.subplots(figsize=(11, 4.4))
ax.bar(k, observado, color=COLORES["acento"], alpha=0.85, label="observado")
ax.plot(k, pmf_poisson(k, media), color=COLORES["tinta"], ls="--", lw=1.5, label="Poisson")
ax.plot(k, pmf_binomial_negativa(k, media, varianza), color=COLORES["secundario"], lw=2,
        label="binomial negativa")  # fmt: skip
ax.set_xlabel("Salones en la AGEB (eje recortado en 45)")
ax.set_ylabel("Proporción de AGEBs")
ax.set_title(f"Salones por AGEB, {REF}: observado contra Poisson y binomial negativa")
ax.legend()
plt.tight_layout()
guardar_figura(fig, "03_distribucion_conteo")
plt.show()

resumen = pd.Series(
    {
        "AGEBs": len(y),
        "media": media,
        "varianza": varianza,
        "varianza / media": varianza / media,
        "mediana": y.median(),
        "máximo": y.max(),
        "% de ceros observado": 100 * y.eq(0).mean(),
        "% de ceros esperado, Poisson": 100 * pmf_poisson([0], media)[0],
        "% de ceros esperado, binomial negativa": 100
        * pmf_binomial_negativa([0], media, varianza)[0],
        "AGEBs con más de 45 salones": int(y.gt(45).sum()),
    },
    name="valor",
)
guardar_tabla(resumen.rename_axis("indicador").to_frame(), "03_resumen_conteo")
resumen.to_frame().style.format(precision=2, thousands=",")

# %% [markdown]
# **Conclusión 1.**
# - **Sobredispersión fuerte**: la varianza es 8.8 veces la media (media 8.8, varianza 77.6).
#   Una Poisson con la misma media pondría casi todas las AGEBs entre 4 y 14 salones y
#   prácticamente ningún cero (0.01 %); se descarta.
# - La binomial negativa reproduce la forma del resto de la distribución (decreciente, con cola
#   larga hasta 67), pero aun así espera 8.5 % de ceros contra **18 %** observado. Hay más ceros
#   de los que explica la dispersión: la sección 2 muestra de dónde vienen.
#
# ## 2. ¿Dónde están los ceros?
#
# Si los ceros fueran AGEBs con demanda y sin oferta, serían justo las oportunidades que busca
# el producto. Si son AGEBs sin actividad económica (parques, zonas industriales, periferia
# rural), son ceros estructurales. Se comparan con el número de **otros** establecimientos
# registrados en la AGEB (todos menos los salones).

# %%
decil = pd.qcut(por_ageb["otros_establecimientos"], 10, labels=False) + 1
por_decil = (
    por_ageb.groupby(decil)
    .agg(
        agebs=("n_salones", "size"),
        otros_establecimientos_mediana=("otros_establecimientos", "median"),
        salones_media=("n_salones", "mean"),
        ceros_pct=("n_salones", lambda s: 100 * s.eq(0).mean()),
    )
    .rename_axis("decil_otros_establecimientos")
)
r = np.corrcoef(np.log1p(por_ageb["otros_establecimientos"]), np.log1p(por_ageb["n_salones"]))[0, 1]

fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
ax[0].scatter(por_ageb["otros_establecimientos"], por_ageb["n_salones"], s=8, alpha=0.35,
              color=COLORES["acento"], edgecolor="none")  # fmt: skip
ax[0].set_xscale("symlog", linthresh=1)
ax[0].set_yscale("symlog", linthresh=1)
for eje in (ax[0].xaxis, ax[0].yaxis):
    eje.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
ax[0].set_xlabel("Otros establecimientos en la AGEB (escala log)")
ax[0].set_ylabel("Salones en la AGEB (escala log)")
ax[0].set_title(f"Salones contra el resto de la actividad (r de log(1+x) = {r:.2f})")
ax[0].grid(axis="x", color=COLORES["gris_claro"])

ax[1].bar(por_decil.index, por_decil["ceros_pct"], color=COLORES["acento"])
for x, (v, m) in enumerate(
    zip(por_decil["ceros_pct"], por_decil["otros_establecimientos_mediana"]), 1
):
    ax[1].text(x, v, f"{v:.0f} %", ha="center", va="bottom", fontsize=8)
    ax[1].text(x, -9, f"{m:,.0f}", ha="center", fontsize=8, color=COLORES["gris"])
ax[1].set_xticks(por_decil.index)
ax[1].set_ylim(-14, 105)
ax[1].set_xlabel("Decil de otros establecimientos (en gris, la mediana de cada decil)")
ax[1].set_ylabel("% de AGEBs sin salones")
ax[1].set_title("AGEBs sin salones según la actividad de la AGEB")
plt.tight_layout()
guardar_figura(fig, "03_ceros_actividad")
plt.show()

ceros = por_ageb[por_ageb["n_salones"].eq(0)]
md(
    f"De las **{len(ceros):,}** AGEBs sin salones, **{ceros['otros_establecimientos'].lt(20).sum():,}** "
    f"tienen menos de 20 establecimientos de otros giros (mediana: "
    f"{ceros['otros_establecimientos'].median():.0f}). Solo "
    f"{ceros['otros_establecimientos'].ge(100).sum():,} tienen 100 o más."
)
con_miles(por_decil, 1)

# %% [markdown]
# **Conclusión 2.**
# - **Los ceros son AGEBs casi sin actividad económica, no zonas con demanda y sin oferta.** En
#   el decil con menos establecimientos (mediana: 2) el 96 % de las AGEBs no tiene salones; en el
#   segundo (mediana: 14), el 56 %. Desde el cuarto decil, 3 % o menos. De las 479 AGEBs sin
#   salones, 395 tienen menos de 20 establecimientos de otros giros y solo 10 tienen 100 o más.
# - Son ceros estructurales: zonas rurales, industriales, parques o equipamientos. Un modelo que
#   los trate como "oportunidad" estaría equivocado. Si las variables explicativas (población,
#   actividad) capturan qué AGEBs no tienen vida comercial, una binomial negativa puede bastar;
#   si no, hace falta un modelo de dos partes (*hurdle*).
# - **El conteo de salones sigue de cerca la actividad del resto de la AGEB** (r = 0.85 en
#   escala log). Es el predictor más fuerte a la vista, pero usarlo cambia la pregunta: la brecha
#   se mediría respecto a la actividad comercial de la zona y no respecto a su población.
#
# ## 3. Concentración y mapa
#
# ¿Los salones se reparten de forma pareja o se concentran en pocas AGEBs? ¿Las AGEBs con
# muchos salones están juntas?

# %%
orden = y.sort_values(ascending=False)
top_10pct = orden.head(int(len(orden) * 0.10)).sum() / orden.sum()
colonia = salones.groupby("agebkey")["nomb_asent"].agg(lambda s: s.mode().iloc[0])
top = por_ageb.loc[orden.head(10).index, ["alcaldia", "n_salones", "establecimientos"]].join(
    colonia.rename("colonia_mas_frecuente")
)

fig, ax = plt.subplots(figsize=(7.5, 7.5))
sin = por_ageb[por_ageb["n_salones"].eq(0)]
con = por_ageb[por_ageb["n_salones"].gt(0)].sort_values("n_salones")
ax.scatter(sin["longitud"], sin["latitud"], s=6, color=COLORES["gris_claro"], label="sin salones")
puntos = ax.scatter(con["longitud"], con["latitud"], c=con["n_salones"], s=10, cmap="Reds",
                    norm=plt.matplotlib.colors.LogNorm())  # fmt: skip
barra = fig.colorbar(puntos, ax=ax, shrink=0.6, label="salones en la AGEB (escala log)")
barra.set_ticks([1, 3, 10, 30, 60], labels=["1", "3", "10", "30", "60"])
ax.set_aspect(1 / np.cos(np.deg2rad((LIMITES["lat_min"] + LIMITES["lat_max"]) / 2)))
ax.set_xticks([])
ax.set_yticks([])
ax.grid(False)
for borde in ax.spines.values():
    borde.set_visible(False)
ax.set_title(f"Salones por AGEB, {REF} (un punto por AGEB)")
ax.legend(loc="lower left")
plt.tight_layout()
guardar_figura(fig, "03_mapa_salones_ageb")
plt.show()

md(
    f"El 10 % de las AGEBs con más salones concentra el **{100 * top_10pct:.0f} %** de los "
    f"salones; el 50 % con más salones, el {100 * orden.head(len(orden) // 2).sum() / orden.sum():.0f} %."
)
con_miles(top)

# %% [markdown]
# **Conclusión 3.**
# - **Concentración moderada**: el 10 % de las AGEBs con más salones tiene el 32 % de ellos y la
#   mitad de las AGEBs tiene el 87 %.
# - Las AGEBs con más salones (46 a 67) son centros de barrio y corredores comerciales con 600 a
#   1,100 establecimientos: Tacuba, Cuautepec, el centro de Cuajimalpa, la Guerrero, la Roma Sur,
#   el Centro. Un conteo alto no es necesariamente saturación: puede reflejar clientela que
#   llega de otras zonas.
# - **El patrón es espacialmente agrupado**: las AGEBs con muchos salones se juntan en el oriente
#   (Iztapalapa) y el norte (Gustavo A. Madero), y las AGEBs sin salones en el sur rural (Tlalpan,
#   Xochimilco, Milpa Alta) y el poniente. AGEBs vecinas se parecen, así que una validación con
#   AGEBs al azar dejaría vecinas en entrenamiento y prueba y sobrestimaría el desempeño.
#
# ## 4. Salones por alcaldía
#
# La alcaldía es la unidad natural para agrupar AGEBs en la validación cruzada espacial (cada
# pliegue deja fuera una alcaldía completa). Importa cuántas AGEBs tiene cada una y si su nivel
# de salones es parecido.

# %%
es_81 = ref["codigo_act"].str.startswith("81")
alcaldias = pd.DataFrame(
    {
        "agebs": por_ageb.groupby("alcaldia").size(),
        "salones": salones["municipio"].value_counts(),
        "establecimientos": ref["municipio"].value_counts(),
        "sector_81": ref.loc[es_81, "municipio"].value_counts(),
        "media_por_ageb": por_ageb.groupby("alcaldia")["n_salones"].mean(),
        "ceros_pct": por_ageb.groupby("alcaldia")["n_salones"].agg(lambda s: 100 * s.eq(0).mean()),
    }
).rename_axis("alcaldia")
alcaldias["salones_pct_cdmx"] = 100 * alcaldias["salones"] / alcaldias["salones"].sum()
alcaldias["salones_x100_establecimientos"] = (
    100 * alcaldias["salones"] / alcaldias["establecimientos"]
)
alcaldias["salones_pct_sector_81"] = 100 * alcaldias["salones"] / alcaldias["sector_81"]
alcaldias = alcaldias.drop(columns=["establecimientos", "sector_81"]).sort_values("salones")
guardar_tabla(alcaldias, "03_salones_por_alcaldia")

fig, ax = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
ax[0].barh(alcaldias.index, alcaldias["salones"], color=COLORES["acento"])
for i, (v, n) in enumerate(zip(alcaldias["salones"], alcaldias["agebs"])):
    ax[0].text(v, i, f" {v:,} ({n} AGEBs)", va="center", fontsize=8)
ax[0].set_xlim(0, alcaldias["salones"].max() * 1.35)
ax[0].set_title("Salones (y AGEBs) por alcaldía")
ax[0].grid(axis="y", visible=False)
formato_miles(ax[0], "x")
ax[1].scatter(alcaldias["salones_x100_establecimientos"], alcaldias.index, color=COLORES["acento"],
              s=40, zorder=3)  # fmt: skip
promedio = 100 * len(salones) / len(ref)
ax[1].axvline(promedio, color=COLORES["tinta"], ls="--", lw=0.8)
ax[1].text(promedio, len(alcaldias) - 0.5, f" CDMX: {promedio:.1f}", fontsize=8, va="bottom")
ax[1].set_title("Salones por cada 100 establecimientos")
ax[1].grid(axis="x", color=COLORES["gris_claro"])
ax[1].grid(axis="y", visible=False)
plt.tight_layout()
guardar_figura(fig, "03_salones_por_alcaldia")
plt.show()

con_miles(alcaldias.sort_values("salones", ascending=False), 1)

# %% [markdown]
# **Conclusión 4.**
# - **Las alcaldías son grupos muy desiguales**: de 45 AGEBs (Cuajimalpa) a 457 (Iztapalapa, 17 %
#   de las AGEBs y 22 % de los salones). En una validación que deja fuera una alcaldía a la vez,
#   los pliegues tendrán tamaños muy distintos; conviene reportar el error por pliegue y no solo
#   el promedio.
# - Dos alcaldías son atípicas y pondrán a prueba la extrapolación del modelo: **Milpa Alta**
#   (72 % de AGEBs sin salones, rural) y **Cuauhtémoc** (2.6 salones por cada 100
#   establecimientos contra 5.1 de la CDMX: el comercio no residencial del centro diluye la
#   proporción). Venustiano Carranza (3.9) y Miguel Hidalgo (4.1) siguen el mismo patrón que
#   Cuauhtémoc.
# - Los salones son entre 33 % y 42 % del sector 81 en todas las alcaldías salvo Cuauhtémoc
#   (24 %). Fuera de los ceros rurales y del centro comercial, la proporción de salones es
#   parecida en toda la ciudad: la variación que importa está **dentro** de cada alcaldía, entre
#   AGEBs.
#
# ## 5. Perfil del negocio
#
# ¿Qué tipo de establecimiento es un salón en el DENUE? Importa para saber qué variables
# tienen sentido (por ejemplo, si hay cadenas cuya ubicación no responde a la demanda local) y
# qué tan confiable es el registro.

# %%
razon = salones["raz_social"].str.upper().str.strip().value_counts()
perfil = pd.Series(
    {
        "0 a 5 personas (%)": 100 * salones["per_ocu"].eq(MICRO).mean(),
        "persona física, sin razón social (%)": 100 * salones["raz_social"].isna().mean(),
        "establecimiento fijo (%)": 100 * salones["tipounieco"].eq("Fijo").mean(),
        "en mercado público (%)": 100 * salones["tipocencom"].eq("MERCADO PUBLICO").mean(),
        "en plaza, centro o edificio comercial (%)": 100
        * salones["tipocencom"]
        .isin(["CENTRO Y PLAZA COMERCIAL", "EDIFICIO COMERCIAL Y DE SERVICIOS"])
        .mean(),
        "salones en razones sociales con 5 o más": int(razon[razon >= 5].sum()),
    },
    name="valor",
)
display(perfil.to_frame().style.format(precision=1, thousands=","))

nombres = salones["nom_estab"].str.lower().str.strip().value_counts()
md(
    "Nombres más repetidos: "
    + "; ".join(f"«{n}» ({v:,})" for n, v in nombres.head(10).items())
    + ". Razones sociales más repetidas: "
    + "; ".join(f"«{n}» ({v:,})" for n, v in razon.head(5).items())
    + "."
)

# %% [markdown]
# **Conclusión 5.**
# - **El salón típico es un micronegocio independiente**: 97 % con 0 a 5 personas, 86 % de
#   personas físicas y 99 % fijos. Menos de 1 de cada 10 está en un mercado público (4.6 %) o
#   en una plaza o edificio comercial (4.8 %).
# - **No hay cadenas relevantes.** Los nombres más repetidos son genéricos («estetica sin
#   nombre», «barberia»), así que contar nombres repetidos no detecta cadenas. Las razones
#   sociales que más se repiten también son genéricas, y las que tienen 5 o más salones suman
#   104 (0.4 % del giro). La ubicación la decide cada negocio, lo que es consistente con
#   explicar la oferta con la demanda local.
# - Que casi todos sean micronegocios es también la principal limitación: es el segmento que el
#   directorio actualiza con menos frecuencia (EDA 01, sección 5).
#
# ## 6. Conclusiones e implicaciones para el modelo
#
# 1. **Variable respuesta**: número de salones por AGEB en 05/2026; media 8.8 y varianza 77.6.
# 2. **Familia del modelo**: conteos sobredispersos. Poisson queda descartada; la binomial
#    negativa (o modelos de árboles con pérdida Poisson, que no asumen una varianza fija)
#    describe la forma de la distribución.
# 3. **Ceros**: el 18 % de las AGEBs no tiene salones y casi todas son AGEBs sin actividad
#    económica. Son ceros estructurales, no oportunidades. El universo del Censo 2020 agregará
#    AGEBs residenciales sin negocios, así que hay que comparar binomial negativa contra un
#    modelo de dos partes una vez definido ese universo.
# 4. **Variables explicativas**: la actividad económica de la AGEB explica buena parte del
#    conteo (r = 0.85), pero medir la brecha contra la actividad y no contra la población cambia
#    la pregunta del producto.
# 5. **Validación**: el patrón es espacialmente agrupado, así que la validación separa zonas.
#    Agrupar por alcaldía da pliegues de 45 a 457 AGEBs, con Milpa Alta y Cuauhtémoc como casos
#    atípicos; el error se reporta por pliegue.
# 6. **Perfil**: micronegocios independientes, sin cadenas. No se necesita una variable de
#    cadenas, y una unidad en el conteo equivale a un negocio pequeño.
#
# **Limitación.** El universo de esta sección (AGEBs con algún establecimiento) es provisional;
# las cifras de ceros cambian con el universo del Censo 2020.
