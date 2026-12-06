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
#     display_name: geonegocio-cdmx
#     language: python
#     name: python3
# ---

# %% [markdown]
# # EDA-01 · ¿Qué negocio elegimos para el modelo de ML?
#
# **Datos:** DENUE (INEGI), sector SCIAN 81, CDMX, ediciones
# 2025-05, 2026-05 y 2026-11 (salida del ETL en `data/interim/`).
#
# Este notebook cubre las dos primeras etapas de CRISP-DM:
#
# 1. **Comprensión del negocio**: qué queremos predecir y qué hace a un giro un buen
#    candidato.
# 2. **Comprensión de los datos**: qué dicen los datos sobre cada giro candidato y qué
#    limitaciones tienen para el modelado.
#
# Termina con una recomendación de giro y las decisiones que siguen para la etapa de
# preparación de datos.

# %% [markdown]
# ## 1. Comprensión del negocio
#
# **Objetivo del proyecto:** identificar zonas de la CDMX con oportunidad para abrir un
# negocio, es decir, zonas donde la oferta actual de un giro es baja respecto a lo que
# las características de la zona permitirían esperar.
#
# **Primera decisión:** elegir el giro (clase SCIAN de 6 dígitos). Un buen candidato para
# ML debe cumplir:
#
# | Criterio | Por qué importa | Cómo se mide aquí |
# |---|---|---|
# | Volumen | El modelo necesita muchos ejemplos repartidos en muchas zonas | Establecimientos en 2026-11 |
# | Demanda de proximidad | La ubicación solo decide el éxito si el cliente llega caminando o en trayectos cortos | Juicio: servicio al consumidor final (B2C) |
# | Perfil emprendedor | Que el resultado sirva a quien abre un negocio pequeño | % de establecimientos con 0 a 5 personas |
# | Dinamismo | Un giro que se renueva deja huecos y entradas que el modelo puede detectar | % incorporado al DENUE en 2024 o después |
# | Variación espacial | Si el giro está en todas partes por igual, no hay zona que recomendar | Cobertura y dispersión por AGEB |

# %%
# --- Librerías ---
from itertools import pairwise  # recorre una lista en pares consecutivos (edición vs. siguiente)

import matplotlib.pyplot as plt  # gráficas
import numpy as np  # cálculos numéricos
import pandas as pd  # tablas (DataFrames)
from IPython.display import display  # muestra una tabla a mitad de celda (no solo la última)
from matplotlib.colors import LinearSegmentedColormap  # escala de color para los mapas
from matplotlib.ticker import StrMethodFormatter  # formato de los números en los ejes
from plotnine import (  # gráficas por capas (gramática de gráficos, estilo ggplot2)
    aes,
    element_blank,
    element_line,
    element_text,
    geom_point,
    geom_segment,
    ggplot,
    labs,
    scale_fill_manual,
    scale_x_continuous,
    theme,
    theme_minimal,
)

from geonegocio_cdmx.config import load_config  # lee config.yaml con rutas absolutas
from geonegocio_cdmx.etl.denue import cargar_edicion  # edición homologada por el ETL

# --- Presentación de tablas ---
pd.set_option("display.max_colwidth", 60)  # recorta textos largos a 60 caracteres
pd.set_option("display.width", 160)  # ancho máximo antes de partir la tabla en bloques


def con_miles(df: pd.DataFrame, decimales: int = 1) -> "pd.io.formats.style.Styler":
    """Muestra una tabla con separador de miles (23,565) y los decimales indicados.

    Solo cambia cómo se ve la tabla; los datos siguen siendo numéricos.
    """
    return df.style.format(precision=decimales, thousands=",")


# Separador de miles en los ejes de las gráficas (ej. 20,000 en lugar de 20000).
MILES_EN_EJE = StrMethodFormatter("{x:,.0f}")

# --- Parámetros del proyecto (config.yaml, los mismos que usa el ETL) ---
cfg = load_config()
# Ediciones de este EDA, en orden: un subconjunto de las que homologa el ETL (denue.ediciones).
EDICIONES = ["2025-05", "2026-05", "2026-11"]
assert set(EDICIONES) <= set(cfg["denue"]["ediciones"]), "Edición fuera de config.yaml"
SECTOR = "81"  # SCIAN 81: otros servicios excepto actividades gubernamentales
LIMITES = cfg["denue"]["limites_cdmx"]  # lat/lon mínimos y máximos: encuadre de los mapas

# --- Colores: un solo tono para lo que se mide, gris para el contexto ---
AZUL = "#257de0"  # barras y valores destacados; primer giro en comparativas
NARANJA = "#f47230"  # segundo giro en comparativas
GRIS = "#c8c8c8"  # contexto (ej. años no censales) y bordes de ejes
TEXTO = "#191919"  # títulos y números
TEXTO_SECUNDARIO = "#666666"  # etiquetas de ejes, más tenues para que resalten los datos
# Escala de un solo tono para los mapas: claro = pocos establecimientos, oscuro = muchos.
SECUENCIAL_AZUL = LinearSegmentedColormap.from_list(
    "azul", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)

# --- Estilo por omisión de todas las gráficas del notebook ---
plt.rcParams.update(
    {
        "axes.spines.top": False,  # sin borde superior
        "axes.spines.right": False,  # sin borde derecho
        "axes.edgecolor": GRIS,  # ejes en gris: el marco no compite con los datos
        "axes.labelcolor": TEXTO_SECUNDARIO,
        "xtick.color": TEXTO_SECUNDARIO,
        "ytick.color": TEXTO_SECUNDARIO,
        "axes.titlecolor": TEXTO,
        "axes.titlesize": 12,
        "figure.dpi": 110,  # resolución de las imágenes
    }
)

# %% [markdown]
# ## 2. Comprensión de los datos
#
# ### 2.1 Carga
#
# Cada edición se lee ya homologada por el ETL (`geonegocio_cdmx.etl.denue`, CDMX completa) y
# aquí se filtra al sector 81 con coordenadas dentro de la CDMX. Las columnas de AGEB y manzana
# cambian de nombre entre ediciones (`ageb` → `cve_ageb`, `manzana` → `cve_mza`); el ETL ya las
# homologa como `ageb` y `manzana`, y aquí se usan con el prefijo `cve_`.

# %%
denue = {}
for edicion in EDICIONES:
    df = cargar_edicion(edicion, cfg=cfg)
    dentro = df["latitud"].between(LIMITES["lat_min"], LIMITES["lat_max"]) & df["longitud"].between(
        LIMITES["lon_min"], LIMITES["lon_max"]
    )
    df = df[df["codigo_act"].str.startswith(SECTOR, na=False) & dentro]
    df = df.drop(columns=["edicion", "agebkey"]).reset_index(drop=True)
    df = df.rename(columns={"ageb": "cve_ageb", "manzana": "cve_mza"})
    df["clave_ageb"] = df["cve_mun"] + df["cve_ageb"]
    denue[edicion] = df

actual = denue[EDICIONES[-1]]
resumen_ediciones = pd.DataFrame(
    {
        "establecimientos": {e: len(d) for e, d in denue.items()},
        "clases_scian": {e: d["codigo_act"].nunique() for e, d in denue.items()},
        "agebs": {e: d["clave_ageb"].nunique() for e, d in denue.items()},
    }
)
con_miles(resumen_ediciones)

# %% [markdown]
# ### 2.2 Diccionario de variables
#
# Descripciones resumidas del diccionario oficial que el INEGI incluye en cada descarga
# (`diccionario_de_datos/denue_diccionario_de_datos.csv`). La actividad se clasifica con el
# **SCIAN 2018**. Todas las columnas se leen como texto, salvo `latitud` y `longitud`, que el
# ETL convierte a número.
#
# - **Completitud**: % de registros con valor en la edición 2026-11 (CDMX, sector 81).
# - **Ediciones**: en cuáles de las tres ediciones aparece la columna (tras homologar
#   `ageb` y `manzana`).
# - **Uso en el proyecto**: para qué sirve en este análisis o en el modelo.

# %%
DICCIONARIO = [
    # (variable, descripción, uso en el proyecto)
    (
        "id",
        "Identificador numérico único del establecimiento en el DENUE.",
        "Llave para comparar ediciones (altas y bajas); regla DQ de duplicados.",
    ),
    (
        "clee",
        (
            "Clave Estadística Empresarial: única por establecimiento (28 caracteres);"
            " inicia con entidad, municipio y clase SCIAN."
        ),
        (
            "Regla DQ de duplicados dentro de cada edición. No es llave entre ediciones (el"
            " INEGI la reasignó en 05/2026; usar id) ni agrupa sucursales de una cadena."
        ),
    ),
    (
        "nom_estab",
        "Nombre comercial; si no tiene, el nombre genérico de la actividad.",
        "Descriptivo; apoyo para detectar cadenas.",
    ),
    (
        "raz_social",
        "Razón social de personas morales; vacía para personas físicas (confidencialidad).",
        "Indicador de formalidad: persona moral o física.",
    ),
    (
        "codigo_act",
        "Clase SCIAN 2018 de la actividad principal (6 dígitos).",
        "Filtro de sector y elección del giro.",
    ),
    ("nombre_act", "Nombre de la clase SCIAN.", "Descriptivo."),
    (
        "per_ocu",
        "Rango de personal ocupado: 0 a 5, 6 a 10, 11 a 30, 31 a 50, 51 a 100, 101 a 250, 251 y más.",
        "Tamaño del negocio; perfil micro.",
    ),
    (
        "tipo_vial",
        "Tipo de vialidad del domicilio (calle, avenida, andador...).",
        "Posible variable: ubicación sobre avenida.",
    ),
    ("nom_vial", "Nombre de la vialidad del domicilio.", "No se usa."),
    ("tipo_v_e_1", "Tipo de la primera vialidad de referencia (entre calles).", "No se usa."),
    ("nom_v_e_1", "Nombre de la primera vialidad de referencia.", "No se usa."),
    ("tipo_v_e_2", "Tipo de la segunda vialidad de referencia (entre calles).", "No se usa."),
    ("nom_v_e_2", "Nombre de la segunda vialidad de referencia.", "No se usa."),
    ("tipo_v_e_3", "Tipo de la vialidad posterior de referencia.", "No se usa."),
    ("nom_v_e_3", "Nombre de la vialidad posterior de referencia.", "No se usa."),
    ("numero_ext", "Número exterior.", "No se usa: la ubicación viene en coordenadas."),
    ("letra_ext", "Letra del número exterior.", "No se usa."),
    ("edificio", "Nombre del edificio donde está el establecimiento.", "No se usa."),
    ("edificio_e", "Piso o nivel dentro del edificio.", "No se usa."),
    ("numero_int", "Número interior.", "No se usa."),
    ("letra_int", "Letra del número interior.", "No se usa."),
    (
        "tipo_asent",
        "Tipo de asentamiento (colonia, fraccionamiento, unidad habitacional...).",
        "Descriptivo de la zona.",
    ),
    (
        "nomb_asent",
        "Nombre del asentamiento (colonia).",
        "Etiqueta legible de las zonas; agregación por colonia.",
    ),
    (
        "tipocencom",
        "Tipo de plaza o centro comercial donde está el establecimiento.",
        "Marcar negocios dentro de plazas (concentraciones atípicas).",
    ),
    ("nom_cencom", "Nombre de la plaza o centro comercial.", "Igual que `tipocencom`."),
    ("num_local", "Número de local dentro de la plaza.", "No se usa."),
    ("cod_postal", "Código postal (5 dígitos).", "Unidad espacial alternativa."),
    (
        "cvegeo",
        "Clave geoestadística: entidad + municipio + localidad + AGEB + manzana.",
        "Unión con el Censo 2020 a nivel manzana.",
    ),
    ("cve_ent", "Clave de la entidad federativa.", "Filtro a la CDMX (`09`)."),
    ("entidad", "Nombre de la entidad federativa.", "Descriptivo."),
    (
        "cve_mun",
        "Clave del municipio; en la CDMX, de la alcaldía.",
        "Agregación por alcaldía; parte de la clave de AGEB.",
    ),
    ("municipio", "Nombre del municipio o alcaldía.", "Agregación por alcaldía."),
    ("cve_loc", "Clave de la localidad.", "Parte de la clave geoestadística."),
    ("localidad", "Nombre de la localidad.", "Descriptivo."),
    (
        "cve_ageb",
        "Clave del AGEB, unidad básica del Marco Geoestadístico Nacional (antes `ageb`).",
        "Unidad espacial principal; unión con el Censo 2020.",
    ),
    (
        "cve_mza",
        "Clave de la manzana (antes `manzana`).",
        "Unión con el Censo 2020 a nivel manzana.",
    ),
    ("telefono", "Teléfono del establecimiento.", "No se usa (dato de contacto)."),
    (
        "correoelec",
        "Correo electrónico del establecimiento.",
        "Posible indicador de presencia digital.",
    ),
    ("www", "Sitio web del establecimiento.", "Posible indicador de presencia digital."),
    (
        "tipounieco",
        "Tipo de establecimiento: fijo o semifijo.",
        "Posible filtro: solo establecimientos fijos.",
    ),
    ("latitud", "Latitud en grados (WGS84).", "Ubicación; regla DQ; variables espaciales."),
    ("longitud", "Longitud en grados (WGS84).", "Ubicación; regla DQ; variables espaciales."),
    (
        "fecha_alta",
        "Año y mes (AAAA-MM) en que el establecimiento se incorporó al DENUE; no es su fecha de apertura.",
        "Indicador de entrada al mercado; no usar como antigüedad.",
    ),
]


def completitud_pct(columna: pd.Series) -> float:
    """Porcentaje de registros con valor (ni nulo ni texto vacío)."""
    con_valor = columna.notna() & (columna.astype(str).str.strip() != "")
    return round(con_valor.mean() * 100, 1)


diccionario = pd.DataFrame(DICCIONARIO, columns=["variable", "descripcion", "uso_en_el_proyecto"])
diccionario["completitud_pct"] = [completitud_pct(actual[v]) for v in diccionario["variable"]]
diccionario["ediciones"] = [
    ", ".join(e for e, d in denue.items() if v in d.columns) for v in diccionario["variable"]
]
sin_documentar = set(actual.columns) - set(diccionario["variable"]) - {"clave_ageb"}
assert not sin_documentar, f"Columnas sin documentar: {sin_documentar}"

with pd.option_context("display.max_colwidth", None, "display.max_rows", None):
    display(diccionario.set_index("variable"))

# %% [markdown]
# ### 2.3 Hallazgo clave: el DENUE casi no cambia entre ediciones recientes
#
# El `id` de cada establecimiento se conserva entre ediciones, así que se pueden contar
# altas (ids nuevos) y bajas (ids que desaparecen).

# %%
ids = {e: set(d["id"]) for e, d in denue.items()}
pares = list(pairwise(EDICIONES)) + [(EDICIONES[0], EDICIONES[-1])]
altas_bajas = pd.DataFrame(
    [
        {
            "periodo": f"{ini} → {fin}",
            "se_mantienen": len(ids[ini] & ids[fin]),
            "altas": len(ids[fin] - ids[ini]),
            "bajas": len(ids[ini] - ids[fin]),
            "bajas_pct": len(ids[ini] - ids[fin]) / len(ids[ini]) * 100,
        }
        for ini, fin in pares
    ]
)
con_miles(altas_bajas, decimales=2)

# %% [markdown]
# Entre mayo de 2025 y noviembre de 2026 desaparecen apenas unas decenas de
# establecimientos de ~67 mil. En la realidad muchos negocios pequeños cierran cada año,
# así que el DENUE **no** está registrando cierres entre ediciones: se actualiza a fondo
# con cada Censo Económico. Lo confirma `fecha_alta`, que es la fecha de incorporación al
# directorio (no la de apertura del negocio):

# %%
altas_por_anio = actual["fecha_alta"].str[:4].value_counts().sort_index()

fig, ax = plt.subplots(figsize=(9, 3.2))
colores = [
    AZUL if anio in {"2010", "2014", "2019", "2024"} else GRIS for anio in altas_por_anio.index
]
ax.bar(altas_por_anio.index, altas_por_anio.values, color=colores, width=0.6)
ax.set_title("Establecimientos vigentes por año de incorporación al DENUE (2026-11)", loc="left")
ax.set_ylabel("establecimientos")
ax.yaxis.set_major_formatter(MILES_EN_EJE)
ax.grid(axis="y", color="#eeeeee")
ax.set_axisbelow(True)
for anio, valor in altas_por_anio.items():
    if anio in {"2010", "2014", "2019", "2024"}:
        ax.annotate(f"{valor:,}", (anio, valor), ha="center", va="bottom", fontsize=8, color=TEXTO)
ax.text(
    0.99,
    0.95,
    "En azul: años de levantamiento censal",
    transform=ax.transAxes,
    ha="right",
    va="top",
    fontsize=8,
    color=TEXTO_SECUNDARIO,
)
plt.tight_layout()
plt.show()

# %% [markdown]
# **Implicación para ML:** no podemos usar altas y bajas entre estas ediciones como variable
# objetivo (por ejemplo, "¿sobrevive el negocio?"), porque los cierres no se registran
# hasta el siguiente censo. Opciones:
#
# - **Brecha de oferta (recomendada para empezar):** modelar cuántos establecimientos del
#   giro *deberían* existir en cada zona según sus características (demanda, actividad
#   comercial) y comparar contra los que existen. La oportunidad es la diferencia.
# - **Supervivencia entre censos:** requiere descargar ediciones de 2015 y 2020 (antes y
#   después de los Censos Económicos 2014 y 2019) para observar cierres reales.

# %% [markdown]
# ### 2.4 Composición del sector 81 por clase

# %%
total_agebs = actual["clave_ageb"].nunique()
ids_inicio = ids[EDICIONES[0]]


def resumir_clase(grupo: pd.DataFrame) -> pd.Series:
    """Indicadores de selección de giro para una clase SCIAN."""
    por_ageb = grupo["clave_ageb"].value_counts()
    return pd.Series(
        {
            "establecimientos": len(grupo),
            "micro_pct": (grupo["per_ocu"] == "0 a 5 personas").mean() * 100,
            "incorporados_2024_pct": (grupo["fecha_alta"] >= "2024").mean() * 100,
            "altas_periodo": (~grupo["id"].isin(ids_inicio)).sum(),
            "cobertura_agebs_pct": len(por_ageb) / total_agebs * 100,
            "max_en_un_ageb": por_ageb.max(),
        }
    )


clases = (
    actual.groupby(["codigo_act", "nombre_act"])
    .apply(resumir_clase, include_groups=False)
    .sort_values("establecimientos", ascending=False)
    # apply devuelve todo como float; los conteos se regresan a entero.
    .astype({"establecimientos": int, "altas_periodo": int, "max_en_un_ageb": int})
)
con_miles(clases.head(20))

# %%
top = clases.head(15).reset_index().iloc[::-1]
etiquetas = top["nombre_act"].where(
    top["nombre_act"].str.len() <= 48, top["nombre_act"].str.slice(0, 47) + "…"
)

fig, ax = plt.subplots(figsize=(9, 5.5))
ax.barh(etiquetas, top["establecimientos"], color=AZUL, height=0.6)
ax.set_title(
    "Las 15 clases con más establecimientos del sector 81 en la CDMX (2026-11)", loc="left"
)
ax.set_xlabel("establecimientos")
ax.xaxis.set_major_formatter(MILES_EN_EJE)
ax.grid(axis="x", color="#eeeeee")
ax.set_axisbelow(True)
for y, valor in enumerate(top["establecimientos"]):
    ax.annotate(
        f"{valor:,.0f}",
        (valor, y),
        xytext=(3, 0),
        textcoords="offset points",
        va="center",
        fontsize=8,
        color=TEXTO,
    )
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 2.5 Filtro de candidatos
#
# Se descartan clases que no son negocios para el consumidor final o que no dependen de
# la proximidad (asociaciones religiosas y civiles, maquinaria industrial, sanitarios
# públicos) y se exige volumen para entrenar (≥ 1,000 establecimientos) y perfil micro
# (≥ 90 % con 0 a 5 personas).

# %%
NO_B2C_DE_PROXIMIDAD = {
    "813210",  # Asociaciones y organizaciones religiosas
    "813230",  # Asociaciones y organizaciones civiles
    "811312",  # Reparación y mantenimiento de maquinaria y equipo industrial
    "812130",  # Sanitarios públicos y bolerías
}
MIN_ESTABLECIMIENTOS = 1_000
MIN_MICRO_PCT = 90

candidatos = clases.reset_index()
candidatos = candidatos[
    ~candidatos["codigo_act"].isin(NO_B2C_DE_PROXIMIDAD)
    & (candidatos["establecimientos"] >= MIN_ESTABLECIMIENTOS)
    & (candidatos["micro_pct"] >= MIN_MICRO_PCT)
]
con_miles(candidatos)

# %% [markdown]
# ### 2.6 Comparación de los tres finalistas
#
# Los tres giros con más volumen que pasan el filtro: salones de belleza, lavanderías y
# talleres mecánicos. Se comparan en mapa y en cómo se reparten por AGEB.

# %%
FINALISTAS = {
    "812110": "Salones de belleza y peluquerías",
    "812210": "Lavanderías y tintorerías",
    "811111": "Reparación mecánica de autos",
}
denue_finalistas = actual[actual["codigo_act"].isin(FINALISTAS)]

fig, ejes = plt.subplots(1, 3, figsize=(13, 5.2), sharex=True, sharey=True)
aspecto = 1 / np.cos(np.deg2rad((LIMITES["lat_min"] + LIMITES["lat_max"]) / 2))
for ax, (codigo, nombre) in zip(ejes, FINALISTAS.items(), strict=True):
    sub = denue_finalistas[denue_finalistas["codigo_act"] == codigo]
    ax.scatter(actual["longitud"], actual["latitud"], s=0.5, color="#dddddd", rasterized=True)
    hb = ax.hexbin(
        sub["longitud"],
        sub["latitud"],
        gridsize=45,
        mincnt=1,
        cmap=SECUENCIAL_AZUL,
        extent=(LIMITES["lon_min"], LIMITES["lon_max"], LIMITES["lat_min"], LIMITES["lat_max"]),
    )
    ax.set_title(f"{nombre}\n{len(sub):,} establecimientos", loc="left", fontsize=10)
    ax.set_aspect(aspecto)
    ax.set_xticks([])
    ax.set_yticks([])
    for borde in ax.spines.values():
        borde.set_visible(False)
    barra = fig.colorbar(hb, ax=ax, shrink=0.6, pad=0.02)
    barra.set_label("establecimientos por hexágono", color=TEXTO_SECUNDARIO, fontsize=8)
    barra.outline.set_visible(False)
fig.suptitle(
    "Dónde están los tres finalistas (gris: todo el sector 81 como referencia)",
    x=0.01,
    ha="left",
    color=TEXTO,
)
plt.tight_layout(rect=(0, 0, 1, 0.92))
plt.show()

# %% [markdown]
# **Distribución por AGEB.** Para un modelo de brecha de oferta conviene que el giro
# esté en muchas zonas y que su cantidad varíe entre ellas (si todas las zonas tuvieran
# lo mismo, no habría nada que explicar).

# %%
agebs = actual["clave_ageb"].unique()
conteos_ageb = (
    denue_finalistas.groupby(["codigo_act", "clave_ageb"])
    .size()
    .unstack(fill_value=0)
    .reindex(columns=agebs, fill_value=0)
    .rename(index=FINALISTAS)
)
cortes = [-1, 0, 2, 5, 10, np.inf]
nombres_cortes = ["0", "1-2", "3-5", "6-10", "más de 10"]
reparto = conteos_ageb.apply(
    lambda fila: (
        pd.cut(fila, cortes, labels=nombres_cortes)
        .value_counts(normalize=True)
        .reindex(nombres_cortes)
        * 100
    ),
    axis=1,
)
reparto.insert(0, "promedio_por_ageb", conteos_ageb.mean(axis=1))
con_miles(reparto)

# %% [markdown]
# **¿Se acompañan entre sí?** Correlación del número de establecimientos por AGEB entre
# los finalistas y el resto del sector 81. Una correlación alta indica que el giro sigue
# la actividad comercial general de la zona: una buena señal para un modelo de brecha de
# oferta, porque la actividad del entorno ayuda a explicar cuántos debería haber.

# %%
resto_sector = (
    actual[~actual["codigo_act"].isin(FINALISTAS)]["clave_ageb"]
    .value_counts()
    .reindex(agebs, fill_value=0)
    .rename("Resto del sector 81")
)
pd.concat([conteos_ageb.T, resto_sector], axis=1).corr(method="spearman").round(2)

# %% [markdown]
# ### 2.7 Profundización en los dos casos de uso: salones de belleza y lavanderías
#
# #### 2.7.1 Caso principal: salones de belleza

# %%
salones = actual[actual["codigo_act"] == "812110"]
por_alcaldia = (
    pd.DataFrame(
        {
            "salones": salones["municipio"].value_counts(),
            "sector_81": actual["municipio"].value_counts(),
        }
    )
    .assign(salones_pct_del_sector=lambda d: d["salones"] / d["sector_81"] * 100)
    .sort_values("salones", ascending=False)
)
con_miles(por_alcaldia)

# %%
datos = por_alcaldia.iloc[::-1]
fig, ax = plt.subplots(figsize=(9, 5))
ax.barh(datos.index, datos["salones"], color=AZUL, height=0.6)
ax.set_title("Salones de belleza y peluquerías por alcaldía (2026-11)", loc="left")
ax.set_xlabel("establecimientos")
ax.xaxis.set_major_formatter(MILES_EN_EJE)
ax.grid(axis="x", color="#eeeeee")
ax.set_axisbelow(True)
for y, valor in enumerate(datos["salones"]):
    ax.annotate(
        f"{valor:,}",
        (valor, y),
        xytext=(3, 0),
        textcoords="offset points",
        va="center",
        fontsize=8,
        color=TEXTO,
    )
plt.tight_layout()
plt.show()

# %% [markdown]
# El conteo absoluto refleja sobre todo el tamaño de cada alcaldía. Para hablar de
# saturación u oportunidad falta la **demanda**: población, hogares y nivel
# socioeconómico por AGEB (Censo de Población y Vivienda 2020, INEGI). Sin eso, una
# alcaldía con muchos salones puede estar saturada o simplemente ser muy poblada.

# %% [markdown]
# #### 2.7.2 Caso alternativo: lavanderías y tintorerías
#
# Mismos indicadores para los dos giros, lado a lado. "Resto del sector 81" excluye a
# ambos giros, para que la correlación de cada uno no se mida contra el otro.

# %%
CASOS = {"812110": "Salones de belleza", "812210": "Lavanderías"}
resto_sin_casos = (
    actual[~actual["codigo_act"].isin(CASOS)]["clave_ageb"]
    .value_counts()
    .reindex(agebs, fill_value=0)
)
diez_pct_agebs = int(len(agebs) * 0.10)


def indicadores_caso(codigo: str) -> pd.Series:
    """Indicadores de un giro para comparar los dos casos de uso."""
    giro = actual[actual["codigo_act"] == codigo]
    por_ageb = giro["clave_ageb"].value_counts().reindex(agebs, fill_value=0)
    return pd.Series(
        {
            "establecimientos": len(giro),
            "% del sector 81": len(giro) / len(actual) * 100,
            "% de AGEB con presencia": (por_ageb > 0).mean() * 100,
            "% de AGEB sin ninguno": (por_ageb == 0).mean() * 100,
            "promedio por AGEB": por_ageb.mean(),
            "máximo en una AGEB": por_ageb.max(),
            "% en el 10 % de AGEB con más": (
                por_ageb.nlargest(diez_pct_agebs).sum() / len(giro) * 100
            ),
            "correlación por AGEB con el resto del sector": por_ageb.corr(
                resto_sin_casos, method="spearman"
            ),
            "% con 0 a 5 personas": (giro["per_ocu"] == "0 a 5 personas").mean() * 100,
            "% sin razón social (persona física)": (giro["raz_social"].isna()).mean() * 100,
            "% incorporado al DENUE en 2024 o después": (giro["fecha_alta"] >= "2024").mean() * 100,
            "altas may-2025 → nov-2026": (~giro["id"].isin(ids_inicio)).sum(),
            "% en plaza o mercado": giro["tipocencom"].notna().mean() * 100,
            "en mercados públicos": (giro["tipocencom"] == "MERCADO PUBLICO").sum(),
        }
    )


comparativa = pd.DataFrame({nombre: indicadores_caso(c) for c, nombre in CASOS.items()})

# Cada fila tiene su propio formato: conteos sin decimales, correlación con dos, % con uno.
FILAS_CONTEO = [
    "establecimientos",
    "máximo en una AGEB",
    "altas may-2025 → nov-2026",
    "en mercados públicos",
]
FILAS_CORRELACION = ["correlación por AGEB con el resto del sector"]
(
    con_miles(comparativa, decimales=1)
    .format(precision=0, thousands=",", subset=pd.IndexSlice[FILAS_CONTEO, :])
    .format(precision=2, subset=pd.IndexSlice[FILAS_CORRELACION, :])
)

# %% [markdown]
# **¿Dónde se concentra cada giro?** Para comparar giros de tamaño muy distinto (23 mil
# contra 5 mil), cada punto es el **% de los establecimientos del giro en la CDMX** que está
# en esa alcaldía. Arriba, las alcaldías donde las lavanderías pesan más que los salones.

# %%
reparto_alcaldia = (
    actual[actual["codigo_act"].isin(CASOS)]
    .assign(giro=lambda d: d["codigo_act"].map(CASOS))
    .groupby("giro")["municipio"]
    .value_counts(normalize=True)
    .mul(100)
    .unstack("giro")
)
reparto_alcaldia["diferencia"] = (
    reparto_alcaldia["Lavanderías"] - reparto_alcaldia["Salones de belleza"]
)
orden_alcaldias = reparto_alcaldia.sort_values("diferencia").index.tolist()

# plotnine necesita la tabla en dos formas: ancha para la línea que une los dos puntos
# de cada alcaldía y larga (una fila por alcaldía y giro) para los puntos.
ancho = reparto_alcaldia.reset_index()
ancho["municipio"] = pd.Categorical(ancho["municipio"], categories=orden_alcaldias)
largo = ancho.melt(
    id_vars="municipio", value_vars=list(CASOS.values()), var_name="giro", value_name="pct"
)
largo["giro"] = pd.Categorical(largo["giro"], categories=list(CASOS.values()))

(
    ggplot()
    + geom_segment(
        ancho,
        aes(x="Salones de belleza", xend="Lavanderías", y="municipio", yend="municipio"),
        color=GRIS,
        size=1,
    )
    + geom_point(largo, aes(x="pct", y="municipio", fill="giro"), color="white", size=4, stroke=0.6)
    + scale_fill_manual(values={"Salones de belleza": AZUL, "Lavanderías": NARANJA})
    + scale_x_continuous(labels=lambda valores: [f"{v:.0f} %" for v in valores])
    + labs(
        title="¿En qué alcaldías se concentra cada giro? (2026-11)",
        subtitle="% de los establecimientos del giro en la CDMX que están en cada alcaldía",
        x="% del giro en la CDMX",
        y="",
        fill="",
    )
    + theme_minimal()
    + theme(
        figure_size=(9, 5.5),
        legend_position="top",
        panel_grid_major_y=element_blank(),
        panel_grid_minor=element_blank(),
        panel_grid_major_x=element_line(color="#eeeeee"),
        axis_text=element_text(color=TEXTO_SECUNDARIO),
        plot_title=element_text(color=TEXTO, size=12),
        plot_subtitle=element_text(color=TEXTO_SECUNDARIO, size=9),
    )
)

# %% [markdown]
# **¿Comparten zonas?** Cruce de las AGEB según tengan o no cada giro, y cuántos salones
# hay por cada lavandería donde conviven los dos.

# %%
salones_por_ageb = conteos_ageb.loc[FINALISTAS["812110"]]
lavanderias_por_ageb = conteos_ageb.loc[FINALISTAS["812210"]]
cruce_agebs = pd.crosstab(
    salones_por_ageb.gt(0).map({True: "con salones", False: "sin salones"}),
    lavanderias_por_ageb.gt(0).map({True: "con lavanderías", False: "sin lavanderías"}),
    margins=True,
    margins_name="total",
)
display(con_miles(cruce_agebs, decimales=0))

conviven = lavanderias_por_ageb > 0
salones_por_lavanderia = salones_por_ageb[conviven] / lavanderias_por_ageb[conviven]
pd.DataFrame(
    {
        "AGEB con lavanderías": [f"{len(salones_por_lavanderia):,}"],
        "salones por lavandería · percentil 25": [salones_por_lavanderia.quantile(0.25)],
        "mediana": [salones_por_lavanderia.median()],
        "percentil 75": [salones_por_lavanderia.quantile(0.75)],
    }
).style.format(precision=1).hide(axis="index")

# %% [markdown]
# #### 2.7.3 Comparativa de los dos casos de uso
#
# | Dimensión | Caso 1 · Salones de belleza (812110) | Caso 2 · Lavanderías (812210) |
# |---|---|---|
# | Volumen | 23,565 establecimientos: datos de sobra para modelar por AGEB | 5,245: suficiente, pero con zonas de conteos bajos (2 por AGEB en promedio) |
# | Tipo de oportunidad | **Relativa**: hay salones en el 94 % de las AGEB; la pregunta es dónde hay *menos de los que la zona sostiene* | **Literal**: 1 de cada 4 AGEB no tiene ninguna; 450 AGEB tienen salones pero no lavanderías |
# | Dónde pesa más | Oriente y norte (Iztapalapa, Gustavo A. Madero) | Centro y sur (Coyoacán, Benito Juárez, Tlalpan) |
# | Relación con el entorno | Fuerte: sigue la actividad comercial de la zona | Más débil: el comercio alrededor explica menos; la hipótesis es que pesa más el tipo de vivienda |
# | Dinamismo | Alto: 44 % entró al DENUE en el censo 2024 | Moderado: 24 % |
# | Demanda que lo explicaría (hipótesis) | Población, sobre todo adulta, y flujo de personas (mercados, plazas, transporte) | Hogares sin lavadora, departamentos y hogares pequeños, nivel socioeconómico |
# | Dato del Censo 2020 a incorporar | Población por edad y sexo por AGEB | Viviendas que disponen de lavadora por AGEB (por confirmar en el diccionario del censo), viviendas y ocupantes |
# | Riesgo principal | Saturación: mucha competencia y alta rotación | Mercado más chico: un error de ubicación pesa más porque hay pocos negocios por zona |
# | Uso del modelo | Ranking de AGEB con más brecha entre salones esperados y observados | Mapa de AGEB sin lavandería con demanda suficiente, más brecha en las que ya tienen |
#
# **Lectura:** los dos casos usan los mismos datos y el mismo planteamiento (brecha de
# oferta por AGEB), pero responden preguntas distintas. Los salones prueban si el modelo
# detecta zonas *subatendidas* en un mercado saturado; las lavanderías, si detecta zonas
# *desatendidas* con un indicador de demanda casi directo. Hacer los dos sirve para validar
# la metodología en dos tipos de mercado.

# %% [markdown]
# ## 3. Hallazgos y recomendación
#
# ### Hallazgos
#
# **Prioridad** = valor del hallazgo para la recomendación:
#
# - **Alta**: define el giro o el planteamiento del modelo.
# - **Media**: matiza la recomendación o el diseño de variables.
# - **Baja**: afecta la ejecución, no la decisión.
#
# | # | Hallazgo | Evidencia | Insight para el proyecto | Prioridad |
# |---|---|---|---|---|
# | 1 | El DENUE no registra cierres entre ediciones recientes | 0.04 % de bajas entre may-2025 y nov-2026; `fecha_alta` concentrada en 2010, 2014, 2019 y 2024 (años censales) | No se puede entrenar un modelo de "sobrevive / cierra" con estas ediciones. El planteamiento debe ser de **brecha de oferta**: salones esperados vs. observados por zona | Alta |
# | 2 | Los salones de belleza dominan el sector 81 | 23,565 establecimientos: 35 % del sector y 4.5 veces el segundo giro | Es el único giro con volumen para modelar por AGEB sin quedarse con zonas casi vacías | Alta |
# | 3 | Los salones siguen la actividad comercial de la zona | Correlación por AGEB de 0.76 con el resto del sector 81 (lavanderías 0.56, talleres 0.60) | El entorno explica dónde hay salones: el modelo tiene señal para estimar cuántos *debería* haber | Alta |
# | 4 | Están en casi toda la ciudad, con mucha variación entre zonas | Presentes en el 94 % de las AGEB; 10 por AGEB en promedio; 39 % de las AGEB con más de 10 y 6 % sin ninguno | La oportunidad no es "donde no hay salones" sino "donde hay menos de los que la zona sostiene": la variable objetivo es un conteo por zona | Alta |
# | 5 | Falta la demanda | El DENUE solo describe la oferta | Sin población, hogares y nivel socioeconómico por AGEB (Censo 2020) no se distingue una zona saturada de una muy poblada. Es el primer insumo a incorporar | Alta |
# | 6 | Mucha rotación en el giro | 44 % de los salones vigentes entró al DENUE en el censo 2024, contra 24 % de lavanderías y 27 % de talleres | Abrir es fácil y es probable que cerrar también: elegir bien la ubicación pesa más, justo lo que ofrece el producto | Media |
# | 7 | La oportunidad se ve por AGEB, no por alcaldía | Los salones son 33–42 % del sector en casi todas las alcaldías; solo Cuauhtémoc baja a 24 % | La unidad espacial del modelo debe ser fina (AGEB o hexágono); un ranking por alcaldía no aporta | Media |
# | 8 | Perfil de negocio pequeño e independiente | 97 % con 0 a 5 personas; 96 % sin razón social (personas físicas) | El usuario del resultado es un emprendedor individual, no una cadena: las recomendaciones deben ser simples y por zona | Media |
# | 9 | Uno de cada diez salones está en una plaza o mercado | 10.6 % en plazas o mercados; 1,074 en mercados públicos | Los mercados y plazas generan flujo de personas: candidatos a variable del entorno | Media |
# | 10 | Las lavanderías son un mercado distinto, con huecos literales | 24.5 % de las AGEB sin lavanderías; 450 AGEB con salones pero sin lavanderías (solo 27 al revés); pesan más en Coyoacán, Benito Juárez y Tlalpan | Buen segundo caso de uso: valida la metodología en un mercado *desatendido* (vs. *subatendido* en salones) y tiene un indicador de demanda casi directo en el Censo 2020 (viviendas con lavadora) | Media |
# | 11 | Columnas que cambian entre ediciones | `ageb` → `cve_ageb`, `manzana` → `cve_mza`; `cvegeo` solo existe en 2026-11 | Homologarlas en el ETL antes de construir variables; `cvegeo` permite unir con el Censo a nivel manzana | Baja |
# | 12 | Concentraciones atípicas en plazas comerciales | Giros de reparación con más de 200 establecimientos en una sola AGEB; en salones el máximo es 67 | No afecta a salones; si se elige otro giro, hay que tratar las plazas por separado | Baja |
# | 13 | Datos de origen limpios | Ninguna regla DQ descartó registros en las tres ediciones | Las reglas DQ quedan como monitoreo de ediciones futuras | Baja |
#
# ### Recomendación: salones y clínicas de belleza y peluquerías (SCIAN 812110)
#
# Es el giro con más datos, presencia en casi toda la ciudad, variación entre zonas,
# relación clara con su entorno y perfil emprendedor. **Segundo caso de uso:** lavanderías y
# tintorerías (812210). Con 76 % de cobertura tiene huecos literales (450 AGEB con salones
# pero sin lavanderías), se concentra en otras alcaldías y tiene un indicador de demanda
# casi directo en el Censo 2020. Correr el mismo modelo en los dos giros valida la
# metodología en un mercado subatendido y en uno desatendido (ver 2.7.3).
#
# **Riesgo a vigilar:** con presencia en el 94 % de las AGEB, la pregunta no es "dónde no
# hay salones" sino "dónde hay menos de los que la zona sostiene". Responderla exige datos
# de demanda.
#
# ### Siguientes pasos (Preparación de los datos)
#
# - Confirmar el giro con el equipo y fijarlo en `config.yaml` (ej.
#   `denue.clase_objetivo: "812110"`).
# - Homologar en el ETL `ageb` → `cve_ageb` y `manzana` → `cve_mza`.
# - Incorporar la demanda: población, hogares y nivel socioeconómico por AGEB (Censo de
#   Población y Vivienda 2020) y los polígonos de AGEB del Marco Geoestadístico (INEGI).
# - Definir la unidad espacial del modelo: AGEB (se une al censo directamente) o hexágonos
#   (tamaño uniforme).
# - Evaluar descargar los sectores 46 (comercio al por menor) y 72 (alimentos y bebidas)
#   como indicadores de flujo de personas.
# - Planteamiento del modelo: brecha de oferta (salones esperados vs. observados por zona),
#   con validación por bloques espaciales.
