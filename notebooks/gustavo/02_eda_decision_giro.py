# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # EDA para decidir el giro del proyecto: ¿seguimos con salones (SCIAN 812110)?
#
# **Autor:** Gustavo · **Fecha:** 2-dic-2026
#
# **Pregunta.** El giro "salones y clínicas de belleza" se eligió en una conversación previa, antes de contrastarlo con los datos. Este notebook usa la DENUE de CDMX para (1) documentar la calidad del directorio, (2) comparar salones contra los 931 giros (clases SCIAN) de CDMX y (3) dejar una recomendación defendible.
#
# **Estructura.** Cada sección tiene un gráfico y una conclusión. Las cifras de las conclusiones provienen de corridas con los datos de INEGI (`00_screening_giros.py` y este notebook); los textos que aparecen justo debajo de algunos gráficos se generan al ejecutar.
#
# **Requisitos.** Datos de CDMX completos descargados con
# `uv run python -m geonegocio_cdmx.etl.download --alcance cdmx --ediciones 2021-05 2021-11 2022-05 2022-11 2025-05 2026-05`.
# Si faltan ediciones, las secciones que las usan se omiten solas.
# %%
# ruff: noqa: E501
import os
import re
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import Markdown, display

warnings.filterwarnings("ignore", category=FutureWarning)
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 110, "axes.titleweight": "bold", "axes.titlesize": 11})


def _raiz_repo():
    p = Path(os.environ.get("GEONEGOCIO_ROOT", Path.cwd())).resolve()
    for c in [p, *p.parents]:
        if (c / "pyproject.toml").exists():
            return c
    return p


RAIZ = _raiz_repo()
RAW = RAIZ / "data/raw/denue_cdmx"
INTERIM = RAIZ / "data/interim"
FIG = RAIZ / "reports/figures/eda_giro"
TABLAS = RAIZ / "reports/tablas"
FIG.mkdir(parents=True, exist_ok=True)
TABLAS.mkdir(parents=True, exist_ok=True)

MICRO = "0 a 5 personas"
SALONES = "812110"
GIROS = {  # clase SCIAN -> etiqueta corta
    "812110": "Salones de belleza",
    "621211": "Consultorios dentales",
    "464111": "Farmacias",
    "722511": "Restaurantes a la carta",
    "462112": "Minisúper",
    "461212": "Cerveza (menudeo)",
}
COLOR = {
    "812110": "#c0392b",
    "621211": "#2e86c1",
    "464111": "#28b463",
    "722511": "#e59866",
    "462112": "#8e44ad",
    "461212": "#7f8c8d",
}
MUNICIPIOS = {
    "002": "Azcapotzalco", "003": "Coyoacán", "004": "Cuajimalpa", "005": "Gustavo A. Madero",
    "006": "Iztacalco", "007": "Iztapalapa", "008": "Magdalena Contreras", "009": "Milpa Alta",
    "010": "Álvaro Obregón", "011": "Tláhuac", "012": "Tlalpan", "013": "Xochimilco",
    "014": "Benito Juárez", "015": "Cuauhtémoc", "016": "Miguel Hidalgo",
    "017": "Venustiano Carranza",
}  # fmt: skip
# Giros extra que queremos mirar aunque no pasen el filtro de tamaño (búsqueda por nombre de clase)
EXTRAS_REGEX = r"mascota|veterinari|cafeter|gimnasio|lavander|papeler|tortiller|abarrotes|dentales"

EDICIONES = sorted(
    d.name for d in RAW.iterdir() if d.is_dir() and any(d.glob("*.csv"))
) if RAW.exists() else []
print(f"Repo: {RAIZ}")
print(f"Ediciones CDMX completas disponibles: {EDICIONES}")
assert EDICIONES, "No hay datos en data/raw/denue_cdmx (ver requisitos arriba)."


def md(texto):
    display(Markdown(texto))


def guardar(fig, nombre):
    fig.savefig(FIG / f"{nombre}.png", bbox_inches="tight", dpi=150)


# %% [markdown]
# ## 0. Carga compacta de las ediciones
#
# Se lee cada edición una vez y se guarda una versión compacta (claves hasheadas) para poder
# comparar ediciones sin cargar miles de millones de bytes. Para detectar "bajas gemelas"
# (una alta que en realidad es una baja re-codificada) se usa la misma regla de siempre: mismo
# nombre+CP **o** mismas coordenadas redondeadas a 4 decimales. Los registros sin nombre o sin
# coordenadas no pueden ser gemelos, así que las cifras pueden diferir ±1 pp del screening.

# %%
USECOLS = {
    "clee", "nom_estab", "codigo_act", "nombre_act", "per_ocu", "cod_postal", "cve_ent",
    "cve_mun", "cve_loc", "ageb", "cve_ageb", "latitud", "longitud", "fecha_alta",
}  # fmt: skip


def _hash(s):
    return pd.util.hash_pandas_object(s.fillna("").astype(str), index=False).to_numpy()


def leer_edicion(ed):
    archivo = sorted((RAW / ed).glob("*.csv"))[0]
    df = None
    for enc in ("utf-8", "latin-1"):
        try:
            df = pd.read_csv(
                archivo, encoding=enc, dtype=str, usecols=lambda c: c.strip().lower() in USECOLS
            )
            break
        except UnicodeDecodeError:
            continue
    if df is None:
        raise SystemExit(f"No pude leer {archivo}")
    df.columns = df.columns.str.strip().str.lower()
    if "cve_ent" in df.columns:
        df = df[df["cve_ent"] == "09"]
    ageb = "cve_ageb" if "cve_ageb" in df.columns else "ageb"
    lat = pd.to_numeric(df["latitud"], errors="coerce")
    lon = pd.to_numeric(df["longitud"], errors="coerce")
    nom = df["nom_estab"].fillna("").str.lower().str.strip()
    if "fecha_alta" in df.columns:  # INEGI mezcla "2013 07" y "2013-07": normalizar a AAAA-MM
        ym = df["fecha_alta"].fillna("").str.extract(r"(\d{4})\D?(\d{2})")
        fecha = (ym[0] + "-" + ym[1]).fillna("")
    else:
        fecha = ""
    out = pd.DataFrame(
        {
            "clee": _hash(df["clee"]),
            "codigo_act": df["codigo_act"].astype("category"),
            "micro": df["per_ocu"].eq(MICRO).to_numpy(),
            "mun": df["cve_mun"].astype("category"),
            "agebkey": (df["cve_mun"] + df["cve_loc"] + df[ageb]).astype("category"),
            "k_nom": _hash(nom + "|" + df["cod_postal"].fillna("")),
            "nom_ok": nom.ne("").to_numpy(),
            "k_geo": _hash(lat.round(4).astype(str) + "|" + lon.round(4).astype(str)),
            "geo_ok": (lat.notna() & lon.notna()).to_numpy(),
            "lat": lat.astype("float32").to_numpy(),
            "lon": lon.astype("float32").to_numpy(),
            "fecha_alta": fecha,
        }
    )
    nombres = df.groupby("codigo_act")["nombre_act"].first().to_dict()
    return out.reset_index(drop=True), nombres


ED, NOMBRES = {}, {}
for ed in EDICIONES:
    ED[ed], nm = leer_edicion(ed)
    NOMBRES.update(nm)
    print(f"{ed}: {len(ED[ed]):,} establecimientos | {ED[ed]['agebkey'].nunique():,} AGEBs")

ED_ULT = EDICIONES[-1]
ED_PREV = "2025-05" if "2025-05" in ED and ED_ULT != "2025-05" else None
UNIVERSO = ED[ED_ULT]["agebkey"].nunique()
print(f"\nEdición de referencia: {ED_ULT} | AGEBs con al menos un establecimiento: {UNIVERSO:,}")

# %%
_cache = {}


def ventana(ed0, ed1):
    """Altas/bajas por CLEE entre dos ediciones, con marca de baja gemela y de alta reciente."""
    if (ed0, ed1) in _cache:
        return _cache[(ed0, ed1)]
    A, B = ED[ed0], ED[ed1]
    altas = B[~B["clee"].isin(A["clee"])].copy()
    bajas = A[~A["clee"].isin(B["clee"])]
    gem_nom = altas["nom_ok"] & altas["k_nom"].isin(bajas.loc[bajas["nom_ok"], "k_nom"])
    gem_geo = altas["geo_ok"] & altas["k_geo"].isin(bajas.loc[bajas["geo_ok"], "k_geo"])
    altas["gemela"] = gem_nom | gem_geo
    base = str(pd.Period(ed0, "M") - 1)
    altas["reciente"] = altas["fecha_alta"] >= base
    _cache[(ed0, ed1)] = (altas, bajas)
    return altas, bajas


def perfil(ed):
    d = ED[ed]
    g = d.groupby("codigo_act", observed=True).agg(
        stock=("clee", "size"), agebs=("agebkey", "nunique"), micro=("micro", "mean")
    )
    g["giro"] = [NOMBRES.get(c, "") for c in g.index]
    g["cobertura"] = g["agebs"] / d["agebkey"].nunique()
    return g


# %% [markdown]
# ## 1. El directorio completo: tamaño y estabilidad
#
# Si el directorio fuera una medida fiel de la economía, su tamaño no debería saltar de una
# edición a otra sin razón. Aquí vemos el total de CDMX, el stock de cada giro en índice
# (primera edición = 100) y la serie de salones.

# %%
fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))

tot = pd.Series({e: len(ED[e]) for e in EDICIONES})
ax[0].plot(range(len(tot)), tot.values, marker="o", color="#34495e")
ax[0].set_xticks(range(len(tot)), tot.index, rotation=45)
ax[0].set_title("Establecimientos en la DENUE de CDMX (todos los giros)")
ax[0].set_ylabel("Establecimientos")
for i, v in enumerate(tot.values):
    ax[0].annotate(f"{v:,.0f}", (i, v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
ax[0].margins(y=0.12)

idx = {}
for c, nom in GIROS.items():
    s = pd.Series({e: (ED[e]["codigo_act"] == c).sum() for e in EDICIONES})
    idx[c] = 100 * s / s.iloc[0]
    ax[1].plot(range(len(s)), idx[c].values, marker="o", label=nom, color=COLOR[c],
               lw=3 if c == SALONES else 1.5)  # fmt: skip
ax[1].plot(range(len(tot)), 100 * tot.values / tot.iloc[0], "k--", label="Toda la DENUE")
ax[1].set_xticks(range(len(tot)), tot.index, rotation=45)
ax[1].set_title(f"Stock por giro (índice, {EDICIONES[0]} = 100)")
ax[1].legend(fontsize=7)

# Serie de salones: ediciones completas + ediciones del ETL de sector 81 (2024-05, 2026-11, ...)
serie_salones = {e: int((ED[e]["codigo_act"] == SALONES).sum()) for e in EDICIONES}
for p in sorted(INTERIM.glob("denue_salones_*.parquet")):
    e = p.stem.replace("denue_salones_", "")
    if e not in serie_salones:
        serie_salones[e] = len(pd.read_parquet(p))
serie_salones = pd.Series(serie_salones).sort_index()
fechas = pd.to_datetime(serie_salones.index + "-01", format="%Y-%m-%d")
ax[2].step(fechas, serie_salones.values, where="post", color=COLOR[SALONES], alpha=0.5)
ax[2].plot(fechas, serie_salones.values, "o", color=COLOR[SALONES])
for f, v in zip(fechas, serie_salones.values):
    ax[2].annotate(f"{v:,.0f}", (f, v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
ax[2].set_title("Salones (812110) en CDMX por edición")
ax[2].set_ylabel("Establecimientos")
ax[2].margins(y=0.15)
plt.tight_layout()
guardar(fig, "01_stock_directorio")
plt.show()

# %% [markdown]
# **Conclusión 1.**
# - La DENUE de CDMX pasa de ~474 mil establecimientos (2022) a ~463 mil (05/2026), -2.4 %: el total casi no crece y, aun así, las "altas por CLEE" se cuentan por decenas de miles (sección 2). Un total estable con un flujo enorme es señal de re-codificación.
# - Los salones pasan de 20,321 (2022-05) a 20,408 (05/2024) y a 23,467 (05/2025). El salto de ≈ +3,000 ocurre entre 05/2024 y 05/2025 y coincide con el lote de `fecha_alta` 2024-11 (sección 3), que probablemente corresponde a la incorporación del Censo Económico 2024 (hipótesis de trabajo). Es un cambio de **cobertura**, no 3 mil aperturas en un año.
# - De 05/2025 a 05/2026 el stock de salones casi no cambia (23,467 → 23,535): el corte transversal más reciente es estable y es el que usa la capa 1.
# %% [markdown]
# ## 2. La CLEE no es una identidad estable: altas y bajas son sobre todo re-codificación
#
# Para cada par de ediciones consecutivas: cuántas CLEE aparecen (altas) y cuántas desaparecen
# (bajas), y qué porcentaje de las altas tiene una **baja gemela** (mismo negocio con otra clave).

# %%
pares = list(zip(EDICIONES[:-1], EDICIONES[1:]))
filas = []
for e0, e1 in pares:
    altas, bajas = ventana(e0, e1)
    meses = (pd.Period(e1, "M") - pd.Period(e0, "M")).n
    filas.append(
        {
            "ventana": f"{e0}→{e1}\n({meses} m)",
            "altas": len(altas),
            "bajas": len(bajas),
            "pct_gemela": altas["gemela"].mean() if len(altas) else np.nan,
            "altas_sin_gemela": int((~altas["gemela"]).sum()),
        }
    )
tab_pares = pd.DataFrame(filas).set_index("ventana")
display(tab_pares.assign(pct_gemela=lambda d: (100 * d["pct_gemela"]).round(0)))

fig, ax = plt.subplots(1, 2, figsize=(15, 4.6))
x = np.arange(len(tab_pares))
ax[0].bar(x - 0.2, tab_pares["altas"], 0.4, label="Altas por CLEE", color="#2e86c1")
ax[0].bar(x + 0.2, tab_pares["bajas"], 0.4, label="Bajas por CLEE", color="#e59866")
ax[0].set_yscale("log")
ax[0].set_xticks(x, tab_pares.index, fontsize=8)
ax[0].set_title("Altas y bajas por CLEE entre ediciones (escala log)")
ax[0].legend()
ax2 = ax[0].twinx()
ax2.plot(x, 100 * tab_pares["pct_gemela"], "k-o", label="% altas con baja gemela")
ax2.set_ylim(0, 105)
ax2.set_ylabel("% gemela")
ax2.grid(False)
ax2.legend(loc="upper left")

ax[1].bar(x, tab_pares["altas"] - tab_pares["altas_sin_gemela"], label="Re-codificación (con gemela)", color="#bdc3c7")
ax[1].bar(x, tab_pares["altas_sin_gemela"], bottom=tab_pares["altas"] - tab_pares["altas_sin_gemela"],
          label="Sin gemela (candidatas a alta real)", color="#c0392b")  # fmt: skip
ax[1].set_yscale("log")
ax[1].set_xticks(x, tab_pares.index, fontsize=8)
ax[1].set_title("Composición de las altas (escala log)")
ax[1].legend(fontsize=8)
plt.tight_layout()
guardar(fig, "02_altas_bajas_gemelas")
plt.show()

# %% [markdown]
# **Conclusión 2.**
# - 05/2021→05/2022 el directorio estuvo casi congelado: **853** altas en toda CDMX (48 % con gemela). 05/2025→05/2026 hubo **95,471** altas y **93,501** bajas con **93 %** de gemelas.
# - En 05/2026 INEGI re-codificó casi todo el directorio. Las altas por CLEE **no miden aperturas**, lo que hace inviable validar "predice aperturas" con datos de directorio, para cualquier giro (H2 original).
# - Consecuencia de diseño: usar **conteos por AGEB dentro de una edición** (corte transversal), nunca identidades de establecimiento entre ediciones.
# %% [markdown]
# ## 3. `fecha_alta` es la fecha del lote, no de la apertura
#
# Si `fecha_alta` fuera la fecha de apertura veríamos una distribución suave. Vemos picos.

# %%
ed_f = "2026-05" if "2026-05" in ED else ED_ULT
fig, ax = plt.subplots(1, 2, figsize=(16, 4.4), sharex=True)
for a, (titulo, sel) in zip(
    ax, [("Toda la DENUE de CDMX", slice(None)), ("Salones (812110)", ED[ed_f]["codigo_act"] == SALONES)]
):
    s = ED[ed_f].loc[sel, "fecha_alta"]
    s = s[s >= "2005"].value_counts().sort_index()
    f = pd.to_datetime(s.index + "-01", format="%Y-%m-%d")
    a.bar(f, s.values, width=25, color="#34495e")
    a.set_yscale("log")
    a.set_ylim(bottom=0.8)
    a.set_title(f"{titulo}: altas por mes de `fecha_alta` (edición {ed_f})")
    for fi, vi in s.nlargest(6).items():
        a.annotate(fi, (pd.to_datetime(fi + "-01", format="%Y-%m-%d"), vi), textcoords="offset points",
                   xytext=(0, 4), ha="center", fontsize=8, color="#c0392b")  # fmt: skip
plt.tight_layout()
guardar(fig, "03_fecha_alta_lotes")
plt.show()

top_meses = ED[ed_f]["fecha_alta"].value_counts().head(6)
md(
    "Meses con más registros (toda CDMX, edición "
    + ed_f
    + "): "
    + ", ".join(f"**{k}** ({v:,})" for k, v in top_meses.items())
)

# %% [markdown]
# **Conclusión 3.** `fecha_alta` se concentra en lotes (2010-07, 2014-12, 2019-11, 2024-11,
# 2025-04, 2026-04). Por eso la señal "alta reciente" no sirve como apertura real y por eso las
# "recientes" del screening (p. ej. 303 minisúper y 249 cerveza) son campañas de actualización
# de INEGI, no nuevos negocios. El único uso válido de `fecha_alta` en el proyecto es describir
# cuándo se incorporó un registro, no cuándo abrió.

# %% [markdown]
# ## 4. Comparación de los giros candidatos
#
# Seis giros que salieron en el análisis: salones, consultorios dentales, farmacias,
# restaurantes a la carta, minisúper y menudeo de cerveza.

# %%
P = perfil(ED_ULT)
sel = P.loc[[c for c in GIROS if c in P.index]].copy()
sel["etiqueta"] = [GIROS[c] for c in sel.index]
sel["agebs_por_estab"] = sel["agebs"] / sel["stock"]
sel["estab_por_ageb_cubierta"] = sel["stock"] / sel["agebs"]
display(
    sel[["etiqueta", "stock", "agebs", "cobertura", "micro", "estab_por_ageb_cubierta"]]
    .rename(columns={"estab_por_ageb_cubierta": "estab/AGEB cubierta"})
    .round(2)
)
sel.to_csv(TABLAS / "comparacion_giros_perfil.csv")

orden = sel.sort_values("stock", ascending=True)
fig, ax = plt.subplots(1, 4, figsize=(18, 3.8), sharey=True)
colores = [COLOR[c] for c in orden.index]
ax[0].barh(orden["etiqueta"], orden["stock"], color=colores)
ax[0].set_xscale("log")
ax[0].set_title("Establecimientos")
ax[1].barh(orden["etiqueta"], 100 * orden["cobertura"], color=colores)
ax[1].set_title("% de AGEBs con al menos uno")
ax[2].barh(orden["etiqueta"], 100 * orden["micro"], color=colores)
ax[2].set_title("% microestablecimientos (0-5 personas)")
ax[3].barh(orden["etiqueta"], orden["estab_por_ageb_cubierta"], color=colores)
ax[3].set_title("Establecimientos por AGEB cubierta")
for a in ax:
    a.grid(axis="y", visible=False)
plt.tight_layout()
guardar(fig, "04_perfil_giros")
plt.show()

# %% [markdown]
# **Conclusión 4.**
# - **Salones:** 23,535 establecimientos en 2,186 AGEBs, 97 % micro. Es el giro con más volumen de los seis y está presente en el 82 % de las AGEBs del directorio (2,186 de 2,665): ≈ 8.8 salones por AGEB en promedio y 10.8 en las AGEBs donde hay al menos uno. Hay señal suficiente para un modelo de conteos, con un 18 % de AGEBs sin salones que debe tratarse de forma explícita (sección 7).
# - Dentistas (7,420 en 1,811 AGEBs) y farmacias (6,572 en 1,840) tienen buena cobertura pero ~3x menos volumen; la demanda de restaurantes (7,781 en 1,471) depende más del flujo de personas que de los residentes (juicio de dominio); minisúper (3,065, 10 % micro) y cerveza (1,033 en 734 AGEBs) son pequeños y con muchos ceros.
# - Que un giro sea 97 % micro es un doble filo: es el tipo de unidad que INEGI actualiza menos (sección 8, riesgos).
# %% [markdown]
# ## 5. ¿Las "altas" de cada giro son aperturas o re-codificación?
#
# Altas por cada 100 establecimientos, separando las que tienen baja gemela (mismo negocio con
# otra CLEE) de las que no. Dos ventanas: el directorio "congelado" de 2021-22 y la edición
# re-codificada de 2025-26.

# %%
ventanas_fig = [v for v in [("2021-05", "2022-05"), ("2025-05", "2026-05")] if v[0] in ED and v[1] in ED]
fig, ax = plt.subplots(1, len(ventanas_fig), figsize=(7.5 * len(ventanas_fig), 4.4), sharey=True, squeeze=False)
tab_flujo = []
for a, (e0, e1) in zip(ax[0], ventanas_fig):
    altas, _ = ventana(e0, e1)
    stock = ED[e1]["codigo_act"].value_counts()
    filas = []
    for c, nom in GIROS.items():
        al = altas[altas["codigo_act"] == c]
        s = stock.get(c, np.nan)
        filas.append(
            {
                "giro": nom,
                "con_gemela": 100 * al["gemela"].sum() / s,
                "sin_gemela": 100 * (~al["gemela"]).sum() / s,
                "altas": len(al),
            }
        )
    t = pd.DataFrame(filas).set_index("giro")
    t["ventana"] = f"{e0}→{e1}"
    tab_flujo.append(t.reset_index())
    t[["con_gemela", "sin_gemela"]].plot.barh(
        stacked=True, ax=a, color=["#bdc3c7", "#c0392b"], legend=(a is ax[0][0])
    )
    a.set_title(f"Altas por 100 establecimientos, {e0}→{e1}")
    a.set_xlabel("altas / 100 establecimientos")
    a.grid(axis="y", visible=False)
plt.tight_layout()
guardar(fig, "05_altas_por_giro")
plt.show()
tab_flujo = pd.concat(tab_flujo)
tab_flujo.round(2).to_csv(TABLAS / "altas_por_giro_ventanas.csv", index=False)
display(tab_flujo.round(2))

# %% [markdown]
# **Conclusión 5.**
# - En 2025-26 los seis giros tienen una barra gris dominante: casi todas sus "altas" son
#   re-codificación (salones 97 %, restaurantes 97 %, farmacias 92 %, dentistas 86 %, minisúper
#   80 %). La excepción relativa es **cerveza** (36 % gemela), pero con solo 3 y 2 altas en
#   2021-22 y un stock pequeño, parece una campaña de actualización de pocas marcas; no lo
#   podemos distinguir de crecimiento real con estos datos.
# - En 2021-22 los flujos son minúsculos e irregulares (salones: 35 altas en una ventana y 1 en
#   la siguiente; dentistas al revés). Son lotes, no tasas de apertura.
# - **Ningún giro permite validar "predecir aperturas" con la DENUE.** Elegir el giro por su
#   flujo de altas sería un criterio circular (premia a los giros que INEGI actualizó).

# %% [markdown]
# ## 6. Universo ampliado de candidatos y un marcador sencillo
#
# Además de los seis giros, miramos todas las clases SCIAN con ≥ 3,000 establecimientos y ≥ 40 %
# de cobertura de AGEBs, más giros de interés por nombre (mascotas, veterinarias, cafeterías,
# gimnasios, lavanderías, papelerías, tortillerías, abarrotes). Para cada una:
# - **tamaño** (log del stock),
# - **cobertura** (% de AGEBs con al menos uno),
# - **persistencia espacial**: correlación de `log(1+conteo)` por AGEB entre 05/2025 y 05/2026
#   (si el patrón de dónde hay negocios cambia mucho en un año, el corte transversal es ruidoso),
# - **estabilidad del stock** entre ambas ediciones (1 − |cambio %|).
#
# El marcador es el promedio de los percentiles de estos cuatro criterios; es una ayuda
# descriptiva para comparar, no una prueba. No incluye el flujo de altas por la razón de la sección 5.

# %%
pool_mask = (P["stock"] >= 3000) & (P["cobertura"] >= 0.40)
extras = P[P["giro"].str.contains(EXTRAS_REGEX, flags=re.I, regex=True) & (P["stock"] >= 300)].index
pool = sorted(set(P.index[pool_mask]) | set(extras) | (set(GIROS) & set(P.index)))
print(f"Clases en el pool: {len(pool)}")

M = P.loc[pool, ["giro", "stock", "agebs", "cobertura", "micro"]].copy()
if ED_PREV:
    universo = sorted(set(ED[ED_PREV]["agebkey"].astype(str)) | set(ED[ED_ULT]["agebkey"].astype(str)))

    def conteos(ed):
        d = ED[ed]
        d = d[d["codigo_act"].isin(pool)]
        t = d.groupby(["codigo_act", "agebkey"], observed=True).size().unstack(fill_value=0)
        t.columns = t.columns.astype(str)
        t.index = t.index.astype(str)
        return t.reindex(index=pool, columns=universo, fill_value=0)

    C0, C1 = conteos(ED_PREV), conteos(ED_ULT)
    M["persistencia"] = [np.corrcoef(np.log1p(C0.loc[c]), np.log1p(C1.loc[c]))[0, 1] for c in M.index]
    s0 = pd.Series({c: C0.loc[c].sum() for c in M.index})
    s1 = pd.Series({c: C1.loc[c].sum() for c in M.index})
    M["cambio_stock_1a"] = (s1 - s0) / s0
    M["estabilidad"] = 1 - M["cambio_stock_1a"].abs()
    crit = ["stock", "cobertura", "persistencia", "estabilidad"]
else:
    M["persistencia"] = np.nan
    M["estabilidad"] = np.nan
    crit = ["stock", "cobertura"]

M["log_stock"] = np.log10(M["stock"])
pct = M[["log_stock"] + [c for c in crit if c != "stock"]].rank(pct=True)
M["marcador"] = pct.mean(axis=1)
M["posicion"] = M["marcador"].rank(ascending=False, method="min").astype(int)
M = M.sort_values("marcador", ascending=False)
M.round(3).to_csv(TABLAS / "candidatos_marcador.csv")
display(M.drop(columns="log_stock").head(20).round(3))

# %%
# Scatter: tamaño vs cobertura, color = % micro; resalta los seis giros
fig, ax = plt.subplots(1, 2, figsize=(18, 5.8), gridspec_kw={"width_ratios": [1, 1.1]})
sc = ax[0].scatter(100 * M["cobertura"], M["stock"], c=100 * M["micro"], cmap="viridis_r",
                   s=50, alpha=0.8, edgecolor="white")  # fmt: skip
ax[0].set_yscale("log")
for c in M.index:
    if c in GIROS or M.loc[c, "posicion"] <= 5:
        xc = 100 * M.loc[c, "cobertura"]
        ax[0].annotate(GIROS.get(c, M.loc[c, "giro"][:28]), (xc, M.loc[c, "stock"]),
                       textcoords="offset points", xytext=(-6 if xc > 80 else 6, 4), fontsize=8,
                       ha="right" if xc > 80 else "left",
                       color=COLOR.get(c, "black"), fontweight="bold" if c == SALONES else None)  # fmt: skip
ax[0].set_xlabel("% de AGEBs con al menos un establecimiento")
ax[0].set_ylabel("Establecimientos (log)")
ax[0].set_title("Candidatos: tamaño vs cobertura (color = % micro)")
plt.colorbar(sc, ax=ax[0], label="% micro")

top = M.head(12).copy()
for c in GIROS:  # asegurar que los seis estén en el gráfico
    if c in M.index and c not in top.index:
        top.loc[c] = M.loc[c]
heat = pct.loc[top.index].rename(columns={"log_stock": "tamaño"})
heat.index = [GIROS.get(c, M.loc[c, "giro"][:46]) for c in heat.index]
sns.heatmap(heat, annot=True, fmt=".2f", cmap="RdYlGn", vmin=0, vmax=1, ax=ax[1], cbar_kws={"label": "percentil"})
ax[1].set_title("Marcador: percentil en cada criterio (1 = mejor del pool)")
plt.tight_layout()
guardar(fig, "06_candidatos_marcador")
plt.show()

# %%
# Conclusión generada desde los datos
sal = M.loc[SALONES] if SALONES in M.index else None
if sal is not None:
    n = len(M)
    partes = [
        f"**Resultado del marcador (pool de {n} clases):** salones ocupa la posición "
        f"**{int(sal['posicion'])}** de {n} (marcador {sal['marcador']:.2f})."
    ]
    for c, etiqueta in [("stock", "tamaño"), ("cobertura", "cobertura de AGEBs")] + (
        [("persistencia", "persistencia espacial"), ("estabilidad", "estabilidad del stock")] if ED_PREV else []
    ):
        r = int(M[c].rank(ascending=False, method="min")[SALONES])
        valor = f"{sal[c]:,.0f}" if c == "stock" else f"{sal[c]:.2f}"
        partes.append(f"- {etiqueta}: puesto {r} de {n} (valor {valor}).")
    mejores = M.head(5)
    partes.append(
        "- Top 5 del marcador: "
        + "; ".join(f"{GIROS.get(c, M.loc[c, 'giro'][:40])} ({M.loc[c, 'marcador']:.2f})" for c in mejores.index)
        + "."
    )
    md("\n".join(partes))

# %% [markdown]
# **Conclusión 6.**
# - En el pool de 36 clases (≥ 3,000 establecimientos con ≥ 40 % de cobertura, más giros de interés por nombre) salones queda en la posición 1 (marcador 0.94), seguido de restaurantes de tacos (0.91), de antojitos (0.87), papelerías (0.81) y frutas y verduras (0.80).
# - La ventaja se explica por tamaño y cobertura, donde salones es segundo, solo detrás de abarrotes (38,996 establecimientos en 92 % de las AGEBs). En persistencia y estabilidad casi todas las clases son prácticamente iguales (persistencia entre 0.99 y 1.00, cambio de stock de ±4 % o menos), así que esas dos columnas ordenan diferencias mínimas y no deben leerse como una ventaja.
# - El margen de salones sobre las taquerías (0.94 vs 0.91) es pequeño: el marcador identifica giros con datos suficientes, no el mejor negocio.
# - Abarrotes lidera tamaño y cobertura, pero su conteo es casi proporcional a la población: la "brecha" no agregaría información sobre el Censo.
# - Dentistas (posición 17) y farmacias (19) quedan a media tabla; minisúper y cerveza, al final.
# %% [markdown]
# ## 6b. Todos los giros: ¿por qué miramos estos y no otros?
#
# Hasta aquí comparamos seis giros que salieron de la conversación. Esta sección pone **todas las
# clases SCIAN** de CDMX sobre la mesa y justifica, con un embudo de criterios, cuáles merecen
# considerarse. Tres preguntas:
# 1. ¿Dónde está la economía registrada (sectores) y dónde caen nuestros seis giros?
# 2. ¿Alguna clase, no solo las seis, tiene un flujo de altas que no sea re-codificación?
# 3. ¿Qué clases pasan los criterios de tamaño, cobertura, demanda local y estabilidad, y dónde
#    queda salones entre ellas?
#
# Requiere las ediciones 2025-05 y 2026-05 (para persistencia) y, para la figura de flujos,
# también 2021-05 y 2022-05. Los umbrales del embudo son **criterios de juicio** y están en un solo
# lugar (`UMBRAL`) para poder cambiarlos y ver cómo se mueve el resultado (sensibilidad más abajo).

# %%
assert ED_PREV, "Esta sección necesita las ediciones 2025-05 y 2026-05 en data/raw/denue_cdmx."

SECTORES = {
    "11": "Agricultura y pesca", "21": "Minería", "22": "Energía y agua", "23": "Construcción",
    "31": "Manufacturas", "32": "Manufacturas", "33": "Manufacturas", "43": "Comercio al por mayor",
    "46": "Comercio al por menor", "48": "Transportes y almacenamiento",
    "49": "Transportes y almacenamiento", "51": "Medios masivos", "52": "Finanzas y seguros",
    "53": "Inmobiliarios", "54": "Serv. profesionales y técnicos", "55": "Corporativos",
    "56": "Apoyo a negocios", "61": "Educación", "62": "Salud y asistencia social",
    "71": "Esparcimiento y deportes", "72": "Alojamiento y alimentos",
    "81": "Otros servicios", "93": "Gobierno y organismos",
}  # fmt: skip
# Sectores donde el cliente es el consumidor final y la demanda es local (criterio de juicio)
SECTORES_CONSUMIDOR = {"46", "62", "72", "81", "71", "61"}
UMBRAL = {"stock": 3000, "cobertura": 0.40, "persistencia": 0.90, "cambio_max": 0.05}

PU = P.copy()
PU.index = PU.index.astype(str)
PU["sector"] = PU.index.str[:2]
PU["sector_nombre"] = PU["sector"].map(SECTORES).fillna("Otros")
EXCEPCIONES = set(PU.index[PU["giro"].str.contains(EXTRAS_REGEX, flags=re.I, regex=True)])
PU["consumidor"] = PU["sector"].isin(SECTORES_CONSUMIDOR) | PU.index.isin(EXCEPCIONES)
SEIS = [c for c in GIROS if c in PU.index]
print(f"{len(PU):,} clases SCIAN con al menos un establecimiento ({ED_ULT}); {PU['stock'].sum():,} establecimientos")

# %%
# Panorama: sectores y universo completo de clases
S = (
    PU.assign(micro_n=PU["micro"] * PU["stock"])
    .groupby("sector_nombre")
    .agg(stock=("stock", "sum"), clases=("stock", "size"), micro_n=("micro_n", "sum"))
)
S["micro"] = S["micro_n"] / S["stock"]
S = S.sort_values("stock")
sectores_nuestros = {SECTORES[c[:2]] for c in SEIS}

fig, ax = plt.subplots(1, 2, figsize=(18, 6.4), gridspec_kw={"width_ratios": [1, 1.2]})
cols = [COLOR[SALONES] if n in sectores_nuestros else "#95a5a6" for n in S.index]
ax[0].barh(S.index, S["stock"], color=cols)
for y, (v, m) in enumerate(zip(S["stock"], S["micro"])):
    ax[0].text(v, y, f"  {v:,.0f} · {100 * m:.0f} % micro", va="center", fontsize=8)
ax[0].set_xlim(0, S["stock"].max() * 1.35)
ax[0].set_title(f"Establecimientos por sector SCIAN, CDMX {ED_ULT} (rojo = sectores de nuestros 6 giros)")
ax[0].grid(axis="y", visible=False)

cons = PU["consumidor"]
ax[1].scatter(100 * PU.loc[~cons, "cobertura"], PU.loc[~cons, "stock"], s=14, c="#bdc3c7", label="Sector no orientado al consumidor")
ax[1].scatter(100 * PU.loc[cons, "cobertura"], PU.loc[cons, "stock"], s=18, c="#2e86c1", alpha=0.7, label="Orientado al consumidor / local")
for c in SEIS:
    ax[1].scatter(100 * PU.loc[c, "cobertura"], PU.loc[c, "stock"], s=110, c=COLOR[c], edgecolor="black", zorder=5)
    xc = 100 * PU.loc[c, "cobertura"]
    ax[1].annotate(GIROS[c], (xc, PU.loc[c, "stock"]), textcoords="offset points",
                   xytext=(-8 if xc > 85 else 8, 5), ha="right" if xc > 85 else "left", fontsize=8,
                   fontweight="bold" if c == SALONES else None)  # fmt: skip
ax[1].axvline(100 * UMBRAL["cobertura"], color="k", ls="--", lw=0.8)
ax[1].axhline(UMBRAL["stock"], color="k", ls="--", lw=0.8)
ax[1].set_yscale("log")
ax[1].set_xlabel("% de AGEBs con al menos un establecimiento de la clase")
ax[1].set_ylabel("Establecimientos (log)")
ax[1].set_title(f"Las {len(PU):,} clases SCIAN: tamaño vs cobertura (líneas = umbrales)")
ax[1].legend(fontsize=8, loc="lower right")
plt.tight_layout()
guardar(fig, "06b_universo_giros")
plt.show()

# %%
# Flujo de altas en TODAS las clases: ¿alguna tiene altas que no sean re-codificación?
def flujo_por_clase(e0, e1):
    altas, _ = ventana(e0, e1)
    a = altas.assign(c=altas["codigo_act"].astype(str))
    g = a.groupby("c").agg(altas=("clee", "size"), gem=("gemela", "sum"))
    st = ED[e1]["codigo_act"].astype(str).value_counts()
    g = g.reindex(st.index, fill_value=0)
    g["stock"] = st
    g["sin_gemela"] = g["altas"] - g["gem"]
    g["tasa_sg"] = 100 * g["sin_gemela"] / g["stock"]
    g["pct_gemela"] = g["gem"] / g["altas"].replace(0, np.nan)
    return g


F_NUEVA = flujo_por_clase(ED_PREV, ED_ULT)
hay_vieja = "2021-05" in ED and "2022-05" in ED
F_VIEJA = flujo_por_clase("2021-05", "2022-05") if hay_vieja else None

fig, ax = plt.subplots(1, 2 if hay_vieja else 1, figsize=(17 if hay_vieja else 9, 5.8), squeeze=False)
a0 = ax[0][0]
f = F_NUEVA[(F_NUEVA["altas"] >= 20) & (F_NUEVA["stock"] >= 100)]
a0.scatter(f["stock"], 100 * f["pct_gemela"], s=np.sqrt(f["altas"]) * 3, c="#2e86c1", alpha=0.45, edgecolor="white")
for c in SEIS:
    if c in f.index:
        a0.scatter(f.loc[c, "stock"], 100 * f.loc[c, "pct_gemela"], s=120, c=COLOR[c], edgecolor="black", zorder=5)
        a0.annotate(GIROS[c], (f.loc[c, "stock"], 100 * f.loc[c, "pct_gemela"]), textcoords="offset points",
                    xytext=(6, 5), fontsize=8)  # fmt: skip
a0.axhline(50, color="k", ls="--", lw=0.8)
a0.set_xscale("log")
a0.set_ylim(0, 102)
a0.set_xlabel("Establecimientos de la clase (log)")
a0.set_ylabel("% de altas con baja gemela")
a0.set_title(f"{ED_PREV}→{ED_ULT}: % de altas que son re-codificación, por clase (tamaño = altas)")

n_f = len(f)
n_bajo = int((f["pct_gemela"] < 0.5).sum())
if hay_vieja:
    a1 = ax[0][1]
    g = F_NUEVA[["tasa_sg", "stock"]].join(F_VIEJA["tasa_sg"], rsuffix="_vieja", how="inner")
    g = g[g["stock"] >= 300]
    a1.scatter(g["tasa_sg_vieja"] + 0.01, g["tasa_sg"] + 0.01, s=18, c="#34495e", alpha=0.5)
    for c in SEIS:
        if c in g.index:
            a1.scatter(g.loc[c, "tasa_sg_vieja"] + 0.01, g.loc[c, "tasa_sg"] + 0.01, s=110, c=COLOR[c], edgecolor="black", zorder=5)
            a1.annotate(GIROS[c], (g.loc[c, "tasa_sg_vieja"] + 0.01, g.loc[c, "tasa_sg"] + 0.01),
                        textcoords="offset points", xytext=(6, 5), fontsize=8)  # fmt: skip
    a1.set_xscale("log")
    a1.set_yscale("log")
    a1.set_xlabel("Altas sin gemela por 100 establecimientos, 2021-05→2022-05")
    a1.set_ylabel("Altas sin gemela por 100 establecimientos, 2025-05→2026-05")
    a1.set_title("¿Un giro dinámico lo es en ambos periodos? (clases con ≥ 300 establecimientos)")
    rho = g[["tasa_sg_vieja", "tasa_sg"]].corr(method="spearman").iloc[0, 1]
plt.tight_layout()
guardar(fig, "06c_flujo_todas_las_clases")
plt.show()

txt = (
    f"**Flujo (todas las clases con ≥ 20 altas y ≥ 100 establecimientos, {ED_PREV}→{ED_ULT}):** "
    f"{n_bajo} de {n_f} clases ({100 * n_bajo / max(n_f, 1):.0f} %) tienen menos de la mitad de sus altas "
    f"como re-codificación."
)
if hay_vieja:
    txt += (
        f" Correlación de Spearman entre la tasa de altas sin gemela de 2021-22 y la de 2025-26: "
        f"**{rho:.2f}**."
    )
md(txt)

# %% [markdown]
# **Conclusión 6b (flujos).**
# - De las 325 clases con ≥ 20 altas y ≥ 100 establecimientos, solo 3 (1 %) tienen menos de la mitad de sus altas como re-codificación; la mayoría supera 80 %.
# - La correlación de Spearman entre la tasa de altas sin gemela de 2021-22 y la de 2025-26 es -0.19: las clases que parecen dinámicas en un periodo no lo son en el otro.
# - Cerveza es la única clase de interés con menos de la mitad de gemelas (36 %) y con una tasa alta de altas sin gemela en 2025-26 (≈ 20 por 100), pero sin movimiento en 2021-22 y con apenas 1,033 establecimientos: es el patrón de una campaña de actualización puntual.
# - **Ningún giro**, no solo los seis, permite validar "predice aperturas" con la DENUE. Por eso H2 pasa a validación de cobertura y el giro no se elige por su flujo de altas.
# %%
# Embudo de criterios sobre TODAS las clases
univ = sorted(set(ED[ED_PREV]["agebkey"].astype(str)) | set(ED[ED_ULT]["agebkey"].astype(str)))
clases_corr = list(PU.index[PU["stock"] >= min(500, UMBRAL["stock"])])


def conteos_clases(ed, clases):
    d = ED[ed]
    d = d[d["codigo_act"].astype(str).isin(clases)]
    t = d.groupby([d["codigo_act"].astype(str), d["agebkey"].astype(str)]).size().unstack(fill_value=0)
    return t.reindex(index=clases, columns=univ, fill_value=0)


def corr_filas(a, b):
    x = np.log1p(a.to_numpy(dtype=float))
    y = np.log1p(b.to_numpy(dtype=float))
    x -= x.mean(1, keepdims=True)
    y -= y.mean(1, keepdims=True)
    den = np.sqrt((x**2).sum(1) * (y**2).sum(1))
    return pd.Series(np.where(den > 0, (x * y).sum(1) / np.where(den > 0, den, 1), np.nan), index=a.index)


C0, C1 = conteos_clases(ED_PREV, clases_corr), conteos_clases(ED_ULT, clases_corr)
PU["persistencia"] = corr_filas(C0, C1)
s0, s1 = C0.sum(axis=1), C1.sum(axis=1)
PU["cambio_stock_1a"] = ((s1 - s0) / s0.replace(0, np.nan)).reindex(PU.index)
PU["estabilidad"] = 1 - PU["cambio_stock_1a"].abs()


def embudo(U):
    c1 = PU["stock"] >= U["stock"]
    c2 = c1 & (PU["cobertura"] >= U["cobertura"])
    c3 = c2 & PU["consumidor"]
    c4 = c3 & (PU["persistencia"] >= U["persistencia"])
    c5 = c4 & (PU["cambio_stock_1a"].abs() <= U["cambio_max"])
    return pd.DataFrame(
        {"todas las clases": True, f"stock ≥ {U['stock']:,}": c1,
         f"cobertura ≥ {100 * U['cobertura']:.0f} % AGEBs": c2, "sector orientado al consumidor": c3,
         f"persistencia ≥ {U['persistencia']:.2f}": c4,
         f"|Δ stock 1 año| ≤ {100 * U['cambio_max']:.0f} %": c5}, index=PU.index)  # fmt: skip


E = embudo(UMBRAL)
conteo = E.sum()

fig, ax = plt.subplots(1, 2, figsize=(17, 5.2), gridspec_kw={"width_ratios": [1, 1.1]})
ax[0].barh(conteo.index[::-1], conteo.values[::-1], color="#34495e")
for y, v in enumerate(conteo.values[::-1]):
    ax[0].text(v, y, f"  {v:,}", va="center")
ax[0].set_xscale("log")
ax[0].set_xlim(1, conteo.max() * 4)
ax[0].set_title("Embudo: clases SCIAN que pasan cada criterio (acumulado)")
ax[0].grid(axis="y", visible=False)

seis_tab = E.loc[SEIS].copy()
seis_tab.index = [GIROS[c] for c in seis_tab.index]
sns.heatmap(seis_tab.astype(int), annot=np.where(seis_tab.to_numpy(), "✓", "✗"), fmt="", cmap="RdYlGn",
            vmin=0, vmax=1, cbar=False, ax=ax[1], linewidths=1)  # fmt: skip
ax[1].set_title("¿Dónde sale cada uno de nuestros 6 giros del embudo?")
ax[1].tick_params(axis="x", rotation=30)
plt.tight_layout()
guardar(fig, "06d_embudo_giros")
plt.show()

sobrev = PU[E.iloc[:, -1]].sort_values("stock", ascending=False)
nuevos = sobrev[~sobrev.index.isin(SEIS)]
md(
    f"**Sobreviven a todo el embudo {len(sobrev)} clases** "
    + ("(" + ", ".join(f"{GIROS.get(c, v['giro'][:35])}" for c, v in sobrev.head(12).iterrows()) + ").")
    + (
        f" De ellas **{len(nuevos)} no estaban entre los seis**: "
        + ", ".join(f"{v['giro'][:40]} ({v['stock']:,})" for c, v in nuevos.head(8).iterrows())
        + "."
        if len(nuevos)
        else ""
    )
)
display(
    sobrev[["giro", "sector_nombre", "stock", "cobertura", "micro", "persistencia", "cambio_stock_1a"]]
    .head(25)
    .round(3)
)
sobrev.round(3).to_csv(TABLAS / "embudo_sobrevivientes.csv")

# %%
# Sensibilidad: ¿cuántas clases pasan hasta "consumidor" según los umbrales, y salones sigue dentro?
stocks = [1000, 2000, 3000, 5000, 10000]
cobs = [0.3, 0.4, 0.5, 0.6, 0.8]
cuenta = pd.DataFrame(index=[f"{s:,}" for s in stocks], columns=[f"{100 * c:.0f} %" for c in cobs], dtype=float)
sal_ok = cuenta.copy()
for s in stocks:
    for c in cobs:
        U = {**UMBRAL, "stock": s, "cobertura": c}
        e3 = (PU["stock"] >= s) & (PU["cobertura"] >= c) & PU["consumidor"]
        cuenta.loc[f"{s:,}", f"{100 * c:.0f} %"] = e3.sum()
        sal_ok.loc[f"{s:,}", f"{100 * c:.0f} %"] = float(bool(e3.get(SALONES, False)))
fig, ax = plt.subplots(figsize=(7.5, 4.2))
sns.heatmap(cuenta, annot=True, fmt=".0f", cmap="Blues", ax=ax, cbar_kws={"label": "clases que pasan"})
for i in range(len(stocks)):
    for j in range(len(cobs)):
        if sal_ok.iloc[i, j] == 0:
            ax.add_patch(plt.Rectangle((j, i), 1, 1, fill=False, edgecolor="red", lw=2))
ax.set_xlabel("umbral de cobertura de AGEBs")
ax.set_ylabel("umbral de establecimientos")
ax.set_title("Sensibilidad del embudo (rojo = salones queda fuera)")
plt.tight_layout()
guardar(fig, "06e_sensibilidad_umbrales")
plt.show()

# %%
# Marcador sobre todas las clases que pasan tamaño, cobertura y demanda local
pool2 = PU[E.iloc[:, 3] & PU["persistencia"].notna()].copy()
pool2["log_stock"] = np.log10(pool2["stock"])
pct2 = pool2[["log_stock", "cobertura", "persistencia", "estabilidad"]].rank(pct=True)
pool2["marcador"] = pct2.mean(axis=1)
pool2["posicion"] = pool2["marcador"].rank(ascending=False, method="min").astype(int)
pool2 = pool2.sort_values("marcador", ascending=False)
pool2.round(3).to_csv(TABLAS / "marcador_todas_las_clases.csv")

top = pool2.head(20).iloc[::-1]
fig, ax = plt.subplots(figsize=(10, 7))
colores = [COLOR.get(c, "#95a5a6") for c in top.index]
ax.barh([GIROS.get(c, v["giro"][:48]) for c, v in top.iterrows()], top["marcador"], color=colores)
ax.set_xlabel("marcador (promedio de percentiles: tamaño, cobertura, persistencia, estabilidad)")
ax.set_title(f"Top 20 de {len(pool2)} clases que pasan tamaño, cobertura y demanda local")
ax.grid(axis="y", visible=False)
plt.tight_layout()
guardar(fig, "06f_marcador_todas_las_clases")
plt.show()

if SALONES in pool2.index:
    sal = pool2.loc[SALONES]
    n = len(pool2)
    lineas = [
        f"**Salones: posición {int(sal['posicion'])} de {n}** clases que pasan tamaño, cobertura y demanda local "
        f"(marcador {sal['marcador']:.2f})."
    ]
    for c, nombre in [("stock", "establecimientos"), ("cobertura", "cobertura"), ("persistencia", "persistencia"), ("estabilidad", "estabilidad")]:
        r_ = int(pool2[c].rank(ascending=False, method="min")[SALONES])
        v_ = f"{sal[c]:,.0f}" if c == "stock" else f"{sal[c]:.2f}"
        lineas.append(f"- {nombre}: puesto {r_} de {n} ({v_})")
    lineas.append("- Top 5: " + "; ".join(f"{GIROS.get(c, v['giro'][:40])} ({v['marcador']:.2f})" for c, v in pool2.head(5).iterrows()))
    md("\n".join(lineas))
else:
    md(f"**Salones no pasa el filtro de tamaño/cobertura/demanda con los umbrales actuales** (`UMBRAL` = {UMBRAL}).")

# %% [markdown]
# **Conclusión 6b (embudo y marcador).**
# - Embudo sobre las 931 clases SCIAN de CDMX: 35 tienen ≥ 3,000 establecimientos, 31 cubren ≥ 40 % de las AGEBs y 28 pertenecen a sectores orientados al consumidor. Los filtros de persistencia y estabilidad no eliminan ninguna: las ediciones 05/2025 y 05/2026 conservan los mismos conteos por AGEB (el re-keying cambió claves, no ubicaciones), así que funcionan como verificación de sanidad y no como criterio de selección.
# - De los seis giros, cinco pasan todo el embudo (salones, dentistas, farmacias, restaurantes a la carta y minisúper); cerveza sale por tamaño.
# - Otras 23 clases que no estaban entre los seis superan el embudo. Las más grandes: abarrotes (38,996), frutas y verduras (13,165), papelerías (12,213), ropa (11,654), restaurantes de tacos (10,295) y cafeterías (9,860).
# - Sensibilidad: salones permanece dentro del embudo en las 25 combinaciones de umbrales evaluadas (tamaño de 1,000 a 10,000; cobertura de 30 % a 80 %). Con ≥ 10,000 establecimientos y ≥ 80 % de cobertura solo pasan 2 clases, entre ellas salones.
# - Marcador (28 clases): salones es el primero (0.94), segundo en tamaño, cobertura y persistencia y quinto en estabilidad, seguido de restaurantes de tacos (0.89), de antojitos (0.84), papelerías (0.79) y frutas y verduras (0.77).
#
# **Justificación de los giros considerados.**
# - Los seis giros salieron de la conversación y del screening inicial, no de una regla. El embudo los contrasta con las 931 clases: cinco superan todos los filtros y cerveza queda fuera por tamaño.
# - Criterios: **tamaño** (señal para un modelo de conteos por AGEB), **cobertura** (pocos ceros), **demanda local** (el Censo residencial debe explicar la oferta), **persistencia y estabilidad** (verificación de que el corte de 05/2026 no depende del re-keying). El flujo de altas se excluye deliberadamente (secciones 5 y 6b).
# - Las 23 clases adicionales que sobreviven se evalúan con criterio de negocio en la sección 8.
# %% [markdown]
# ## 7. Salones en detalle
#
# ¿El conteo de salones por AGEB es un buen objeto de modelado? Distribución, sobredispersión,
# persistencia de un año a otro, reparto por alcaldía y mapa.

# %%
ed_s = ED_ULT
dS = ED[ed_s][ED[ed_s]["codigo_act"] == SALONES]
univ_ult = pd.Index(ED[ed_s]["agebkey"].astype(str).unique())
cnt = dS.groupby("agebkey", observed=True).size()
cnt.index = cnt.index.astype(str)
cnt = cnt.reindex(univ_ult, fill_value=0)
media, var = cnt.mean(), cnt.var()

fig, ax = plt.subplots(2, 2, figsize=(15, 10))
ax[0, 0].hist(cnt.clip(upper=cnt.quantile(0.99)), bins=40, color=COLOR[SALONES], alpha=0.85)
ax[0, 0].set_title(f"Salones por AGEB, {ed_s}  (media {media:.1f}, var/media {var / media:.1f})")
ax[0, 0].set_xlabel("salones en la AGEB (recortado al p99)")
ax[0, 0].set_ylabel("AGEBs")

if ED_PREV:
    c0 = ED[ED_PREV][ED[ED_PREV]["codigo_act"] == SALONES].groupby("agebkey", observed=True).size()
    c0.index = c0.index.astype(str)
    c0 = c0.reindex(univ_ult, fill_value=0)
    r = np.corrcoef(np.log1p(c0), np.log1p(cnt))[0, 1]
    ax[0, 1].scatter(c0 + 1, cnt + 1, s=8, alpha=0.35, color="#34495e")
    lim = [1, max(c0.max(), cnt.max()) + 1]
    ax[0, 1].plot(lim, lim, "r--", lw=1)
    ax[0, 1].set_xscale("log")
    ax[0, 1].set_yscale("log")
    ax[0, 1].set_title(f"Conteo por AGEB: {ED_PREV} vs {ed_s} (r de log1p = {r:.3f})")
    ax[0, 1].set_xlabel(f"salones + 1 en {ED_PREV}")
    ax[0, 1].set_ylabel(f"salones + 1 en {ed_s}")
else:
    ax[0, 1].axis("off")

por_mun = dS.groupby("mun", observed=True).size().rename(index=MUNICIPIOS).sort_values()
ax[1, 0].barh(por_mun.index.astype(str), por_mun.values, color=COLOR[SALONES])
ax[1, 0].set_title("Salones por alcaldía")
ax[1, 0].grid(axis="y", visible=False)

mapa = dS[dS["lat"].between(19.0, 19.65) & dS["lon"].between(-99.4, -98.9)]
hb = ax[1, 1].hexbin(mapa["lon"], mapa["lat"], gridsize=55, cmap="Reds", mincnt=1, bins="log")
plt.colorbar(hb, ax=ax[1, 1], label="salones (log)")
ax[1, 1].set_title("Densidad de salones (hexbin)")
ax[1, 1].set_xlabel("longitud")
ax[1, 1].set_ylabel("latitud")
ax[1, 1].set_aspect(1 / np.cos(np.deg2rad(19.4)))
plt.tight_layout()
guardar(fig, "07_salones_detalle")
plt.show()

ceros = (cnt == 0).mean()
md(
    f"**Datos de salones ({ed_s}):** {len(dS):,} establecimientos en {int((cnt > 0).sum()):,} de "
    f"{len(cnt):,} AGEBs del directorio ({100 * ceros:.1f} % de ceros), media {media:.1f} y "
    f"varianza/media = {var / media:.1f}"
    + (f"; correlación de conteos entre ediciones (log1p) = {r:.3f}." if ED_PREV else ".")
)

# %% [markdown]
# **Conclusión 7.**
# - Salones en 2026-05: media de 8.8 por AGEB y varianza/media de 8.8. La sobredispersión es fuerte, así que Poisson simple no basta: el baseline es **binomial negativa**, con árboles/LightGBM y validación cruzada **espacial** (por alcaldía o bloques de AGEBs), no aleatoria.
# - El 18 % de las AGEBs del directorio no tiene salones (pico en 0 del histograma). El universo (AGEBs con algún establecimiento) puede incluir AGEBs no residenciales; el universo definitivo debe venir del marco geoestadístico o del Censo, y el modelo debe tratar ese exceso de ceros (por ejemplo, con un modelo de dos partes).
# - La correlación entre los conteos por AGEB de 05/2025 y 05/2026 es 1.000: el re-keying no alteró los conteos. Por la misma razón, las dos ediciones no son observaciones independientes y no sirven para validar el modelo.
# - Por alcaldía, Iztapalapa (~5,200) y Gustavo A. Madero (~3,000) concentran más salones, seguidas de Cuauhtémoc (~1,750). Como los totales siguen a la población, la comparación relevante es contra la demanda del Censo 2020.
# %% [markdown]
# ## 8. Otros candidatos y cómo se comparan con salones
#
# Lectura de negocio apoyada en las secciones 4-6b. Las cifras de stock, cobertura y re-codificación provienen de los datos; los argumentos sobre cómo se decide la ubicación de cada giro son juicio de dominio.
#
# | Candidato | Datos 05/2026 | Lectura |
# |---|---|---|
# | **Papelerías (465311)** | 12,213 en 2,111 AGEBs (79 % de cobertura), 98 % micro; posición 4 del marcador | Mejor alternativa por datos: demanda ligada a población en edad escolar, medible con el Censo. Menor volumen y ticket bajo |
# | **Lavanderías y tintorerías (812210)** | 5,229 en 1,755 AGEBs (66 %), 97 % micro; posición 10 | Mismo sector y lógica que salones (servicio personal local), con ~4x menos volumen |
# | **Restaurantes: tacos y antojitos (722514, 722513)** | 10,295 y 9,550; cobertura ≈ 72 %; posiciones 2 y 3 | Demanda de flujo (trabajo, tránsito) que el Censo residencial no captura |
# | **Consultorios dentales (621211)** | 7,420 en 1,811 AGEBs, 95 % micro; posición 17 | ~3x menos volumen; la oferta depende de ingreso y seguridad social, variables que el Censo mide con ruido |
# | **Farmacias sin minisúper (464111)** | 6,572 en 1,840 AGEBs; posición 19 | Ubicación decidida por cadenas, no por la demanda local; 92 % de sus altas 2025-26 son re-codificación |
# | **Restaurantes a la carta (722511)** | 7,781 en 1,471 AGEBs, 54 % micro | Demanda de población flotante; 97 % de re-codificación en 2025-26 |
# | **Minisúper (462112)** | 3,065, 10 % micro | Giro de cadenas; su flujo "reciente" es campaña de actualización (0 altas en 2021-22) |
# | **Cerveza (461212)** | 1,033 en 734 AGEBs | Sale del embudo por tamaño; regulación de alcohol que no modelamos |
# | **Abarrotes (461110)** | 38,996 en 2,455 AGEBs (92 %) | Conteo casi proporcional a la población: la brecha no agrega información sobre el Censo |
# | **Veterinarias y mascotas** | No figuran entre las 25 clases más grandes que superan el embudo | Giro atractivo en historia, de volumen menor |
#
# **Por qué salones es la mejor opción (con sus límites):**
# 1. **Volumen y cobertura:** 23,535 establecimientos en 2,186 AGEBs (82 % del universo). Es segundo en tamaño y cobertura, solo detrás de abarrotes, y primero en el marcador del pool de 28 clases; permanece dentro del embudo en las 25 combinaciones de umbrales evaluadas.
# 2. **Demanda local y peatonal:** el cliente suele ser residente de la zona, así que las variables del Censo (población por edad y sexo, hogares, ingreso proxy) tienen sentido causal; no ocurre lo mismo con restaurantes (flujo) o farmacias y minisúper (cadenas).
# 3. **Corte transversal estable:** +68 salones entre 05/2025 y 05/2026 (+0.3 %).
# 4. **Inmunidad al problema encontrado:** la capa 1 usa conteos por AGEB de una sola edición; no depende de la CLEE entre ediciones ni de `fecha_alta`.
# 5. **Costo de cambiar:** el ETL, la descarga y las pruebas ya existen para 812110; cambiar de giro cuesta 1-2 días sin mejorar la validación (ningún giro valida H2).
#
# **Riesgos que se declaran en el reporte:**
# - 97 % de los salones son micro: es la parte del directorio con **cobertura más incierta**. El salto de ≈ +3 mil entre 05/2024 y 05/2025 sugiere que el directorio sub-registraba y que siguen faltando; parte de la "brecha" puede ser sub-registro y no mercado desatendido.
# - 18 % de las AGEBs del directorio no tiene salones: el modelo debe tratar el exceso de ceros y definir bien el universo de AGEBs.
# - La clase 812110 mezcla salones, peluquerías y clínicas de belleza, modelos de negocio distintos dentro de un mismo giro.
# - El modelo se entrena en una sola edición (05/2026) tras un re-keying masivo, y las ediciones 05/2025 y 05/2026 no son observaciones independientes.
# %% [markdown]
# ## 9. Conclusiones y siguientes pasos
#
# 1. **Giro:** salones (812110). Es primero en el marcador, segundo en tamaño y cobertura solo detrás de abarrotes (descartado por su proporcionalidad con la población), tiene demanda local clara y el pipeline ya existe. Alternativas con sustento en datos: papelerías y lavanderías.
# 2. **Núcleo del proyecto:** capa 1 (conteo esperado por AGEB con variables del Censo; brecha = esperado − observado), entrenada con 05/2026, con baselines, binomial negativa, modelos de árboles, validación cruzada espacial e intervalos conformal.
# 3. **Validación de la brecha:** H2 se reformula. Recomendación: validación de **cobertura** con el lote 2024-11 (≈ 9.7 mil altas sin gemela en 1,936 AGEBs; neto +3,059 salones), declarando que el directorio no permite validar aperturas. Alternativa: sin validación hacia adelante.
# 4. **Reporte:** sección de calidad de datos con las secciones 1-3, 5 y 6b de este notebook.
# 5. **Siguientes pasos:** cruzar con el Censo 2020 y el marco geoestadístico para definir el universo de AGEBs; informar al profesor del cambio de H2.
#
# Tablas exportadas a `reports/tablas/` y figuras a `reports/figures/eda_giro/`.