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
# # EDA 01 · Calidad del DENUE: qué mide el directorio y qué no
#
# **Pregunta.** ¿Qué tan confiable es el DENUE como fotografía de la oferta de negocios en la
# CDMX y qué no permite medir? La respuesta define dos decisiones del proyecto: qué variable
# respuesta se modela y cómo se puede validar el modelo.
#
# **Datos.** DENUE completo de la CDMX (todos los sectores), ocho ediciones entre 05/2021 y
# 11/2026. Las cifras de corte transversal usan la edición de referencia **05/2026**
# (`denue.edicion_referencia` en `config.yaml`).
#
# **Cómo reproducir** (desde la raíz del repo):
#
# ```bash
# uv run python -m geonegocio_cdmx.etl.download --alcance cdmx   # CSV del INEGI
# uv run python -m geonegocio_cdmx.etl.denue                    # parquet homologado + cifras control
# ```
#
# La lógica de lectura, homologación y reglas de calidad vive en
# `geonegocio_cdmx.etl.denue`; este notebook solo la orquesta y analiza. Las figuras se
# guardan en `reports/figures/eda/` y las tablas en `reports/tablas/eda/`.
#
# **Estructura.**
# 1. Fuente y variables
# 2. Reglas de calidad dentro de cada edición
# 3. Tamaño del directorio en el tiempo
# 4. Identidad entre ediciones: `id` contra CLEE
# 5. Altas y bajas: el directorio se actualiza por lotes
# 6. Dos ediciones no son dos observaciones
# 7. Universo de AGEBs
# 8. Conclusiones e implicaciones para el modelo

# %%
from itertools import pairwise

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display

from geonegocio_cdmx.config import load_config
from geonegocio_cdmx.etl.denue import MICRO, SCIAN_SALONES, cargar_edicion, cifras_control
from geonegocio_cdmx.utils.graficas import (
    COLORES,
    aplicar_estilo,
    formato_miles,
    guardar_figura,
    guardar_tabla,
)

cfg = load_config()
PARAM = cfg["denue"]
EDICIONES = PARAM["ediciones_cdmx"]
REF = PARAM["edicion_referencia"]
LOTE_CENSO = "2024-11"  # lote de fecha_alta del Censo Económico 2024 (sección 5)

aplicar_estilo()
pd.set_option("display.max_colwidth", 90)


def md(texto: str) -> None:
    """Muestra texto Markdown generado con los datos."""
    display(Markdown(texto))


def con_miles(df: pd.DataFrame, decimales: int = 0):
    """Tabla con separador de miles; solo cambia la presentación."""
    return df.style.format(precision=decimales, thousands=",")


def fecha(edicion: str) -> pd.Timestamp:
    """'AAAA-MM' → primer día del mes, para ejes a escala real de tiempo."""
    return pd.Timestamp(f"{edicion}-01")


# %% [markdown]
# ## 1. Fuente y variables
#
# El DENUE es el directorio de unidades económicas del INEGI: un renglón por establecimiento
# activo, con su actividad (clase SCIAN de 6 dígitos), tamaño, domicilio, coordenadas y fecha
# de incorporación. El INEGI publica dos ediciones al año. Se descarga la CDMX completa (un CSV
# por edición) y se registran URL, fecha y hash en `data/raw/denue_cdmx/manifest.json`.
#
# Para comparar ediciones sin agotar la memoria se cargan solo las columnas necesarias.

# %%
COLUMNAS = ["id", "clee", "codigo_act", "per_ocu", "agebkey", "fecha_alta"]


def cargar_compacta(edicion: str) -> pd.DataFrame:
    """Edición con columnas mínimas y tipos compactos (id entero, categorías)."""
    df = cargar_edicion(edicion, COLUMNAS, cfg)
    df["id"] = pd.to_numeric(df["id"], downcast="integer")
    for col in ("codigo_act", "per_ocu", "agebkey", "fecha_alta"):
        df[col] = df[col].astype("category")
    return df


ED = {e: cargar_compacta(e) for e in EDICIONES}


def es_salon(df: pd.DataFrame) -> pd.Series:
    return df["codigo_act"].eq(SCIAN_SALONES)


resumen = pd.DataFrame(
    {
        "establecimientos": {e: len(d) for e, d in ED.items()},
        "clases_scian": {e: d["codigo_act"].nunique() for e, d in ED.items()},
        "agebs": {e: d["agebkey"].nunique() for e, d in ED.items()},
        "salones": {e: int(es_salon(d).sum()) for e, d in ED.items()},
        "salones_micro_pct": {
            e: 100 * d.loc[es_salon(d), "per_ocu"].eq(MICRO).mean() for e, d in ED.items()
        },
    }
).rename_axis("edicion")
con_miles(resumen, 1)

# %% [markdown]
# **El esquema cambia entre ediciones.** La edición 11/2026 renombró `ageb` → `cve_ageb` y
# `manzana` → `cve_mza` y agregó `cvegeo`; el ETL regresa las dos primeras a su nombre anterior
# para que todas las ediciones compartan esquema. `fecha_alta` aparece como "AAAA MM" en unas
# ediciones y "AAAA-MM" en otras; se normaliza a "AAAA-MM".
#
# **Diccionario de variables** (resumido del diccionario oficial que el INEGI incluye en cada
# descarga), con la completitud en la edición de referencia: % de registros con valor. Aquí se
# muestran las variables que usa el proyecto; las 44 están en
# `reports/tablas/eda/01_diccionario_denue.csv`.

# %%
DICCIONARIO = [
    # (variable, descripción, uso en el proyecto)
    ("id", "Identificador numérico del establecimiento. Estable entre ediciones (sección 4).", "Llave para comparar ediciones; regla de duplicados."),
    ("clee", "Clave Estadística Empresarial: clave compuesta de entidad, municipio, clase SCIAN de origen y consecutivos. No es estable entre ediciones (sección 4).", "No se usa como llave."),
    ("nom_estab", "Nombre comercial; si no tiene, el nombre genérico de la actividad.", "Descriptivo."),
    ("raz_social", "Razón social de personas morales; vacía para personas físicas.", "Descriptivo: formalidad."),
    ("codigo_act", "Clase SCIAN de la actividad principal (6 dígitos). SCIAN 2018 hasta 05/2024 y SCIAN 2023 desde 05/2025.", "Selección del giro (812110)."),
    ("nombre_act", "Nombre de la clase SCIAN.", "Descriptivo."),
    ("per_ocu", "Rango de personal ocupado: 0 a 5, 6 a 10, 11 a 30, 31 a 50, 51 a 100, 101 a 250, 251 y más.", "Tamaño; perfil micro (0 a 5 personas)."),
    ("tipo_vial", "Tipo de vialidad del domicilio.", "No se usa."),
    ("nom_vial", "Nombre de la vialidad.", "No se usa."),
    ("tipo_v_e_1", "Tipo de la primera entrecalle.", "No se usa."),
    ("nom_v_e_1", "Nombre de la primera entrecalle.", "No se usa."),
    ("tipo_v_e_2", "Tipo de la segunda entrecalle.", "No se usa."),
    ("nom_v_e_2", "Nombre de la segunda entrecalle.", "No se usa."),
    ("tipo_v_e_3", "Tipo de la vialidad posterior.", "No se usa."),
    ("nom_v_e_3", "Nombre de la vialidad posterior.", "No se usa."),
    ("numero_ext", "Número exterior.", "No se usa: la ubicación viene en coordenadas."),
    ("letra_ext", "Letra del número exterior.", "No se usa."),
    ("edificio", "Edificio.", "No se usa."),
    ("edificio_e", "Piso o nivel.", "No se usa."),
    ("numero_int", "Número interior.", "No se usa."),
    ("letra_int", "Letra del número interior.", "No se usa."),
    ("tipo_asent", "Tipo de asentamiento (colonia, unidad habitacional...).", "Descriptivo."),
    ("nomb_asent", "Nombre del asentamiento (colonia).", "Etiquetas legibles de zonas."),
    ("tipocencom", "Tipo de plaza o centro comercial donde está el establecimiento.", "Descriptivo: negocios en plazas y mercados."),
    ("nom_cencom", "Nombre de la plaza o centro comercial.", "Descriptivo."),
    ("num_local", "Número de local en la plaza.", "No se usa."),
    ("cod_postal", "Código postal.", "No se usa."),
    ("cve_ent", "Clave de entidad federativa.", "Regla de calidad: debe ser 09."),
    ("entidad", "Nombre de la entidad.", "Descriptivo."),
    ("cve_mun", "Clave de municipio (alcaldía en la CDMX).", "Agregación por alcaldía; grupos de validación."),
    ("municipio", "Nombre de la alcaldía.", "Descriptivo."),
    ("cve_loc", "Clave de localidad.", "Parte de la clave de AGEB."),
    ("localidad", "Nombre de la localidad.", "Descriptivo."),
    ("ageb", "Clave del AGEB (`cve_ageb` en 11/2026).", "Unidad de análisis; unión con el Censo."),
    ("manzana", "Clave de la manzana (`cve_mza` en 11/2026).", "No se usa."),
    ("cvegeo", "Clave geoestadística completa; solo en 11/2026.", "No se usa: no existe en la edición de referencia."),
    ("telefono", "Teléfono.", "No se usa."),
    ("correoelec", "Correo electrónico.", "No se usa."),
    ("www", "Sitio web.", "No se usa."),
    ("tipounieco", "Tipo de unidad económica: fija o semifija.", "Descriptivo."),
    ("latitud", "Latitud (WGS84).", "Ubicación; regla de calidad."),
    ("longitud", "Longitud (WGS84).", "Ubicación; regla de calidad."),
    ("fecha_alta", "Año y mes en que el registro se incorporó al DENUE; no es la fecha de apertura (sección 5).", "Solo descriptivo."),
    ("agebkey", "Derivada: entidad + municipio + localidad + AGEB (13 caracteres).", "Llave de la tabla por AGEB."),
]  # fmt: skip

ref_completa = cargar_edicion(REF, cfg=cfg)
diccionario = pd.DataFrame(DICCIONARIO, columns=["variable", "descripcion", "uso"])
diccionario["completitud_pct"] = [
    100 * ref_completa[v].astype("string").str.strip().replace("", pd.NA).notna().mean()
    if v in ref_completa
    else np.nan
    for v in diccionario["variable"]
]
sin_documentar = set(ref_completa.columns) - set(diccionario["variable"]) - {"edicion"}
assert not sin_documentar, f"Columnas sin documentar: {sin_documentar}"
del ref_completa
guardar_tabla(diccionario, "01_diccionario_denue")
usados = diccionario[~diccionario["uso"].str.startswith("No se usa")]
with pd.option_context("display.max_rows", None):
    display(usados.set_index("variable").style.format({"completitud_pct": "{:.1f}"}))

# %% [markdown]
# **Lectura.** Las variables que usa el proyecto (`id`, `codigo_act`, `per_ocu`, claves
# geográficas, coordenadas y `fecha_alta`) vienen completas. Los campos vacíos se concentran en
# datos de contacto, entrecalles y razón social (las personas físicas no la reportan), que no
# se usan.
#
# ## 2. Reglas de calidad dentro de cada edición
#
# El ETL (`geonegocio_cdmx.etl.denue`) aplica dos tipos de reglas:
#
# | Regla | Falla si... | Qué hace el ETL |
# |---|---|---|
# | Entidad | `cve_ent` no es 09 | se detiene |
# | `id` único | el `id` se repite en la misma edición | se detiene |
# | Clave de AGEB | `agebkey` no tiene 13 caracteres | se detiene |
# | `coordenadas_invalidas` | latitud o longitud vacías o fuera del rectángulo de la CDMX (`denue.limites_cdmx`) | cuenta, no borra |
# | `fecha_alta_invalida` | `fecha_alta` no tiene formato de año y mes | cuenta, no borra |
#
# Las tres primeras definen si el archivo es usable; si alguna falla, el ETL no escribe nada.
# Las dos últimas no afectan el conteo por AGEB (que usa `agebkey`, no las coordenadas) y solo
# se reportan.

# %%
COLUMNAS_DQ = ["edicion", "codigo_act", "latitud", "longitud", "fecha_alta"]
cifras = pd.DataFrame(
    [cifras_control(cargar_edicion(e, COLUMNAS_DQ, cfg), PARAM["limites_cdmx"]) for e in EDICIONES]
).set_index("edicion")
con_miles(cifras)

# %% [markdown]
# **Conclusión 2.** Cada edición es internamente limpia: las ocho pasan las reglas que detienen
# el ETL (ningún registro de otra entidad, ningún `id` repetido, ninguna clave de AGEB mal
# formada) y las coordenadas inválidas no llegan a 70 en ninguna edición (68 en 05/2021, 2 en
# la de referencia). Las cifras control del ETL quedan en
# `reports/tablas/cifras_control_denue_cdmx.csv`. Los problemas del DENUE no están
# dentro de una edición sino **entre ediciones** (secciones 3 a 6).
#
# ## 3. Tamaño del directorio en el tiempo
#
# Si el DENUE midiera la economía de forma continua, su tamaño cambiaría de manera gradual. Los
# ejes están a escala real de tiempo: entre 11/2022 y 05/2024 no se descargaron ediciones.

# %%
ETIQUETAR = {EDICIONES[0], "2024-05", "2025-05", EDICIONES[-1]}  # puntos con valor escrito
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
for a, col, color, titulo in [
    (ax[0], "establecimientos", COLORES["gris"], "Toda la DENUE de la CDMX"),
    (ax[1], "salones", COLORES["acento"], "Salones de belleza (SCIAN 812110)"),
]:
    serie = resumen[col]
    x = [fecha(e) for e in serie.index]
    a.plot(x, serie.values, marker="o", color=color, lw=2)
    for xi, (e, v) in zip(x, serie.items()):
        if e not in ETIQUETAR:
            continue
        a.annotate(f"{v:,.0f}", (xi, v), textcoords="offset points", xytext=(0, 8),
                   ha="center", fontsize=8)  # fmt: skip
    a.set_title(titulo)
    a.margins(y=0.18)
    a.axvline(fecha(LOTE_CENSO), color=COLORES["tinta"], ls=":", lw=1)
    a.text(fecha(LOTE_CENSO), a.get_ylim()[1], " lote 2024-11 (Censo Económico)",
           fontsize=8, va="top", color=COLORES["tinta"])  # fmt: skip
    a.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
    formato_miles(a)
ax[0].set_ylabel("Establecimientos")
plt.tight_layout()
guardar_figura(fig, "01_tamano_directorio")
plt.show()

# %% [markdown]
# **Conclusión 3.**
# - El directorio casi no cambia de tamaño entre 2021 y 2022 (≈ 474 mil) ni entre 2025 y 2026
#   (≈ 461 a 464 mil). El único cambio grande ocurre entre 05/2024 y 05/2025: −15 mil en total y
#   **+3,059 salones** (20,408 → 23,467).
# - Ese salto coincide con el lote de `fecha_alta` 2024-11, que corresponde a la actualización
#   del directorio con el Censo Económico 2024 (sección 5), y con el cambio de SCIAN 2018 a
#   SCIAN 2023 (de 946 a 925 clases).
# - Desde 05/2025 los salones se mueven poco (23,467 → 23,535 → 23,565): el corte transversal
#   reciente es estable.
#
# ## 4. Identidad entre ediciones: `id` contra CLEE
#
# Para contar altas y bajas hace falta un identificador que se conserve entre ediciones. El
# DENUE trae dos candidatos: `id` y la CLEE. Para cada par de ediciones consecutivas se cuentan
# altas (claves nuevas) y bajas (claves que desaparecen) con cada uno, y cuántos registros
# conservan su `id` pero cambian de CLEE o de clase SCIAN.

# %%
filas = []
for e0, e1 in pairwise(EDICIONES):
    A, B = ED[e0], ED[e1]
    ids0, ids1 = set(A["id"]), set(B["id"])
    clee0, clee1 = set(A["clee"]), set(B["clee"])
    comunes = A.merge(B, on="id", suffixes=("_0", "_1"))
    filas.append(
        {
            "ventana": f"{e0} → {e1}",
            "meses": (pd.Period(e1, "M") - pd.Period(e0, "M")).n,
            "altas_id": len(ids1 - ids0),
            "bajas_id": len(ids0 - ids1),
            "altas_clee": len(clee1 - clee0),
            "bajas_clee": len(clee0 - clee1),
            "mismo_id_otra_clee": int((comunes["clee_0"] != comunes["clee_1"]).sum()),
            "mismo_id_otra_clase": int(
                (comunes["codigo_act_0"].astype(str) != comunes["codigo_act_1"].astype(str)).sum()
            ),
        }
    )
ventanas = pd.DataFrame(filas).set_index("ventana")
guardar_tabla(ventanas, "01_altas_bajas_id_clee")
con_miles(ventanas)

# %%
fig, ax = plt.subplots(1, 2, figsize=(13, 4.4), sharey=True)
y = np.arange(len(ventanas))[::-1]
for a, tipo in zip(ax, ["altas", "bajas"]):
    por_id, por_clee = ventanas[f"{tipo}_id"], ventanas[f"{tipo}_clee"]
    a.hlines(y, por_id, por_clee, color=COLORES["gris_claro"], lw=3)
    a.scatter(por_clee, y, color=COLORES["gris"], s=45, label="por CLEE", zorder=3)
    a.scatter(por_id, y, color=COLORES["acento"], s=45, label="por id", zorder=3)
    a.set_xscale("log")
    a.set_title(f"{tipo.capitalize()} entre ediciones consecutivas (escala log)")
    a.grid(axis="x", color=COLORES["gris_claro"])
    a.grid(axis="y", visible=False)
    formato_miles(a, "x")
ax[0].set_yticks(y, ventanas.index)
ax[0].legend(loc="lower right")
plt.tight_layout()
guardar_figura(fig, "01_altas_bajas_id_clee")
plt.show()

# %% [markdown]
# **¿Qué cambia en la CLEE?** Para los registros que conservan su `id` entre 05/2025 y 05/2026
# pero cambian de CLEE, se compara la clave (28 caracteres) posición por posición.

# %%
comunes = ED["2025-05"][["id", "clee"]].merge(ED["2026-05"][["id", "clee"]], on="id")
recodificados = comunes[comunes["clee_x"] != comunes["clee_y"]]
antes = np.array([list(c) for c in recodificados["clee_x"]])
despues = np.array([list(c) for c in recodificados["clee_y"]])
posiciones = np.flatnonzero((antes != despues).any(axis=0)) + 1
md(
    f"**{len(recodificados):,}** de {len(comunes):,} registros "
    f"({100 * len(recodificados) / len(comunes):.0f} %) conservan su `id` con otra CLEE. "
    f"Posiciones de la clave que cambian en alguno: {posiciones.min()} a {posiciones.max()}."
)
recodificados.head(3).rename(columns={"clee_x": "clee 2025-05", "clee_y": "clee 2026-05"})

# %% [markdown]
# **Conclusión 4.**
# - **El `id` es el identificador estable; la CLEE no.** En 05/2026 el INEGI reasignó la CLEE
#   de 85,789 registros (19 % de los que siguen) sin cambiar su `id`. Solo cambian los
#   caracteres 18 a 28 de la clave, los consecutivos del final; entidad, municipio y clase
#   SCIAN de origen quedan igual. Es una recodificación administrativa, no negocios nuevos.
# - Por eso, en 2025-26 la CLEE cuenta 95,471 altas y el `id` 9,686: el 90 % de las "altas
#   por CLEE" son esos 85,789 registros que ya existían con otra clave.
# - Toda comparación entre ediciones se hace por `id`. Aun así, la sección 5 muestra que las
#   altas por `id` tampoco son aperturas.
#
# ## 5. Altas y bajas: el directorio se actualiza por lotes
#
# Si `fecha_alta` fuera la fecha de apertura, su distribución sería suave. La gráfica cuenta los
# registros vigentes en la edición de referencia por mes de `fecha_alta`.

# %%
ref = ED[REF]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.0), sharex=True)
for a, titulo, sel, color in [
    (ax[0], "Toda la DENUE de la CDMX", slice(None), COLORES["gris"]),
    (ax[1], "Salones (812110)", es_salon(ref), COLORES["acento"]),
]:
    meses = ref.loc[sel, "fecha_alta"].astype(str)
    meses = meses[meses >= "2009"].value_counts().sort_index()
    x = [fecha(m) for m in meses.index]
    a.bar(x, meses.values, width=28, color=color)
    a.set_yscale("log")
    a.set_title(f"{titulo}, edición {REF}")
    a.set_ylabel("Registros por mes (escala log)")
    for m, v in meses.nlargest(5).items():
        a.annotate(m, (fecha(m), v), textcoords="offset points", xytext=(0, 3), ha="center",
                   fontsize=8, color=COLORES["tinta"])  # fmt: skip
    a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
plt.tight_layout()
guardar_figura(fig, "01_fecha_alta_lotes")
plt.show()

top = ref["fecha_alta"].astype(str).value_counts()
md(
    f"En {REF}, los cinco meses con más registros concentran el "
    f"**{100 * top.head(5).sum() / len(ref):.0f} %** del directorio: "
    + ", ".join(f"{m} ({v:,})" for m, v in top.head(5).items())
    + "."
)

# %% [markdown]
# Los picos coinciden con los Censos Económicos (2009 → lote 2010-07, 2014 → 2014-12,
# 2019 → 2019-11, 2024 → 2024-11) y con actualizaciones menores (2025-04, 2026-04). Para ver qué
# entra con cada lote se siguen los salones por `id` en cada ventana.

# %%
filas = []
for e0, e1 in pairwise(EDICIONES):
    A, B = ED[e0], ED[e1]
    s0, s1 = set(A.loc[es_salon(A), "id"]), set(B.loc[es_salon(B), "id"])
    altas = B[es_salon(B) & B["id"].isin(s1 - s0)]
    filas.append(
        {
            "ventana": f"{e0} → {e1}",
            "salones_inicio": len(s0),
            "altas": len(s1 - s0),
            "altas_con_fecha_alta_2024_11": int(altas["fecha_alta"].eq(LOTE_CENSO).sum()),
            "bajas": len(s0 - s1),
            "salones_fin": len(s1),
        }
    )
mov_salones = pd.DataFrame(filas).set_index("ventana")
guardar_tabla(mov_salones, "01_movimientos_salones")
con_miles(mov_salones)

# %% [markdown]
# **Conclusión 5.**
# - **El DENUE se actualiza por lotes ligados al Censo Económico, no de forma continua.** Entre
#   05/2025 y 05/2026 hubo 68 altas y **ninguna baja** de salones en un año, algo imposible en
#   un giro de micronegocios con rotación alta: entre censos, el directorio casi no registra
#   cierres.
# - Casi todo el movimiento ocurre en la ventana 05/2024 → 05/2025: 10,666 altas y 7,607 bajas
#   de salones (en toda la CDMX, 141,868 altas y 157,202 bajas por `id`). 9,632 de esas altas
#   tienen `fecha_alta` 2024-11. Esa ventana mezcla aperturas reales de 2019 a 2024, negocios que
#   ya existían y no estaban registrados, cierres acumulados de cinco años y
#   reclasificaciones por el cambio a SCIAN 2023; **con estos datos no se pueden separar.**
# - `fecha_alta` indica cuándo entró un registro al directorio, no cuándo abrió el negocio.
# - **Consecuencia para el proyecto:** las altas no miden aperturas, así que no se puede validar
#   "las zonas con brecha reciben más negocios nuevos". La variable respuesta es
#   el **conteo de salones por AGEB en una sola edición**.
#
# ## 6. Dos ediciones no son dos observaciones
#
# Si se usaran dos ediciones como datos independientes (por ejemplo, entrenar con una y validar
# con otra), haría falta que difirieran. Se compara el conteo de salones por AGEB entre ediciones.


# %%
def salones_por_ageb(edicion: str) -> pd.Series:
    d = ED[edicion]
    return d.loc[es_salon(d)].groupby("agebkey", observed=True).size()


fig, ax = plt.subplots(1, 2, figsize=(12, 5.2))
comparaciones = []
for a, (e0, e1) in zip(ax, [("2025-05", "2026-05"), ("2024-05", "2025-05")]):
    par = pd.concat([salones_por_ageb(e0), salones_por_ageb(e1)], axis=1).fillna(0)
    par.columns = [e0, e1]
    r = par.corr().iloc[0, 1]
    iguales = (par[e0] == par[e1]).mean()
    comparaciones.append({"par": f"{e0} vs {e1}", "agebs": len(par), "correlacion": r,
                          "agebs_con_igual_conteo_pct": 100 * iguales})  # fmt: skip
    a.scatter(par[e0], par[e1], s=9, alpha=0.35, color=COLORES["acento"], edgecolor="none")
    lim = par.to_numpy().max() * 1.05
    a.plot([0, lim], [0, lim], color=COLORES["tinta"], lw=0.8, ls="--")
    a.set_xlim(0, lim)
    a.set_ylim(0, lim)
    a.set_xlabel(f"Salones por AGEB, {e0}")
    a.set_ylabel(f"Salones por AGEB, {e1}")
    a.set_title(f"{e0} vs {e1}: r = {r:.4f}; {100 * iguales:.0f} % de AGEBs iguales")
    a.grid(axis="x", color=COLORES["gris_claro"])
plt.tight_layout()
guardar_figura(fig, "01_conteos_ageb_ediciones")
plt.show()
comparaciones = pd.DataFrame(comparaciones).set_index("par")
con_miles(comparaciones, 3)

# %% [markdown]
# **Conclusión 6.**
# - Entre 05/2025 y 05/2026 los conteos por AGEB son prácticamente idénticos (r = 0.9997; el
#   97 % de las AGEBs tiene exactamente el mismo número de salones). Usar ambas ediciones como
#   observaciones distintas duplicaría los datos sin agregar información y daría una validación
#   optimista. **El modelo usa una sola edición: 05/2026.**
# - Entre 05/2024 y 05/2025 sí hay diferencias (r = 0.897; solo 15 % de AGEBs iguales): es el
#   efecto del lote 2024-11. Esa ventana es la única que permitiría una validación de
#   *cobertura* (¿la brecha estimada con 05/2024 anticipa dónde el Censo Económico agregó
#   salones?).
#
# ## 7. Universo de AGEBs
#
# El modelo necesita una lista de AGEBs que incluya las que no tienen salones (ceros reales).
# El porcentaje de AGEBs "con salón" depende de contra qué universo se mida.

# %%
r = ED[REF]
universo = pd.Series(
    {
        "AGEBs con algún establecimiento": r["agebkey"].nunique(),
        "AGEBs con algún negocio del sector 81": r.loc[
            r["codigo_act"].astype(str).str.startswith("81"), "agebkey"
        ].nunique(),
        "AGEBs con al menos un salón": r.loc[es_salon(r), "agebkey"].nunique(),
    },
    name="agebs",
).rename_axis("universo")
con_salon = universo.iloc[-1]
universo_tabla = universo.to_frame().assign(pct_con_salon=lambda d: 100 * con_salon / d["agebs"])

conteo = salones_por_ageb(REF).reindex(r["agebkey"].unique(), fill_value=0)
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw={"width_ratios": [1, 1.2]})
ax[0].barh(universo.index[::-1], universo.values[::-1],
           color=[COLORES["acento"], COLORES["gris"], COLORES["gris"]])  # fmt: skip
for i, v in enumerate(universo.values[::-1]):
    ax[0].text(v, i, f" {v:,}", va="center", fontsize=9)
ax[0].set_title(f"AGEBs según el universo ({REF})")
ax[0].grid(axis="y", visible=False)
ax[0].set_xlim(0, universo.max() * 1.15)
formato_miles(ax[0], "x")
ax[1].hist(conteo, bins=np.arange(0, conteo.max() + 2) - 0.5, color=COLORES["acento"])
ax[1].set_title("Salones por AGEB (universo: AGEBs con algún establecimiento)")
ax[1].set_xlabel("Salones en el AGEB")
ax[1].set_ylabel("AGEBs")
plt.tight_layout()
guardar_figura(fig, "01_universo_agebs")
plt.show()

md(
    f"Con el universo de {len(conteo):,} AGEBs con algún establecimiento: media de "
    f"**{conteo.mean():.1f}** salones por AGEB, varianza/media = **{conteo.var() / conteo.mean():.1f}**, "
    f"**{100 * conteo.eq(0).mean():.0f} %** de ceros. Solo en las AGEBs con salones: media "
    f"{conteo[conteo > 0].mean():.1f}, varianza/media {conteo[conteo > 0].var() / conteo[conteo > 0].mean():.1f}."
)
con_miles(universo_tabla, 1)

# %% [markdown]
# **Conclusión 7.**
# - La cobertura de salones es 82 % si el universo son las AGEBs con algún establecimiento y
#   92 % si son las que tienen algún negocio del sector 81. Ninguno de los dos es el universo
#   correcto para el modelo: una AGEB sin ningún negocio registrado también puede ser un cero
#   real.
# - **El universo correcto son las AGEBs urbanas con población del Censo 2020.** Las cifras de
#   ceros y dispersión de esta sección son provisionales y cambian con ese universo.
# - Los conteos están sobredispersos (varianza/media muy por encima de 1), lo que descarta un
#   Poisson simple y apunta a la binomial negativa.
#
# ## 8. Conclusiones e implicaciones para el modelo
#
# 1. **Cada edición es limpia por dentro** (sección 2): las reglas de calidad casi no marcan
#    registros. Los problemas del DENUE están entre ediciones.
# 2. **El identificador estable es `id`.** La CLEE se reasignó en 05/2026 para el 19 % de los
#    registros; contar altas por CLEE multiplica por diez el movimiento aparente (sección 4).
# 3. **El directorio se actualiza por lotes ligados al Censo Económico** (sección 5). Entre
#    censos casi no registra cierres (0 bajas de salones en 2025-26); en la actualización de
#    2024-11 mezcla aperturas, negocios no registrados, cierres acumulados y reclasificaciones.
#    `fecha_alta` es la fecha de incorporación, no de apertura.
# 4. **No se puede validar "predice aperturas"** con el DENUE, para ningún giro.
#    La variable respuesta es el conteo de salones por AGEB en un corte transversal.
# 5. **Se usa una sola edición, 05/2026** (sección 6): las ediciones recientes son casi idénticas
#    y no son observaciones independientes. La ventana 05/2024 → 05/2025 es la única que
#    permitiría una validación de cobertura.
# 6. **El universo de AGEBs debe venir del Censo** (sección 7); los ceros son reales y los
#    conteos están sobredispersos.
#
# **Limitación.** El 97 % de los salones son micronegocios (0 a 5
# personas), justo el segmento que el directorio actualiza con menos frecuencia. Parte de una
# "brecha" estimada puede ser sub-registro y no falta de oferta.
