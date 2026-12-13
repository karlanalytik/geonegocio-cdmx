"""Figuras de resultados para el reporte y la presentación, a partir de ``reports/tablas/``.

Cada figura es una función pura (tabla -> figura de matplotlib); ``main`` lee los CSV que dejan
``training.baseline``, ``evaluation.brecha``, ``interpretacion`` y ``robustez_brecha`` y guarda los
PNG en ``reports/figuras/``. Así las figuras salen de las mismas tablas que el reporte.

Uso (después de los pasos anteriores)::

    uv run python -m geonegocio_cdmx.evaluation.figuras
"""

from __future__ import annotations

import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from geonegocio_cdmx.evaluation.conformal import ALCALDIAS

LOGGER = logging.getLogger(__name__)

# Paleta apta para daltonismo (Okabe-Ito); la línea base va en gris
COLOR = {
    "gradient_boosting": "#0072B2",
    "binomial_negativa": "#E69F00",
    "hurdle": "#009E73",
    "tasa_por_habitante": "#8A8A8A",
}
NOMBRE = {
    "gradient_boosting": "Boosting (Poisson)",
    "binomial_negativa": "Binomial negativa",
    "hurdle": "Hurdle",
    "tasa_por_habitante": "Tasa por habitante (línea base)",
}
VARIABLES = {
    "log_pob": "Población (log)", "pct_fem": "% mujeres", "pct_18ymas": "% 18 años o más",
    "pct_60ymas": "% 60 años o más", "graproes": "Escolaridad", "tasa_pea": "Tasa de PEA",
    "pct_ocupada": "% PEA ocupada", "pct_auto": "% viviendas con auto",
    "pct_internet": "% viviendas con internet",
}  # fmt: skip
GRIS, ACENTO, ALERTA = "#8A8A8A", "#0072B2", "#D55E00"


def _estilo(ax) -> None:
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    ax.tick_params(length=3)


def fig_modelos(cv: pd.DataFrame, por_alcaldia: pd.DataFrame) -> Figure:
    """Deviance global por modelo (izq.) y por alcaldía (der.), validación leave-one-out."""
    cv = cv.sort_values("deviance_poisson")
    por = por_alcaldia.assign(nombre=por_alcaldia["alcaldia"].map(ALCALDIAS))
    orden = por[por["modelo"] == "gradient_boosting"].sort_values("deviance_poisson")["nombre"]

    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.8), gridspec_kw={"width_ratios": [1, 1.5]})
    a.barh([NOMBRE[m] for m in cv["modelo"]], cv["deviance_poisson"],
           color=[COLOR[m] for m in cv["modelo"]])  # fmt: skip
    for y, v in enumerate(cv["deviance_poisson"]):
        a.text(v + 0.03, y, f"{v:.2f}", va="center", fontsize=9)
    a.invert_yaxis()
    a.set_xlim(0, cv["deviance_poisson"].max() * 1.15)
    a.set_xlabel("Deviance de Poisson (menor es mejor)")
    a.set_title("Global (2,389 AGEB)", loc="left", fontsize=11)
    _estilo(a)

    y = {n: i for i, n in enumerate(orden)}
    for m, g in por.groupby("modelo"):
        b.scatter(g["deviance_poisson"], g["nombre"].map(y), s=26, color=COLOR[m],
                  label=NOMBRE[m], zorder=3, alpha=0.9)  # fmt: skip
    b.set_yticks(list(y.values()), list(y.keys()))
    b.invert_yaxis()
    b.grid(axis="y", color="#E5E5E5", zorder=0)
    b.set_xlabel("Deviance de Poisson por alcaldía")
    b.set_title("Por alcaldía", loc="left", fontsize=11)
    b.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4)
    _estilo(b)
    fig.suptitle("Desempeño por modelo, validación dejando fuera una alcaldía",
                 x=0.01, ha="left", fontsize=12)  # fmt: skip
    fig.tight_layout()
    return fig


def fig_esperado_observado(ranking: pd.DataFrame) -> Figure:
    """Salones esperados contra observados por AGEB; resalta candidatas y robustas."""
    r = ranking
    resto = ~r["candidata"]
    cand = r["candidata"] & ~r["robusta"]
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    lim = float(max(r["esperado"].max(), r["n_salones"].max())) * 1.03
    ax.plot([0, lim], [0, lim], color=GRIS, lw=1, ls="--", zorder=1)
    ax.scatter(r.loc[resto, "esperado"], r.loc[resto, "n_salones"], s=8, color="#C9C9C9",
               label="Dentro del intervalo", zorder=2)  # fmt: skip
    ax.scatter(r.loc[cand, "esperado"], r.loc[cand, "n_salones"], s=14, color="#E69F00",
               label="Candidata", zorder=3)  # fmt: skip
    ax.scatter(r.loc[r["robusta"], "esperado"], r.loc[r["robusta"], "n_salones"], s=18,
               color=ALERTA, label="Candidata robusta", zorder=4)  # fmt: skip
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("Salones esperados por el modelo")
    ax.set_ylabel("Salones observados (DENUE 05/2026)")
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    ax.set_title("Salones esperados y observados por AGEB", loc="left", fontsize=11)
    _estilo(ax)
    fig.tight_layout()
    return fig


def fig_cobertura(cob: pd.DataFrame, nominal: float = 0.8) -> Figure:
    """Cobertura empírica del intervalo conformal por alcaldía contra la nominal."""
    c = cob[cob["mun"] != "TOTAL"].sort_values("cobertura")
    total = float(cob.loc[cob["mun"] == "TOTAL", "cobertura"].iloc[0])
    fig, ax = plt.subplots(figsize=(7, 5.4))
    colores = [ALERTA if v < nominal - 0.05 else ACENTO for v in c["cobertura"]]
    ax.barh(c["alcaldia"], 100 * c["cobertura"], color=colores, zorder=3)
    ax.axvline(100 * nominal, color="black", lw=1, ls="--", zorder=4)
    ax.text(100 * nominal + 0.4, -0.9, f"Nominal {100 * nominal:.0f} %", fontsize=8, va="bottom")
    for y, (v, n) in enumerate(zip(c["cobertura"], c["n"], strict=True)):
        ax.text(100 * v + 0.5, y, f"{100 * v:.1f} %  (n={n})", va="center", fontsize=8)
    ax.set_xlim(50, 100)
    ax.set_xlabel("Cobertura empírica (%)")
    cortas = c.loc[c["cobertura"] < nominal - 0.05, "alcaldia"].tolist()
    nota = f"; cortas: {', '.join(cortas)}" if cortas else ""
    ax.set_title(f"Cobertura global {100 * total:.1f} %{nota}", loc="left", fontsize=10)
    ax.grid(axis="x", color="#E5E5E5", zorder=0)
    _estilo(ax)
    fig.tight_layout()
    return fig


def fig_importancia(imp: pd.DataFrame, efectos: pd.DataFrame) -> Figure:
    """Importancia por permutación del boosting (izq.) y efectos de la binomial negativa (der.)."""
    imp = imp.sort_values("aumento_deviance")
    ef = efectos.sort_values("factor")
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.6))
    a.barh([VARIABLES[v] for v in imp["variable"]], imp["aumento_deviance"], color=ACENTO)
    a.set_xlabel("Aumento de la deviance al barajar la variable")
    a.set_title("Importancia por permutación (boosting)", loc="left", fontsize=11)
    _estilo(a)

    y = np.arange(len(ef))
    b.errorbar(ef["factor"], y, xerr=[ef["factor"] - ef["factor_ic95_inf"],
                                      ef["factor_ic95_sup"] - ef["factor"]],
               fmt="o", color=ACENTO, ecolor="#9CC3DD", capsize=2)  # fmt: skip
    b.axvline(1, color="black", lw=1, ls="--")
    b.set_yticks(y, [VARIABLES[v] for v in ef["variable"]])
    b.set_xscale("log")
    b.set_xlabel("Factor por desviación estándar (IC 95 %)")
    b.set_title("Efectos (binomial negativa)", loc="left", fontsize=11)
    b.grid(axis="y", color="#EEEEEE")
    _estilo(b)
    fig.suptitle("Qué variables explican el conteo de salones",
                 x=0.01, ha="left", fontsize=12)  # fmt: skip
    fig.tight_layout()
    return fig


def fig_concentracion(con: pd.DataFrame, nivel: float = 0.8) -> Figure:
    """Candidatas por alcaldía contra las esperadas por azar (% de las AGEB)."""
    c = con[np.isclose(con["nivel"], nivel)].copy()
    c["pct"] = 100 * c["candidatas"] / c["agebs"]
    c["azar"] = 100 * c["esperadas_azar"] / c["agebs"]
    c = c.sort_values("pct")
    fig, ax = plt.subplots(figsize=(7, 5.4))
    sig = c["q_valor"] < 0.05
    ax.barh(c["alcaldia"], c["pct"], color=[ALERTA if s else "#B7B7B7" for s in sig], zorder=3)
    ax.axvline(float(c["azar"].iloc[0]), color="black", lw=1, ls="--", zorder=4)
    ax.text(float(c["azar"].iloc[0]) + 0.2, -0.9, "Esperado por azar", fontsize=8, va="bottom")
    for y, (p, k, n) in enumerate(zip(c["pct"], c["candidatas"], c["agebs"], strict=True)):
        ax.text(p + 0.3, y, f"{p:.1f} %  ({k}/{n})", va="center", fontsize=8)
    ax.set_xlim(0, max(c["pct"].max() * 1.25, 12))
    ax.set_xlabel(f"AGEB candidatas (% de las AGEB), intervalos al {100 * nivel:.0f} %")
    ax.set_title("Candidatas por alcaldía y esperadas por azar (naranja: q < 0.05)",
                 loc="left", fontsize=10)  # fmt: skip
    ax.grid(axis="x", color="#E5E5E5", zorder=0)
    _estilo(ax)
    fig.tight_layout()
    return fig


def fig_cuartiles(cuart: pd.DataFrame, azar: float = 10.0) -> Figure:
    """% de candidatas por cuartil de cada variable (escolaridad, internet, población, etc.)."""
    vars_ = list(dict.fromkeys(cuart["variable"]))
    cols = min(3, len(vars_))
    filas = -(-len(vars_) // cols)
    fig, ejes = plt.subplots(filas, cols, figsize=(3.6 * cols, 3.2 * filas), sharey=True,
                             squeeze=False)  # fmt: skip
    planos = list(ejes.ravel())
    for ax, v in zip(planos, vars_, strict=False):
        g = cuart[cuart["variable"] == v]
        ax.bar(range(len(g)), g["pct_candidatas"], color=ACENTO, zorder=3)
        ax.axhline(azar, color="black", lw=1, ls="--", zorder=4)
        ax.set_xticks(range(len(g)), ["Q1\nbajo", "Q2", "Q3", "Q4\nalto"][: len(g)])
        ax.set_title(v, fontsize=10)
        ax.grid(axis="y", color="#E5E5E5", zorder=0)
        _estilo(ax)
    for ax in planos[len(vars_):]:
        ax.set_axis_off()
    for fila in range(filas):
        ejes[fila, 0].set_ylabel("AGEB candidatas (%)")
    if len(planos) > len(vars_):
        planos[-1].text(0.0, 0.6, "Línea punteada:\n10 % esperado por azar", fontsize=9,
                        transform=planos[-1].transAxes)  # fmt: skip
    fig.suptitle("¿Dónde caen las candidatas?", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    return fig


def main() -> None:
    from geonegocio_cdmx.config import load_config

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config()
    raiz = cfg["paths"]["processed"].parent.parent
    t = raiz / "reports" / "tablas"
    salida = raiz / "reports" / "figuras"
    salida.mkdir(parents=True, exist_ok=True)

    cv = pd.read_csv(t / "cv_modelos.csv")
    por = pd.read_csv(t / "cv_por_alcaldia.csv", dtype={"alcaldia": str})
    ranking = pd.read_csv(t / "brecha_agebs.csv", dtype={"ageb_key": str})
    cob = pd.read_csv(t / "cobertura_conformal.csv", dtype={"mun": str})
    imp = pd.read_csv(t / "importancia_permutacion_gb.csv")
    ef = pd.read_csv(t / "efectos_binomial_negativa.csv")
    figuras = {
        "fig_modelos": lambda: fig_modelos(cv, por),
        "fig_esperado_observado": lambda: fig_esperado_observado(ranking),
        "fig_cobertura": lambda: fig_cobertura(cob),
        "fig_importancia": lambda: fig_importancia(imp, ef),
    }
    if (t / "concentracion_alcaldias.csv").exists():  # salida de robustez_brecha
        con = pd.read_csv(t / "concentracion_alcaldias.csv")
        cuart = pd.read_csv(t / "candidatas_por_cuartil.csv")
        figuras["fig_concentracion"] = lambda: fig_concentracion(con)
        figuras["fig_cuartiles"] = lambda: fig_cuartiles(cuart)
    for nombre, hacer in figuras.items():
        fig = hacer()
        fig.savefig(salida / f"{nombre}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
        LOGGER.info("Figura %s", salida / f"{nombre}.png")


if __name__ == "__main__":
    main()