"""Zonas prioritarias de verificación: grupos de AGEB candidatas contiguas.

Una *zona* es un conjunto de dos o más AGEB candidatas conectadas entre sí (vecindad de reina).
Se ordenan por la brecha total (salones esperados menos observados, sumados sobre la zona). Para
saber si las zonas son más grandes de lo que daría el azar, se compara contra permutaciones de
las etiquetas de candidata *dentro de cada alcaldía* (misma hipótesis nula que en ``espacial``).

Una zona es una lista de lugares donde conviene verificar primero, no un diagnóstico de déficit:
la agrupación también la produciría un factor omitido con variación territorial suave.

Uso (después de ``evaluation.brecha``)::

    uv run python -m geonegocio_cdmx.evaluation.zonas             # candidatas al 80 %
    uv run python -m geonegocio_cdmx.evaluation.zonas --nivel 0.9  # sensibilidad al 90 %
"""

from __future__ import annotations

import logging

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components

LOGGER = logging.getLogger(__name__)
MINIMO = 2  # AGEB mínimas para llamar zona a un grupo
PERMUTACIONES = 999


def _componentes(marcadas: np.ndarray, adyacencia: sparse.csr_matrix) -> np.ndarray:
    """Etiqueta de componente conexo para cada AGEB marcada (-1 para las no marcadas)."""
    etiquetas = np.full(len(marcadas), -1)
    idx = np.flatnonzero(marcadas)
    if len(idx):
        _, lab = connected_components(adyacencia[idx][:, idx], directed=False)
        etiquetas[idx] = lab
    return etiquetas


def asignar_zonas(
    df: pd.DataFrame, adyacencia: sparse.csr_matrix, minimo: int = MINIMO
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Devuelve (tabla de zonas ordenada por brecha total, AGEB con su zona).

    ``df`` trae ageb_key, alcaldia, n_salones, esperado, brecha, candidata, robusta y pobtot,
    en el mismo orden que ``adyacencia``; si trae ``c90`` y ``c95`` (candidata también con
    intervalos al 90 y 95 %), la tabla cuenta cuántas AGEB de cada zona lo son.
    """
    d = df.reset_index(drop=True).copy()
    d["componente"] = _componentes(d["candidata"].to_numpy(dtype=bool), adyacencia)
    tamano = d[d["componente"] >= 0].groupby("componente")["ageb_key"].size()
    validas = tamano[tamano >= minimo].index
    z = d[d["componente"].isin(validas)]
    extra = {c: (c, "sum") for c in ("c90", "c95") if c in z.columns}  # confianza adicional
    tabla = (
        z.groupby("componente")
        .agg(
            alcaldia=("alcaldia", lambda s: " / ".join(sorted(set(s)))),
            agebs=("ageb_key", "size"),
            robustas=("robusta", "sum"),
            **extra,
            observados=("n_salones", "sum"),
            esperados=("esperado", "sum"),
            brecha_total=("brecha", "sum"),
            poblacion=("pobtot", "sum"),
        )
        .sort_values("brecha_total", ascending=False)
        .reset_index(drop=True)
    )
    tabla["brecha_por_ageb"] = (tabla["brecha_total"] / tabla["agebs"]).round(1)
    tabla.insert(0, "zona", [f"Z{i + 1:02d}" for i in range(len(tabla))])
    tabla[["esperados", "brecha_total"]] = tabla[["esperados", "brecha_total"]].round(1)
    orden = {c: f"Z{i + 1:02d}" for i, c in enumerate(
        z.groupby("componente")["brecha"].sum().sort_values(ascending=False).index)}  # fmt: skip
    d["zona"] = d["componente"].map(orden)
    cols = ["ageb_key", "zona", *[c for c in ("c90", "c95") if c in d.columns]]
    return tabla, d[cols].dropna(subset=["zona"])


def contra_azar(
    df: pd.DataFrame,
    adyacencia: sparse.csr_matrix,
    n_perm: int = PERMUTACIONES,
    seed: int = 42,
    minimo: int = MINIMO,
) -> pd.DataFrame:
    """Zonas, AGEB en zonas y zona más grande, frente al azar dentro de cada alcaldía."""
    rng = np.random.default_rng(seed)
    grupos = [np.flatnonzero(df["mun"].to_numpy() == g) for g in df["mun"].unique()]
    x = df["candidata"].to_numpy(dtype=bool)

    def resumen(marcadas):
        lab = _componentes(marcadas, adyacencia)
        tam = np.bincount(lab[lab >= 0]) if (lab >= 0).any() else np.array([0])
        grandes = tam[tam >= minimo]
        return [len(grandes), int(grandes.sum()), int(tam.max())]

    obs = np.array(resumen(x), dtype=float)
    nulo = []
    for _ in range(n_perm):
        perm = np.arange(len(x))
        for idx in grupos:
            perm[idx] = rng.permutation(idx)
        nulo.append(resumen(x[perm]))
    nulo = np.array(nulo, dtype=float)
    nombres = ["zonas", "agebs_en_zonas", "zona_mas_grande"]
    return pd.DataFrame(
        {
            "estadistico": nombres,
            "observado": obs,
            "esperado_azar": nulo.mean(axis=0).round(1),
            "p95_azar": np.quantile(nulo, 0.95, axis=0),
            "p_valor": [(1 + np.sum(nulo[:, i] >= obs[i])) / (1 + n_perm) for i in range(3)],
        }
    )


def figura_zonas(
    poligonos: gpd.GeoDataFrame, membresia: pd.DataFrame, tabla: pd.DataFrame, top: int = 10
):
    """Mapa estático: las AGEB de zonas se colorean por confianza (candidata al 80 %, al 90 % o
    al 95 %), las candidatas aisladas van en beige y las ``top`` zonas de mayor brecha se
    delinean y numeran."""
    import matplotlib.patheffects as pe
    from matplotlib.patches import Patch

    g = poligonos.to_crs(32614).copy()
    m = membresia.set_index("ageb_key")
    g["zona"] = g.index.map(m["zona"])
    for col in ("c90", "c95"):
        g[col] = g.index.map(m[col]).fillna(False).astype(bool) if col in m.columns else False
    mejores = list(tabla["zona"].head(top))
    fig, ax = plt.subplots(figsize=(8.4, 8.4))
    g.plot(ax=ax, color="#EEEEEE", edgecolor="white", linewidth=0.2)
    en_zona = g["zona"].notna()
    niveles = [
        (en_zona & ~g["c90"] & ~g["c95"], "#F4A582"),
        (en_zona & g["c90"] & ~g["c95"], "#D6604D"),
        (en_zona & g["c95"], "#67001F"),
    ]
    for mascara, color in niveles:
        if mascara.any():
            g[mascara].plot(ax=ax, color=color, edgecolor="white", linewidth=0.3)
    g["mun"] = g.index.str[2:5]
    g.dissolve("mun").boundary.plot(ax=ax, color="#9A9A9A", linewidth=0.5)
    halo = [pe.withStroke(linewidth=3, foreground="white")]
    sel = g[g["zona"].isin(mejores)]
    sel.dissolve("zona").boundary.plot(ax=ax, color="#222222", linewidth=0.9)
    for zona in mejores:
        sub = g[g["zona"] == zona]
        if sub.empty:
            continue
        c = sub.loc[sub.area.idxmax(), "geometry"].representative_point()
        ax.annotate(zona, (c.x, c.y), xytext=(16, 16), textcoords="offset points", fontsize=8,
                    ha="center", va="center", weight="bold", path_effects=halo,
                    arrowprops={"arrowstyle": "-", "lw": 0.6, "color": "#222222"})  # fmt: skip
    leyenda = [
        Patch(color="#F4A582", label="Candidata al 80 % (en zona)"),
        Patch(color="#D6604D", label="También al 90 %"),
        Patch(color="#67001F", label="También al 95 %"),
        Patch(facecolor="#EEEEEE", edgecolor="#9A9A9A", label="Resto (incluye candidatas aisladas)"),
    ]
    ax.legend(handles=leyenda, loc="lower left", fontsize=8, frameon=False,
              title="Confianza de la candidata", title_fontsize=8)  # fmt: skip
    ax.set_axis_off()
    ax.set_title(f"Zonas de verificación prioritaria (numeradas: top {len(mejores)} por brecha)",
                 loc="left", fontsize=11)  # fmt: skip
    nota = "Blanco: fuera del universo urbano del modelo."
    ax.text(0.01, 0.0, nota, transform=ax.transAxes, fontsize=7, color="#555555")
    fig.tight_layout()
    return fig


def main() -> None:
    import argparse

    from geonegocio_cdmx.config import load_config
    from geonegocio_cdmx.evaluation.espacial import preparar, sufijo

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--nivel", type=float, default=0.8, help="nivel del intervalo (0.8, 0.9, 0.95)")
    nivel = ap.parse_args().nivel
    suf = sufijo(nivel)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config()
    raiz = cfg["paths"]["processed"].parent.parent
    df, pol, a = preparar(cfg, alpha=1 - nivel)
    LOGGER.info("Nivel %.0f%%: %d candidatas", 100 * nivel, int(df["candidata"].sum()))

    tabla, membresia = asignar_zonas(df, a)
    azar = contra_azar(df, a, seed=cfg["seed"])
    tablas = raiz / "reports" / "tablas"
    tablas.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(tablas / f"zonas_prioritarias{suf}.csv", index=False)
    membresia.to_csv(tablas / f"zonas_agebs{suf}.csv", index=False)
    azar.to_csv(tablas / f"zonas_vs_azar{suf}.csv", index=False)

    figuras = raiz / "reports" / "figuras"
    figuras.mkdir(parents=True, exist_ok=True)
    fig = figura_zonas(pol, membresia, tabla)
    fig.savefig(figuras / f"fig_zonas{suf}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("\n%s", tabla.head(15).to_string(index=False))
    LOGGER.info("\n%s", azar.round(3).to_string(index=False))


if __name__ == "__main__":
    main()