"""Compara giros (clases SCIAN) de toda la DENUE de CDMX para decidir el giro del proyecto.

Para cada clase y ventana (edición base -> edición siguiente) mide:
- tamaño: establecimientos y AGEBs con al menos uno, proporción de micro (0 a 5 personas);
- calidad de las "altas por CLEE": cuántas tienen una baja "gemela" (mismo nombre+CP o mismas
  coordenadas, es decir, reasignación de clave y no un negocio nuevo) y cuántas tienen
  ``fecha_alta`` posterior a la edición base (candidatas a apertura real).

Requiere los datos de CDMX completos (todos los sectores)::

    uv run python -m geonegocio_cdmx.etl.download --alcance cdmx --ediciones 2025-05 2026-05

Uso (desde la raíz del repo)::

    uv run python notebooks/gustavo/00_screening_giros.py
    uv run python notebooks/gustavo/00_screening_giros.py --ventanas 2025-05:2026-05 2022-05:2022-11

Cuidado: la edición 11/2024 cambió de SCIAN 2018 a SCIAN 2023; una ventana que la cruce puede
mezclar códigos de clase distintos.
"""

import argparse
from pathlib import Path

import pandas as pd

RAIZ = Path("data/raw/denue_cdmx")
COLS = {
    "clee", "nom_estab", "codigo_act", "nombre_act", "per_ocu", "cod_postal", "cve_ent",
    "cve_mun", "cve_loc", "ageb", "cve_ageb", "latitud", "longitud", "fecha_alta",
}  # fmt: skip
MICRO = "0 a 5 personas"


def _leer(archivo):
    for enc in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(
                archivo,
                encoding=enc,
                dtype=str,
                usecols=lambda c: c.strip().lower() in COLS,
            )
        except UnicodeDecodeError:
            continue
    raise SystemExit(f"No pude leer {archivo} ni en utf-8 ni en latin-1")


def cargar(ed):
    archivos = sorted((RAIZ / ed).glob("*.csv"))
    if not archivos:
        raise SystemExit(
            f"Falta {RAIZ / ed}. Corre: uv run python -m geonegocio_cdmx.etl.download "
            f"--alcance cdmx --ediciones {ed}"
        )
    df = _leer(archivos[0])
    df.columns = df.columns.str.strip().str.lower()
    faltan = {"clee", "codigo_act", "nom_estab"} - set(df.columns)
    if faltan:
        raise SystemExit(f"{ed}: faltan columnas {faltan}; columnas: {list(df.columns)}")
    if "cve_ent" in df.columns:
        df = df[df["cve_ent"] == "09"]
    df = df.copy()
    ageb = "cve_ageb" if "cve_ageb" in df.columns else "ageb"
    df["agebkey"] = df["cve_mun"] + df["cve_loc"] + df[ageb]
    df["k_nom"] = df["nom_estab"].str.lower().str.strip() + "|" + df["cod_postal"].fillna("")
    lat = pd.to_numeric(df["latitud"], errors="coerce").round(4).astype(str)
    lon = pd.to_numeric(df["longitud"], errors="coerce").round(4).astype(str)
    df["k_geo"] = lat + "|" + lon
    if "fecha_alta" not in df.columns:
        print(f"  aviso: {ed} no trae fecha_alta; 'altas_recientes' saldrá en 0")
        df["fecha_alta"] = ""
    return df


def analizar(ed0, ed1, min_stock, top, clases=()):
    A, B = cargar(ed0), cargar(ed1)
    altas = B[~B["clee"].isin(A["clee"])].copy()
    bajas = A[~A["clee"].isin(B["clee"])]
    altas["gemela"] = altas["k_nom"].isin(set(bajas["k_nom"])) | altas["k_geo"].isin(
        set(bajas["k_geo"])
    )
    base_ym = str(pd.Period(ed0, "M") - 1)  # mes anterior a la edición base
    altas["reciente"] = altas["fecha_alta"].fillna("") >= base_ym

    g = B.groupby("codigo_act").agg(
        giro=("nombre_act", "first"),
        stock=("clee", "size"),
        agebs=("agebkey", "nunique"),
        micro=("per_ocu", lambda s: (s == MICRO).mean()),
    )
    a = altas.groupby("codigo_act").agg(
        altas=("clee", "size"), pct_gemela=("gemela", "mean"), recientes=("reciente", "sum")
    )
    b = bajas.groupby("codigo_act").size().rename("bajas")
    full = g.join(a).join(b).fillna(0)
    full["recientes_x100"] = 100 * full["recientes"] / full["stock"]
    out = full[full["stock"] >= min_stock]

    pd.set_option("display.width", 250, "display.max_colwidth", 42)
    print(f"\n{'=' * 100}\nVENTANA {ed0} -> {ed1}  (reciente = fecha_alta >= {base_ym})")
    print(
        f"Toda la DENUE CDMX: stock {ed1}={len(B)} | altas por CLEE={len(altas)} "
        f"({altas['gemela'].mean():.0%} con baja gemela) | altas recientes="
        f"{int(altas['reciente'].sum())} | bajas={len(bajas)}"
    )
    if clases:
        print("\nClases de interés:")
        print(full.reindex(list(clases)).round(2).to_string())
    if top > 0:
        print(f"\nTop {top} clases por tamaño (stock >= {min_stock}):")
        print(out.sort_values("stock", ascending=False).head(top).round(2).to_string())
        print(f"\nTop {top} clases por altas recientes (flujo de aperturas medible):")
        print(out.sort_values("recientes", ascending=False).head(top).round(2).to_string())


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--ventanas", nargs="+", default=["2025-05:2026-05"], metavar="AAAA-MM:AAAA-MM")
    p.add_argument("--min-stock", type=int, default=300)
    p.add_argument("--top", type=int, default=25, help="0 = solo las clases de --clases")
    p.add_argument("--clases", nargs="+", default=[], metavar="CODIGO_SCIAN")
    args = p.parse_args()
    for v in args.ventanas:
        ed0, ed1 = v.split(":")
        analizar(ed0, ed1, args.min_stock, args.top, tuple(args.clases))


if __name__ == "__main__":
    main()