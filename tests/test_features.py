import geopandas as gpd
import pandas as pd
from shapely.geometry import box

from geonegocio_cdmx.features.build import FEATURES, cargar_base, cargar_universo


def _universo_etl(tmp_path):
    """Imita la salida de etl.universo: GeoParquet con agebkey, banderas y tvivparhab."""
    n = 6
    df = pd.DataFrame(
        {
            "agebkey": [f"0900{i + 2}0001{i:04d}" for i in range(n)],
            "n_salones": [0, 3, 5, 1, 2, 0],
            "pobtot": [0.0, 3000, 4000, 2500, 3500, 3000],
            "pobfem": [0, 1560, 2080, 1300, 1820, 1560],
            "p_18ymas": [0, 2300, 3100, 1900, 2700, 2300],
            "p_60ymas": [0, 450, 600, 380, 520, 450],
            "graproes": [None, 10.0, 11.0, 9.5, 10.5, None],  # la última AGEB queda incompleta
            "pea": [0, 1300, 1800, 1000, 1500, 1300],
            "pocupada": [0, 1250, 1750, 960, 1450, 1250],
            "vivpar_hab": [0, 900, 1200, 750, 1050, 900],
            "tvivparhab": [0, 1000, 1300, 800, 1100, 1000],
            "vph_autom": [0, 360, 480, 300, 420, 360],
            "vph_inter": [0, 540, 720, 450, 630, 540],
            "sin_poblacion": [True, False, False, False, False, False],
        }
    )
    g = gpd.GeoDataFrame(df, geometry=[box(i, 0, i + 1, 1) for i in range(n)], crs=4326)
    ruta = tmp_path / "universo.parquet"
    g.to_parquet(ruta)
    return ruta


def test_cargar_universo_quita_geometria_y_sin_poblacion(tmp_path):
    u = cargar_universo(_universo_etl(tmp_path))
    assert "geometry" not in u.columns and "ageb_key" in u.columns
    assert len(u) == 5 and (u["pobtot"] > 0).all()


def test_cargar_base_excluye_incompletas_y_usa_tvivparhab(tmp_path):
    df = cargar_base(_universo_etl(tmp_path))
    assert len(df) == 4  # sin población (1) e incompleta por graproes (1) fuera
    assert df[FEATURES].notna().all().all()
    fila = df.iloc[0]  # AGEB 1: 360 viviendas con auto de 1000 particulares habitadas
    assert abs(fila["pct_auto"] - 0.36) < 1e-9