"""Pruebas del ETL del marco geoestadístico (AGEB urbanas) con capas sintéticas, sin red."""

import json
import zipfile

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Polygon, box

from geonegocio_cdmx.etl import ageb

# Proyección cónica conforme de Lambert del INEGI (ITRF2008), en metros.
CRS_INEGI = "EPSG:6372"
X0, Y0 = 2_800_000, 820_000  # un punto dentro de la CDMX en EPSG:6372


def _cuadro(i: int, lado: float = 1_000) -> Polygon:
    """Cuadro de ``lado`` metros, desplazado ``i`` lados hacia el este."""
    return box(X0 + i * lado, Y0, X0 + (i + 1) * lado, Y0 + lado)


def _capa(claves: list[str], geometrias: list | None = None) -> gpd.GeoDataFrame:
    geometrias = geometrias or [_cuadro(i) for i in range(len(claves))]
    return gpd.GeoDataFrame(
        {
            "CVEGEO": claves,
            "CVE_ENT": [c[:2] for c in claves],
            "CVE_MUN": [c[2:5] for c in claves],
            "CVE_LOC": [c[5:9] for c in claves],
            "CVE_AGEB": [c[9:] for c in claves],
        },
        geometry=geometrias,
        crs=CRS_INEGI,
    )


def _shp(carpeta, capa: gpd.GeoDataFrame, nombre: str = "09a"):
    carpeta.mkdir(parents=True, exist_ok=True)
    capa.to_file(carpeta / f"{nombre}.shp")
    return carpeta / f"{nombre}.shp"


CLAVES = ["0900700010123", "0900700010456"]


def test_leer_marco_renombra_reproyecta_y_calcula_area(tmp_path):
    gdf = ageb.leer_marco(_shp(tmp_path, _capa(CLAVES)))

    assert list(gdf.columns) == ["agebkey", "area_km2", "geometry"]
    assert gdf["agebkey"].tolist() == CLAVES
    assert gdf.crs.to_epsg() == 4326
    assert gdf["area_km2"].tolist() == pytest.approx([1.0, 1.0], rel=0.01)


_MOÑO = Polygon([(X0, Y0), (X0 + 10, Y0 + 10), (X0 + 10, Y0), (X0, Y0 + 10)])  # se cruza


@pytest.mark.parametrize(
    ("capa", "regla"),
    [
        (_capa(CLAVES[:1] * 2), "agebkey duplicadas"),
        (_capa(["090070001012"]), "agebkey incompletas"),
        (_capa(["1500700010123"]), "otra entidad"),
        (_capa(CLAVES[:1], [_MOÑO]), "geometrías inválidas"),
    ],
)
def test_validar_falla_con_reglas_estructurales(tmp_path, capa, regla):
    gdf = ageb.leer_marco(_shp(tmp_path, capa))

    with pytest.raises(ValueError, match=regla):
        ageb.validar(gdf, clave_entidad="09")


def test_validar_falla_sin_agebs_o_sin_crs():
    vacia = gpd.GeoDataFrame({"agebkey": []}, geometry=[], crs="EPSG:4326")
    sin_crs = gpd.GeoDataFrame({"agebkey": CLAVES[:1]}, geometry=[_cuadro(0)])

    with pytest.raises(ValueError, match="sin AGEBs"):
        ageb.validar(vacia, clave_entidad="09")
    with pytest.raises(ValueError, match="CRS"):
        ageb.validar(sin_crs, clave_entidad="09")


def _denue(gdf_marco: gpd.GeoDataFrame) -> pd.DataFrame:
    """Cinco establecimientos: dentro de su AGEB, en otra AGEB, fuera, sin coordenadas, rural."""
    c0 = gdf_marco.geometry.iloc[0].centroid
    c1 = gdf_marco.geometry.iloc[1].centroid
    return pd.DataFrame(
        {
            "agebkey": [CLAVES[0], CLAVES[0], CLAVES[1], CLAVES[1], "0900701350157"],
            "codigo_act": ["812110", "812110", "461110", "812110", "812110"],
            "latitud": [c0.y, c1.y, 19.0, None, c0.y],
            "longitud": [c0.x, c1.x, -99.5, None, c0.x],
        }
    )


def test_cruzar_mide_pareja_entre_fuentes_y_punto_en_poligono(tmp_path):
    gdf = ageb.leer_marco(_shp(tmp_path, _capa(CLAVES)))
    censo = pd.DataFrame({"agebkey": [CLAVES[0], "0900700019999"], "pobtot": [1500, 300]})

    assert ageb.cruzar(gdf, censo, _denue(gdf)) == {
        "agebs_marco": 2,
        "agebs_censo": 2,
        "agebs_censo_sin_poligono": 1,
        "pobtot_sin_poligono": 300,
        "agebs_marco_sin_censo": 1,
        "establecimientos": 5,
        "establecimientos_sin_poligono": 1,
        "salones_sin_poligono": 1,
        "establecimientos_con_coordenadas": 3,
        "punto_en_su_ageb": 1,
        "punto_en_otra_ageb": 1,
        "punto_fuera_de_agebs_urbanas": 1,
        "punto_en_su_ageb_pct": 33.33,
    }


def _entidad() -> gpd.GeoDataFrame:
    """Polígono estatal sintético que contiene a las AGEBs de prueba."""
    return gpd.GeoDataFrame(
        {"CVEGEO": ["09"], "CVE_ENT": ["09"], "NOMGEO": ["Ciudad de México"]},
        geometry=[box(X0 - 5_000, Y0 - 5_000, X0 + 7_000, Y0 + 6_000)],
        crs=CRS_INEGI,
    )


def _zip_marco(ruta, carpeta_shp):
    with zipfile.ZipFile(ruta, "w") as zf:
        for archivo in carpeta_shp.iterdir():
            zf.write(archivo, f"conjunto_de_datos/{archivo.name}")
        zf.writestr("conjunto_de_datos/09m.shp", "manzanas: no debe extraerse")
        zf.writestr("catalogos/municipios.csv", "a\n")


def test_descargar_marco_extrae_solo_las_capas_pedidas_y_es_idempotente(tmp_path, monkeypatch):
    shp = _shp(tmp_path / "origen", _capa(CLAVES))
    _shp(tmp_path / "origen", _entidad(), nombre="09ent")
    llamadas = []

    def fake_download(url, dest):
        llamadas.append(url)
        _zip_marco(dest, shp.parent)
        return "abc123"

    monkeypatch.setattr(ageb, "_download", fake_download)
    destino = tmp_path / "raw" / "marco"

    url = "https://x/09_ciudaddemexico.zip"
    ageb.descargar_marco(destino, url, version="2020", capas=["09a", "09ent"])
    ageb.descargar_marco(destino, url, version="2020", capas=["09a", "09ent"])

    assert len(llamadas) == 1
    extraidos = sorted(p.name for p in (destino / "2020").iterdir())
    assert extraidos == sorted(p.name for p in shp.parent.iterdir())
    manifest = json.loads((destino / "manifest.json").read_text())
    assert manifest[0]["edicion"] == "2020" and manifest[0]["zip_sha256"] == "abc123"


def test_procesar_marco_escribe_geoparquet_y_cifras(tmp_path):
    cfg = {
        "paths": {n: tmp_path / n for n in ("raw", "interim", "processed", "reports")},
        "denue": {"edicion_referencia": "2026-05", "clave_entidad_cdmx": "09"},
        "censo": {"anio": "2020"},
        "marco": {"version": "2020", "capa": "09a", "capa_entidad": "09ent"},
    }
    _shp(tmp_path / "raw" / "marco" / "2020", _capa(CLAVES))
    _shp(tmp_path / "raw" / "marco" / "2020", _entidad(), nombre="09ent")
    gdf = ageb.leer_marco(tmp_path / "raw" / "marco" / "2020" / "09a.shp")
    cfg["paths"]["interim"].mkdir()
    cfg["paths"]["processed"].mkdir()
    _denue(gdf).to_parquet(cfg["paths"]["interim"] / "denue_cdmx_completo_2026-05.parquet")
    pd.DataFrame({"agebkey": CLAVES, "pobtot": [1, 2]}).to_parquet(
        cfg["paths"]["processed"] / "censo_ageb_2020.parquet"
    )

    cifras = ageb.procesar_marco(cfg)

    salida = gpd.read_parquet(cfg["paths"]["processed"] / "marco_ageb_2020.parquet")
    assert salida.crs.to_epsg() == 4326 and len(salida) == 2
    tabla = pd.read_csv(tmp_path / "reports" / "tablas" / "cifras_control_marco_ageb.csv")
    assert tabla.loc[0, "agebs_marco"] == 2 and tabla.loc[0, "punto_en_su_ageb"] == 1
    assert cifras["area_km2"] == pytest.approx(2.0, rel=0.01)
    limite = gpd.read_parquet(cfg["paths"]["processed"] / "marco_entidad_2020.parquet")
    assert limite.crs.to_epsg() == 4326 and len(limite) == 1
    assert list(limite.columns) == ["cve_ent", "geometry"]


def test_procesar_marco_falla_si_no_esta_la_capa(tmp_path):
    cfg = {
        "paths": {n: tmp_path / n for n in ("raw", "interim", "processed", "reports")},
        "marco": {"version": "2020", "capa": "09a", "capa_entidad": "09ent"},
    }

    with pytest.raises(FileNotFoundError, match="09a"):
        ageb.procesar_marco(cfg)


def test_leer_limite_estatal_reproyecta_y_valida():
    limite = ageb.leer_limite_estatal(_entidad())

    assert limite.crs.to_epsg() == 4326 and limite["cve_ent"].tolist() == ["09"]
    with pytest.raises(ValueError, match="un solo polígono"):
        ageb.leer_limite_estatal(pd.concat([_entidad(), _entidad()]))
