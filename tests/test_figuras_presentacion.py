"""Pruebas de las figuras de la presentación con tablas sintéticas (sin datos reales)."""

import pandas as pd
import pytest

from geonegocio_cdmx.utils import figuras_presentacion as fp


def _cfg(tmp_path):
    tablas = tmp_path / "reports" / "tablas" / "eda"
    tablas.mkdir(parents=True)
    pd.DataFrame(
        {
            "indicador": [
                "Ceros observados en la muestra",
                "Ceros esperados: Poisson con población",
                "Ceros esperados: binomial negativa con población",
                "Ceros esperados: binomial negativa con población, área y perfil",
            ],
            "valor": [231, 39, 138, 142],
        }
    ).to_csv(tablas / "04_ceros_y_dispersion.csv", index=False)
    pd.DataFrame(
        {
            "habitantes_en_la_ageb": ["0", "1 a 99", "100 a 999", "1,000 a 4,999"],
            "salones_por_10mil_hab": [None, 245.8, 41.3, 27.6],
        }
    ).to_csv(tablas / "04_poblacion_por_tamano.csv", index=False)
    return {"paths": {"reports": tmp_path / "reports"}}


def test_figuras_desde_tablas_se_escriben_y_pesan_menos_del_limite(tmp_path):
    cfg = _cfg(tmp_path)
    fp.aplicar_estilo()

    rutas = [fp.figura_ceros(cfg, tmp_path), fp.figura_tasa_tamano(cfg, tmp_path)]

    for ruta in rutas:
        assert ruta.exists() and ruta.stat().st_size / 1024 < fp.LIMITE_KB


def test_guardar_falla_si_la_figura_pasa_el_limite(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    monkeypatch.setattr(fp, "LIMITE_KB", 0)

    with pytest.raises(ValueError, match="límite"):
        fp.figura_ceros(cfg, tmp_path)


def test_tabla_faltante_dice_que_la_genera(tmp_path):
    cfg = {"paths": {"reports": tmp_path / "reports"}}

    with pytest.raises(FileNotFoundError, match="EDA o el ETL"):
        fp.figura_ceros(cfg, tmp_path)


def test_clasificar_tasa_por_cada_10_mil_habitantes():
    universo = pd.DataFrame(
        {"n_salones": [0, 1, 3, 5, 10, 2], "pobtot": [1000, 1000, 1500, 2000, 1000, 50]}
    )

    clases = fp.clasificar_tasa(universo)

    assert clases.tolist() == ["0", "Hasta 15", "15 a 25", "15 a 25", "Más de 40", "Sin dato"]


def test_contar_por_h3_agrupa_puntos_de_la_misma_celda():
    latitud = pd.Series([19.4326, 19.4326, 19.30])
    longitud = pd.Series([-99.1332, -99.1332, -99.00])

    conteo = fp.contar_por_h3(latitud, longitud, resolucion=8)

    assert sorted(conteo.tolist()) == [1, 2]


def test_clasificar_brecha_distingue_robustas_candidatas_y_fuera_del_modelo():
    agebkey = pd.Series(["0900200010010", "0900200010025", "0900200010030", "0900200010045"])
    ranking = pd.DataFrame(
        {
            "ageb_key": ["0900200010010", "0900200010025", "0900200010030"],
            "candidata": [True, True, False],
            "robusta": [True, False, False],
        }
    )

    clases = fp.clasificar_brecha(agebkey, ranking)

    assert clases.tolist() == [
        "Robustas",
        "Solo con el boosting",
        "Resto de las AGEB",
        "Fuera del modelo",
    ]


def test_figura_importancia_desde_la_tabla_del_modelo(tmp_path):
    cfg = _cfg(tmp_path)
    pd.DataFrame(
        {
            "variable": ["log_pob", "pct_60ymas", "graproes"],
            "aumento_deviance": [5.8, 1.3, 0.1],
            "desv_est": [3.0, 0.9, 0.2],
        }
    ).to_csv(tmp_path / "reports" / "tablas" / "importancia_permutacion_gb.csv", index=False)
    fp.aplicar_estilo()

    ruta = fp.figura_importancia(cfg, tmp_path)

    assert ruta.exists() and ruta.stat().st_size / 1024 < fp.LIMITE_KB


def test_figura_cobertura_desde_la_tabla_conformal(tmp_path):
    cfg = _cfg(tmp_path)
    pd.DataFrame(
        {
            "mun": ["004", "010", "012", "TOTAL"],
            "cobertura": [0.71, 0.726, 0.805, 0.797],
            "n": [31, 197, 205, 433],
            "alcaldia": ["Cuajimalpa", "Álvaro Obregón", "Tlalpan", "TOTAL"],
        }
    ).to_csv(tmp_path / "reports" / "tablas" / "cobertura_conformal.csv", index=False)
    fp.aplicar_estilo()

    ruta = fp.figura_cobertura(cfg, tmp_path)

    assert ruta.exists() and ruta.stat().st_size / 1024 < fp.LIMITE_KB


def test_figura_cobertura_falla_sin_fila_total(tmp_path):
    cfg = _cfg(tmp_path)
    pd.DataFrame(
        {"mun": ["004"], "cobertura": [0.71], "n": [31], "alcaldia": ["Cuajimalpa"]}
    ).to_csv(tmp_path / "reports" / "tablas" / "cobertura_conformal.csv", index=False)

    with pytest.raises(ValueError, match="TOTAL"):
        fp.figura_cobertura(cfg, tmp_path)


def test_clasificar_zonas_distingue_confianza_aisladas_y_fuera_del_modelo():
    agebkey = pd.Series(["A", "B", "C", "D", "E"])
    ranking = pd.DataFrame(
        {"ageb_key": ["A", "B", "C", "D"], "candidata": [True, True, True, False]}
    )
    membresia = pd.DataFrame({"ageb_key": ["A", "B"], "zona": ["Z01", "Z01"], "c95": [True, False]})

    clases = fp.clasificar_zonas(agebkey, ranking, membresia)

    assert clases.tolist() == [
        "En zona, también al 95 %",
        "En zona (al 80 o 90 %)",
        "Candidata aislada",
        "Resto de las AGEB",
        "Fuera del modelo",
    ]


def test_zonas_a_etiquetar_suma_las_completas_al_95_sin_repetir():
    zonas = pd.DataFrame(
        {
            "zona": [f"Z{i:02d}" for i in range(1, 10)],
            "agebs": [8, 7, 7, 6, 5, 6, 5, 4, 3],
            "c95": [8, 1, 0, 1, 1, 0, 1, 4, 3],
        }
    )

    assert fp.zonas_a_etiquetar(zonas) == ["Z01", "Z02", "Z03", "Z04", "Z05", "Z08", "Z09"]


HTML_MAPA = """<head><link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
</head><body><script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script><script>
const map = L.map('map').setView([19.38, -99.14], 10.5);
L.tileLayer('https://{s}.basemaps.cartocdn.com/light_nolabels/{z}/{x}/{y}{r}.png',
  { attribution: 'CARTO', maxZoom: 18 }).addTo(map);
const lab = L.tileLayer('https://{s}.basemaps.cartocdn.com/light_only_labels/{z}/{x}/{y}{r}.png',
  { pane: 'shadowPane' }).addTo(map);
const capa = L.geoJSON(DATA).addTo(map);
function leyenda() {}
</script></body>"""


def test_usar_leaflet_local_cambia_el_cdn_y_el_mapa_base():
    local = fp.usar_leaflet_local(HTML_MAPA)

    assert "unpkg.com" not in local and "cartocdn" not in local
    assert 'href="leaflet/leaflet.css"' in local and 'src="leaflet/leaflet.js"' in local
    assert local.count("L.tileLayer(") == 2 and "World_Light_Gray_Base" in local
    assert "L.geoJSON(DATA).addTo(map);" in local
    assert local.index("map.fitBounds(capa.getBounds()") < local.index("function leyenda()")
    assert fp.ESTILO_PROYECCION + "</head>" in local
    assert local.endswith("\n") and all(linea == linea.rstrip() for linea in local.splitlines())


def test_usar_leaflet_local_falla_si_la_plantilla_cambio():
    with pytest.raises(ValueError, match="mapa_plantilla"):
        fp.usar_leaflet_local("<head></head><body>sin leaflet</body>")
