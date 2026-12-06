"""Pruebas offline del módulo de descarga (no tocan la red del INEGI)."""

import json
import zipfile

import pytest

from geonegocio_cdmx.etl import download as dl


def _fake_zip(path, csv_name="denue_inegi_81_1_.csv"):
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(f"conjunto_de_datos/{csv_name}", "id,nom_estab\n1,Salon X\n")
        zf.writestr("diccionario_de_datos/dic.csv", "a,b\n")  # no debe extraerse
        zf.writestr("metadatos/leeme.txt", "x")


def test_build_url_edicion_historica():
    assert dl.build_url("2026-05", 1) == (
        "https://www.inegi.org.mx/contenidos/masiva/denue/2026_05/denue_00_81_1_0526_csv.zip"
    )
    assert dl.build_url("2025-05", 2).endswith("2025_05/denue_00_81_2_0525_csv.zip")


def test_build_url_edicion_vigente_va_en_la_raiz():
    assert dl.build_url("2026-11", 1) == (
        "https://www.inegi.org.mx/contenidos/masiva/denue/denue_00_81_1_csv.zip"
    )


def test_extract_solo_csv_de_datos(tmp_path):
    z = tmp_path / "a.zip"
    _fake_zip(z)
    out = tmp_path / "out"
    out.mkdir()
    archivos = dl._extract_csv(z, out)
    assert [a["archivo"] for a in archivos] == ["denue_inegi_81_1_.csv"]
    assert sorted(p.name for p in out.iterdir()) == ["denue_inegi_81_1_.csv"]


def test_download_denue_es_idempotente_y_escribe_manifiesto(tmp_path, monkeypatch):
    llamadas = []

    def fake_download(url, dest):
        llamadas.append(url)
        _fake_zip(dest, csv_name=f"denue_{len(llamadas)}.csv")
        return "abc123"

    monkeypatch.setattr(dl, "_download", fake_download)
    dl.download_denue(tmp_path, ("2026-05",))
    assert len(llamadas) == 2  # partes 1 y 2
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert {e["parte"] for e in manifest} == {1, 2}
    assert all(e["edicion"] == "2026-05" and e["zip_sha256"] == "abc123" for e in manifest)
    assert not list((tmp_path / "2026-05").glob("*.zip"))  # zips eliminados

    dl.download_denue(tmp_path, ("2026-05",))  # segunda corrida: no baja nada
    assert len(llamadas) == 2


def test_zip_invalido_falla(tmp_path, monkeypatch):
    monkeypatch.setattr(dl.time, "sleep", lambda s: None)

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, n):
            return b""  # contenido vacío: no es zip

    monkeypatch.setattr(dl, "urlopen", lambda req, timeout: Resp())
    with pytest.raises(RuntimeError, match="No se pudo descargar"):
        dl._download("https://x/y.zip", tmp_path / "y.zip")


def test_build_url_cdmx():
    base = "https://www.inegi.org.mx/contenidos/masiva/denue"
    assert dl.build_url_cdmx("2026-05") == f"{base}/2026_05/denue_09_0526_csv.zip"
    assert dl.build_url_cdmx("2022-11") == f"{base}/2022_11/denue_09_1122_csv.zip"
    assert dl.build_url_cdmx("2026-11") == f"{base}/denue_09_csv.zip"  # edición vigente: raíz
    with pytest.raises(ValueError):
        dl.build_url_cdmx("2013-10")


def test_download_cdmx_es_un_archivo_por_edicion(tmp_path, monkeypatch):
    llamadas = []

    def fake_download(url, dest):
        llamadas.append(url)
        _fake_zip(dest)
        return "h"

    monkeypatch.setattr(dl, "_download", fake_download)
    manifest = dl.download_denue(tmp_path, ("2025-05", "2026-05"), alcance="cdmx")
    assert len(llamadas) == 2 and all("denue_09_" in u for u in llamadas)
    assert {e["parte"] for e in manifest} == {0}


def test_urls_censo_es_un_solo_archivo_de_cdmx():
    urls = dl.urls_edicion("2020", alcance="censo")
    assert len(urls) == 1
    assert urls[0][1].endswith("ageb_mza_urbana_09_cpv2020_csv.zip")


def test_download_censo_y_verify_detecta_cambios(tmp_path, monkeypatch):
    def fake_download(url, dest):
        _fake_zip(dest, csv_name="conjunto_de_datos_ageb_urbana_09_cpv2020.csv")
        return "abc123"

    monkeypatch.setattr(dl, "_download", fake_download)
    dl.download_denue(tmp_path, ("2020",), alcance="censo")
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest[0]["fuente"].startswith("INEGI, Censo")
    assert len(manifest[0]["archivos"][0]["sha256"]) == 64
    assert dl.verify_manifest(tmp_path)

    (tmp_path / "2020" / "conjunto_de_datos_ageb_urbana_09_cpv2020.csv").write_text("alterado")
    assert not dl.verify_manifest(tmp_path)