import pandas as pd

from geonegocio_cdmx.etl.censo import leer_censo_ageb


def test_leer_censo_ageb_filtra_fila_resumen_y_arma_clave(tmp_path):
    csv = tmp_path / "censo.csv"
    pd.DataFrame(
        {
            "ENTIDAD": ["09", "09", "09"],
            "MUN": ["007", "007", "007"],
            "LOC": ["0001", "0001", "0001"],
            "AGEB": ["0123", "0123", "0456"],
            "MZA": ["000", "001", "000"],
            "NOM_LOC": ["Total AGEB urbana", "Manzana", "Total AGEB urbana"],
            "POBTOT": ["1500", "100", "*"],
        }
    ).to_csv(csv, index=False)

    out = leer_censo_ageb(csv, columnas=["pobtot", "no_existe"])

    assert out["ageb_key"].tolist() == ["0900700010123", "0900700010456"]
    assert out["ageb_key"].str.len().eq(13).all()
    assert out.loc[0, "pobtot"] == 1500
    assert pd.isna(out.loc[1, "pobtot"])
