import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def universo_sintetico():
    """Fábrica de universos sintéticos de AGEBs (mismo esquema que el parquet del modelo)."""

    def fabrica(n=600, seed=0):
        rng = np.random.default_rng(seed)
        mun = rng.integers(2, 18, n)
        pob = rng.integers(500, 12000, n)
        grap = rng.normal(10, 2, n)
        mu = pob / 400 * np.exp(0.15 * (grap - 10))
        y = rng.negative_binomial(5, 5 / (5 + mu))
        return pd.DataFrame(
            {
                "ageb_key": [f"09{m:03d}0001{i:04d}" for i, m in enumerate(mun)],
                "n_salones": y, "pobtot": pob.astype(float), "pobfem": pob * 0.52,
                "p_18ymas": pob * 0.78, "p_60ymas": pob * 0.15, "graproes": grap,
                "pea": pob * 0.45, "pocupada": pob * 0.43, "vivpar_hab": pob / 3.2,
                "vph_autom": pob / 3.2 * 0.4, "vph_inter": pob / 3.2 * 0.6,
            }
        )  # fmt: skip

    return fabrica
