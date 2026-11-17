# geonegocio-cdmx

## Setup
`uv sync --frozen`. Los datos van en `data/` y no se versionan.

Activa las revisiones automáticas antes de cada commit (una sola vez): `uv run pre-commit install`.

## Configuración
Rutas, semilla y parámetros viven en `src/geonegocio_cdmx/config/config.yaml`. Desde el código:

```python
from geonegocio_cdmx.config import load_config

cfg = load_config()
cfg["paths"]["raw"]  # Path absoluto a data/raw
cfg["seed"]
```

## Estructura
- `src/geonegocio_cdmx/`: código del proyecto como paquete instalable; se importa como `geonegocio_cdmx.<módulo>` desde notebooks, scripts y tests (`config`, `etl`, `features`, `training`, `evaluation`, `inference`, `utils`).
- `notebooks/`: notebooks numerados (`01_eda.ipynb`, ...), cada uno emparejado con un `.py` vía jupytext para revisar diffs; sincroniza con `uv run jupytext --sync notebooks/<nombre>.py`.
- `tests/`: pruebas con `uv run pytest`.
- `reports/`: resultados que sí se versionan (bitácoras, tablas).
- `data/`: datos locales, fuera de git (sólo se versiona la estructura).
  - `raw/`: datos originales, sin modificar.
  - `interim/`: datos intermedios de limpieza o transformación.
  - `processed/`: datos finales listos para modelar.
- `artifacts/models/`: modelos entrenados (`.pkl`, `.joblib`), fuera de git.
