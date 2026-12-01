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

## Descarga y preparación de los datos (DENUE)
Fuente: INEGI, DENUE, descarga masiva del sector SCIAN 81. Ediciones, sector, entidad y
límites de la CDMX se configuran en la sección `denue` de `config.yaml`.

1. **Descarga** (módulo `etl.download`, hoy en la rama `feature/gustavo-eda`): baja y
   descomprime los CSV nacionales en `data/raw/denue/<edicion>/` y registra URL, fecha y hash
   en `data/raw/denue/manifest.json`.
   ```bash
   uv run python -m geonegocio_cdmx.etl.download              # usa --dry-run para ver solo las URLs
   ```
2. **Transformación**: filtra a la CDMX, aplica las reglas DQ (sector, coordenadas dentro de
   la CDMX, `id` sin duplicados) y escribe `data/interim/denue_cdmx_<edicion>.parquet`.
   ```bash
   uv run python -m geonegocio_cdmx.etl.transformar_denue     # --ediciones 2026-11 para una sola
   ```
3. **Cifras control**: registros leídos, descartados por cada regla y finales, por edición, en
   `reports/cifras_control_denue.csv`.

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
