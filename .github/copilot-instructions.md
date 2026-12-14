<!-- Espejo de CLAUDE.md: cualquier cambio se hace en ambos archivos. -->
# GitHub Copilot Instructions — geonegocio-cdmx


## Objetivo del repositorio

Producto de datos geoespacial para identificar oportunidades de negocio en la Ciudad de
México con Machine Learning. Usa como fuente principal el DENUE (Directorio Estadístico
Nacional de Unidades Económicas, INEGI): se descargan las ediciones históricas, se filtran
a la CDMX (`cve_ent == "09"`) y a las clases SCIAN de interés, se construyen variables
espaciales (densidad de competidores, oferta complementaria, cobertura por zona) y se
entrenan modelos que señalan las zonas con demanda potencial y poca oferta. El primer caso
de estudio es el sector SCIAN 81 (Otros servicios: salones de belleza, peluquerías, etc.).

El flujo completo vive en el paquete `src/geonegocio_cdmx/`:

| Módulo | Responsabilidad |
|---|---|
| `config` | Carga de `config.yaml` (rutas, semilla, parámetros) |
| `etl` | Descarga del DENUE, filtrado a CDMX/SCIAN, limpieza y reglas DQ |
| `features` | Variables espaciales y agregaciones por zona (AGEB, colonia, hexágono) |
| `training` | Entrenamiento de modelos y búsqueda de hiperparámetros |
| `evaluation` | Métricas, validación espacial y comparación de modelos |
| `inference` | Scoring de zonas y generación de mapas de oportunidad |
| `utils` | Utilidades compartidas (logging, I/O, geometría) |

## Reglas obligatorias

1. Todo debe ser en español: respuestas, comentarios, docstrings, nombres de documentos,
   commits, contenido de `reports/`, y también los identificadores del código (módulos,
   clases, funciones, variables) en `src/` y `tests/` — ej. `descargar_denue`,
   `filtrar_cdmx`, `calcular_densidad_competidores`. Se exceptúan palabras reservadas de
   Python (`self`, `__init__`, `__main__`), abreviaturas técnicas universales (`df`,
   `gdf`, `ax`, `crs`, `url`, `cfg`, `X`, `y`) y términos propios del DENUE/INEGI que no
   tienen traducción estándar (nombres de columnas como `cve_ent`, `codigo_act`,
   `nom_estab`, `latitud`, `longitud`).
2. Todo desarrollo sigue las etapas de CRISP-DM y cada etapa tiene su lugar en el repo:
   - Comprensión del negocio → `README.md` y `docs/`
   - Comprensión de los datos → `notebooks/01_eda`
   - Preparación de los datos → `src/geonegocio_cdmx/etl/`, `src/geonegocio_cdmx/features/`
   - Modelado → `src/geonegocio_cdmx/training/`
   - Evaluación → `src/geonegocio_cdmx/evaluation/`
   - Despliegue → `src/geonegocio_cdmx/inference/` (scoring y mapas de oportunidad)

   Los notebooks van numerados en orden de etapa (`01_eda`, `02_...`) y emparejados con
   un `.py` vía jupytext (`uv run jupytext --sync notebooks/<nombre>.py`).
3. Todo entregable debe tener evidencia verificable en GitHub.
4. No se aceptan puntos sin evidencia en README, docs, commits, logs, tests o `reports/`.
5. No exponer secretos, tokens ni credenciales: cualquier token (ej. `TOKEN_API_DENUE`, si
   se usa la API del INEGI) va siempre en `.env`, nunca hardcodeado ni commiteado.
6. Todo código debe incluir logging, manejo de errores, docstrings y pruebas cuando aplique.
7. Toda transformación de datos debe tener reglas DQ y cifras control (ej. registros
   leídos vs. filtrados a CDMX, coordenadas nulas o fuera del polígono de la CDMX
   descartadas, duplicados por `id`/CLEE detectados, hash de cada archivo descargado).
8. Los datos (`data/`) y los modelos (`artifacts/models/`) no se versionan; lo que sí se
   versiona como resultado (bitácoras, tablas de cifras control, métricas, mapas) va en
   `reports/` y su estado se refleja en el README.
9. Las rutas, la semilla y los parámetros se leen de `config.yaml` vía `load_config()`;
   nunca se escriben rutas absolutas ni se fija una semilla distinta en el código.
10. Flujo de ramas: `main` ← `develop` ← `feature/<persona>-<tema>` (ej.
    `feature/antonio-etl`). Nada se integra a `develop` sin pasar `pytest` y `ruff`.

## Definition of Done

Una entrega está completa solo si tiene:

- Código versionado en una rama `feature/*` integrada a `develop`.
- Tests o validación equivalente (`uv run pytest`, `uv run ruff check`).
- Reglas Data Quality y cifras control.
- Documentación funcional y técnica (README, `docs/`).
- Evidencia en GitHub / `reports/`.
- Pipeline o ejecución reproducible (`uv sync --frozen` + módulo o notebook).

---

Todos los productos de datos deben seguir estos principios:

### 1. Legibilidad sobre complejidad
- Preferir implementaciones explícitas y mantenibles
- Evitar abstracciones innecesarias
- Evitar over-engineering y comportamiento mágico
- El código debe ser comprensible en minutos, no horas

### 2. Mentalidad production-first
- Incluir logging y error handling
- Ser testeable y observable
- Evitar hardcoding de paths y credenciales

### 3. Reproducibilidad
El workflow debe ser reproducible con `uv` (`uv sync --frozen` + `.python-version` +
`uv.lock`) tanto en desarrollo local como en cualquier máquina que clone el repo — sin
pasos manuales ni dependencias de entorno no declaradas en `pyproject.toml`. Los procesos
aleatorios (splits, modelos, muestreos) usan la `seed` de `config.yaml`. Las descargas
registran URL, fecha y hash para poder rastrear qué edición del DENUE se usó.

### 4. Modularidad
- Separar lógica reutilizable (`src/geonegocio_cdmx/`) de la exploración (`notebooks/`):
  los notebooks orquestan, no duplican lógica.
- Evitar scripts monolíticos.
- Cada módulo tiene una responsabilidad clara (ver la tabla del objetivo) y se importa
  como `geonegocio_cdmx.<módulo>`.
- Los procesos ejecutables se corren como módulo: `uv run python -m geonegocio_cdmx.etl.<x>`.

### 5. Rigor geoespacial y de ML
- Guardar coordenadas en WGS84 (`EPSG:4326`); proyectar a un CRS métrico (ej. UTM 14N,
  `EPSG:32614`) antes de calcular distancias, buffers o densidades.
- Declarar siempre el `crs` de cada `GeoDataFrame`; nunca operar entre capas con CRS
  distinto.
- Evitar fuga de información espacial: la validación separa zonas (validación por
  bloques o grupos geográficos), no solo filas al azar.
- Toda métrica de modelo se reporta junto con su línea base (ej. modelo ingenuo por
  densidad) en `reports/`.

---

## Estándares de Código

### Python 3.12+
Todo código debe ser compatible con Python 3.12 mínimo (ver `.python-version` y
`requires-python` en `pyproject.toml`).

### PEP 8 - Convenciones de Nombres

| Elemento | Convención | Ejemplo |
|---|---|---|
| Módulos | `snake_case` en español | `limpiar_denue.py` |
| Paquetes | `snake_case` en español | `preprocesamiento/` |
| Clases | `PascalCase` en español | `ConfiguracionDescargaDenue` |
| Funciones | `snake_case` en español | `filtrar_coordenadas_validas()` |
| Variables | `snake_case` en español | `df_limpio` |
| Constantes | `UPPER_SNAKE_CASE` en español | `CLAVE_ENTIDAD_CDMX = "09"` |
| Miembros privados | `_underscore` | `_descargar_archivo` |

### Formato de Código

- Línea máxima: **100 caracteres** (ver `[tool.ruff]` en `pyproject.toml`)
- Indentación: **4 espacios** (nunca tabs)
- Formato y lint con `ruff` (corre en pre-commit: `uv run pre-commit install`)
- Líneas en blanco:
  - 2 líneas entre definiciones top-level
  - 1 línea entre métodos en una clase
- Imports ordenados:
  1. Standard library
  2. Third-party
  3. Local/project imports
- Un import por línea
- Evitar wildcard imports (`from x import *`)

### Type Annotations (Requeridas)

```python
# ✅ Correcto
def filtrar_coordenadas_validas(df: pd.DataFrame, columna_lat: str) -> pd.DataFrame:
    """Descarta filas con coordenadas nulas o fuera de la CDMX."""
    pass

# ❌ Incorrecto
def filtrar_coordenadas_validas(df, columna_lat):
    pass
```

- Todos los parámetros y retornos deben tener type hints
- Usar `T | None` para valores nulables
- Usar `list[T]`, `dict[K, V]`, `tuple[T, ...]` (lowercase)
- Evitar `Any` sin justificación explícita

### Docstrings (Google Style)

```python
def calcular_densidad_competidores(
    gdf_establecimientos: gpd.GeoDataFrame, radio_metros: float
) -> gpd.GeoDataFrame:
    """Cuenta competidores dentro de un radio alrededor de cada establecimiento.

    Args:
        gdf_establecimientos: Establecimientos del DENUE en un CRS métrico.
        radio_metros: Radio de búsqueda en metros.

    Returns:
        El mismo GeoDataFrame con la columna `n_competidores`.

    Raises:
        ValueError: Si el CRS de entrada no es métrico.
    """
```

### Manejo de Errores

```python
# ✅ Correcto
try:
    df = pd.read_csv(ruta_csv, encoding="latin-1")
except FileNotFoundError:
    logger.error("No se encontró el archivo del DENUE: %s", ruta_csv)
    raise

# ❌ Incorrecto
try:
    df = pd.read_csv(ruta_csv)
except Exception:
    pass  # Falla silenciosa
```

### Logging (nunca `print()`)

```python
import logging

logger = logging.getLogger(__name__)

logger.info("Filtrando DENUE a CDMX: edicion=%s", edicion)
logger.warning("Coordenadas inválidas descartadas: %d de %d filas", n_descartados, total)
logger.error("Fallo al descargar %s: %s", url, exc)
```

### Configuración (sin hardcoding)

```python
# ✅ Correcto
from geonegocio_cdmx.config import load_config

cfg = load_config()
ruta_raw = cfg["paths"]["raw"]
token = os.environ["TOKEN_API_DENUE"]

# ❌ Incorrecto
ruta_raw = "/Users/alguien/geonegocio-cdmx/data/raw"
token = "abc123..."
```

### Testing con pytest

- Usar `pytest` para todos los tests (`uv run pytest`)
- Archivos: `tests/test_<modulo>.py`
- Funciones: `test_<comportamiento>()`
- Mock de dependencias externas (descargas del INEGI, red): los tests no deben bajar
  archivos reales
- Usar DataFrames pequeños construidos en el test en lugar de leer `data/`

---

## Criterios de Calidad de Código

Todo código generado o revisado debe cumplir estos criterios:

1. **Cumplimiento de PEP 8** — nombres, formato, imports, longitud de línea
2. **Type annotations** — presencia y corrección
3. **Docstrings** — completitud y estilo Google
4. **Manejo de errores** — específico, con logging, sin fallas silenciosas
5. **Logging** — uso correcto del módulo `logging`, niveles apropiados
6. **Configuración** — sin secretos, rutas o credenciales hardcodeadas; todo vía
   `config.yaml` o `.env`
7. **Modularidad** — separación de responsabilidades, sin lógica monolítica
8. **Testabilidad** — funciones testeables, efectos secundarios aislados
9. **Reproducibilidad** — reproducible vía `uv sync --frozen`, con semilla y ediciones del
   DENUE trazables
10. **Rigor geoespacial** — CRS explícito, distancias en CRS métrico, validación sin fuga
    espacial
