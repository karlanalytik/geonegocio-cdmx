# geonegocio-cdmx

## Presentación ejecutiva
**Verla en línea:** https://karlanalytik.github.io/geonegocio-cdmx/presentacion/ (GitHub Pages
publica la carpeta `docs/`; la raíz del sitio redirige a la presentación).

La presentación del proyecto final está en `docs/presentacion/index.html`: un solo archivo HTML
con sus figuras en `docs/presentacion/assets/`, sin CDN ni frameworks. Ábrelo con doble clic (o
arrástralo a Chrome) y navega con las flechas, la barra espaciadora, RePág/AvPág o un clic;
`Inicio`/`Fin` van a la primera y la última página, `N` muestra las notas del orador y `G` la vista
de todas las páginas en miniatura. `#n` en la URL abre la página n. Para exportarla a PDF, imprime
desde Chrome (`Cmd + P`), elige "Guardar como PDF", márgenes "Ninguno" y activa "Gráficos de
fondo": sale una diapositiva por página en 16:9.

Son 29 páginas principales (15 minutos de exposición: Karla 4, Antonio 4 y Gustavo 7, según el
guion de resultados), con los resultados del modelado: comparación de modelos contra la línea
base, variables que explican la oferta, cobertura de los intervalos, zonas prioritarias de
verificación, limitaciones (H2) y recomendaciones. La página 25 incrusta en un `<iframe>` el
**mapa interactivo de la brecha**
(`docs/presentacion/assets/mapa_brecha.html`): con internet se ve el mapa base de Esri; sin
internet, los polígonos y los datos se ven igual sobre fondo blanco, porque Leaflet va local en
`assets/leaflet/`. En el PDF esa página muestra la figura estática del mapa. Al final, el apéndice
(A1–A10) respalda las preguntas y los anexos (R1–R6) reúnen fuentes, código, evidencia, referencias
y glosario. Todas las figuras y el mapa interactivo se generan desde las tablas de `reports/` con
`uv run python -m geonegocio_cdmx.utils.figuras_presentacion`, y cada cifra de la presentación
indica en su nota de fuente la tabla de origen. Las dos imágenes 3D (el fondo de la portada y el
mapa de la página de zonas) se hacen en Kepler.gl; el procedimiento está en "Mapas de los
salones".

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

## Pipeline completo: orden de ejecución
Las tres fuentes se unen por `agebkey` (entidad + municipio + localidad + AGEB, 13 caracteres).
Cada paso usa la salida del anterior, así que se corren en este orden desde la raíz del repo:
primero el ETL (pasos 1 a 5), después el modelado y la evaluación (pasos 6 a 15) y al final las
figuras de la presentación (paso 16). Los pasos 12 y 13 se corren con los tres niveles del
intervalo (80 % por defecto, 90 % y 95 %).

```bash
uv sync --frozen
# ETL
uv run python -m geonegocio_cdmx.etl.download   # 1. descarga la DENUE (todas las ediciones)
uv run python -m geonegocio_cdmx.etl.denue      # 2. DENUE homologada y salones por AGEB
uv run python -m geonegocio_cdmx.etl.censo      # 3. Censo 2020 por AGEB + cruce con la DENUE
uv run python -m geonegocio_cdmx.etl.ageb       # 4. polígonos de las AGEB + cruce con todo
uv run python -m geonegocio_cdmx.etl.universo   # 5. tabla por AGEB: universo del modelo
# Modelado y evaluación
uv run python -m geonegocio_cdmx.training.baseline         # 6. cuatro modelos, validación por alcaldía
uv run python -m geonegocio_cdmx.evaluation.brecha         # 7. intervalos, brecha y candidatas
uv run python -m geonegocio_cdmx.evaluation.interpretacion # 8. efectos e importancia de variables
uv run python -m geonegocio_cdmx.evaluation.cobertura_h2   # 9. validación de cobertura (H2)
uv run python -m geonegocio_cdmx.evaluation.sensibilidad   # 10. sensibilidad del boosting
uv run python -m geonegocio_cdmx.evaluation.robustez_brecha  # 11. robustez de las candidatas
uv run python -m geonegocio_cdmx.evaluation.espacial         # 12. diagnóstico espacial (80 %)
uv run python -m geonegocio_cdmx.evaluation.espacial --nivel 0.9
uv run python -m geonegocio_cdmx.evaluation.espacial --nivel 0.95
uv run python -m geonegocio_cdmx.evaluation.zonas            # 13. zonas prioritarias (80 %)
uv run python -m geonegocio_cdmx.evaluation.zonas --nivel 0.9
uv run python -m geonegocio_cdmx.evaluation.zonas --nivel 0.95
uv run python -m geonegocio_cdmx.evaluation.figuras          # 14. figuras de resultados
uv run python -m geonegocio_cdmx.evaluation.mapa --poligonos data/processed/universo_agebs_2026-05.parquet  # 15. mapa de la brecha
# Presentación
uv run python -m geonegocio_cdmx.utils.figuras_presentacion  # 16. figuras y mapa interactivo
uv run python -m geonegocio_cdmx.utils.exportar_mapas        # 17. capas para Kepler.gl (opcional)
```

Las descargas se registran en un `manifest.json` y no se repiten si ya existen; para forzarlas
usa `--force` en el paso correspondiente. Cada paso deja sus cifras control o sus tablas de
resultados en `reports/tablas/`; el detalle del modelado está en
[Modelado y evaluación](#modelado-y-evaluación).

## Descarga y preparación de los datos (DENUE)
Fuente: INEGI, DENUE, descarga masiva de la CDMX completa (todos los sectores, un archivo por
edición). Ediciones, edición de referencia, entidad y límites de la CDMX se configuran en la
sección `denue` de `config.yaml`.

1. **Descarga**: baja y descomprime las ediciones en `data/raw/denue_cdmx/<edicion>/` y
   registra URL, fecha y hash en `data/raw/denue_cdmx/manifest.json`.
   ```bash
   uv run python -m geonegocio_cdmx.etl.download              # usa --dry-run para ver solo las URLs
   ```
2. **ETL**: homologa el esquema entre ediciones, aplica las reglas DQ y escribe una copia en
   parquet de cada edición (`data/interim/denue_cdmx_completo_<edicion>.parquet`) y el conteo
   de salones de belleza (SCIAN 812110) por AGEB (`data/processed/ageb_salones_<edicion>.parquet`).
   ```bash
   uv run python -m geonegocio_cdmx.etl.denue                 # --ediciones 2026-05 para una sola
   ```
   Si una edición trae registros de otra entidad, `id` repetidos o claves de AGEB incompletas,
   el ETL se detiene. Las coordenadas fuera de la CDMX y las `fecha_alta` sin formato se cuentan
   y no se borran.
3. **Cifras control**: registros, fallas DQ, salones y AGEBs con salones por edición, en
   `reports/tablas/cifras_control_denue_cdmx.csv`.

## Censo 2020 por AGEB
Fuente: INEGI, Censo de Población y Vivienda 2020, principales resultados por AGEB y manzana
urbana de la CDMX. Año, URL e indicadores se configuran en la sección `censo` de `config.yaml`.

```bash
uv run python -m geonegocio_cdmx.etl.censo                 # descarga (si falta), procesa y cruza
```

Descarga el CSV en `data/raw/censo/2020/` (URL, fecha y hash en `data/raw/censo/manifest.json`)
y escribe una fila por AGEB urbana con `agebkey` (la misma clave que el DENUE) y los
indicadores en `data/processed/censo_ageb_2020.parquet`. Si el archivo no trae AGEBs, trae otra
entidad o `agebkey` duplicadas o incompletas, el ETL se detiene. Los valores suprimidos por
confidencialidad (`*`) quedan nulos y se cuentan. Cifras control (AGEBs, población cubierta
frente al total de la CDMX, valores suprimidos, AGEBs sin población) en
`reports/tablas/cifras_control_censo_ageb.csv`.

Al final cruza el Censo con la edición de referencia de la DENUE (`denue.edicion_referencia`)
por `agebkey` y guarda la completitud en ambos sentidos en
`reports/tablas/cifras_control_cruce_denue_censo.csv`: AGEBs en una fuente y no en la otra, y
establecimientos y salones en AGEBs sin datos del Censo.

## Marco geoestadístico (AGEB urbanas)
Fuente: INEGI, Marco Geoestadístico, Censo de Población y Vivienda 2020 (CDMX). Versión, URL y
capa se configuran en la sección `marco` de `config.yaml`. Requiere haber corrido antes
`etl.denue` y `etl.censo`.

```bash
uv run python -m geonegocio_cdmx.etl.ageb                  # descarga (si falta), procesa y cruza
```

Descarga el marco, extrae solo las capas de AGEB urbanas (`09a`) y del límite estatal (`09ent`)
en `data/raw/marco/2020/` (URL, fecha y hash en `data/raw/marco/manifest.json`) y escribe un
GeoParquet en WGS84 (`EPSG:4326`) con `agebkey`, `area_km2` (calculada en UTM 14N) y el
polígono en `data/processed/marco_ageb_2020.parquet`, además del polígono de la CDMX en
`data/processed/marco_entidad_2020.parquet` (para medir el efecto de borde). Si la capa no trae
AGEBs o CRS, trae otra entidad, `agebkey` duplicadas o incompletas, o geometrías inválidas, el
ETL se detiene. Las cifras control (área, cruce con el Censo y la DENUE, y cuántos
establecimientos caen dentro de la AGEB que indica su clave) quedan en
`reports/tablas/cifras_control_marco_ageb.csv`.

## Tabla por AGEB (universo del modelo)
Une por `agebkey` las salidas de los tres ETL para la edición de referencia de la DENUE
(`denue.edicion_referencia`). Requiere haber corrido antes `etl.denue`, `etl.censo` y `etl.ageb`.

```bash
uv run python -m geonegocio_cdmx.etl.universo
```

Escribe un GeoParquet en WGS84 (`EPSG:4326`) en `data/processed/universo_agebs_<edicion>.parquet`
con una fila por AGEB urbana que tiene Censo y polígono: `cve_mun` (alcaldía), `n_salones` y
`n_micro` (0 si no hay salones: son ceros reales), `area_km2`, los indicadores del Censo, las
marcas `sin_poblacion` y `con_suprimidos` (no se descartan: lo decide el modelado) y el
polígono. Las variables derivadas (porcentajes, tasas) corresponden a `features`. Si hay
`agebkey` duplicadas, `n_salones` nulos o los salones del universo más los que quedan fuera no
suman los de la DENUE, el ETL se detiene. Las cifras control (AGEBs del universo y excluidas,
AGEBs sin salones, sin población o con suprimidos, y salones dentro y fuera del universo)
quedan en `reports/tablas/cifras_control_universo_agebs.csv`.

## Modelado y evaluación

Esta sección viene de [`reports/reporte/readme_modelado.md`](reports/reporte/readme_modelado.md),
el README del modelado que acompaña al borrador del reporte.

Requiere haber corrido el ETL (`etl.download`, `etl.denue`, `etl.censo`, `etl.ageb`,
`etl.universo`). Todos los pasos se ejecutan desde la raíz del repo, en este orden, y escriben sus
tablas en `reports/tablas/` (de ahí salen todas las cifras del reporte y la presentación):

| Paso | Comando                                                                                                      | Qué hace                                                                                                                                                                                        | Salidas                                                                                                                                                                     |
| ---- | ------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1    | `uv run python -m geonegocio_cdmx.training.baseline`                                                         | Validación dejando fuera una alcaldía (16 pliegues): tasa por habitante (línea base), binomial negativa, boosting con pérdida de Poisson y modelo hurdle                                        | `cv_modelos.csv`, `cv_por_alcaldia.csv`, `artifacts/predictions/oof_2026-05.parquet`                                                                                        |
| 2    | `uv run python -m geonegocio_cdmx.evaluation.brecha`                                                         | Intervalos conformales al 80 %, brecha (esperado − observado), candidatas y candidatas robustas                                                                                                 | `brecha_agebs.csv`, `cobertura_conformal.csv`                                                                                                                               |
| 3    | `uv run python -m geonegocio_cdmx.evaluation.interpretacion`                                                 | Efectos de la binomial negativa e importancia por permutación del boosting                                                                                                                      | `efectos_binomial_negativa.csv`, `importancia_permutacion_gb.csv`                                                                                                           |
| 4    | `uv run python -m geonegocio_cdmx.evaluation.cobertura_h2`                                                   | Validación de cobertura (H2): brecha con 05/2024 contra el cambio hasta 05/2025                                                                                                                 | `validacion_cobertura_h2.csv`                                                                                                                                               |
| 5    | `uv run python -m geonegocio_cdmx.evaluation.sensibilidad`                                                   | Sensibilidad del boosting a profundidad e iteraciones (no sirve para elegir el modelo)                                                                                                          | `sensibilidad_boosting.csv`                                                                                                                                                 |
| 6    | `uv run python -m geonegocio_cdmx.evaluation.robustez_brecha`                                                | Qué tan defendible es la lista de candidatas: niveles 80/90/95 %, concentración por alcaldía contra el azar y candidatas por cuartil de escolaridad, internet, población, superficie y densidad | `candidatas_por_nivel.csv`, `concentracion_alcaldias.csv`, `candidatas_por_cuartil.csv`, `candidatas_correlacion.csv`                                                       |
| 7    | `uv run python -m geonegocio_cdmx.evaluation.espacial`                                                       | Diagnóstico espacial: I de Moran de los residuos y agrupamiento de candidatas vecinas, con pruebas de permutación (global y dentro de cada alcaldía)                                            | `autocorrelacion_espacial.csv`; con `--nivel 0.9` y `--nivel 0.95`: `_n90.csv`, `_n95.csv`                                                                                  |
| 8    | `uv run python -m geonegocio_cdmx.evaluation.zonas`                                                          | Zonas prioritarias: grupos de AGEB candidatas contiguas, ordenadas por brecha total y comparadas con el azar dentro de cada alcaldía                                                            | `zonas_prioritarias.csv`, `zonas_agebs.csv`, `zonas_vs_azar.csv`, `reports/figuras/fig_zonas.png`; con `--nivel 0.9` y `--nivel 0.95` las mismas con sufijo `_n90` y `_n95` |
| 9    | `uv run python -m geonegocio_cdmx.evaluation.figuras`                                                        | Figuras de resultados a partir de las tablas anteriores                                                                                                                                         | `reports/figuras/*.png`                                                                                                                                                     |
| 10   | `uv run python -m geonegocio_cdmx.evaluation.mapa --poligonos data/processed/universo_agebs_2026-05.parquet` | Mapa de la brecha por AGEB                                                                                                                                                                      | `reports/mapa/mapa_brecha.png` y `mapa_brecha.html`                                                                                                                         |

Los pasos 7 y 8 se corren tres veces (`--nivel 0.8` por defecto, `--nivel 0.9` y `--nivel 0.95`).

La semilla (`seed` en `config.yaml`) fija el boosting y la validación. Las variables explicativas
vienen solo del Censo 2020 (`features/build.py`); ninguna variable del DENUE entra como
explicativa. Pruebas: `uv run pytest -q`.

El modelo se ajusta con **2,389 AGEB**: las 2,431 del universo menos 17 sin población y 25 con
alguna variable faltante. El boosting reduce 8.7 % la devianza de Poisson de la línea base
(4.89 contra 5.36) y señala 241 AGEB candidatas, de las cuales 162 son robustas (la binomial negativa
coincide). El número de candidatas es casi el que daría el azar (241 contra 239), pero se agrupan
más de lo esperado: 154 AGEB forman 51 zonas contiguas (121 por azar) y tres zonas siguen siendo
candidatas completas al 95 %; la lista de zonas está en `reports/tablas/zonas_prioritarias.csv`.
La validación H2 salió negativa: la brecha no anticipó dónde creció el directorio, así
que las candidatas son una hipótesis para revisar en campo. El borrador de resultados, discusión y
limitaciones está en `reports/reporte/borrador_resultados.md`.

## Estado del proyecto

| Etapa (CRISP-DM) | Entregable | Estado |
|---|---|---|
| Comprensión de los datos | `notebooks/eda/01_calidad_denue`: qué mide el DENUE y qué no (`id` estable, CLEE reasignada, altas por lotes del Censo Económico) | Listo |
| Comprensión de los datos | `notebooks/eda/02_eleccion_giro`: planteamiento (brecha de oferta por AGEB) y elección del giro (salones de belleza) | Listo |
| Comprensión de los datos | `notebooks/eda/03_salones_por_ageb`: variable respuesta (sobredispersión, ceros estructurales, grupos por alcaldía) | Listo |
| Comprensión de los datos | `notebooks/eda/04_validacion_datos`: de las descargas a la tabla por AGEB (inventario, cifras control de cada fuente, validación visual de los polígonos, cruce, universo, semejanza entre AGEBs, AGEB contra población, salones por habitante por alcaldía, ceros y dispersión, coordenadas repetidas, efecto de borde y propuesta de H3) | Listo |
| Preparación de los datos | `geonegocio_cdmx.etl.download` y `geonegocio_cdmx.etl.denue`, con reglas DQ y cifras control | Listo |
| Preparación de los datos | `geonegocio_cdmx.etl.censo`: Censo 2020 por AGEB (demanda), con reglas DQ y cifras control | Listo |
| Preparación de los datos | `geonegocio_cdmx.etl.ageb`: marco geoestadístico (polígonos de las AGEB urbanas), con reglas DQ y cifras control | Listo |
| Preparación de los datos | `geonegocio_cdmx.etl.universo`: tabla por AGEB, universo del modelo (DENUE + Censo + marco), con reglas DQ y cifras control | Listo |
| Modelado | `geonegocio_cdmx.training.baseline`: línea base (tasa por habitante), binomial negativa, boosting con pérdida de Poisson y modelo hurdle, con validación dejando fuera una alcaldía | Listo |
| Evaluación | `geonegocio_cdmx.evaluation`: intervalos conformales, brecha y candidatas (`brecha`), interpretación, validación de cobertura H2, sensibilidad, robustez de las candidatas, diagnóstico espacial, zonas prioritarias, figuras y mapa de la brecha | Listo |
| Despliegue | Presentación ejecutiva (`docs/presentacion/`) con los resultados del modelado y el mapa interactivo de la brecha | Listo |
| Reporte escrito | `reports/reporte/` (Quarto): secciones 2 a 15 escritas; falta la revisión final | En curso |

Las figuras de los EDA están en `reports/figures/eda/` y las tablas que usa el reporte en
`reports/tablas/eda/`. Los notebooks se versionan ejecutados (los datos no se versionan) y se
regeneran con `uv run jupytext --to ipynb --execute notebooks/eda/<nombre>.py`.

## Reporte escrito
El reporte está en `reports/reporte/`: `reporte.qmd` reúne las secciones de `secciones/` (un
archivo por sección, numerado como la sección de los lineamientos del proyecto: `02_resumen` a
`15_anexos`; la 1 es la portada, que va en el encabezado de `reporte.qmd`, para que varias
personas editen sin conflictos) y `referencias.bib` las
fuentes, con la liga al documento oficial de cada una. No recalcula nada: lee las cifras de
`reports/tablas/` y las figuras de `reports/figures/`, así que requiere haber corrido antes el
ETL y los EDA. Se genera un HTML autocontenido con:

```bash
uv run quarto render reports/reporte/reporte.qmd   # escribe reports/reporte/reporte.html
```

El HTML no se versiona (`.gitignore`).

## Modelo de datos
Las tres fuentes se unen por `agebkey` (entidad + municipio + localidad + AGEB, 13 caracteres):
la DENUE aporta la oferta, el Censo 2020 la demanda y el marco geoestadístico el polígono.

![Las tres fuentes se unen por la clave del AGEB](docs/img/conexion_fuentes_ageb.png)

```mermaid
erDiagram
    ESTABLECIMIENTO_DENUE }o--o| AGEB_MARCO : "se ubica en"
    AGEB_CENSO |o--o| AGEB_MARCO : "describe"
    AGEB_MARCO ||--o| UNIVERSO_AGEB : "aporta polígono y área"
    AGEB_CENSO ||--o| UNIVERSO_AGEB : "aporta la demanda"
    ESTABLECIMIENTO_DENUE }o--o| UNIVERSO_AGEB : "se cuenta en n_salones"

    ESTABLECIMIENTO_DENUE {
        string id PK "estable entre ediciones"
        string edicion PK "AAAA-MM"
        string agebkey FK "13 caracteres"
        string codigo_act "clase SCIAN; 812110 = salones"
        string per_ocu "personal ocupado"
        float latitud
        float longitud
    }
    AGEB_CENSO {
        string agebkey PK
        int pobtot "población total"
        float indicadores "edad, escolaridad, empleo, vivienda"
    }
    AGEB_MARCO {
        string agebkey PK
        float area_km2
        geometry poligono "EPSG:4326"
    }
    UNIVERSO_AGEB {
        string agebkey PK
        string cve_mun "alcaldía"
        int n_salones "variable respuesta"
        int n_micro
        float area_km2
        float indicadores "del Censo"
        geometry poligono
    }
```

| Entidad | Módulo | Salida | Un renglón por |
|---|---|---|---|
| `ESTABLECIMIENTO_DENUE` | `etl.denue` | `data/interim/denue_cdmx_completo_<edicion>.parquet` | establecimiento y edición |
| `AGEB_CENSO` | `etl.censo` | `data/processed/censo_ageb_2020.parquet` | AGEB urbana del Censo |
| `AGEB_MARCO` | `etl.ageb` | `data/processed/marco_ageb_2020.parquet` | AGEB urbana con polígono |
| `UNIVERSO_AGEB` | `etl.universo` | `data/processed/universo_agebs_<edicion>.parquet` | AGEB urbana con Censo y polígono |

Las relaciones son opcionales porque no todas las claves tienen pareja: hay establecimientos en
AGEBs rurales sin Censo ni polígono urbano, y AGEBs del Censo sin polígono. Cada ETL cuenta
esos casos en sus cifras control (`reports/tablas/`).

## Mapas de los salones
Hay tres formas de verlos. **Mapas estáticos** (para el reporte y la presentación, sin internet):
`uv run python -m geonegocio_cdmx.utils.figuras_presentacion` genera, junto con las demás
figuras, `mapa_tasa_ageb.png` (salones por cada 10 mil habitantes por AGEB; en dorado las AGEB
habitadas sin salones y en gris las de menos de 100 habitantes), `mapa_h3_salones.png` (salones
por hexágono H3 de resolución 8) y `mapa_brecha.png` (AGEB candidatas y robustas del modelo) en
`docs/presentacion/assets/`. **Mapa interactivo de la brecha**: `evaluation.mapa` escribe
`reports/mapa/mapa_brecha.html` (un solo archivo con los datos incrustados; carga Leaflet y el
mapa base de CARTO desde internet, y CARTO ahora muestra la marca "API KEY REQUIRED" en sus
teselas). La versión de la presentación, `docs/presentacion/assets/mapa_brecha.html`, la genera
`utils.figuras_presentacion` con las mismas funciones: pesa menos de 1,000 KB (polígonos
simplificados a 35 m), usa Leaflet local y el mapa base de Esri, y encuadra todas las AGEB al
abrir. **Exploración interactiva en
Kepler.gl**: `uv run python -m geonegocio_cdmx.utils.exportar_mapas` escribe en
`data/processed/mapas/` (no se versiona) `salones_<edicion>.csv` (un punto por salón con `lat`,
`lng`, nombre, tamaño, alcaldía y celdas H3 de resolución 8 y 9), `agebs_<edicion>.geojson`
(polígonos simplificados con salones, población y tasa) y `limite_cdmx.geojson`. Ábrelos en
https://kepler.gl/demo arrastrando los archivos: Kepler procesa los datos en el navegador sin
subirlos, crea una capa de puntos con `lat`/`lng` y permite agregar por H3 o colorear las AGEB
por `salones_10mil`. Para compartir una vista, exporta su configuración desde Kepler (JSON) y
guárdala junto a los demás resultados.

**Imágenes 3D de la presentación (Kepler.gl).** Con el modelado ya corrido, `exportar_mapas`
escribe además `kepler_h3_salones.csv` (salones por hexágono H3 de resolución 8),
`kepler_brecha_zonas.geojson` (AGEB con su clase en el mapa de zonas y `altura` = brecha de las
candidatas) y `kepler_zonas_etiquetas.csv` (un rótulo por zona, a 1,200 m de altitud para que
flote sobre las columnas). Las dos vistas están guardadas, sin datos, en
`reports/mapa/kepler_portada.json` y `reports/mapa/kepler_zonas.json` (capas, colores, mapa base
Dark Matter y cámara). Para rehacerlas: carga los archivos en https://kepler.gl/demo, aplica esa
configuración, usa *Exportar imagen* (16:9, la resolución más grande, sin leyenda) y prepara las
imágenes con
`uv run python -m geonegocio_cdmx.utils.imagenes_kepler --portada <png portada> --zonas <png zonas>`,
que escribe `portada_kepler_h3.jpg` y `mapa_zonas_kepler.jpg` en `docs/presentacion/assets/`
(recortes, degradado para el texto y el límite de 1,000 KB del repo). El mapa base es de CARTO
y OpenStreetMap, y se acredita en las dos páginas.

## Estructura
- `src/geonegocio_cdmx/`: código del proyecto como paquete instalable; se importa como `geonegocio_cdmx.<módulo>` desde notebooks, scripts y tests (`config`, `etl`, `features`, `training`, `evaluation`, `inference`, `utils`).
- `notebooks/eda/`: notebooks numerados por etapa (`01_calidad_denue`, ...), cada uno emparejado con un `.py` vía jupytext para revisar diffs; sincroniza con `uv run jupytext --sync notebooks/eda/<nombre>.py`.
- `tests/`: pruebas con `uv run pytest`.
- `reports/`: resultados que sí se versionan: cifras control y tablas del modelo (`tablas/`), figuras (`figures/`), mapa de la brecha (`mapa/`) y borrador del reporte (`reporte/`).
- `docs/`: sitio de GitHub Pages: presentación ejecutiva (`presentacion/`) y diagrama de fuentes (`img/`).
- `data/`: datos locales, fuera de git (sólo se versiona la estructura).
  - `raw/`: datos originales, sin modificar.
  - `interim/`: datos intermedios de limpieza o transformación.
  - `processed/`: datos finales listos para modelar.
- `artifacts/models/`: modelos entrenados (`.pkl`, `.joblib`), fuera de git.
