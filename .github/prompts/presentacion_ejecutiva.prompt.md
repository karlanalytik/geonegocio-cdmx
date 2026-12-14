---
description: "Presentación ejecutiva del proyecto final en HTML dentro del repo, estilo consultoría"
---

# Proyecto ML: presentación ejecutiva del proyecto final (HTML dentro del repo, estilo consultoría)

## Contexto
Lee primero `CLAUDE.md`, `README.md`, `src/geonegocio_cdmx/config/config.yaml`, las conclusiones
de `notebooks/eda/*.py` y todas las tablas de `reports/tablas/` y `reports/tablas/eda/`.
Es el **proyecto final de "Aprendizaje de máquina – estadístico" (ITAM)**, que se evalúa como un
**proyecto de consultoría analítica**. Problema: estimar, por AGEB, cuántos salones de belleza
(SCIAN 812110) esperaríamos según el perfil de la población (Censo 2020) contra los observados
en el DENUE 05/2026. Brecha = esperados − observados.

- **Equipo (3 integrantes):** Karla Soto, Gustavo Pardo y Antonio Esparza.
- **Fecha de la presentación:** 15 de diciembre de 2026.

## 1. Cada página del HTML es una diapositiva de PowerPoint
- Archivo único y autocontenido: `docs/presentacion/index.html` (más `docs/presentacion/assets/`
  para las figuras). Va en `docs/` para poder publicarla con GitHub Pages; usa solo rutas
  relativas. **Sin CDN ni dependencias externas**: tiene que funcionar sin internet. Nada de
  frameworks (reveal.js, React…). El curso premia el minimalismo.
- Las imágenes van como **archivos separados** en `assets/`, nunca incrustadas en el HTML en
  base64. Cada archivo debe pesar menos de 1,000 KB: el hook `check-added-large-files` bloquea el
  commit si se pasa.
- Las figuras se generan con un **script reproducible** (no a mano):
  `uv run python -m geonegocio_cdmx.utils.figuras_presentacion`, que las escribe en
  `docs/presentacion/assets/` desde las tablas de `reports/` y la tabla por AGEB. Incluye dos
  **mapas estáticos de los salones** que deben aparecer en la presentación:
  `mapa_h3_salones.png` (salones por hexágono H3 de resolución 8) y `mapa_tasa_ageb.png`
  (salones por cada 10 mil habitantes por AGEB, con las AGEB habitadas sin salones resaltadas).
- Cada diapositiva es un `<section class="slide">` con **lienzo fijo de 1920×1080 (16:9)**,
  escalado completo a la ventana con `transform: scale()`. Se ve **una sola página a la vez**,
  como en PowerPoint.
- **Nada hace scroll ni se desborda.** Si el contenido no cabe, se divide en dos páginas o se
  recorta el texto; nunca se reduce la letra por debajo del mínimo (cuerpo ≥ 24 px, pie, fuente
  e indicador ≥ 16 px sobre el lienzo de 1920).
- Navegación: flechas ←/→, espacio, RePág/AvPág, Inicio/Fin, clic. Tecla `N`: notas del orador.
  Tecla `G`: vista de cuadrícula con todas las páginas en miniatura, para saltar a cualquiera.
  `#n` en la URL abre la página n.
- `@media print`: **una diapositiva por página en PDF** a 16:9, con numeración e indicadores
  visibles, para entregarla también como PDF.

## 2. Plantilla común de cada página (rejilla fija)
Todas las páginas de contenido usan la misma rejilla, con márgenes y posiciones idénticos. La
parte superior queda limpia: solo el título.
1. **Título de acción (arriba):** una oración completa que dice *la conclusión* de la página,
   no el tema. ✗ "Calidad de datos" → ✓ "El DENUE se actualiza por lotes: sus altas no miden
   aperturas". Máximo 2 líneas (unas 15 palabras).
2. **Subtítulo opcional** que dice qué muestra la gráfica o tabla (unidades, periodo, universo).
3. **Cuerpo:** un solo mensaje, demostrado con **una** evidencia principal (gráfica, tabla o
   2-3 cifras grandes). Si se necesita texto, como máximo 3 viñetas que sostengan el título.
4. **Fuente (justo encima del pie):** obligatoria cuando hay datos, con el archivo de origen
   ("Fuente: INEGI, DENUE 05/2026; Censo 2020. reports/tablas/eda/…"). Si la página usa una
   referencia de los anexos, la cita así: "ver R3".
5. **Pie (abajo), discreto, sobre un filete fino gris claro:**
   - A la izquierda, el **indicador de sección**: las 7 secciones de la agenda como texto
     pequeño (16-18 px) en gris claro y la actual en verde ITAM, sin cajas, fondos ni negritas
     pesadas. Debe orientar sin competir con el contenido.
   - A la derecha, "ITAM · Proyecto final de Aprendizaje de Máquina" en gris y el **número de
     página "n / total"**.
- **Todas las páginas van numeradas**, incluidas la portada (con el número oculto si se ve mejor
  así, pero contada), los separadores, el apéndice ("A1, A2…") y los anexos ("R1, R2…").
- El total se calcula en automático con JS; no se escribe a mano.

## 3. Buenas prácticas tipo McKinsey (obligatorias)
- **Principio de pirámide / SCR:** la historia arranca con la respuesta. El resumen ejecutivo
  (página 2-3) dice Situación → Complicación → Resolución y la recomendación principal.
- **Prueba de la lectura horizontal:** si se leen *solo los títulos* de principio a fin, deben
  contar la historia completa sin huecos. Entrega esa lista como comprobación (ver §7).
- **Una página = un mensaje.** Todo lo de la página prueba el título; lo que no lo prueba se va
  al apéndice.
- **Gráficas limpias:** sin bordes, sin 3D, sin fondos de color; sin gridlines o muy tenues;
  etiquetas de datos directas en lugar de leyendas; ejes con unidades; el dato clave resaltado
  en verde ITAM y el resto en grises. Si una figura no cumple esto o no se lee a tamaño de
  proyección, regénerala **con código** en `utils/figuras_presentacion.py`, nunca a mano.
- **Cifras con formato consistente:** separador de miles con coma, porcentajes sin decimales
  salvo que importen, y la misma unidad en toda la presentación.
- **Separadores de sección** al inicio de cada sección de la agenda, con la agenda completa y la
  sección actual resaltada.
- Sin emojis, sombras, degradados, clip-art ni animaciones; transiciones nulas o un fundido mínimo.

## 4. Estilo visual: ITAM sobrio y ejecutivo
- **Color.** Verde institucional ITAM `#006851` (variable `--green` de la hoja de estilos de
  itam.mx). Neutros: texto `#1F2A24`, grises `#5F6B66` / `#B8C0BC` / `#E6EAE8`. Un solo acento
  apagado (por ejemplo dorado `#B08D3C`), solo si el verde ya está en uso. Todo color va como
  variable CSS en `:root`.
- **Fondos.** Blanco en todas las páginas de contenido. Solo la portada, los separadores y el
  cierre van en verde ITAM con texto blanco.
- **Espacio.** Márgenes laterales amplios y constantes (unos 96 px), alineación a la izquierda,
  mucho espacio en blanco. Mejor una página con aire que una página llena.
- **Jerarquía tipográfica fija.** Título 48-52 px semibold; subtítulo 26 px gris oscuro; cuerpo
  28 px; cifras grandes 88-96 px en verde; fuente, pie e indicador 16-18 px. Tipografía del
  sistema: `"Helvetica Neue", Arial, sans-serif`. Nada en cursiva salvo términos técnicos.
- **Un solo elemento decorativo:** un filete corto verde (por ejemplo, bajo el título). Nada más.
- **Tablas.** Sin bordes verticales ni rellenos de color; solo filetes horizontales finos;
  números alineados a la derecha con cifras tabulares; la fila clave en verde.
- **Mensaje clave.** Como máximo una caja por página: filete verde a la izquierda y fondo gris
  muy claro.
- **Figuras a la medida.** Se generan con el tamaño del espacio que ocupan, para que su texto
  quede en 24 px o más al proyectar.
- **Mapas.** Escala secuencial de verdes del ITAM; el acento dorado solo para las AGEB habitadas
  sin salones; gris claro para "sin dato". Leyenda directa y legible, sin norte ni escala
  decorativos. El futuro mapa de brecha usa el mismo estilo.

### 4.1 Portada ejecutiva
- Fondo verde ITAM a sangre completa, con mucho aire y sin imágenes decorativas.
- Arriba, en mayúsculas pequeñas y espaciadas: **"PROYECTO FINAL · APRENDIZAJE DE MÁQUINA"**.
- Título grande (72-80 px) con la pregunta de negocio y, debajo, una línea con lo que entrega el
  proyecto (la propuesta de valor).
- Una franja discreta con 3 cifras clave del proyecto, tomadas de `reports/tablas/` (por ejemplo
  23,535 salones · 2,431 AGEB · 3 fuentes del INEGI).
- Abajo, separados por un filete fino: los 3 integrantes, "Aprendizaje de máquina – estadístico ·
  ITAM" y la fecha "15 de diciembre de 2026".
- El cierre usa el mismo lenguaje visual que la portada.

## 5. Guion: cubrir la rúbrica completa (15 min de exposición + 5 de preguntas)
Unas 15 páginas principales (aproximadamente 1 minuto cada una), más el apéndice y los anexos,
que no se exponen. Las 7 secciones del indicador son las del **contenido sugerido de la rúbrica
(4.3.1)**. En cada página indica en las notas qué punto de la rúbrica cubre.

| # | Sección (indicador) | Página: título de acción tentativo | Rúbrica |
|---|---|---|---|
| 1 | — | Portada ejecutiva (ver §4.1) | — |
| 2 | — | Resumen ejecutivo (SCR + recomendación) | 3.7 |
| 3 | — | Agenda (las 7 secciones) | — |
| 4 | 1 Contexto | Abrir un salón hoy se decide por intuición; los datos públicos permiten priorizar zonas. Evidencia: **mapa H3 de salones** y 3 cifras | 3.1 contexto y relevancia |
| 5 | 2 Objetivos | Objetivo general, objetivos específicos y pregunta; definición de brecha; por qué ML | 3.1 |
| 6 | 3 Datos y metodología | Tres fuentes del INEGI unidas por la clave AGEB cubren 99.8 % de los salones | 3.2 fuentes y variables |
| 7 | 3 | El DENUE se actualiza por lotes: sus altas no miden aperturas (y qué hicimos al respecto) | 3.2 calidad, inconsistencias |
| 8 | 3 | Universo, faltantes, ceros y transformaciones justificadas | 3.2 / 3.3 |
| 9 | 3 | Los conteos están sobredispersos y con exceso de ceros: ni Poisson ni la binomial negativa bastan | 3.3 EDA |
| 10 | 3 | Los salones crecen menos que la población (elasticidad 0.76): entra como variable, no como *offset* | 3.3 ingeniería de variables |
| 11 | 4 Modelos | Línea base → binomial negativa → dos partes → árboles: por qué cada uno e hiperparámetros | 3.4 |
| 12 | 5 Evaluación | Las AGEB vecinas se parecen: validación por bloques espaciales y brecha fuera de muestra | 3.5 partición, validación, leakage |
| 13 | 5 | Comparación de modelos con la métrica elegida; generalización por bloque y por alcaldía | 3.5 |
| 14 | 6 Hallazgos | Antes del modelo, la oferta por habitante ya varía mucho: cuántas AGEB habitadas no tienen salones. Evidencia: **mapa de tasa por AGEB** | 3.6 |
| 15 | 6 | Mapa y ranking de AGEB con mayor brecha, con intervalo | 3.6 |
| 16 | 6 | Qué variables explican la oferta y dónde falla el modelo (equidad) | 3.6 |
| 17 | 6 | Limitaciones: qué *no* dice la brecha | 3.6 / 6 |
| 18 | 7 Conclusiones | Recomendaciones de negocio respaldadas por la evidencia + extensiones | 3.7 |
| 19 | — | Cierre / preguntas | — |
| A1… | Apéndice | Respaldo para preguntas: cifras control del ETL, `id` vs CLEE, tratamiento de ceros, detalle de la validación, H2 reformulada, calidad geoespacial | defensa |
| R1… | Anexos | Referencias de todo lo que cita la presentación (ver §5.1) | evidencia |

Los títulos son tentativos: redáctalos a partir de los resultados reales. Asigna cada página a
uno de los **3 integrantes** (la rúbrica exige que todos expongan, con tiempos parecidos) y
anótalo en las notas del orador, junto con 2-3 frases de lo que se dice y una pregunta probable
del público con su respuesta.

### 5.1 Anexos: referencias
Sección final, después del apéndice, numerada "R1, R2…". Reúne todo lo que la presentación
cita, para que cualquier cifra o afirmación se pueda rastrear:
- **R1 · Fuentes de datos:** DENUE (ediciones usadas), Censo de Población y Vivienda 2020 y Marco
  Geoestadístico 2020: edición, URL de descarga, fecha de descarga y sha256 abreviado, tomados de
  `reports/tablas/eda/04_inventario_descargas.csv` y `config.yaml`.
- **R2 · Código y reproducibilidad:** repositorio y rama, los cinco comandos del ETL completo,
  los módulos (`etl.download`, `etl.denue`, `etl.censo`, `etl.ageb`, `etl.universo`) y el script
  de figuras.
- **R3 · Evidencia del análisis:** los notebooks EDA 01 a 04 (qué responde cada uno) y las tablas
  de cifras control de `reports/tablas/`.
- **R4 · Referencias metodológicas:** binomial negativa y modelos de dos partes, validación
  cruzada espacial, I de Moran y H3. **Solo referencias verificables** (autor, año, título,
  revista o editorial, DOI o URL); si una referencia no se puede verificar, no se incluye.
- **R5 · Glosario:** AGEB, DENUE, SCIAN, CLEE, brecha, sobredispersión, modelo de dos partes
  (*hurdle*), I de Moran.

## 6. Reglas sobre las cifras (no negociables)
- **Toda cifra sale de `reports/tablas/`** o de un artefacto generado por el código, y cada página
  con datos indica en su nota de fuente el archivo de origen. No copies cifras del reporte en PDF:
  varias están desactualizadas. Las vigentes según el repo son: universo de 2,431 AGEB urbanas;
  262 sin salones (10.8 %); 23,535 salones en 05/2026; 90 % de las altas por CLEE son
  recodificaciones; 68 altas y 0 bajas de salones entre 05/2025 y 05/2026; r = 0.9997 entre
  esas ediciones.
- El código de modelado aún no existe (`features/`, `training/`, `evaluation/` están vacíos).
  En las páginas de modelos, evaluación y hallazgos usa **marcadores visibles**
  (`[PENDIENTE: métrica BN vs línea base]`) con un estilo inconfundible (borde punteado gris).
  **No inventes resultados ni referencias.**
- Si dos tablas se contradicen, detente y repórtalo en lugar de elegir una.

## 7. Entrega y verificación
1. **Antes de escribir el HTML**, muéstrame: (a) la lista de títulos de acción en orden (prueba
   de lectura horizontal), (b) la evidencia y la fuente de cada página, (c) el reparto de
   páginas por integrante con el tiempo estimado (que sume ≤ 15 min) y (d) el contenido de los
   anexos R1-R5.
2. Con mi visto bueno, construye el HTML. Luego revisa **cada página** a 1920×1080 y 1280×720:
   nada se corta ni se desborda, la numeración "n / total", "A1…" y "R1…" es correcta, el
   indicador del pie marca la sección correcta y el PDF impreso sale con una página por
   diapositiva.
3. Agrega a `README.md` una sección breve: cómo abrir la presentación y cómo exportarla a PDF.
4. Haz commit en la rama `feature/visualizacion` con un mensaje claro; **no hagas push** sin
   preguntarme.
