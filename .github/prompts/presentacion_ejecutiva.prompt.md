---
description: "Presentación ejecutiva del proyecto final en HTML dentro del repo, estilo consultoría"
---

# Proyecto ML: presentación ejecutiva del proyecto final (HTML dentro del repo, estilo consultoría)

## Contexto
Lee primero `CLAUDE.md`, `README.md`, `src/geonegocio_cdmx/config/config.yaml`, las conclusiones
de `notebooks/eda/*.py` y todas las tablas de `reports/tablas/` y `reports/tablas/eda/`.
Es el proyecto final de "Aprendizaje de máquina – estadístico" (ITAM), que se evalúa como un
**proyecto de consultoría analítica**. Problema: estimar, por AGEB, cuántos salones de belleza
(SCIAN 812110) esperaríamos según el perfil de la población (Censo 2020) contra los observados
en el DENUE 05/2026. Brecha = esperados − observados.

## 1. Cada página del HTML es una diapositiva de PowerPoint
- Archivo único y autocontenido: `docs/presentacion/index.html` (más `docs/presentacion/assets/`
  para las copias de las figuras de `reports/figures/`). Va en `docs/` para poder publicarla con
  GitHub Pages; usa solo rutas relativas. **Sin CDN ni dependencias externas**: tiene que
  funcionar sin internet. Nada de frameworks (reveal.js, React…). El curso premia el
  minimalismo.
- Las imágenes van como **archivos separados** en `assets/`, nunca incrustadas en el HTML en
  base64. Cada archivo debe pesar menos de 1,000 KB: el hook `check-added-large-files` bloquea el
  commit si se pasa.
- La copia de figuras de `reports/figures/` a `docs/presentacion/assets/` se hace con un
  **script reproducible** (no a mano), para que al regenerar una figura la presentación se
  actualice con el mismo comando.
- Cada diapositiva es un `<section class="slide">` con **lienzo fijo de 1920×1080 (16:9)**,
  escalado completo a la ventana con `transform: scale()`. Se ve **una sola página a la vez**,
  como en PowerPoint.
- **Nada hace scroll ni se desborda.** Si el contenido no cabe, se divide en dos páginas o se
  recorta el texto; nunca se reduce la letra por debajo del mínimo (cuerpo ≥ 24 px, notas ≥ 16 px
  sobre el lienzo de 1920).
- Navegación: flechas ←/→, espacio, RePág/AvPág, Inicio/Fin, clic. Tecla `N`: notas del orador.
  Tecla `G`: vista de cuadrícula con todas las páginas en miniatura, para saltar a cualquiera.
  `#n` en la URL abre la página n.
- `@media print`: **una diapositiva por página en PDF** a 16:9, con numeración e indicadores
  visibles, para entregarla también como PDF.

## 2. Plantilla común de cada página (rejilla fija)
Todas las páginas de contenido usan la misma rejilla, con márgenes y posiciones idénticos:
1. **Indicador de sección (arriba, izquierda):** las 7 secciones de la agenda en una barra
   horizontal discreta; la actual en verde ITAM y negrita, las demás en gris claro. Así el
   público sabe en qué parte de la presentación está.
2. **Título de acción (arriba):** una oración completa que dice *la conclusión* de la página,
   no el tema. ✗ "Calidad de datos" → ✓ "El DENUE se actualiza por lotes: sus altas no miden
   aperturas". Máximo 2 líneas (unas 15 palabras).
3. **Subtítulo opcional** que dice qué muestra la gráfica o tabla (unidades, periodo, universo).
4. **Cuerpo:** un solo mensaje, demostrado con **una** evidencia principal (gráfica, tabla o
   2-3 cifras grandes). Si se necesita texto, como máximo 3 viñetas que sostengan el título.
5. **Pie (abajo):** a la izquierda, la nota de **Fuente** obligatoria cuando hay datos ("Fuente:
   INEGI, DENUE 05/2026; Censo 2020. Análisis del equipo."); al centro, "ITAM · Aprendizaje de
   máquina · Proyecto final"; a la derecha, **número de página "n / total"**.
- **Todas las páginas van numeradas**, incluidas la portada (con el número oculto si se ve mejor
  así, pero contada), los separadores y el apéndice. En el apéndice, numeración "A1, A2…".
- El total se calcula en automático con JS; no se escribe a mano.

## 3. Buenas prácticas tipo McKinsey (obligatorias)
- **Principio de pirámide / SCR:** la historia arranca con la respuesta. El resumen ejecutivo
  (página 2-3) dice Situación → Complicación → Resolución y la recomendación principal.
- **Prueba de la lectura horizontal:** si se leen *solo los títulos* de principio a fin, deben
  contar la historia completa sin huecos. Entrega esa lista como comprobación (ver §6).
- **Una página = un mensaje.** Todo lo de la página prueba el título; lo que no lo prueba se va
  al apéndice.
- **Gráficas limpias:** sin bordes, sin 3D, sin fondos de color; sin gridlines o muy tenues;
  etiquetas de datos directas en lugar de leyendas; ejes con unidades; el dato clave resaltado
  en verde ITAM y el resto en grises. Si una figura de `reports/figures/` no cumple esto o no se
  lee a tamaño de proyección, regénerala **con código** (un script en `src/` o en el notebook
  correspondiente), nunca a mano.
- **Cifras con formato consistente:** separador de miles con coma, porcentajes sin decimales
  salvo que importen, y la misma unidad en toda la presentación.
- **Separadores de sección** al inicio de cada sección de la agenda, con la agenda completa y la
  sección actual resaltada (esto también es parte del indicador de avance).
- Sin emojis, sombras, degradados, clip-art ni animaciones; transiciones nulas o un fundido mínimo.

## 4. Estilo visual: ITAM sobrio
- Fondo **blanco** en todas las páginas de contenido. Solo la portada, los separadores y el
  cierre pueden ir en verde ITAM con texto blanco.
- Verde institucional ITAM: usa `#00553C` como **valor provisional** y verifícalo contra el
  logotipo oficial (itam.mx). Todo color va como variable CSS en `:root`.
- Neutros: texto `#1F2A24`, grises `#5F6B66` / `#B8C0BC` / `#E6EAE8`. Un solo acento apagado
  (por ejemplo dorado `#B08D3C`), solo para el dato a resaltar si el verde ya está en uso.
- Tipografía del sistema: `"Helvetica Neue", Arial, sans-serif`. Títulos en semibold; nada en
  cursiva salvo términos técnicos.

## 5. Guion: cubrir la rúbrica completa (15 min de exposición + 5 de preguntas)
Unas 15 páginas principales (aproximadamente 1 minuto cada una) más el apéndice. Las 7
secciones del indicador son las del **contenido sugerido de la rúbrica (4.3.1)**. En cada página
indica en las notas qué punto de la rúbrica cubre.

| # | Sección (indicador) | Página: título de acción tentativo | Rúbrica |
|---|---|---|---|
| 1 | — | Portada: título, 4 integrantes, curso, fecha | — |
| 2 | — | Resumen ejecutivo (SCR + recomendación) | 3.7 |
| 3 | — | Agenda (las 7 secciones) | — |
| 4 | 1 Contexto | Abrir un salón hoy se decide por intuición; los datos públicos permiten priorizar zonas | 3.1 contexto y relevancia |
| 5 | 2 Objetivos | Objetivo general, objetivos específicos y pregunta; definición de brecha; por qué ML | 3.1 |
| 6 | 3 Datos y metodología | Tres fuentes del INEGI unidas por la clave AGEB cubren 99.8 % de los salones | 3.2 fuentes y variables |
| 7 | 3 | El DENUE se actualiza por lotes: sus altas no miden aperturas (y qué hicimos al respecto) | 3.2 calidad, inconsistencias |
| 8 | 3 | Universo, faltantes, ceros y transformaciones justificadas | 3.2 / 3.3 |
| 9 | 3 | Los conteos están sobredispersos: un Poisson no alcanza, se justifica la binomial negativa | 3.3 EDA |
| 10 | 3 | Variables construidas y por qué (offset de población, tasas, etc.) | 3.3 ingeniería de variables |
| 11 | 4 Modelos | Línea base → binomial negativa → árboles: por qué cada uno e hiperparámetros | 3.4 |
| 12 | 5 Evaluación | Validación cruzada espacial por alcaldía y brecha fuera de muestra para evitar fuga | 3.5 partición, validación, leakage |
| 13 | 5 | Comparación de modelos con la métrica elegida; generalización por alcaldía | 3.5 |
| 14 | 6 Hallazgos | Mapa y ranking de AGEB con mayor brecha, con intervalo | 3.6 |
| 15 | 6 | Qué variables explican la oferta y dónde falla el modelo (equidad) | 3.6 |
| 16 | 6 | Limitaciones: qué *no* dice la brecha | 3.6 / 6 |
| 17 | 7 Conclusiones | Recomendaciones de negocio respaldadas por la evidencia + extensiones | 3.7 |
| 18 | — | Cierre / preguntas | — |
| A1… | Apéndice | Respaldo para preguntas: cifras control del ETL, `id` vs CLEE, tratamiento de ceros, detalle de la validación, H2 reformulada | defensa |

Los títulos son tentativos: redáctalos a partir de los resultados reales. Asigna cada página a
uno de los **4 integrantes** (la rúbrica exige que todos expongan) y anótalo en las notas del
orador, junto con 2-3 frases de lo que se dice y una pregunta probable del público con su respuesta.

## 6. Reglas sobre las cifras (no negociables)
- **Toda cifra sale de `reports/tablas/`** o de un artefacto generado por el código, y cada página
  con datos indica en su nota de fuente el archivo de origen. No copies cifras del reporte en PDF:
  varias están desactualizadas. Las vigentes según el repo son: universo de 2,431 AGEB urbanas;
  262 sin salones (10.8 %); 23,535 salones en 05/2026; 90 % de las altas por CLEE son
  recodificaciones; 68 altas y 0 bajas de salones entre 05/2025 y 05/2026; r = 0.9997 entre
  esas ediciones.
- El código de modelado aún no existe (`features/`, `training/`, `evaluation/` están vacíos).
  En las páginas 10 a 15 usa **marcadores visibles** (`[PENDIENTE: métrica BN vs línea base]`)
  con un estilo inconfundible (borde punteado gris). **No inventes resultados.**
- Si dos tablas se contradicen, detente y repórtalo en lugar de elegir una.

## 7. Entrega y verificación
1. **Antes de escribir el HTML**, muéstrame: (a) la lista de títulos de acción en orden (prueba
   de lectura horizontal), (b) la evidencia y la fuente de cada página y (c) el reparto de
   páginas por integrante con el tiempo estimado (que sume ≤ 15 min).
2. Con mi visto bueno, construye el HTML. Luego revisa **cada página** a 1920×1080 y 1280×720:
   nada se corta ni se desborda, la numeración "n / total" es correcta, el indicador de sección
   marca la sección correcta y el PDF impreso sale con una página por diapositiva.
3. Agrega a `README.md` una sección breve: cómo abrir la presentación y cómo exportarla a PDF.
4. Haz commit en la rama `feature/visualizacion` con un mensaje claro; **no hagas push** sin
   preguntarme.
