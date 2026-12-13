# 2. Resumen ejecutivo

**Pregunta.** ¿En qué zonas de la Ciudad de México hay menos salones de belleza de los que su perfil
demográfico haría esperar, y esa diferencia anticipa dónde abrirán nuevos negocios? Se trabajó con
los salones y peluquerías (clase SCIAN 812110) del Directorio Estadístico Nacional de Unidades
Económicas (DENUE, edición 05/2026) y con el Censo de Población y Vivienda 2020, a nivel de AGEB
urbana (2,389 AGEB con datos completos).

**Método.** Se estimó cuántos salones debería tener cada AGEB dada su población y sus características
y se comparó con los que tiene. Se probaron cuatro modelos y el mejor, un boosting con pérdida de
Poisson, se evaluó dejando fuera una alcaldía completa a la vez, de modo que cada predicción se hace
sobre una zona que el modelo no vio. Las AGEB con muchos menos salones de los esperados, más allá de
un intervalo de predicción conformal del 80 %, se llamaron *candidatas*.

**Resultados.**
- El boosting reduce la *deviance* 8.7 % frente a la línea base de salones por habitante y gana en 12 de
  las 16 alcaldías. El modelo es, en esencia, un modelo de tamaño de población: la población explica
  casi todo y las demás variables aportan poco.
- Hay 241 candidatas (10.1 % de las AGEB), 162 de ellas confirmadas por un segundo modelo. Pero el
  azar por sí solo produciría unas 239, así que *el número de candidatas no mide un déficit*. Lo
  útil es el orden por brecha y su ubicación.
- Álvaro Obregón es la única alcaldía con más candidatas de las esperables (44 frente a 19.7,
  también tras corregir por pruebas múltiples).
- Las candidatas tienden a agruparse en el territorio. Se ordenaron 51 zonas de dos o más AGEB
  contiguas; ninguna es estadísticamente excepcional, pero dos conservan todas sus AGEB incluso con
  intervalos del 95 %: una en Xochimilco y una entre Benito Juárez y Álvaro Obregón
  (@fig-zonas).
- **La brecha no anticipa aperturas** (hipótesis H2): la correlación con el cambio de salones entre
  2024 y 2025 es prácticamente cero (−0.003). El cambio en el directorio refleja sobre todo cuándo
  se actualizó el DENUE y no la entrada de negocios al mercado.

**Recomendación.** Usar la brecha como lista de visita y verificación, no como señal de oportunidad
comercial. Empezar por las zonas que persisten con intervalos más anchos y revisar en campo, o con
una segunda fuente, si el salón realmente falta o simplemente no está en el directorio.

**Qué no se afirma.** Que falte oferta en alguna zona. El modelo no ve ingreso, población flotante ni
corredores comerciales; cualquiera de ellos produciría el mismo patrón.

# 12. Conclusiones y recomendaciones

**Conclusiones.**

1. **El modelo funciona, y no por sofisticación.** Un boosting con pérdida de Poisson reduce 8.7 % la *deviance* de
   la línea base de salones por habitante en validación dejando fuera una alcaldía a la vez, y su
   ventaja es estable ante la elección de hiperparámetros (@tbl-modelos, @tbl-sensibilidad). Sin
   embargo, casi todo el poder predictivo viene de la población; las variables sociodemográficas
   restantes casi no agregan información (@tbl-efectos).
2. **H1, respaldada en sentido descriptivo.** El modelo identifica zonas con menos salones de los que
   su perfil predice y permite ordenarlas para verificarlas; no demuestra que en ellas falte
   oferta. Con intervalos al 80 % cerca de 10 % de las AGEB queda por debajo del límite
   aunque el modelo sea correcto, y el número de candidatas coincide con ese azar. Lo que sostiene la
   lista es su ranking, su confirmación por dos modelos y su agrupamiento territorial, no su
   cantidad.
3. **Hay estructura territorial moderada.** Álvaro Obregón concentra más candidatas de las esperables
   y las candidatas son vecinas entre sí más de lo que haría el azar, sobre todo con intervalos del
   80 % (@tbl-espacial). La señal se debilita con intervalos más anchos y ninguna zona individual
   es excepcional (@tbl-zonas-azar).
4. **H2 no se sostiene** con estos datos: la brecha no predice dónde aumentan
   los salones del directorio. La explicación más plausible es que el DENUE se actualiza por lotes
   (el de 2024-11 incorporó casi 9,600 salones de una vez) y por eso el cambio observado no mide
   aperturas reales.
5. **Lo que la brecha mide es, a lo sumo, una diferencia respecto del patrón de la ciudad.** No
   incorpora ingreso, rentas, competencia ni población flotante, y puede reflejar negocios que
   existen pero no están en el directorio.

**Recomendaciones.**

1. **Verificar antes de decidir.** Tratar las zonas de @tbl-zonas como lista de visita. Empezar por
   las que mantienen todas sus AGEB con intervalos del 95 % (Xochimilco; Benito Juárez y Álvaro
   Obregón) y por las dos AGEB contiguas de Iztapalapa sin ningún salón registrado, que puede ser
   un caso de omisión del directorio y es el más barato de revisar. Si la verificación confirma
   omisiones, la brecha sirve además como control de calidad del directorio.
2. **No usar la brecha como señal de oportunidad comercial** sin añadir variables de demanda y
   competencia que este análisis no tiene (ingreso, rentas, flujo de personas, giros relacionados).
3. **Reportar siempre el ranking y el nivel de confianza**, no el conteo de candidatas, y mostrar
   que la lista nunca es mejor que lo que el intervalo permite afirmar.
4. **Mejoras prioritarias:** incorporar población flotante y variables de vecindad, y
   validar con una segunda fuente (visitas de campo o directorios alternativos) una muestra de las
   candidatas robustas. Es lo que permitiría separar déficit de oferta de sub-registro.