<!--
Borrador de las secciones 9, 10, 11 y 13 del reporte (Quarto). Todas las cifras salen de
reports/tablas/ (corrida del 12-dic-2026 sobre el universo de etl.universo). Si se vuelve a correr
el modelo, hay que actualizar las cifras. Las referencias usan las claves de referencias.bib.
Los números de figura y tabla los asigna Quarto con las etiquetas {#tbl-...} y {#fig-...}.
-->

# 9. Estrategia de evaluación y validación

**Problema y variable objetivo.** Para cada AGEB urbana de la Ciudad de México se modela el número
de salones de belleza (clase SCIAN 812110) registrados en la edición 05/2026 del DENUE a partir de
características sociodemográficas del Censo 2020. Se trata de un conteo no negativo, con exceso de
varianza y una proporción pequeña de ceros (9.7 % de las AGEB del modelo), por lo que los modelos
usan familias de conteo (Poisson, binomial negativa) y no mínimos cuadrados.

**Universo.** El universo parte de las 2,431 AGEB urbanas que tienen a la vez datos del Censo 2020 y
polígono en el Marco Geoestadístico. Se excluyen 17 AGEB sin población (exposición cero) y 25 con
al menos una variable explicativa faltante (23 con valores suprimidos por confidencialidad y 2 con
denominadores no disponibles), de modo que el modelo se ajusta con **2,389 AGEB** (2,431 − 17 − 25). Las AGEB sin salones se conservan con conteo cero: son ceros reales del
directorio, no datos faltantes.

**Métricas.** La métrica principal es la *deviance* de Poisson promedio por AGEB, que es la pérdida
natural de un modelo de conteo y penaliza los errores relativos al nivel esperado; se acompaña del
error absoluto medio (MAE), que se lee directamente en salones por AGEB.

**Partición y prevención de fuga.** Las AGEB vecinas se parecen entre sí, así que un esquema de
validación cruzada aleatorio dejaría vecinas en entrenamiento y prueba y sobrestimaría el
desempeño [@roberts2017]. Se usa validación cruzada *dejando fuera una alcaldía* (16 pliegues):
cada alcaldía se predice con un modelo que no vio ninguna de sus AGEB. Las variables explicativas
provienen únicamente del Censo 2020; ninguna variable del DENUE entra como explicativa, de modo que
el conteo objetivo no puede filtrarse a las variables. Los hiperparámetros del boosting se fijaron
de antemano en valores conservadores (profundidad 3, tasa de aprendizaje 0.05, 300 iteraciones, 20
observaciones mínimas por hoja) y no se ajustaron contra los resultados de validación; la
sensibilidad a esa elección se reporta en la sección 10 (@tbl-sensibilidad).

**Modelos comparados.** (i) *Línea base*: tasa de salones por habitante, calculada en
entrenamiento y aplicada a la población de la AGEB; (ii) regresión binomial negativa
[@hilbe2011; @cameron2013] con las variables estandarizadas; (iii) *gradient boosting* con pérdida
de Poisson [@friedman2001] (implementación de scikit-learn, @pedregosa2011); (iv) modelo *hurdle*
[@mullahy1986], que combina la probabilidad de tener al menos un salón (regresión logística) con el
número esperado dado que hay al menos uno (boosting de Poisson).

**Incertidumbre.** Los intervalos se construyen con *split conformal prediction*
[@vovk2005; @lei2018; @angelopoulos2023]. Para cada AGEB se calcula el residuo escalado
$s = (y-\mu)/\sqrt{\mu+1}$ con las predicciones fuera de muestra; los cuantiles de $s$ que definen
el intervalo al 80 % de una alcaldía se calculan **solo con las otras 15**, de modo que ninguna
alcaldía participa en su propia calibración y la cobertura reportada es honesta.

# 10. Resultados y comparación de modelos

**Comparación global.** @tbl-modelos muestra el desempeño fuera de muestra. El boosting con pérdida
de Poisson obtiene la menor *deviance* (4.894) y reduce en 8.7 % la de la línea base (5.358); la
binomial negativa y el *hurdle* quedan entre ambos. El *hurdle* no supera al boosting simple, así
que el exceso de ceros no justifica una estructura de dos partes.

| Modelo                          | Deviance de Poisson | MAE (salones por AGEB) |
| ------------------------------- | ------------------- | ---------------------- |
| Gradient boosting (Poisson)     | 4.894               | 5.155                  |
| Hurdle (logística + boosting)   | 5.016               | 5.198                  |
| Binomial negativa               | 5.044               | 5.328                  |
| Tasa por habitante (línea base) | 5.358               | 5.443                  |

: Desempeño fuera de muestra, validación dejando fuera una alcaldía (2,389 AGEB). Fuente:
`reports/tablas/cv_modelos.csv`. {#tbl-modelos}

**Sensibilidad a los hiperparámetros.** Para saber si la ventaja del boosting depende de la
configuración fija, se repitió la misma validación (16 pliegues) con una malla de profundidad
(2, 3, 4) y número de iteraciones (150, 300, 500), manteniendo tasa de aprendizaje y observaciones
por hoja (@tbl-sensibilidad). Las nueve configuraciones superan a la línea base en *deviance*
(4.84 a 5.15 frente a 5.36) y en MAE (5.14 a 5.22 frente a 5.44); ocho de nueve superan también a
la binomial negativa en *deviance* (5.04). La configuración usada (profundidad 3, 300 iteraciones,
4.894) queda a 0.055 (1.1 %) de la mejor de la malla (profundidad 2, 300 iteraciones, 4.839), y el
desempeño empeora con árboles más profundos y más iteraciones, señal de sobreajuste. No se cambió
la configuración a la mejor de la malla, porque elegirla con esta misma validación sesgaría a la
baja el error reportado; la tabla solo muestra que la conclusión no depende de esa elección.

| Profundidad | Iteraciones | Deviance de Poisson | MAE       |
| ----------- | ----------- | ------------------- | --------- |
| 2           | 150         | 4.857               | 5.189     |
| 2           | 300         | 4.839               | 5.140     |
| 2           | 500         | 4.875               | 5.145     |
| 3           | 150         | 4.861               | 5.162     |
| **3**       | **300**     | **4.894**           | **5.155** |
| 3           | 500         | 4.966               | 5.160     |
| 4           | 150         | 4.922               | 5.192     |
| 4           | 300         | 4.996               | 5.195     |
| 4           | 500         | 5.146               | 5.217     |

: Sensibilidad del boosting a la profundidad y al número de iteraciones, validación dejando fuera
una alcaldía (2,389 AGEB). En negritas, la configuración usada. Línea base: 5.358 / 5.443;
binomial negativa: 5.044 / 5.328. Fuente: `reports/tablas/sensibilidad_boosting.csv`.
{#tbl-sensibilidad}

**Heterogeneidad por alcaldía.** La mejora no es uniforme. El boosting supera a la línea base en 12
de las 16 alcaldías (y a la binomial negativa en 9); queda por debajo de la línea base en Coyoacán,
Cuajimalpa, Iztapalapa y Tlalpan, donde la diferencia es pequeña (@fig-modelos). El error es mucho mayor en el
centro: la *deviance* del boosting es 8.64 en Cuauhtémoc y 7.70 en Miguel Hidalgo, frente a 2.88 en
Iztacalco o 3.25 en Milpa Alta (@tbl-alcaldias). En esas alcaldías es plausible que la demanda no
dependa solo de la población residente (población flotante, empleo, turismo), que el Censo no
captura.

![Desempeño por modelo, global (izquierda) y por alcaldía (derecha), validación dejando fuera una
alcaldía. El boosting es el mejor modelo global; la tasa por habitante lo supera en Coyoacán,
Cuajimalpa, Iztapalapa y Tlalpan. Fuente: `reports/tablas/cv_modelos.csv` y
`cv_por_alcaldia.csv`.](../figuras/fig_modelos.png){#fig-modelos}

**Calibración de los intervalos.** Con cobertura nominal de 80 %, la cobertura empírica global es
**79.7 %** (@tbl-alcaldias). Por alcaldía va de 71.0 % (Cuajimalpa, 31 AGEB) a 88.5 % (Magdalena
Contreras, 52 AGEB). El subcubrimiento más relevante es Álvaro Obregón (72.6 %, 197 AGEB): ahí los
intervalos son demasiado estrechos y la proporción de candidatas está probablemente inflada
(@fig-cobertura).

![Cobertura empírica del intervalo conformal al 80 % por alcaldía; en naranja, las que quedan más
de cinco puntos por debajo de la nominal. Fuente:
`reports/tablas/cobertura_conformal.csv`.](../figuras/fig_cobertura.png){#fig-cobertura}

**Brecha y candidatas.** La *brecha* de una AGEB es el número esperado de salones menos el
observado. Una AGEB es *candidata* si lo observado queda por debajo del límite inferior del
intervalo al 80 % y es *robusta* si, además, la binomial negativa coincide. Se identifican 241
candidatas (10.1 % de las AGEB) y 162 robustas. @tbl-alcaldias y @fig-mapa muestran su
distribución, @fig-esperado-observado compara lo esperado con lo observado y @tbl-top lista las
diez AGEB robustas con mayor brecha.

| Alcaldía            | AGEB      | Deviance boosting | Deviance línea base | Cobertura 80 % | Candidatas | Robustas | % candidatas |
| ------------------- | --------- | ----------------- | ------------------- | -------------- | ---------- | -------- | ------------ |
| Álvaro Obregón      | 197       | 5.17              | 5.72                | 72.6 %         | 44         | 35       | 22.3         |
| Azcapotzalco        | 102       | 4.95              | 6.02                | 78.4 %         | 16         | 13       | 15.7         |
| Gustavo A. Madero   | 300       | 4.58              | 5.23                | 79.0 %         | 42         | 24       | 14.0         |
| Miguel Hidalgo      | 117       | 7.70              | 10.80               | 76.9 %         | 15         | 7        | 12.8         |
| Tlalpan             | 205       | 4.40              | 4.32                | 80.5 %         | 26         | 12       | 12.7         |
| Coyoacán            | 155       | 5.13              | 4.79                | 79.4 %         | 19         | 18       | 12.3         |
| Benito Juárez       | 102       | 3.37              | 3.93                | 85.3 %         | 11         | 6        | 10.8         |
| Iztacalco           | 107       | 2.88              | 2.94                | 86.0 %         | 11         | 8        | 10.3         |
| Xochimilco          | 119       | 5.11              | 6.24                | 85.7 %         | 10         | 6        | 8.4          |
| Venustiano Carranza | 146       | 4.10              | 4.67                | 83.6 %         | 12         | 9        | 8.2          |
| Cuajimalpa          | 31        | 7.79              | 7.36                | 71.0 %         | 2          | 2        | 6.5          |
| Magdalena Contreras | 52        | 3.80              | 4.81                | 88.5 %         | 3          | 2        | 5.8          |
| Milpa Alta          | 42        | 3.25              | 3.44                | 88.1 %         | 2          | 2        | 4.8          |
| Iztapalapa          | 453       | 4.52              | 4.30                | 77.7 %         | 20         | 12       | 4.4          |
| Cuauhtémoc          | 152       | 8.64              | 9.64                | 76.3 %         | 5          | 5        | 3.3          |
| Tláhuac             | 109       | 3.68              | 3.91                | 83.5 %         | 3          | 1        | 2.8          |
| **Total**           | **2,389** | **4.89**          | **5.36**            | **79.7 %**     | **241**    | **162**  | **10.1**     |

: Desempeño, cobertura de los intervalos y candidatas por alcaldía. Fuentes:
`reports/tablas/cv_por_alcaldia.csv`, `cobertura_conformal.csv` y `brecha_agebs.csv`.
{#tbl-alcaldias}

![Brecha por AGEB (izquierda) y AGEB candidatas (derecha). Fuente: elaboración propia con DENUE
05/2026, Censo 2020 y Marco Geoestadístico (INEGI). Versión interactiva en
`reports/mapa/mapa_brecha.html`.](../mapa/mapa_brecha.png){#fig-mapa}

![Salones esperados (modelo) y observados (DENUE) por AGEB. La línea punteada marca igualdad; las
candidatas quedan por debajo de ella. Fuente: `reports/tablas/brecha_agebs.csv`.
](../figuras/fig_esperado_observado.png){#fig-esperado-observado}

| #   | AGEB          | Alcaldía            | Observados | Esperados | Intervalo 80 % | Brecha |
| --- | ------------- | ------------------- | ---------- | --------- | -------------- | ------ |
| 1   | 0901300011169 | Xochimilco          | 5          | 23.8      | 13.2 – 38.5    | 18.8   |
| 2   | 0901000011699 | Álvaro Obregón      | 11         | 28.4      | 17.2 – 44.9    | 17.4   |
| 3   | 0901300011031 | Xochimilco          | 4          | 20.9      | 10.9 – 34.6    | 16.9   |
| 4   | 0901000011716 | Álvaro Obregón      | 7          | 22.4      | 12.5 – 37.1    | 15.4   |
| 5   | 0901400010191 | Benito Juárez       | 4          | 19.4      | 9.8 – 33.0     | 15.4   |
| 6   | 0901000011580 | Álvaro Obregón      | 5          | 20.3      | 10.8 – 34.3    | 15.3   |
| 7   | 0901400010971 | Benito Juárez       | 1          | 15.4      | 6.8 – 27.6     | 14.4   |
| 8   | 0901700011312 | Venustiano Carranza | 3          | 17.3      | 8.2 – 29.8     | 14.3   |
| 9   | 0901200011621 | Tlalpan             | 2          | 16.1      | 7.4 – 28.6     | 14.1   |
| 10  | 0901400011024 | Benito Juárez       | 6          | 20.1      | 10.4 – 33.9    | 14.1   |

: Las diez AGEB robustas con mayor brecha. Fuente: `reports/tablas/brecha_agebs.csv`. {#tbl-top}

**Robustez de la lista de candidatas.** Como alrededor de 10 % de las AGEB queda bajo el límite
inferior por azar, se contrastó la lista contra lo que produciría el azar. @tbl-niveles repite el
ejercicio con intervalos al 80, 90 y 95 %: en los tres el número de candidatas coincide con el
esperado por azar (por ejemplo 241 frente a 238.9 al 80 %). Eso es en parte consecuencia de la
calibración conformal, que fija la proporción de observaciones fuera del intervalo, y por sí solo no
descarta que existan déficits; la pregunta informativa es si las candidatas se *concentran*.
@fig-concentracion compara, por alcaldía, las candidatas con las esperadas por azar mediante una
prueba binomial unilateral con corrección de Benjamini-Hochberg entre las 16 alcaldías.

| Nivel del intervalo | Candidatas | Esperadas por azar | Exceso | Robustas |
| ------------------- | ---------- | ------------------ | ------ | -------- |
| 80 %                | 241        | 238.9              | +2.1   | 162      |
| 90 %                | 121        | 119.5              | +1.5   | 68       |
| 95 %                | 56         | 59.7               | −3.7   | 25       |

: Candidatas frente a las esperadas por azar según el nivel del intervalo (2,389 AGEB). Fuente:
`reports/tablas/candidatas_por_nivel.csv`. {#tbl-niveles}

Al 80 %, solo Álvaro Obregón tiene más candidatas de las esperadas tras la corrección (44 frente a
19.7; razón 2.2; q < 0.001). Azcapotzalco (16 frente a 10.2) y Gustavo A. Madero (42 frente a 30.0)
parecen elevadas sin corrección (p = 0.047 y 0.017) pero dejan de serlo con ella (q = 0.25 y 0.13).
Al 95 %, ninguna alcaldía resulta significativa tras la corrección; Álvaro Obregón conserva la razón
más alta entre las grandes (11 frente a 4.9; q = 0.18). En sentido contrario, Iztapalapa, Cuauhtémoc
y Tláhuac tienen menos candidatas de las esperadas (20 frente a 45.3, 5 frente a 15.2 y 3 frente a
10.9).

![Candidatas por alcaldía (% de las AGEB) frente a lo esperado por azar, intervalos al 80 %. En
naranja, las que superan el azar con q < 0.05 tras la corrección por pruebas múltiples. Fuente:
`reports/tablas/concentracion_alcaldias.csv`.](../figuras/fig_concentracion.png){#fig-concentracion}

También se revisó si la brecha se confunde con un sub-registro del directorio, que sería más probable
en zonas de menor escolaridad o menor acceso a internet. @fig-cuartiles muestra que las candidatas
no se concentran ahí: el porcentaje de candidatas es 7.5 % en el cuartil de menor escolaridad y
12.7 % en el de mayor, y 8.7 % frente a 12.1 % según el acceso a internet. Por población el patrón es
otro: 4.2 % en el cuartil de AGEB más pequeñas y entre 10.2 % y 13.4 % en los demás. En las más
pequeñas casi no puede haber candidatas porque el límite inferior se recorta en cero, y en las más
grandes la proporción (13.4 %) supera a la nominal, señal de que los intervalos son algo estrechos
ahí.

Al revisar los mapas de zonas surgió la sospecha de que las candidatas se concentraran en AGEB
extensas o poco densas, que el modelo no distingue porque solo usa población. Los datos no la
respaldan: el porcentaje de candidatas es 8.7 % en el cuartil de menor superficie y 11.6 % en el de
mayor, y por densidad va de 8.9 % en el cuartil menos denso a 12.7 % en el más denso, es decir, en
sentido contrario al de la sospecha. Las correlaciones de la brecha relativa con superficie
(−0.14) y densidad (0.04) son débiles. Las AGEB extensas se ven grandes en el mapa, pero no tienen
más candidatas que las demás.

![Porcentaje de AGEB candidatas por cuartil de escolaridad, acceso a internet, población, superficie y densidad. La línea
punteada es el 10 % esperado por azar. Fuente:
`reports/tablas/candidatas_por_cuartil.csv`.](../figuras/fig_cuartiles.png){#fig-cuartiles}

**Estructura espacial.** El modelo no usa información de vecindad, así que se revisó si sus residuos
y las candidatas se agrupan en el territorio (@tbl-espacial). Con AGEB contiguas como vecinas (5.8
vecinos en promedio), el I de Moran de los residuos es 0.18, y 0.13 al descontar las diferencias
entre alcaldías (permutando dentro de cada una). Además, con intervalos al 80 % las candidatas son
vecinas entre sí más de lo esperable: 117 pares de candidatas contiguas frente a 86.9 esperados al
barajar dentro de cada alcaldía (z = 3.5), y 62 pares de robustas frente a 42.7 (z = 3.1). La señal
se debilita al endurecer el umbral: con intervalos al 90 % son 33 pares frente a 23.2 (p = 0.034) y
al 95 %, 9 frente a 5.2 (p = 0.071). Como se hicieron muchas pruebas, los valores p entre 0.03 y 0.07
se leen como indicios y no como hallazgos. En resumen, las candidatas no son un conjunto aleatorio
de AGEB, pero la agrupación es moderada y no distingue entre un déficit de oferta y factores
omitidos que también varían de forma suave en el territorio (ingreso, corredores comerciales,
población flotante).

| Estadístico                       | Referencia de azar      | Observado | Esperado por azar | z    | p       |
| --------------------------------- | ----------------------- | --------- | ----------------- | ---- | ------- |
| I de Moran de los residuos        | Entre todas las AGEB    | 0.177     | −0.001            | 14.8 | ≤ 0.001 |
| I de Moran de los residuos        | Dentro de cada alcaldía | 0.133     | −0.007            | 10.8 | ≤ 0.001 |
| Pares de candidatas vecinas, 80 % | Entre todas las AGEB    | 117       | 70.9              | 5.7  | ≤ 0.001 |
| Pares de candidatas vecinas, 80 % | Dentro de cada alcaldía | 117       | 86.9              | 3.5  | 0.003   |
| Pares de candidatas vecinas, 90 % | Dentro de cada alcaldía | 33        | 23.2              | 2.1  | 0.034   |
| Pares de candidatas vecinas, 95 % | Dentro de cada alcaldía | 9         | 5.2               | 1.8  | 0.071   |
| Pares de robustas vecinas, 80 %   | Dentro de cada alcaldía | 62        | 42.7              | 3.1  | 0.003   |
| Pares de robustas vecinas, 90 %   | Dentro de cada alcaldía | 7         | 7.7               | −0.3 | 0.656   |
| Pares de robustas vecinas, 95 %   | Dentro de cada alcaldía | 3         | 0.8               | 2.5  | 0.039   |

: Estructura espacial de los residuos y de las candidatas (2,388 AGEB con al menos un vecino;
999 permutaciones, por lo que el menor p alcanzable es 0.001). El I de Moran no depende del umbral.
Fuente: `reports/tablas/autocorrelacion_espacial.csv` (80 %), `_n90.csv` y `_n95.csv`.
{#tbl-espacial}

**Zonas prioritarias de verificación.** Para convertir las candidatas en una lista de lugares a
visitar, se agruparon las candidatas contiguas en *zonas* (dos o más AGEB conectadas) y se ordenaron
por su brecha total, es decir, los salones esperados menos los observados en toda la zona
(@tbl-zonas y @fig-zonas). La tabla indica además cuántas AGEB de cada zona siguen siendo candidatas
con intervalos al 90 % y al 95 %, que sirve como medida de confianza. Hay 51 zonas con 154 AGEB;
@tbl-zonas-azar las compara con lo que produciría el azar dentro de cada alcaldía. Hay más AGEB en
zonas de las esperables (154 frente a 121; p = 0.001), pero el número de zonas apenas excede al
azar (51 frente a 42.7; p = 0.034) y la zona más grande (8 AGEB) no es mayor que la esperada
(9.1; p = 0.67). Por tanto, ninguna zona es estadísticamente excepcional por sí sola: la lista sirve
para ordenar la verificación, no para señalar focos significativos.

| Zona | Alcaldía                         | AGEB | Robustas | Cand. 90 % | Cand. 95 % | Obs. | Esp.  | Brecha total | Brecha por AGEB | Población |
| ---- | -------------------------------- | ---- | -------- | ---------- | ---------- | ---- | ----- | ------------ | --------------- | --------- |
| Z01  | Álvaro Obregón                   | 8    | 7        | 6          | 3          | 28   | 107.0 | 79.0         | 9.9             | 40,063    |
| Z02  | Tlalpan                          | 7    | 3        | 4          | 1          | 28   | 95.4  | 67.4         | 9.6             | 36,518    |
| Z03  | Miguel Hidalgo / Álvaro Obregón  | 7    | 5        | 1          | 0          | 22   | 77.4  | 55.4         | 7.9             | 28,614    |
| Z04  | Azcapotzalco / Gustavo A. Madero | 6    | 6        | 3          | 1          | 20   | 74.2  | 54.2         | 9.0             | 27,650    |
| Z05  | Álvaro Obregón                   | 5    | 3        | 2          | 1          | 35   | 86.8  | 51.8         | 10.4            | 32,006    |
| Z06  | Venustiano Carranza              | 6    | 4        | 2          | 0          | 24   | 75.0  | 51.0         | 8.5             | 26,207    |
| Z07  | Coyoacán                         | 5    | 4        | 4          | 1          | 2    | 45.7  | 43.7         | 8.7             | 13,568    |
| Z08  | Benito Juárez / Álvaro Obregón   | 4    | 3        | 4          | 4          | 4    | 47.4  | 43.4         | 10.8            | 12,043    |
| Z09  | Xochimilco                       | 3    | 3        | 3          | 3          | 10   | 53.0  | 43.0         | 14.3            | 22,017    |
| Z10  | Iztacalco                        | 4    | 2        | 1          | 0          | 30   | 71.5  | 41.5         | 10.4            | 24,004    |

: Las diez zonas de mayor brecha total (candidatas al 80 %). "Cand. 90 %" y "Cand. 95 %" cuentan las
AGEB de la zona que también son candidatas con intervalos más anchos. Fuente:
`reports/tablas/zonas_prioritarias.csv`. {#tbl-zonas}

![Zonas de verificación prioritaria. Las AGEB de las zonas se colorean según la confianza: salmón,
candidatas con intervalos al 80 %; rojo, también al 90 %; guinda, también al 95 %. Se numeran las
diez zonas de mayor brecha total. Las candidatas aisladas, que no forman zona, no se colorean. El tamaño en el mapa depende de la superficie de cada AGEB, no de su importancia. Fuente: `reports/figuras/fig_zonas.png`.](../figuras/fig_zonas.png){#fig-zonas}

| Estadístico             | 80 %: observado | 80 %: azar        | 90 %: observado | 90 %: azar       | 95 %: observado | 95 %: azar      |
| ----------------------- | --------------- | ----------------- | --------------- | ---------------- | --------------- | --------------- |
| Número de zonas         | 51              | 42.7 (p = 0.034)  | 18              | 15.8 (p = 0.27)  | 6               | 4.3 (p = 0.23)  |
| AGEB en zonas           | 154             | 120.7 (p = 0.001) | 48              | 37.6 (p = 0.059) | 15              | 9.4 (p = 0.074) |
| Tamaño de la zona mayor | 8               | 9.1 (p = 0.67)    | 6               | 4.4 (p = 0.14)   | 4               | 2.6 (p = 0.096) |

: Zonas observadas frente a las esperadas por azar al permutar las candidatas dentro de cada
alcaldía (999 permutaciones). Fuente: `reports/tablas/zonas_vs_azar.csv`, `_n90.csv` y `_n95.csv`.
{#tbl-zonas-azar}

Dos zonas se mantienen completas en los tres niveles: la de Benito Juárez y Álvaro Obregón (Z08,
4 de 4 AGEB candidatas al 95 %, con 4 salones observados frente a 47.4 esperados) y la de Xochimilco
(Z09, 3 de 3; 10 observados frente a 53.0). Al 95 % quedan solo seis zonas, entre ellas dos AGEB
contiguas de Iztapalapa sin ningún salón registrado (0 observados frente a 22.4 esperados) con
12,506 habitantes. Un caso así puede deberse a una omisión del directorio o a un uso de suelo
particular, y por eso es de los más baratos de verificar. Como la brecha total favorece a las zonas
con más AGEB, se incluye también la brecha por AGEB: por ese criterio Xochimilco (14.3) y la zona
de Benito Juárez (Z11 de la tabla completa, 13.6) pasan al frente.

# 11. Interpretación y discusión

**Qué explica el modelo.** @tbl-efectos y @fig-importancia resumen la binomial negativa, con variables estandarizadas:
cada columna es el factor por el que se multiplica el número esperado de salones al aumentar la
variable una desviación estándar. La población (en logaritmo) es, por mucho, lo más importante:
una desviación estándar adicional multiplica por 2.12 el conteo esperado. La importancia por
permutación en el boosting coincide: al barajar la población, la *deviance* sube 5.84, frente a 1.26
para el porcentaje de población de 60 años o más y a 0.21 o menos para las demás. En conjunto, el
modelo es esencialmente un modelo de tamaño de población con un ajuste por estructura de edad; las
demás variables aportan poco y no deben leerse como hallazgos sustantivos independientes.
(El signo negativo de la proporción de mujeres, 0.82, convive con el positivo de la población de
60 años o más y probablemente refleja colinealidad entre ambas, por lo que no se interpreta.)

| Variable (por desviación estándar)      | Factor | IC 95 %       | Importancia por permutación |
| --------------------------------------- | ------ | ------------- | --------------------------- |
| Población total (log)                   | 2.123  | 2.036 – 2.214 | 5.84                        |
| % población de 60 años o más            | 1.397  | 1.282 – 1.522 | 1.26                        |
| % población de 18 años o más            | 1.217  | 1.099 – 1.349 | 0.15                        |
| Tasa de población económicamente activa | 1.139  | 1.084 – 1.197 | 0.13                        |
| % población ocupada                     | 1.102  | 1.060 – 1.146 | 0.21                        |
| Grado promedio de escolaridad           | 0.974  | 0.876 – 1.083 | 0.08                        |
| % viviendas con automóvil               | 0.942  | 0.877 – 1.011 | 0.07                        |
| % viviendas con internet                | 0.896  | 0.815 – 0.984 | 0.18                        |
| % población femenina                    | 0.820  | 0.772 – 0.870 | 0.19                        |

: Efectos de la binomial negativa e importancia por permutación en el boosting. Fuentes:
`reports/tablas/efectos_binomial_negativa.csv` e `importancia_permutacion_gb.csv`. {#tbl-efectos}

![Importancia por permutación del boosting (izquierda) y efectos de la binomial negativa por
desviación estándar con IC de 95 % (derecha). Fuente:
`reports/tablas/importancia_permutacion_gb.csv` y
`efectos_binomial_negativa.csv`.](../figuras/fig_importancia.png){#fig-importancia}

**Cómo leer las candidatas.** Con intervalos al 80 % de colas simétricas, aun un modelo perfecto
dejaría alrededor de 10 % de las AGEB por debajo del límite inferior. Las 241 candidatas (10.1 %)
coinciden con las 239 esperadas por azar, y lo mismo ocurre al 90 % y 95 % (@tbl-niveles), de modo
que el *número* de candidatas no mide el déficit de oferta. Lo informativo es el *ranking* por
brecha, la coincidencia de dos modelos (candidatas robustas) y la concentración geográfica. En este
último punto solo hay una señal colectiva: Álvaro Obregón, con 44 candidatas frente a 19.7
esperadas (q < 0.001 al 80 %). Su subcubrimiento (72.6 %) viene casi por completo de la cola
inferior, es decir, el modelo sobreestima ahí; con intervalos al 95 % la diferencia ya no es
significativa tras la corrección (q = 0.18). Con estos datos no se puede distinguir si se trata de un
déficit de oferta o de características de la alcaldía que el Censo no captura (relieve, economía
informal). En el resto de las alcaldías el *número* de candidatas es compatible con el azar, y
Iztapalapa, Cuauhtémoc y Tláhuac tienen más salones de los que su población haría esperar. Sin
embargo, dentro de las alcaldías las candidatas tienden a agruparse en el espacio (@tbl-espacial):
al 80 % son vecinas entre sí más de lo que haría el azar, aunque esa señal se debilita con
intervalos más anchos, y los residuos del modelo muestran autocorrelación (I de Moran 0.13 a
0.18). Eso indica que la lista tiene estructura local y no es solo ruido, pero no permite concluir
que falte oferta, porque cualquier factor omitido con variación territorial suave produciría el
mismo patrón. Tampoco hay zonas individuales estadísticamente excepcionales (@tbl-zonas-azar). Las
pruebas por alcaldía suponen independencia entre AGEB, por lo que sus valores p son optimistas. En
consecuencia, la brecha sirve para *priorizar la verificación*: las zonas de @tbl-zonas, y dentro de
ellas las AGEB que siguen siendo candidatas con intervalos más anchos, son los lugares más
sensatos para empezar. No es evidencia de que falte oferta.

**Hallazgo negativo (H2).** Se evaluó si la brecha calculada con el directorio de 05/2024 anticipa
dónde crecería el número de salones hacia 05/2025 (3,030 altas netas entre las 2,389 AGEB). No lo
hace: la correlación de Spearman entre la brecha y el cambio es −0.003, y el cambio medio es casi
igual en el cuartil de mayor brecha (1.24 salones) que en el resto (1.28). Un criterio ingenuo
(priorizar las AGEB con pocos salones) tampoco funciona (Spearman −0.118). La explicación más
probable es que el cambio observado en el directorio refleja sobre todo cuándo se actualizó el
DENUE y no la entrada de negocios al mercado: el lote de 2024-11 incorporó 9,632 salones
procedentes del Censo Económico 2024 de una sola vez, justo dentro de esa ventana. Por ello la
brecha se interpreta como una **hipótesis para revisar en campo y no como evidencia de una
oportunidad de mercado**.

# 13. Limitaciones y posibles extensiones

1. **Desfase temporal.** Las variables explicativas son del Censo 2020 y la variable objetivo es del
   DENUE 05/2026; la población pudo cambiar en seis años. Es un desfase de medición, no una fuga.
2. **Demanda solo residencial.** El Censo describe a los residentes, no a quienes trabajan, transitan
   o visitan una zona; el error es mayor justo en Cuauhtémoc y Miguel Hidalgo.
3. **El directorio no es el mercado.** El DENUE puede omitir o tardar en registrar negocios
   informales y pequeños, y sus actualizaciones llegan por lotes (H2). Un salón ausente del
   directorio aparece como "brecha" sin serlo. Las candidatas no se concentran en AGEB de baja
   escolaridad ni de menor acceso a internet (@fig-cuartiles), pero esas variables son proxies
   imperfectos del sub-registro.
4. **Brecha no es oportunidad.** El modelo no incluye ingreso, rentas, competencia en giros
   relacionados ni costos, y la brecha compara contra el patrón promedio de la ciudad, no contra un
   óptimo. Las candidatas son un criterio para priorizar visitas de campo.
5. **Intervalos.** La conformal garantiza cobertura marginal, no condicional a cada alcaldía
   (71 % a 88 %), los intervalos son algo estrechos en las AGEB más grandes (13.4 % de candidatas en
   el cuartil de mayor población frente a 10 % nominal), y las AGEB vecinas no son independientes
   (I de Moran de los residuos de 0.13 a 0.18, @tbl-espacial), por lo que los valores p de las
   pruebas por alcaldía son optimistas; la regla de "robusta" es heurística.
6. **Hiperparámetros fijos.** No se hizo búsqueda de hiperparámetros: se fijaron de antemano y la
   malla de @tbl-sensibilidad solo muestra que el resultado es estable ante ellos (el error varía
   1.1 % entre la configuración usada y la mejor de la malla). Con tan pocas AGEB por alcaldía, una
   búsqueda con validación anidada sería una extensión razonable.
7. **Exclusiones.** Se excluyen 17 AGEB sin población y 25 con alguna variable explicativa faltante:
   23 de las 24 que el Censo marca con valores suprimidos (la restante tiene completas las variables
   del modelo y se conserva) y 2 que no están marcadas pero carecen de viviendas particulares
   habitadas o de población ocupada para calcular las proporciones (ambas sin salones). Además, 37
   salones del DENUE (0.16 %) caen fuera del universo por estar en localidades rurales o sin Censo.
8. **Extensiones.** Variables de vecindad o un modelo espacial, población flotante a partir de otros
   giros del DENUE o de movilidad, validación en campo de las candidatas robustas, y repetir el
   análisis para otros giros.

