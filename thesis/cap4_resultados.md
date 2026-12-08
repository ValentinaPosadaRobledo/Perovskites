<!--
Tesis de maestría — Capítulo 4 (borrador, F6.4): Resultados. Por ahora solo la sección de H3
(completada el 2026-12-07); las demás se traducen y amplían desde paper/manuscript/03_results.md.
Cifras de results/f4_2_stats/informe_h3.md (commit 3fec784). Figuras: versiones *_es.
-->

# Capítulo 4. Resultados

Todos los resultados de este capítulo son de validación cruzada sobre el train pool (924
composiciones, 193 positivas) con diez semillas. El conjunto de prueba externo congelado no se ha
abierto.

## 4.1 Sobreestimación de la partición aleatoria (H1)

*[Pendiente: versión en español y ampliada de la Sección 3.1 del artículo.]*

## 4.2 No inferioridad frente al factor de tolerancia τ (H2)

*[Pendiente: versión en español y ampliada de la Sección 3.2 del artículo.]*

## 4.3 Modelo de grafos y procedencia de la estructura (H3)

### 4.3.1 Resultado confirmatorio (criterio A)

Con las estructuras perovskita de Materials Project, el modelo de grafos recupera el 93,5 % de las
positivas en la partición aleatoria a la misma tasa de predicción positiva que el modelo
composicional, una ventaja de +0,040 sobre él (Figura 4.x, panel a). Esa ventaja **no** se reduce
al exigir extrapolación: baja a +0,005 al reservar un elemento A y a −0,019 al reservar un elemento
B, pero sube a +0,054 al reservar una familia del elemento B y a +0,065 al reservar un clúster
químico.

| Esquema | Ventaja del grafo sobre el PU | D | IC 95 % | p (Holm) | ¿Cumple? |
|---|---|---|---|---|---|
| Aleatorio | +0,040 | — | — | — | — |
| Por elemento A | +0,005 | +0,035 | [−0,009; +0,087] | 0,35 | No |
| Por elemento B | −0,019 | +0,059 | [+0,008; +0,119] | 0,10 | No |
| Por familia de B | +0,054 | −0,014 | [−0,100; +0,070] | 0,73 | No |
| Por clúster | +0,065 | −0,025 | [−0,073; +0,030] | 0,70 | No |

D es la ventaja en la partición aleatoria menos la ventaja en cada esquema, por composición
positiva, con intervalos de bootstrap jerárquico (B = 10 000) y valores p corregidos por Holm. El
criterio preregistrado (D > 0 con p de Holm < 0,05) no se cumple en ningún esquema: **H3 no se
sostiene**. Es un resultado nulo y se informa como tal. Por elemento B la ventaja sí se reduce
(intervalo por encima de cero), pero la diferencia no supera la corrección por comparaciones
múltiples.

### 4.3.2 Control de procedencia

La línea base que solo ve el grupo espacial y el sistema cristalino no tiene ventaja sobre el
modelo composicional en la partición aleatoria (−0,003; un −7 % de la ventaja del grafo). Por eso
**la regla preregistrada de procedencia no se activa**: la ventaja del grafo no se atribuye, según
esa regla, a la procedencia de la estructura.

La estructura, sin embargo, informa por sí sola. Con solo la simetría se alcanza una TPR de 0,896
en la partición aleatoria, con P(ŷ = 1 | U) = 0,126, igual que el modelo de solo E_hull (0,895 con
0,154). Al extrapolar, la línea base de simetría también gana terreno sobre el modelo composicional
(+0,030 por familia y +0,045 por clúster), de forma parecida al grafo.

### 4.3.3 Sin procedencia: prototipos cúbicos ideales (S3, exploratorio)

Cuando todas las composiciones reciben un prototipo cúbico ideal, el grafo queda por debajo del
modelo composicional en todos los esquemas, y su desventaja crece al extrapolar:

| Esquema | Ventaja del grafo S3 sobre el PU | D | IC 95 % |
|---|---|---|---|
| Aleatorio | −0,048 | — | — |
| Por elemento A | −0,040 | −0,008 | [−0,051; +0,034] |
| Por elemento B | −0,140 | +0,092 | [+0,029; +0,149] |
| Por familia de B | −0,263 | +0,215 | [+0,081; +0,334] |
| Por clúster | −0,167 | +0,119 | [+0,065; +0,179] |

### 4.3.4 Lectura de conjunto

Con estructuras reales, el grafo conserva una ventaja pequeña sobre el modelo composicional, también
al extrapolar. Sin la información de procedencia (S3), extrapola mucho peor que el modelo
composicional. Junto con el hecho de que la simetría sola también gana al extrapolar, esto sugiere
que la ventaja del grafo con estructuras de Materials Project se apoya en buena parte en distinguir
estructuras experimentales, relajadas e inclinadas, de estructuras hipotéticas idealizadas, y no en
una química que se transfiera a familias nuevas.

Esta lectura es **exploratoria**. La regla preregistrada solo compara las ventajas en la partición
aleatoria, donde la simetría no muestra ventaja, y no capta que la procedencia ayude precisamente al
extrapolar. Se discute como una limitación del control en el Capítulo 5.

En los datos de Gu et al. la situación es distinta: allí una línea base de solo simetría alcanza una
TPR de 0,30–0,39 y una de solo elementos 0,81 a su P(ŷ = 1 | U), frente a 0,957 de su modelo de
grafos; gran parte de la separación viene de la química con que se construyeron sus conjuntos (el
61 % de sus positivas tiene un anión distinto de O o F, frente al 9 % de las no etiquetadas).

## 4.4 Formabilidad, prior de clase, sensibilidades e interpretabilidad

*[Pendiente: versión en español y ampliada de las Secciones 3.4–3.6 del artículo y de los informes
completos de F3.2–F3.4 y F3.6.]*
