<!--
Tesis de maestría — Capítulo 4 (borrador, F6.4): Resultados. §4.3 completada el 2026-12-07;
§4.1, 4.2 y 4.4–4.6 escritas el 2026-12-10 desde paper/manuscript/03_results.md y los informes
de results/ (f3_3_pu/summary.csv, f4_2_stats/{h1,h2_*,h3}.csv e informes, f3_2_prior,
f3_4_formability, f3_6_sensibilidad, f4_3_shap, f4_4_ranking y f4_1_holdout). Figuras: *_es.
-->

# Capítulo 4. Resultados

Las secciones 4.1–4.4 y 4.6 son de validación cruzada sobre el train pool (924 composiciones,
193 positivas) con diez semillas; en ellas se deciden H1–H3. La Sección 4.5 presenta la
evaluación única y descriptiva del conjunto de prueba externo congelado, hecha después de
congelar el preregistro.

## 4.1 Sobreestimación de la partición aleatoria (H1)

### 4.1.1 TPR en el punto de operación preregistrado

Con el umbral calibrado en el bucle interno a un recall nominal de 0,90, el modelo PU `pre_dft`
(solo composición) recupera estas fracciones de las positivas de prueba (Figura 4.1):

| Esquema | TPR (media ± DE, 10 semillas) | P(ŷ = 1 \| U) | TPR a P(ŷ = 1) = 0,10 |
|---|---|---|---|
| Aleatorio | 0,895 ± 0,015 | 0,171 | 0,428 |
| Sistema A–B (diagnóstico) | 0,896 ± 0,019 | 0,174 | 0,427 |
| Por elemento A | 0,852 ± 0,014 | 0,159 | 0,260 |
| Por elemento B | 0,847 ± 0,021 | 0,166 | 0,289 |
| Por familia de B | 0,689 ± 0,045 | 0,150 | 0,322 |
| Por clúster | 0,770 ± 0,036 | 0,190 | 0,325 |
| Temporal (extensión) | 0,744 ± 0,059 | 0,163 | 0,381 |

En ABO₃ cada sistema químico A–B contiene una sola composición, así que la partición por
sistema es idéntica a la aleatoria por construcción; sus cifras lo confirman. La tasa de
predicción positiva entre las no etiquetadas apenas cambia entre esquemas (0,150–0,190): lo
que se degrada al extrapolar es el recall real del umbral, no su permisividad.

### 4.1.2 Resultado confirmatorio

| Esquema | ΔTPR (aleatorio − esquema) | IC 95 % | p (Holm) | ¿Cumple (≥ δ₁ = 0,05)? |
|---|---|---|---|---|
| Por elemento A | 0,044 | [−0,003; 0,102] | 0,082 | No |
| Por elemento B | 0,049 | [0,002; 0,101] | 0,082 | No |
| Por familia de B | 0,206 | [0,139; 0,273] | < 10⁻⁴ | Sí |
| Por clúster | 0,125 | [0,074; 0,173] | < 10⁻⁴ | Sí |

Intervalos de bootstrap jerárquico (B = 10 000; unidad química: el elemento A en `loeo_A` y el
B en los demás) y valores p corregidos por Holm sobre los cuatro esquemas (Figura 4.2a). **H1 no
se sostiene en los cuatro esquemas**: se cumple en los dos que retiran una familia química o un
clúster entero, y no en los que retiran un solo elemento, cuyas estimaciones quedan justo por
debajo de δ₁. Es un resultado nulo parcial. Concuerda con el análisis de extrapolación (S1,
Sección 3.6): solo el esquema por clúster sitúa todas sus positivas en grupos extrapolativos; por
elemento A (0 %), por elemento B (12 %) y por familia (25 %) son esquemas de extrapolación débil.

El modelo `post_dft`, informado por el hull, se degrada menos: 0,008, 0,016, 0,053 y 0,113 en
los esquemas por elemento A, por elemento B, por familia y por clúster (descriptivo).

### 4.1.3 Robustez

En todas las sensibilidades que permiten calcular la caída (Figura 4.3), esta supera δ₁ por
familia y por clúster. Por elemento A, sobre las mismas positivas que el análisis principal,
queda por debajo de δ₁ en todas. Solo lo supera en tres casos:

- en las 41 positivas fuera de la tabla de entrenamiento de τ, tanto en el análisis principal
  (0,095) como en el modelo con τ como feature (0,071);
- al añadir las 24 composiciones ambiguas como positivas (0,061 sobre 217 P).

La caída depende del punto de operación: con recall nominal 0,80 la de la familia sube a 0,304,
y con 0,95 baja a 0,115 (sigue por encima de δ₁). Cambiar GGA/GGA+U por r2SCAN en `post_dft`
modifica la TPR a P(ŷ = 1) fija en 0,003 como máximo.

## 4.2 No inferioridad frente al factor de tolerancia τ (H2)

τ < 4,18 recupera el 92,2 % de las positivas, pero con una tasa de predicción positiva alta
(P(ŷ = 1 | U) = 0,415), más del doble que la del modelo PU. La comparación preregistrada se hace
a la P(ŷ = 1) de τ en cada fold, sobre las positivas en que τ está definido:

| Esquema | Δ (PU − τ), con las de Bartel | IC 95 % | p (Holm) | Δ sin las de Bartel (41 P) | IC 95 % |
|---|---|---|---|---|---|
| Por elemento A | +0,018 | [−0,019; +0,056] | 0,0008 | +0,024 | [0,000; +0,102] |
| Por elemento B | −0,005 | [−0,049; +0,045] | 0,071 | — | — |
| Por familia de B | −0,056 | [−0,135; +0,031] | 0,82 | −0,178 | [−0,336; −0,003] |
| Por clúster | −0,042 | [−0,095; +0,014] | 0,82 | −0,118 | [−0,219; +0,003] |

La no inferioridad (margen δ₂ = 0,05) se demuestra solo por elemento A; en los otros tres
esquemas el resultado no es concluyente (Figura 4.2b). **La no inferioridad no se demuestra en
los cuatro esquemas.** Como fija el preregistro, un resultado no concluyente no se lee como
inferioridad ni como equivalencia.

El análisis principal favorece a τ, que es *in-sample* en las 152 positivas de su tabla de
entrenamiento. Fuera de ella, el PU queda por debajo de τ al extrapolar a familias nuevas. Pero
esa comparación es específica de una P(ŷ = 1) alta. A tasas bajas, que son las que interesan
para el cribado (P(ŷ = 1) entre 0,05 y 0,20), el PU ordena las positivas por encima de τ en todos
los esquemas, sobre las mismas composiciones (Figura 4.4).

**Comparaciones secundarias con todas las líneas base** (TPR a P(ŷ = 1) = 0,10, prueba t
corregida de Nadeau–Bengio y Holm dentro de cada esquema; Tabla 4.1). En la partición aleatoria el
PU supera al modelo de E_hull (+0,067; p de Holm 0,006), a la línea base de simetría (+0,071;
0,0009), a τ (+0,120; 0,0002), a la ventana de Goldschmidt (+0,113; < 10⁻⁴) y al balance de carga
(+0,288; < 10⁻⁴), y no se distingue del `post_dft` (−0,015; 0,16). Por clúster ninguna
diferencia sobrevive a Holm; las más cercanas son τ (+0,089; 0,19) y el balance de carga (+0,244;
0,052). El error estándar se triplica respecto a la partición aleatoria porque los folds por
clúster van de 5 a 373 composiciones.

## 4.3 Modelo de grafos y procedencia de la estructura (H3)

### 4.3.1 Resultado confirmatorio (criterio A)

Con las estructuras perovskita de Materials Project, el modelo de grafos recupera el 93,5 % de las
positivas en la partición aleatoria a la misma tasa de predicción positiva que el modelo
composicional, una ventaja de +0,040 sobre él (Figura 4.5, panel a). Esa ventaja **no** se reduce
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

### 4.4.1 Formabilidad no es sintetizabilidad

Sobre 73 óxidos ABO₃ sintetizados que no son perovskita —negativos verdaderos para la pregunta
más estrecha de la formabilidad—, el modelo PU, puntuado fuera de fold con el esquema por
familia, tiene una tasa de falsos positivos de 0,308 [0,296; 0,321] y un ROC-AUC de 0,750 entre
perovskitas conocidas y estos negativos (Tabla 4.2). τ tiene menos falsos positivos (0,288) y
mayor AUC (0,872), pero se ajustó con parte de estos compuestos: su tasa es 0,188 en los de su
tabla de entrenamiento y 0,556 en el resto. La ventana de Goldschmidt queda en medio (0,394;
AUC 0,782) y el balance de carga no discrimina (0,944; AUC 0,515). La mayoría de las confusiones
son politipos hexagonales y estructuras en cadena con cationes A grandes.

### 4.4.2 Prior de clase

La proporción de perovskitas entre las no etiquetadas es π_U = 0,167 por Elkan–Noto (c = 0,613)
y 0,104 por TIcE (c = 0,719); las variantes van de 0,09 a 0,18 (Tabla 4.3). Equivale a entre 65 y
134 formadoras ocultas entre las 731 no etiquetadas. Como SCAR no se cumple, son valores
descriptivos y ninguna métrica depende de ellos.

### 4.4.3 Qué usa el modelo composicional

En el modelo final de cada semilla —Gradient Boosting en las diez— dos grupos reúnen el 38 % del
valor SHAP absoluto medio (Figura 4.6, Tabla 4.4):

- el indicador de t y μ no definidos (20 %), que marca las composiciones sin asignación con
  balance de carga (287 U y ninguna P);
- el factor de tolerancia de Goldschmidt t (18 %; SHAP medio +0,61 log-odds en P y −0,49 en U).

Con la feature iónica `compound possible` (7 %), cerca del 27 % de la importancia es información
de balance de carga, derivada de la composición y anterior a la síntesis (auditada en F2.3). El
orden es estable entre semillas: la correlación de Spearman media sobre los 45 pares es 0,95 por
grupo (mínimo 0,90) y 0,94 por feature, y los cuatro primeros grupos y features son los mismos en
las diez semillas. Por debajo, el orden de las estadísticas MAGPIE varía (Jaccard del top 10:
0,73), como cabe esperar de features correlacionadas; por eso se resume por grupo.

Añadir τ como feature (sensibilidad 14) sube la TPR +0,045 por familia y +0,033 por clúster,
en parte *in-sample*. En las 41 positivas fuera de la tabla de τ la ganancia se mantiene
(+0,056 y +0,049) con la misma P(ŷ = 1 | U): τ aporta información química que MAGPIE, t y μ no
captan al extrapolar a familias nuevas.

## 4.5 Validación externa en elementos B reservados

El conjunto congelado (126 composiciones, 33 P y 93 U, con B ∈ {Mn, Mo, Pd, Zr, Np, Th, Bi, Ge})
se puntuó una sola vez, el 2026-12-10, con los modelos finales de cada semilla y los umbrales
del bucle interno, sin reajustar nada. Como fija el preregistro (§5.1), esta evaluación es
descriptiva: no vuelve a decidir H1–H3. Los intervalos son de bootstrap jerárquico por elemento
B (B = 10 000).

En el punto de operación preregistrado:

| Modelo | TPR (media ± DE) | IC 95 % | P(ŷ = 1 \| U) | P / U evaluadas |
|---|---|---|---|---|
| PU `pre_dft` | 0,885 ± 0,019 | [0,826; 0,946] | 0,201 | 33 / 93 |
| PU `post_dft` | 0,897 ± 0,016 | [0,840; 0,959] | 0,127 | 33 / 70 |
| τ | 1,000 | [1,000; 1,000] | 0,394 | 31 / 66 |
| Modelo de E_hull | 0,848 | [0,697; 1,000] | 0,180 | 33 / 70 |
| Simetría | 0,818 | [0,677; 0,943] | 0,100 | 33 / 70 |
| Azar | 0,882 | [0,842; 0,919] | 0,887 | 33 / 93 |

La expectativa preregistrada era una TPR comparable a la de validación cruzada por familia
(0,689) y por elemento B (0,847). El IC solapa ese intervalo, pero la estimación puntual queda
por encima. Dos factores explican buena parte de la diferencia: la mitad de las positivas son
manganitas (16 de 33), todas recuperadas, una familia con muchos análogos de A en el train pool;
y el umbral es algo más permisivo en este conjunto (0,201 frente a 0,150–0,171 en validación
cruzada).

La TPR sola no ordena modelos: τ recupera todas las positivas en que está definido, pero marcando
el 39 % de las no etiquetadas, y el azar llega a 0,88 marcando el 89 %. A igual P(ŷ = 1)
(Figura 4.7a), el PU `pre_dft` tiene la TPR más alta hasta P(ŷ = 1) = 0,30; a 0,20 recupera
0,673 de las positivas, frente a 0,482 del modelo de E_hull, 0,465 de τ, 0,470 de la simetría y
0,223 del azar. A la P(ŷ = 1) de τ, la comparación preregistrada da Δ = −0,013 [−0,039; 0,000]
sobre 31 P: los dos modelos están casi saturados y la diferencia cae dentro de δ₂. Es coherente
con la no inferioridad, pero no es una prueba de H2.

Los fallos se concentran en dos elementos (Figura 4.7b). Ningún modelo composicional recupera
las dos perovskitas con Bi en el sitio B (Bi⁵⁺ o valencia mixta, sin análogos en el train pool);
τ no está definido para ellas y solo las líneas base de E_hull las marcan. De las cuatro con Ge,
el PU recupera de media el 55 % y τ, todas. Los demás elementos se recuperan por completo, aunque
cuatro tienen una sola positiva.

De las 93 no etiquetadas reservadas, 14 superan el umbral en las diez semillas; las primeras son
NdZrO₃, CdZrO₃, NaMoO₃, KNpO₃, EuMoO₃ y PbMoO₃. Se informan como candidatas, no como predicciones
validadas.

## 4.6 Ranking de las composiciones no etiquetadas

Las 731 no etiquetadas del train pool se ordenaron por la puntuación fuera de fold del PU
`pre_dft`, con la partición aleatoria (ranking principal) y con la de familia (cada composición
la puntúa un modelo que no vio su familia de B). El orden global es estable entre semillas
(Spearman ≥ 0,82 en todos los pares), pero **la cabeza del ranking no lo es**: dos semillas
comparten de media la mitad de sus 20 primeras (Jaccard 0,54 con la aleatoria y 0,45 con la de
familia). Extrapolar cambia la cabeza: con la de familia caen las candidatas con B del grupo
principal (SmGaO₃ pasa del puesto 11 al 149) y suben las de B 4d/5d (CaWO₃ del 50 al 5). 26
candidatas están entre las 50 primeras en ambos esquemas y superan el umbral en las diez semillas,
entre ellas EuCoO₃, GdCoO₃, PrTiO₃, SrRhO₃, CeFeO₃, CaHfO₃, BaHfO₃ y CaWO₃. Un ranking de "las
mejores candidatas" sin su intervalo de rango sobreinterpreta el modelo.

<!--
Figuras y tablas del capítulo (versiones *_es de paper/figures y paper/tables), por orden de
primera cita (fijado el 2026-12-10):
Figura 4.1 fig_tpr_by_scheme · 4.2 fig_h1_h2_confirmatory · 4.3 fig_sensitivity_h1 ·
4.4 fig_tpr_at_fixed_ppr · 4.5 fig_h3_graph · 4.6 fig_shap_groups · 4.7 fig_holdout ·
Tabla 4.1 tab_nadeau_bengio · 4.2 tab_formability · 4.3 tab_prior · 4.4 tab_shap_features.
Las tablas en Markdown del texto son tablas de resumen sin número.
Capítulo 6: Figura 6.1 fig_pareto_pourbaix.
-->
