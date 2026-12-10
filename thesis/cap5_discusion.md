<!--
Tesis de maestría — Capítulo 5 (borrador, F6.4): Discusión. Versión en español y ampliada de
paper/manuscript/04_discussion.md; cifras del Capítulo 4 y de los informes de results/.
Citas con claves de paper/references.bib ([@clave]).
-->

# Capítulo 5. Discusión

## 5.1 Dónde engaña la partición aleatoria y dónde no

El resultado principal no es una sobreestimación uniforme. En el punto de operación
preregistrado, la partición aleatoria exagera la recuperación de positivas no vistas en unos
0,21 cuando se reserva una familia entera del elemento B y en 0,13 cuando se reserva un clúster
MAGPIE, pero en menos de δ₁ = 0,05 cuando se reserva un solo elemento A o B. El nulo parcial de
H1 informa sobre el diseño; no es un fallo. En los óxidos ABO₃, retirar un elemento deja en el
entrenamiento a sus vecinos químicos —los demás lantánidos en el sitio A, los demás metales 3d
en el B—, y el análisis de distancias (S1) muestra que los esquemas por elemento apenas sitúan
positivas en grupos extrapolativos. Evalúan la interpolación entre análogos cercanos, como
encontraron Li et al. [@li2025ood] en muchas pruebas "fuera de distribución". Solo el esquema
por clúster sitúa todas sus positivas en grupos extrapolativos, y solo los esquemas por familia y
por clúster revelan la pérdida.

De aquí se siguen dos consecuencias prácticas:

1. **Una partición por grupos no es, por sí sola, una prueba de extrapolación.** Hay que
   comprobarlo con un criterio de distancia, como aquí, antes de afirmarlo.
2. **El punto de operación importa.** El umbral calibrado en el bucle interno a un recall
   nominal de 0,90 se cumple con la partición aleatoria y con las de un elemento, pero su recall
   real cae a 0,69 en familias no vistas mientras la tasa de predicción positiva entre las no
   etiquetadas apenas se mueve. Quien fije el umbral con validación cruzada aleatoria y lo aplique
   a química nueva recuperará menos composiciones sintetizables de lo esperado, sin ninguna señal
   de alarma en P(ŷ = 1 | U).

El conjunto externo añade una advertencia distinta. Definido por ocho elementos B reservados, se
comporta más como los esquemas por elemento que como el de familia: su TPR (0,885) queda por
encima de la expectativa preregistrada, sobre todo porque la mitad de sus positivas son
manganitas con muchos análogos de A en el entrenamiento. Sus dos fallos son instructivos. Ningún
modelo composicional recupera las dos perovskitas con Bi en el sitio B, cuya química de Bi⁵⁺ o
valencia mixta no tiene contrapartida en el train pool; y solo se recupera alrededor de la mitad
de las de Ge, que τ marca todas. Una TPR única sobre un conjunto reservado promedia grupos
químicos muy distintos y puede ocultar fallos así; debe acompañarse de la TPR por grupo, con el
número de positivas de cada uno.

## 5.2 Los descriptores simples son fuertes, pero hay que compararlos con justicia

En su propio umbral, τ recupera el 92 % de las positivas en validación cruzada y todas las del
conjunto externo en que está definido. Es sobre todo una consecuencia de su punto de operación:
τ < 4,18 marca como formadoras de perovskita alrededor del 40 % de las no etiquetadas, más del
doble que el modelo PU. A la tasa de τ, el modelo PU solo es no inferior por elemento A; en los
demás esquemas el resultado no es concluyente, y fuera de la tabla de entrenamiento de τ el PU
queda por debajo al reservar familias enteras. A tasas bajas, las que importan para el cribado
(5–20 %), el PU ordena las positivas por encima de τ en todos los esquemas y en el conjunto
externo (0,67 frente a 0,47 a P(ŷ = 1) = 0,20). Añadir τ como feature mejora al PU por familia y
por clúster incluso fuera de la tabla de τ. τ tiene, por tanto, información química que las
estadísticas de composición no captan, pero por sí solo es un filtro grueso.

Las comparaciones con τ en la bibliografía han usado subconjuntos y umbrales distintos
[@gu2022perovskite]. Nuestros resultados muestran por qué importa: el signo de la comparación
depende de la tasa de predicción positiva a la que se haga y de si se incluyen los compuestos
con que se ajustó τ. Las comparaciones deben hacerse a igual P(ŷ = 1), sobre las mismas
composiciones y marcando los compuestos *in-sample* de τ.

Lo mismo vale para el hull. El modelo informado por el hull está cerca del composicional a tasas
bajas y se degrada menos al extrapolar, pero su ventaja no es una medida limpia de la
sintetizabilidad: el hull de Materials Project lo definen en parte las propias fases
experimentales, y las entradas hipotéticas suelen ser prototipos sin relajar. Por eso se informa
como cota superior, junto a una línea base de solo E_hull que ya alcanza una TPR de 0,895 en la
partición aleatoria.

## 5.3 La procedencia de la estructura

El control más útil del estudio es el más simple. Una línea base que solo ve el grupo espacial y
el sistema cristalino de la estructura de Materials Project recupera tantas positivas como la
energía sobre el hull (0,896 frente a 0,895 en la partición aleatoria) con una tasa de predicción
positiva menor. Las estructuras experimentales están relajadas, inclinadas y tienen menor
simetría; las hipotéticas suelen ser prototipos cúbicos ideales. La procedencia de la estructura,
con independencia de la química, separa positivas de no etiquetadas.

La ventaja del modelo de grafos sobre el composicional no se reduce al extrapolar (H3 no se
sostiene en ningún esquema), y la línea base de simetría gana terreno en los mismos esquemas que
el grafo. Con prototipos ideales para todas las composiciones (S3), el grafo cae por debajo del
modelo composicional en todos los esquemas. La regla preregistrada de procedencia, que solo mira
la partición aleatoria, no se activa. Tomados en conjunto, sin embargo, estos controles sugieren
que buena parte de la ventaja del grafo con estructuras de las bases de datos se apoya en
reconocer la procedencia de la estructura y no en una química transferible.

**Limitación del control preregistrado.** La regla compara las ventajas en la partición
aleatoria, donde la simetría no muestra ventaja, y no capta que la procedencia ayude precisamente
al extrapolar. Una regla mejor compararía, esquema por esquema, la ventaja del grafo con la de la
línea base de simetría. Se propone para trabajos futuros.

No es una crítica a los modelos de grafos como tales, sino a cómo se evalúan. Un modelo
estructural solo puede predecir la sintetizabilidad de un compuesto hipotético a partir de una
estructura que alguien ha propuesto, y esa estructura será casi siempre un prototipo. Los modelos
estructurales de sintetizabilidad deberían evaluarse con una línea base de solo simetría y con
prototipos para todos los compuestos, en línea con lo que Davariashtiyani et al.
[@davariashtiyani2024bias] señalan para datos que mezclan fuentes. En los datos de perovskitas de
Gu et al. opera otro atajo: el 61 % de sus positivas tiene un anión distinto de O o F, frente al
9 % de las no etiquetadas, de modo que la química con que se construyeron P y U ya las separa.

## 5.4 Qué aprende el modelo composicional y cómo usar su ranking

Alrededor de una cuarta parte de la importancia del modelo composicional codifica el balance de
carga, y el factor de tolerancia de Goldschmidt es la feature más informativa. Son propiedades de
la composición, disponibles antes de la síntesis, auditadas contra la fuga y químicamente
razonables: una composición sin asignación con balance de carga rara vez es una perovskita
conocida. También significan que el modelo redescubre en buena parte las reglas clásicas de
formabilidad, afinadas con estadísticas elementales. Formabilidad y sintetizabilidad no son lo
mismo: de 73 óxidos ABO₃ sintetizados que no son perovskita, un tercio se puntúa como perovskita,
sobre todo politipos hexagonales y estructuras en cadena con cationes A grandes.

El ranking de candidatas hay que leerlo con su incertidumbre. El orden global es estable entre
semillas, pero dos semillas comparten de media solo la mitad de sus 20 primeras candidatas, y la
cabeza del ranking cambia cuando la puntuación la da un modelo que no vio la familia del elemento
B de la candidata. Una lista de "las mejores candidatas" sin intervalos de rango sobreinterpreta
el modelo. La búsqueda bibliográfica de F5.4 lo confirma desde otro ángulo: ninguna de las
perovskitas biomédicas publicadas es una no etiquetada del estudio, y las que son positivas son
prototipos que el modelo recupera mejor que la positiva media. La bibliografía aplicada no sirve,
por tanto, para validar el descubrimiento; solo para comprobar que el modelo no pierde los casos
fáciles.

## 5.5 Recomendaciones para evaluar modelos de sintetizabilidad

1. Asignar etiquetas y particiones a nivel de composición, para que los polimorfos nunca queden
   a ambos lados de una partición.
2. Informar al menos de una partición que retire familias o clústeres químicos enteros, con una
   comprobación por distancias de que extrapola, y de los tamaños de grupo y positivas por grupo.
3. Comparar modelos a igual P(ŷ = 1) sobre las mismas composiciones e informar siempre de
   P(ŷ = 1 | U).
4. Incluir líneas base simples (τ, E_hull, solo simetría, balance de carga) y marcar los
   compuestos *in-sample* de los descriptores ajustados.
5. En modelos estructurales, añadir una línea base de solo simetría y una evaluación con
   prototipos para todos los compuestos.
6. Calibrar el punto de operación dentro de los folds de entrenamiento e informar de su recall
   real al extrapolar.
7. Preregistrar hipótesis, márgenes y particiones, y congelar un conjunto externo por grupos.

## 5.6 Limitaciones

- **SCAR no se cumple.** Qué perovskitas se han sintetizado depende de la química, el coste, la
  toxicidad y las modas. El prior de clase (0,09–0,18) es descriptivo, la puntuación de Lee–Liu
  solo ordena configuraciones y las métricas con U como negativas son cotas inferiores.
- **Ruido en las etiquetas.** Dependen de la marca experimental de Materials Project y de sus
  identificadores de ICSD, que heredan asignaciones erróneas: se encontraron entradas con los
  papeles de A y B invertidos, y los casos límite exigieron revisión manual.
- **Cobertura.** Materials Project favorece fases ordenadas y estequiométricas. Las soluciones
  sólidas y las perovskitas dopadas, que dominan las aplicaciones (F5.4), quedan fuera del
  espacio de etiquetas.
- **Circularidad del hull y procedencia de la estructura**, que limitan la lectura de `post_dft`
  y del modelo de grafos.
- **Conjunto externo pequeño**: 33 positivas en ocho elementos B, cuatro de ellos con una sola
  positiva. Los intervalos son anchos y no hay potencia para volver a probar H1–H3; por diseño, la
  evaluación externa es descriptiva.
- **Una versión de la base de datos y una funcional** (GGA/GGA+U); r2SCAN solo como
  sensibilidad.

## 5.7 Desviaciones del preregistro y lecciones de proceso

Las desviaciones están en la Sección 3.10 y en el registro del preregistro (§12, Anexo A). Tres
merecen comentario:

1. **El preregistro se congeló después de la validación cruzada.** Las reglas confirmatorias
   (§7–9) están fechadas en el historial de git antes de descargar los datos y no cambiaron; lo
   que garantiza el congelado es el protocolo del conjunto externo. En un estudio futuro, el
   congelado y el depósito deberían hacerse antes de entrenar.
2. **No se depositó en OSF.** Se congeló como etiqueta de git y versión pública de GitHub
   (`preregistro-v1`, 2026-12-10), antes de abrir el conjunto externo. Ofrece una marca de tiempo
   verificable, pero depende de la plataforma.
3. **Exposición accidental.** Antes de la evaluación externa, una orden de inspección de
   archivos mostró la cabecera y dos filas del archivo del conjunto reservado (dos no etiquetadas,
   con B = Mn y Pd). Los modelos, umbrales y hashes ya estaban registrados y no cambiaron. La
   lección es que el acceso al conjunto reservado debe protegerse también frente a herramientas
   genéricas, no solo frente al código del proyecto.
