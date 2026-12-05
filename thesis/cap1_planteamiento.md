<!--
Tesis de maestría — Capítulo 1 (borrador, F6.4). Fuentes: docs/prompt_inicializacion_claude_code.v2.md
(objetivos e hipótesis), docs/preregistro.md (definiciones y reglas, fijadas antes de entrenar),
docs/revision_literatura.md (brecha verificada). Citas con claves de paper/references.bib ([@clave]),
todas presentes en el .bib el 2026-12-01.
-->

# Capítulo 1. Planteamiento del problema

## 1.1 Introducción

Las perovskitas óxido de fórmula ABO₃ son una de las familias estructurales más estudiadas de la
química del estado sólido. Su estructura —un catión B en coordinación octaédrica, octaedros BO₆
que comparten vértices y un catión A más grande en los huecos que estos dejan— admite una gran
variedad de combinaciones de elementos, y de esa variedad nacen propiedades que van de la
ferroelectricidad y la superconductividad a la catálisis y la conducción iónica. Por eso, encontrar
qué combinaciones A–B forman realmente una perovskita es un problema práctico de primer orden en
el diseño de materiales.

Las bases de datos computacionales, como Materials Project [@jain2013materials], contienen miles
de compuestos ABO₃ calculados, muchos de ellos hipotéticos. Para nuestro conjunto de óxidos ABO₃,
de 2 563 entradas solo 329 son perovskitas con registro experimental. Calcular un compuesto es
barato; sintetizarlo no lo es. Saber de antemano cuáles de esas composiciones hipotéticas tienen
probabilidad de sintetizarse como perovskita permitiría orientar el trabajo experimental hacia
los candidatos más prometedores.

La estabilidad termodinámica calculada, medida por la energía sobre el casco convexo (E_hull), se
usa a menudo como sustituto de la sintetizabilidad, pero no lo es: hay compuestos metaestables
que se sintetizan y compuestos estables que nunca se han obtenido. De ahí el interés por los
modelos de aprendizaje automático que estiman la sintetizabilidad directamente a partir de los
compuestos ya sintetizados. Como solo se conocen ejemplos positivos (lo que se ha sintetizado) y
un gran conjunto de compuestos sin etiquetar (lo que no se ha sintetizado *todavía*), el marco
natural es el aprendizaje positivo–no etiquetado (*PU learning*), en el que los no etiquetados no
se tratan como negativos [@elkan2008learning; @mordelet2014bagging]. Este enfoque se ha aplicado a
perovskitas [@gu2022perovskite], a óxidos [@amariamir2025syncotrain; @chung2025solidstate] y a
materiales inorgánicos en general [@jang2020structure; @antoniuk2023synthnn].

La pregunta que motiva esta tesis no es cómo construir un mejor modelo de sintetizabilidad, sino
cuánto se puede confiar en las cifras con que se evalúan estos modelos cuando se usan para lo que
se quieren usar: predecir química que todavía no se ha explorado.

## 1.2 Problema de investigación

### 1.2.1 Descripción del problema

Los modelos PU de sintetizabilidad se han evaluado casi siempre con **particiones aleatorias**:
una fracción aleatoria de los positivos se reserva como prueba y el resto se usa para entrenar.
Gu et al. [@gu2022perovskite], por ejemplo, reportan una tasa de verdaderos positivos (TPR) de
0,957 sobre un 10 % aleatorio de los cristales sintetizados, y trabajos posteriores sobre óxidos
mantienen particiones aleatorias [@amariamir2025syncotrain; @chung2025solidstate].

Esta forma de evaluar tiene tres problemas para la pregunta que interesa en la práctica:

1. **Fuga de información entre entrenamiento y prueba.** Si la partición se hace por *cristal*,
   distintos polimorfos de una misma composición pueden quedar a ambos lados; el modelo
   "reconoce" una composición que ya vio. Incluso particionando por composición, la prueba
   aleatoria contiene composiciones químicamente casi idénticas a las de entrenamiento.
2. **No mide la extrapolación química.** Lo que interesa es predecir composiciones con
   elementos, familias o regiones químicas poco representadas. Una partición aleatoria mide la
   interpolación dentro de la química ya conocida, y es razonable esperar que sobreestime el
   rendimiento fuera de ella [@meredig2018; @witman2025matfold]. Incluso muchas pruebas
   presentadas como "fuera de distribución" en materiales resultan ser interpolación [@li2025ood].
3. **Comparaciones que no son equivalentes.** Comparar un modelo con una regla clásica como el
   factor de tolerancia τ [@bartel2019tolerance] solo tiene sentido si ambos predicen la misma
   proporción de positivos; un modelo que predice "perovskita" para casi todo tiene una TPR alta
   sin ser útil. En la literatura revisada estas comparaciones se hacen con umbrales y
   subconjuntos distintos.

A esto se suman dos fuentes de sesgo propias del dominio. La primera es la **procedencia de la
estructura**: las estructuras de los compuestos sintetizados son experimentales, relajadas y
distorsionadas, mientras que las de los hipotéticos suelen ser prototipos cúbicos ideales; un
modelo que lee la estructura puede aprender esa diferencia en lugar de la sintetizabilidad
[@davariashtiyani2024bias]. La segunda es la **circularidad del casco convexo**: el casco de
Materials Project lo definen en parte las fases ya sintetizadas, de modo que la E_hull no es una
variable independiente de la etiqueta.

### 1.2.2 Brecha

En la literatura revisada (Sección 2.3) ya existen herramientas genéricas de partición fuera de
distribución [@meredig2018; @witman2025matfold], particiones temporales en sintetizabilidad
[@jang2020structure; @antoniuk2023synthnn; @zhu2023synthesizability] y un caso de un único
elemento reservado [@sun2025cpul]. Pero ningún trabajo revisado:

- evalúa la sintetizabilidad PU de **perovskitas óxido** con particiones sistemáticas por
  elemento A, elemento B, familia química y clúster químico;
- etiqueta **a nivel de composición**, identificando la perovskita por conectividad;
- compara con τ **a igual tasa de predicción positiva** y con un margen de no inferioridad
  definido de antemano;
- controla la **procedencia de la estructura** al evaluar modelos de grafos;
- está **preregistrado**.

### 1.2.3 Pregunta de investigación

> ¿Cuánto se degrada el rendimiento de los modelos de aprendizaje positivo–no etiquetado para
> predecir la sintetizabilidad de perovskitas óxido ABO₃ cuando se les exige extrapolar a
> química no vista, y siguen siendo, en esas condiciones, al menos tan útiles como el factor de
> tolerancia τ?

Preguntas derivadas:

1. ¿Cuánto sobreestima la partición aleatoria el rendimiento frente a particiones por elemento,
   por familia química y por clúster químico?
2. ¿Es un modelo PU que solo usa la composición no inferior a τ bajo esas particiones?
3. ¿Conserva un modelo de grafos su ventaja sobre el modelo composicional cuando se le exige
   extrapolar, y cuánto de esa ventaja se debe a la procedencia de la estructura?
4. *(Exploratoria)* Entre los candidatos con alta sintetizabilidad predicha, ¿cuáles serían
   además termodinámicamente estables en medio acuoso fisiológico?

## 1.3 Justificación

**Relevancia científica.** El aprendizaje automático se usa cada vez más para decidir qué
materiales sintetizar. Si las métricas con que se evalúan los modelos sobreestiman su capacidad
de generalizar, las decisiones que se toman con ellos también estarán sesgadas. Los modelos de
sintetizabilidad publicados tienden a sobrepredecir la probabilidad de síntesis
[@schlesinger2026thermodynamic], y la forma de evaluarlos es una de las causas posibles. Una
evaluación cuidadosa no produce un modelo nuevo, pero establece **cuánto se puede confiar** en
los existentes y **cómo** deberían evaluarse los próximos.

**Por qué las perovskitas óxido.** Son una familia con una definición estructural clara (octaedros
que comparten vértices), con descriptores geométricos clásicos (t, μ, τ) que sirven de línea base
interpretable, y con suficiente química conocida (226 composiciones positivas antes de reservar
el conjunto de prueba) para evaluar con particiones por grupos sin quedarse sin datos. Además, el
modelo de referencia de Gu et al. [@gu2022perovskite] trata precisamente perovskitas y publica
datos y código, lo que permite reevaluarlo.

**Por qué una evaluación preregistrada.** En un estudio con muchas decisiones analíticas
(definición de positivo, particiones, umbral, métricas, pruebas estadísticas), fijarlas antes de
ver los resultados evita ajustarlas a posteriori para obtener el resultado deseado. El
preregistro también hace publicable un resultado nulo, que en este contexto es informativo: si
la caída es pequeña, la partición aleatoria es menos engañosa de lo que se teme.

**Relevancia práctica.** El modelo composicional que se evalúa solo necesita la fórmula química,
así que puede aplicarse a composiciones que todavía no tienen estructura calculada. Si resulta no
inferior a τ, ofrece una alternativa con la misma facilidad de uso; si no, la tesis documenta en
qué condiciones conviene seguir usando la regla clásica.

**Extensión exploratoria.** Las perovskitas tienen interés en aplicaciones biomédicas (por
ejemplo, como biomateriales o en imagen), donde la estabilidad en medio acuoso fisiológico es una
condición necesaria. Combinar la sintetizabilidad predicha con la estabilidad termodinámica
acuosa (diagramas de Pourbaix [@singh2017electrochemical]) permite priorizar candidatos, siempre
que se declaren con claridad las limitaciones de un análisis termodinámico sin cinética ni medio
biológico.

## 1.4 Objetivos

### 1.4.1 Objetivo general

Evaluar la capacidad de generalización de modelos de aprendizaje positivo–no etiquetado para
predecir la sintetizabilidad de perovskitas óxido ABO₃ bajo esquemas de partición con control de
fuga de información, y explorar su uso para priorizar candidatos estables en medio acuoso.

### 1.4.2 Objetivos específicos

- **OE1.** Construir un conjunto de datos de perovskitas óxido ABO₃ identificadas por
  conectividad estructural, deduplicadas y etiquetadas a nivel de composición, con particiones
  aleatoria, por elemento A y B, por familia química, por clúster químico y temporal, y con un
  conjunto de prueba externo congelado y definido por grupos.
- **OE2.** Cuantificar la caída de rendimiento entre la partición aleatoria y las particiones por
  grupos para modelos PU composicionales, para el modelo de grafos de Gu et al. y para las líneas
  base (t, τ, E_hull y solo simetría).
- **OE3.** Determinar si un modelo PU composicional e interpretable es no inferior al factor de
  tolerancia τ bajo partición por grupos, e identificar sus variables determinantes y la
  estabilidad de estas entre semillas.
- **OE4 (exploratorio).** Priorizar candidatos con alta sintetizabilidad predicha según su
  estabilidad termodinámica acuosa en condiciones fisiológicas, con filtro de toxicidad y
  discusión explícita de sus limitaciones.

## 1.5 Hipótesis

Las hipótesis, sus márgenes y las reglas de decisión se fijaron en el preregistro antes de
entrenar ningún modelo (Anexo A). Todas usan como métrica la TPR sobre positivos reservados, y
todas las diferencias se calculan de forma pareada por composición. Se contrastan en cuatro
esquemas confirmatorios: por elemento A, por elemento B, por familia del elemento B y por clúster
químico.

- **H1 — Efecto de la partición (OE2).** La TPR del modelo PU composicional, medida en un punto
  de operación fijado en el bucle interno, cae al pasar de la partición aleatoria a cada esquema
  por grupos. La caída es relevante si su valor p (bootstrap jerárquico, corregido por Holm) es
  menor que 0,05 **y** su magnitud es al menos δ₁ = 0,05.
- **H2 — No inferioridad frente a τ (OE3).** Bajo los esquemas por grupos, el modelo PU
  composicional es no inferior a τ en TPR a igual tasa de predicción positiva, con margen
  δ₂ = 0,05.
- **H3 — Grafos frente a composición (OE2).** La ventaja del modelo de grafos sobre el
  composicional se reduce al exigir extrapolación. Se controla con una línea base de solo
  simetría y con prototipos cúbicos ideales (análisis S3) para separar estructura de procedencia.

El objetivo OE4 se plantea como **objetivo exploratorio** y no como hipótesis, porque un
enunciado del tipo "es posible identificar candidatos…" no es falsable.

## 1.6 Alcance, delimitaciones y supuestos

- **Materiales.** Solo óxidos ABO₃ ordenados y estequiométricos presentes en Materials Project
  (versión 2026.09.28). Quedan fuera las soluciones sólidas, las fases dopadas, las de ocupación
  parcial y las deficientes en oxígeno.
- **Definición de la respuesta.** Se predice la sintetizabilidad *como perovskita*: una
  composición es positiva si al menos uno de sus polimorfos perovskita tiene registro
  experimental. Las composiciones sintetizadas solo en otras estructuras no son positivas ni no
  etiquetadas; se usan aparte para la validación de *formabilidad*.
- **Sin validación experimental propia.** Todos los resultados son computacionales.
- **Licencias.** Las estructuras de ICSD no se redistribuyen; solo identificadores y variables
  derivadas.
- **Supuesto SCAR.** Muchos métodos PU suponen que los positivos etiquetados son una muestra al
  azar de todos los positivos (*selected completely at random*). Aquí ese supuesto **no se
  cumple**: lo que se ha sintetizado depende del interés y de la dificultad de cada química. Por
  eso la métrica principal no depende de la prior de clase y las métricas que suponen SCAR se usan
  solo para ordenar modelos.
- **Ruido de etiqueta.** "No etiquetado" significa "sin registro experimental en la copia de ICSD
  que usa Materials Project", no "no sintetizable".
