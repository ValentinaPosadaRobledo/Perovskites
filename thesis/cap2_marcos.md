<!--
Tesis de maestría — Capítulo 2 (borrador, F6.4). Estado del arte basado en
docs/revision_literatura.md (24 referencias verificadas; [TC] texto completo, [R] resumen).
Citas con claves de paper/references.bib (todas presentes el 2026-12-01).
-->

# Capítulo 2. Marco teórico, marco conceptual y estado del arte

## 2.1 Marco teórico

### 2.1.1 La estructura perovskita

La perovskita ideal ABO₃ es cúbica (grupo espacial Pm-3m): el catión B ocupa el centro de un
octaedro de oxígenos, los octaedros BO₆ comparten **solo vértices** y forman una red
tridimensional, y el catión A, más grande, ocupa el hueco de coordinación 12 que queda entre ocho
octaedros. La mayoría de las perovskitas reales no son cúbicas: cuando el catión A es demasiado
pequeño para su hueco, los octaedros giran e inclinan, el ángulo B–O–B se aleja de 180° y la
simetría baja a tetragonal, ortorrómbica (típicamente Pnma) o romboédrica. En nuestros datos, de
las 332 entradas perovskita experimentales, 190 son ortorrómbicas y solo 81 cúbicas.

Lo que define a la perovskita no es su simetría sino su **conectividad**: octaedros que comparten
vértices. Esa es la definición de Bartel et al. [@bartel2019tolerance] y la que se usa en esta
tesis. Dos familias de estructuras ABO₃ se parecen y no son perovskitas en este sentido:

- los **politipos hexagonales** (2H, 4H, 6H…), en los que los octaedros comparten caras en
  columnas, típicos cuando el catión A es demasiado grande;
- estructuras como la **ilmenita** o el tipo LiNbO₃, con octaedros que comparten aristas o caras,
  típicas cuando A y B tienen tamaños parecidos.

Los compuestos con **polianiones** (carbonatos, nitratos, boratos…) tienen fórmulas ABO₃ pero no
son óxidos con octaedros BO₆, y se excluyen.

### 2.1.2 Factores geométricos de formabilidad

La estabilidad de la red perovskita depende en gran medida del ajuste de tamaños entre los iones.
Tres descriptores clásicos lo resumen:

- **Factor de tolerancia de Goldschmidt** [@goldschmidt1926gesetze]:
  t = (r_A + r_O) / [√2 (r_B + r_O)], con los radios iónicos de Shannon [@shannon1976radii].
  t = 1 corresponde al empaquetamiento ideal de la estructura cúbica; en la práctica se forman
  perovskitas, aproximadamente, para 0,8 < t < 1,0, aunque la ventana exacta depende del conjunto
  de datos (Bartel et al. optimizan 0,825 < t < 1,059 en el suyo).
- **Factor octaédrico** μ = r_B / r_O, que indica si el catión B cabe en un octaedro de oxígenos.
- **Factor de tolerancia τ** de Bartel et al. [@bartel2019tolerance]:
  τ = r_X/r_B − n_A [n_A − (r_A/r_B) / ln(r_A/r_B)], con n_A el estado de oxidación de A y
  r_A > r_B por definición. Clasifica como perovskita si τ < 4,18. Se ajustó con 576 compuestos
  ABX₃ caracterizados a condiciones ambiente, con una exactitud del 92 % (94 % en un conjunto de
  prueba aleatorio de 116 compuestos). Una calibración de Platt convierte τ en una probabilidad
  continua.

Todos estos descriptores exigen asignar **estados de oxidación** y, con ellos, radios. Para
compuestos que no admiten una asignación con balance de carga, t y μ no están definidos; en
nuestros datos esto ocurre en 287 composiciones no etiquetadas y en ninguna positiva, un hecho que
el modelo aprende (Capítulo 4).

Estos factores describen la **formabilidad**: si la composición *puede* adoptar la estructura
perovskita. No dicen si alguien la ha sintetizado, ni si se sintetizaría en condiciones
accesibles.

### 2.1.3 Estabilidad termodinámica y sintetizabilidad

La **energía sobre el casco convexo** (E_hull) mide cuánto más alta es la energía de un compuesto
que la combinación más estable de fases con su misma composición global, calculada con la teoría
del funcional de la densidad (DFT). E_hull = 0 indica que el compuesto es termodinámicamente
estable a 0 K frente a sus competidores; E_hull > 0, que es metaestable o inestable.

La E_hull es un indicador imperfecto de la **sintetizabilidad**, por tres razones:

1. muchos compuestos metaestables se sintetizan, porque la síntesis está controlada por la
   cinética, la temperatura, la presión o la vía química;
2. el casco convexo de una base de datos lo definen en parte los compuestos ya conocidos, de modo
   que E_hull no es independiente de lo que se ha sintetizado (circularidad);
3. los compuestos hipotéticos suelen calcularse en estructuras prototipo sin relajar sus
   distorsiones, lo que eleva su energía de forma artificial.

En esta tesis, **sintetizabilidad** significa, operativamente, que existe un registro
experimental del compuesto en la estructura de interés. Es una propiedad del compuesto *y* de la
historia de la investigación química, no solo de su energía.

### 2.1.4 Aprendizaje positivo–no etiquetado

En el aprendizaje supervisado clásico se dispone de ejemplos positivos y negativos. En la
predicción de sintetizabilidad no hay negativos fiables: que un compuesto no se haya sintetizado
no prueba que no pueda sintetizarse. El aprendizaje **positivo–no etiquetado** (PU) aborda este
caso: se aprende a partir de un conjunto de positivos etiquetados (P) y uno de ejemplos sin
etiquetar (U), que mezcla positivos ocultos y negativos.

- **Supuesto SCAR.** Elkan y Noto [@elkan2008learning] muestran que, si los positivos etiquetados
  son una muestra al azar de todos los positivos con una probabilidad constante c (*selected
  completely at random*), un clasificador que distingue P de U es proporcional a uno que
  distingue positivos de negativos, y c puede estimarse. En sintetizabilidad SCAR no se cumple:
  la probabilidad de que una perovskita se haya sintetizado depende de su química.
- **Prior de clase π.** Es la fracción de positivos entre los no etiquetados. Se estima con
  métodos como Elkan–Noto, TIcE [@bekker2018tice] o KM2 [@ramaswamy2016km2]; todos dependen de
  supuestos sobre el mecanismo de etiquetado.
- **Bagging PU.** Mordelet y Vert [@mordelet2014bagging] proponen entrenar muchos clasificadores,
  cada uno con todos los positivos y una muestra aleatoria de los no etiquetados tratada como
  negativa, y promediar sus predicciones. El promedio reduce el efecto de los positivos ocultos
  en cada muestra. Es el método que usan, con distintas variantes, Frey et al. [@frey2019mxenes],
  Gu et al. [@gu2022perovskite] y Chung et al. [@chung2025solidstate].

**Métricas.** Sin negativos verdaderos no se puede calcular la precisión ni la exactitud reales.
Lo que sí se puede medir es la **tasa de verdaderos positivos** (TPR, *recall*) sobre positivos
reservados, y la **tasa de predicción positiva** P(ŷ = 1). La TPR por sí sola no basta: un modelo
que predice "positivo" para todo tiene TPR = 1. Por eso la TPR debe acompañarse de P(ŷ = 1 | U),
y dos modelos solo se comparan con justicia a igual P(ŷ = 1). La métrica de Lee y Liu
[@lee2003weighted], recall²/P(ŷ = 1), supone SCAR y aquí solo sirve para ordenar modelos. Las
métricas que tratan U como negativos (exactitud, F1, ROC-AUC) son solo cotas inferiores.

### 2.1.5 Generalización, fuga de información y particiones fuera de distribución

La **generalización** de un modelo se estima con datos que no vio al entrenar. Lo que se estima
depende de *cómo* se separan esos datos: una partición aleatoria estima el rendimiento sobre
compuestos parecidos a los de entrenamiento; una partición que reserva un elemento o una familia
química estima el rendimiento sobre química nueva. Son dos cantidades distintas, y para el
descubrimiento de materiales interesa la segunda.

Hay **fuga de información** cuando algo del conjunto de prueba influye en el entrenamiento:
duplicados o polimorfos de una misma composición a ambos lados, preprocesamiento ajustado con
todos los datos, o selección de hiperparámetros con el conjunto de prueba. La fuga infla las
métricas sin que se note.

Las **particiones fuera de distribución** (OOD) intentan medir la extrapolación:

- **LOCO-CV** (*leave-one-cluster-out*) agrupa los compuestos por similitud en un espacio de
  descriptores (k-means) y reserva un grupo entero [@meredig2018];
- las particiones por elemento, por sistema químico o por grupo espacial reservan todo lo que
  comparte ese atributo; MatFold las sistematiza y muestra que el error crece en el orden
  aleatoria < estructura < composición < sistema químico < … < elementos
  [@witman2025matfold];
- las particiones **temporales** entrenan con lo conocido hasta una fecha y prueban con lo
  posterior [@jang2020structure; @antoniuk2023synthnn].

Una partición OOD no garantiza extrapolación: si el conjunto de prueba sigue en regiones bien
cubiertas por el entrenamiento, la prueba es en realidad interpolación [@li2025ood]. Por eso
conviene medir cuán lejos queda la prueba del entrenamiento.

### 2.1.6 Inferencia estadística para comparar modelos

- **Validación cruzada anidada.** Un bucle interno elige hiperparámetros y umbral; uno externo
  estima el rendimiento. Así el conjunto de prueba nunca participa en las decisiones del modelo.
- **Prueba t corregida de Nadeau y Bengio** [@nadeau2003inference]. En validación cruzada
  repetida, los conjuntos de entrenamiento se solapan y las diferencias entre folds no son
  independientes; la prueba t ingenua subestima la varianza. Nadeau y Bengio la corrigen con el
  cociente n_test/n_train.
- **Bootstrap jerárquico.** Cuando las unidades están agrupadas (composiciones dentro de
  elementos), se remuestrean primero los grupos y luego las unidades dentro de cada grupo, para
  que el intervalo refleje la variabilidad entre grupos químicos.
- **No inferioridad.** Para afirmar que un modelo "no es peor" que otro no basta con no encontrar
  diferencias significativas: hay que demostrar que la diferencia está por encima de un margen
  −δ fijado de antemano. Un resultado no concluyente no es ni inferioridad ni equivalencia.
- **Comparaciones múltiples.** El procedimiento de Holm [@holm1979simple] ajusta los valores p de
  una familia de pruebas controlando la tasa de error de tipo I global.

### 2.1.7 Interpretabilidad: valores SHAP

Los valores SHAP asignan a cada variable una contribución a la predicción de cada ejemplo, de
modo que la suma de las contribuciones más un valor base reproduce la predicción (propiedad de
aditividad). Para modelos de árboles existe un algoritmo exacto, TreeSHAP [@lundberg2020trees].
Cuando las variables están correlacionadas, el reparto entre ellas es inestable; agrupar variables
relacionadas y medir la estabilidad entre semillas da una lectura más robusta.

### 2.1.8 Estabilidad en medio acuoso: diagramas de Pourbaix

Un diagrama de Pourbaix indica qué especie (sólida o disuelta) de un sistema químico es estable
en agua en función del pH y del potencial electroquímico. Singh et al.
[@singh2017electrochemical] definen la energía de descomposición de Pourbaix ΔG_pbx como la
energía libre de un material por encima de la combinación estable de especies a ese pH y
potencial, y muestran que materiales con ΔG_pbx de hasta ~0,5 eV/átomo pueden persistir en agua,
a menudo por formación de capas pasivantes. Patel et al. [@patel2019efficient] generalizan el cálculo a sistemas de
varios elementos. Es un análisis de equilibrio: no informa sobre velocidades de disolución.

## 2.2 Marco conceptual

El marco teórico define los conceptos por separado. El marco conceptual explica **cómo se
relacionan** en esta tesis: qué se quiere conocer, qué se puede observar, qué distorsiona la
observación y cómo cada decisión metodológica responde a esa distorsión.

### 2.2.1 El objeto de estudio y su sustituto observable

El concepto que interesa es la **sintetizabilidad como perovskita**: la propiedad de una
composición ABO₃ de poder obtenerse con octaedros BO₆ que comparten vértices. Esa propiedad no se
observa directamente. Lo que se observa es un **sustituto**: si existe un registro experimental
de la composición en esa estructura.

Entre el concepto y el sustituto median dos filtros:

1. un **filtro estructural**, que decide si una estructura registrada es perovskita. Si se
   aplica mal, se confunden perovskitas con politipos o ilmenitas. Por eso se usa la
   conectividad, validada a mano, y no la mera semejanza con un prototipo;
2. un **filtro de investigación**, que decide qué composiciones se han intentado sintetizar.
   Depende del interés y de la dificultad de cada química, y es la razón por la que SCAR no se
   cumple y los no etiquetados no son negativos.

De esta relación se derivan tres categorías y no dos: **positivas** (sintetizadas como
perovskita), **no etiquetadas** (sin registro) y **sintetizadas no perovskita**, que sirven para
separar la *formabilidad* (¿adopta la estructura?) de la *sintetizabilidad* (¿se ha obtenido?).

### 2.2.2 Dos fuentes de información y sus riesgos

El modelo puede aprender la sintetizabilidad a partir de dos tipos de información, cada uno con un
riesgo propio:

| Fuente | Qué aporta | Riesgo | Respuesta metodológica |
|---|---|---|---|
| **Composición** (MAGPIE, t, μ) | Química y geometría iónica, disponible antes de calcular o sintetizar | Que la representación no permita extrapolar a química nueva | Particiones por grupos y medida de la distancia a lo conocido |
| **Cálculo DFT** (E_hull, ΔH_f) | Estabilidad relativa | Circularidad: el casco lo definen en parte los compuestos sintetizados | `post_dft` solo como cota superior, junto a una línea base de solo E_hull |
| **Estructura** (grafos cristalinos) | Geometría completa del cristal | Procedencia: experimental distorsionada frente a prototipo cúbico | Línea base de solo simetría y prototipos ideales para todos (S3) |

### 2.2.3 Qué se entiende por generalizar

La tesis distingue dos cantidades:

- **rendimiento de interpolación**, lo que estima la partición aleatoria;
- **rendimiento de extrapolación**, lo que estiman las particiones que reservan un elemento, una
  familia química o un clúster.

La diferencia entre ambas (H1) es la sobreestimación que comete quien evalúa solo con la
partición aleatoria. Pero una partición "por grupos" solo mide extrapolación si el grupo
reservado queda realmente lejos de lo conocido; por eso la distancia al vecino de entrenamiento
más cercano (análisis S1) es parte del marco, no un detalle técnico.

### 2.2.4 Utilidad comparable

Un modelo de sintetizabilidad se usa para **priorizar**: de muchos candidatos, elegir unos pocos.
Su utilidad depende de cuántas perovskitas reales recupera (TPR) **para un número dado de
candidatos propuestos** (P(ŷ = 1)). Por eso:

- el punto de operación se fija sin mirar el conjunto de prueba (recall nominal 0,90 en el bucle
  interno), y la caída de la TPR externa mide cuánto se degrada ese umbral al extrapolar (H1);
- la comparación con τ, cuyo umbral viene de fuera, se hace a igual P(ŷ = 1) (H2).

### 2.2.5 Del modelo a los candidatos

El objetivo exploratorio (OE4) añade una segunda condición a la sintetizabilidad: la
**estabilidad en el medio de uso**. Un candidato útil para aplicaciones en contacto con fluidos
biológicos tiene que ser sintetizable, estable en agua a pH fisiológico y no tóxico. Estas
condiciones no se combinan en una sola puntuación, porque sus escalas no son comparables: se
representan como un **frente de Pareto** (máxima sintetizabilidad, mínima ΔG_pbx) tras un filtro
de toxicidad.

### 2.2.6 Síntesis

En una frase: la tesis estudia la **validez de la evaluación** de modelos que estiman un
concepto no observable (sintetizabilidad como perovskita) a partir de un sustituto sesgado
(registro experimental), con dos amenazas principales —la fuga de información y la circularidad o
procedencia de la información— y una pregunta central —cuánto se degrada el rendimiento al pasar
de interpolar a extrapolar—, respondida con reglas fijadas de antemano.

## 2.3 Estado del arte

La revisión se hizo sobre 24 trabajos verificados en Crossref, diez de ellos leídos a texto
completo (Anexo B). No es una revisión sistemática: la afirmación de que "ningún trabajo hace X"
vale para el conjunto revisado.

### 2.3.1 Predicción de la formabilidad de perovskitas

Los factores geométricos (t, μ) son la herramienta clásica. Bartel et al.
[@bartel2019tolerance] proponen τ, que mejora la clasificación de compuestos ABX₃ caracterizados a
condiciones ambiente hasta una exactitud del 92 %. τ es la línea base de referencia de esta tesis.
Dos rasgos del trabajo importan aquí: su definición de perovskita es la misma que la nuestra
(octaedros que comparten vértices), y sus etiquetas son a condiciones ambiente, lo que explica
que clasifique como no perovskitas algunas fases de alta presión. Como τ se ajustó con un
conjunto que contiene 152 de nuestras 193 composiciones positivas, toda evaluación de τ sobre esos
compuestos es *in-sample*.

### 2.3.2 Aprendizaje PU para la sintetizabilidad

- **Primeras aplicaciones.** Frey et al. [@frey2019mxenes] aplican bagging PU para predecir la
  sintetizabilidad de MXenes y sus precursores. Jang et al. [@jang2020structure] lo extienden a
  materiales inorgánicos con redes de grafos y una prueba temporal: entrenando hasta 2014,
  reportan una TPR del 86,2 % en materiales publicados en 2015–2019, frente al 87,4 % en prueba
  aleatoria. Jang et al. [@jang2024stoichiometry] trabajan después con la estequiometría de
  óxidos.
- **Perovskitas.** Gu et al. [@gu2022perovskite] combinan redes de grafos cristalinos, PU y
  aprendizaje por transferencia sobre perovskitas de MP, OQMD y AFLOW (943 cristales sintetizados
  y 11 964 virtuales, de todas las clases). Reportan una TPR de 0,957 sobre un 10 % aleatorio de
  los cristales sintetizados, con una única partición, a nivel de cristal. Su comparación con τ
  usa subconjuntos y umbrales distintos. Desai et al. [@desai2025bridging] aplican PU a
  perovskitas haluro y calcogenuro, con validación cruzada aleatoria repetida.
- **Óxidos.** SynCoTrain [@amariamir2025syncotrain] aborda la generalización con
  co-entrenamiento de dos redes de grafos, pero evalúa con particiones aleatorias. Chung, Walsh y
  Payne [@chung2025solidstate], el antecedente químico más cercano, aplican bagging PU a óxidos
  ternarios sintetizados en estado sólido, con etiquetas revisadas a mano y solo validación
  cruzada aleatoria repetida.
- **Composición sola.** SynthNN [@antoniuk2023synthnn] predice la sintetizabilidad solo a partir
  de la composición y añade una prueba temporal por décadas; sus métricas tratan los compuestos
  generados artificialmente como negativos. Zhu et al. [@zhu2023synthesizability] usan una
  partición temporal por fecha de carga en Materials Project, que no es el año de síntesis.
- **Otros.** CPUL [@sun2025cpul] reserva todos los compuestos con hierro como un único caso de
  elemento reservado; Aydın et al. [@aydin2026tree] comparan modelos PU basados en árboles.

### 2.3.3 Evaluación fuera de distribución en materiales

Meredig et al. [@meredig2018] introducen LOCO-CV y muestran que la extrapolación es más difícil
de lo que sugiere la validación cruzada aleatoria. MatFold [@witman2025matfold] estandariza
protocolos de partición y muestra que el error de modelos de propiedades crece al pasar de
particiones aleatorias a particiones por sistema químico o elemento; no está pensado para PU ni
ofrece particiones por sitio cristalográfico, por familia del elemento B ni por k-means. Li et
al. [@li2025ood] advierten que muchas pruebas OOD reflejan interpolación. Davariashtiyani et al.
[@davariashtiyani2024bias] muestran que mezclar fuentes de datos experimentales y computacionales
induce sesgos que los modelos de sintetizabilidad aprenden, y Schlesinger et al.
[@schlesinger2026thermodynamic] que estos modelos tienden a sobrepredecir la síntesis.

### 2.3.4 Matriz comparativa

| Trabajo | Materiales | Representación | Evaluación | Extrapolación química sistemática | Comparación con τ a igual P(ŷ=1) |
|---|---|---|---|---|---|
| Gu et al. (2022) | Perovskitas (todas) | Grafo | 10 % aleatorio, por cristal | No | No |
| SynCoTrain (2025) | Óxidos | Grafo | Aleatoria | No | — |
| Chung et al. (2025) | Óxidos ternarios | Composición | 10-fold aleatorio × 10 | No | — |
| Desai et al. (2025) | Perovskitas haluro/calcogenuro | Descriptores | K-fold aleatorio repetido | No | — |
| SynthNN (2023) | Inorgánicos | Composición | Aleatoria + temporal | Temporal | — |
| Jang et al. (2020) | Inorgánicos | Grafo | Aleatoria + temporal | Temporal | — |
| CPUL (2025) | Inorgánicos | Grafo | Aleatoria + compuestos con Fe | Un elemento | — |
| **Esta tesis** | **Perovskitas óxido ABO₃** | **Composición y grafo** | **Aleatoria, por A, por B, por familia, por clúster y temporal; prueba externa por grupos** | **Sí** | **Sí** |

### 2.3.5 Brecha

El conjunto revisado ya ofrece herramientas de partición fuera de distribución, particiones
temporales y un caso aislado de elemento reservado. Lo que falta, y aborda esta tesis, es una
evaluación **preregistrada** de la sintetizabilidad PU de **perovskitas óxido** con particiones
**sistemáticas** por elemento A, elemento B, familia y clúster químico; con etiquetas **por
composición** e identificación por **conectividad**; con una comparación con τ **a igual tasa de
predicción positiva** y margen de no inferioridad fijado de antemano; y con control de la
**procedencia de la estructura** al reevaluar el modelo de grafos de referencia.
