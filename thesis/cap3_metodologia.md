<!--
Tesis de maestría — Capítulo 3 (borrador, F6.4): Metodología. Versión en español y ampliada de
paper/manuscript/02_methods.md. Fuentes: docs/preregistro.md, configs/, informes de results/ F1–F5.
Citas con claves de paper/references.bib. El modelo de grafos (H3) se completó el 2026-12-07,
con la corrida en GPU del grupo.
-->

# Capítulo 3. Metodología

## 3.1 Tipo y diseño de la investigación

La investigación es **cuantitativa, computacional y de carácter evaluativo**: no propone un
algoritmo nuevo, sino que mide, con reglas fijadas de antemano, cómo se comportan modelos y reglas
existentes bajo distintas condiciones de evaluación. Combina dos componentes:

- un **componente confirmatorio** (OE1–OE3), con tres hipótesis cuyas reglas de decisión,
  márgenes y pruebas estadísticas se **preregistraron** antes de entrenar ningún modelo
  (Anexo A). La manipulación central es el **esquema de partición** de los datos (aleatorio frente
  a por grupos químicos); la variable respuesta es la tasa de verdaderos positivos sobre
  positivos reservados;
- un **componente exploratorio** (OE4), sin hipótesis, que combina la sintetizabilidad predicha
  con la estabilidad acuosa calculada para priorizar candidatos.

El diseño es de **medidas repetidas pareadas**: cada composición positiva se evalúa con cada
modelo, en cada esquema y con cada una de diez semillas aleatorias, y todas las comparaciones se
hacen pareadas por composición.

## 3.2 Fases

| Fase | Contenido | Objetivo |
|---|---|---|
| F0 | Preregistro, revisión de literatura, entorno reproducible | — |
| F1 | Descarga de datos, identificación de perovskitas, validación manual, etiquetado, particiones y conjunto de prueba congelado | OE1 |
| F2 | Variables (`pre_dft`, `post_dft`), auditoría de variables, líneas base | OE1–OE3 |
| F3 | Modelos PU, prior de clase, validación cruzada anidada, formabilidad, modelo de grafos, sensibilidades | OE2–OE3 |
| F4 | Pruebas confirmatorias, interpretabilidad (SHAP), evaluación única en el conjunto de prueba | OE2–OE3 |
| F5 | Estabilidad acuosa (Pourbaix), toxicidad, frente de Pareto, lixiviación | OE4 |

## 3.3 Datos: población, unidad de análisis y muestra

**Población.** Óxidos ABO₃ ordenados y estequiométricos registrados en Materials Project
[@jain2013materials], versión de la base de datos 2026.09.28 (consulta del 13 de noviembre de
2026). Se excluyen las entradas retiradas y los candidatos generados por el modelo GNoME, que se
marcan aparte. La consulta devolvió **2 563 entradas**. Las versiones de los paquetes, los
parámetros de la consulta y el hash SHA-256 de cada archivo quedan registrados en
`data/MANIFEST.json`.

**Unidad de análisis.** La **composición reducida** (por ejemplo, SrTiO₃), no la entrada ni el
cristal. Una composición puede tener varias entradas (polimorfos); etiquetar y particionar por
composición impide que un polimorfo quede en entrenamiento y otro de la misma composición en
prueba.

**Fuentes externas.** Los datos de Gu et al. [@gu2022perovskite] (Zenodo) para su reevaluación, y
la tabla de Bartel et al. [@bartel2019tolerance] para τ y para los negativos de formabilidad.

### 3.3.1 Identificación de perovskitas

Cada entrada se clasifica a partir de su estructura con pymatgen [@ong2013pymatgen]:

1. se asignan estados de oxidación (análisis de valencia de enlace o, si falla, conjetura por
   composición);
2. se calcula la coordinación con CrystalNN [@pan2021crystalnn];
3. una entrada es **perovskita** si sus octaedros BO₆ comparten **solo vértices**, cada O une
   exactamente dos B, el ángulo B–O–B mínimo es ≥ 135° y el sitio A tiene coordinación 8–12
   (para cationes A con par libre —Bi, Pb, Sn, Sb, Tl, Hg— basta con ≥ 8 O a menos de 3,3 Å);
4. los compuestos con polianiones se excluyen; los politipos hexagonales (octaedros que comparten
   caras) se clasifican aparte; los casos que no cumplen todos los criterios por poco se marcan
   como **límite**.

Resultado: 1 244 entradas perovskita (329 experimentales), 255 límite, 63 politipos hexagonales,
390 polianiones y 611 no perovskitas. La conectividad se contrastó con la similitud estructural
al prototipo cúbico: coinciden en 1 164 de las 1 244 perovskitas; las discrepancias son, sobre
todo, estructuras muy distorsionadas o límite, que es donde la conectividad discrimina mejor.

**Validación manual.** La autora revisó a mano **59 casos límite** el 13 de noviembre de 2026. En
los 42 casos con decisión clara, la regla automática coincidió en 42 (IC 95 % de Clopper–Pearson:
0,92–1,00). De los 17 casos límite revisados, 3 resultaron perovskitas, 6 no perovskitas y 8
dudosos.

### 3.3.2 Etiquetado

| Etiqueta | Definición | Composiciones |
|---|---|---|
| Positiva (P) | Al menos un polimorfo perovskita con registro experimental (`theoretical == False` en MP, contrastado con sus identificadores de ICSD) | 226 |
| No etiquetada (U) | Sin registro experimental | 824 |
| Sintetizada no perovskita | Registro experimental solo en estructuras no perovskita | 84 |
| Ambigua | Sintetizada, sin evidencia firme de perovskita | 25 |
| Polianión | Excluida | 160 |

El conjunto PU tiene **1 050 composiciones** (prevalencia de positivas etiquetadas: 21,5 %). Las
ambiguas quedan fuera de P y de U en el análisis principal y se cuentan como P en una
sensibilidad. Dos **banderas** se conservan en vez de excluir: fases de alta presión o
metaestables, y estados de oxidación ambiguos; el análisis se repite sin ellas.

### 3.3.3 Conjunto de prueba externo congelado

Antes de cualquier modelado se reservó un **conjunto de prueba definido por grupos**: todas las
composiciones cuyo elemento B pertenece a un conjunto de elementos elegidos con una semilla fija
(`holdout_seed = 2026`), estratificando por familia hasta cubrir ~10–15 % de las positivas. Los
elementos reservados son Mn (3d); Mo, Pd y Zr (4d/5d); Np y Th (4f/5f); y Bi y Ge (grupos
principales). El conjunto tiene **126 composiciones (33 P, el 14,6 % de las positivas; 93 U)**.
Su forma canónica tiene un hash SHA-256 registrado en el preregistro, solo se lee con una función
protegida por una variable de entorno, y una prueba automática impide que el código de
entrenamiento lo mencione.

Todo el entrenamiento, el ajuste y la validación cruzada usan el resto: el **train pool de 924
composiciones (193 P, 731 U)**.

**Evaluación única.** Antes de desbloquear el conjunto, el modelo final de cada semilla se ajustó
con todo el train pool y el mismo bucle interno (configuración y umbral a recall nominal 0,90), y
los umbrales, las configuraciones elegidas y los hashes de los modelos se registraron en git.
Después se puntuaron las composiciones reservadas con esos modelos y umbrales, sin cambios, una
sola vez. La evaluación es descriptiva (no vuelve a decidir H1–H3): TPR micro-agregada y
P(ŷ = 1 | U), con intervalos de bootstrap jerárquico por elemento B; TPR por elemento; curvas
TPR–P(ŷ = 1) de todos los modelos; y diferencia frente a τ a la P(ŷ = 1) de τ. La expectativa
preregistrada, que no es una regla de decisión, era una TPR comparable a la de validación cruzada
por elemento B (0,847) y por familia (0,689).

## 3.4 Variables

### 3.4.1 Variable respuesta

La etiqueta P/U de cada composición. En evaluación, la **TPR** sobre positivos reservados y, como
control, la **tasa de predicción positiva entre los no etiquetados**, P(ŷ = 1 | U).

### 3.4.2 Variables predictoras

| Familia | Contenido | Disponibilidad |
|---|---|---|
| `pre_dft` (principal) | 149 variables de composición MAGPIE [@ward2016magpie] (132 estadísticos de 22 propiedades elementales, 6 de estequiometría, 8 de orbitales de valencia y 3 iónicas) + t + μ: 151 en total | Solo la fórmula |
| `post_dft` (cota superior) | `pre_dft` + E_hull y energía de formación del polimorfo perovskita de menor energía (GGA/GGA+U) | 780 composiciones del train pool (193 P, 587 U) |
| `pre_dft_tau` (sensibilidad) | `pre_dft` + τ | Solo la fórmula |

Los factores t y μ se calculan con la asignación de estados de oxidación y los radios de Shannon
[@shannon1976radii] de Bartel et al. [@bartel2019tolerance]. Faltan en las composiciones sin
asignación con balance de carga (287 U, ninguna P); se imputan con la mediana y un **indicador de
dato faltante**, dentro del flujo de preprocesamiento.

τ no forma parte de la familia principal porque se ajustó con una tabla que contiene 152 de las
193 positivas del train pool.

**Auditoría.** Se verificó que ninguna variable derive de la etiqueta ni de información posterior
a la síntesis. La E_hull se trata con cautela por la circularidad del casco convexo (Sección
2.2.2): `post_dft` se informa como cota superior, siempre junto a una línea base de solo E_hull.

## 3.5 Modelos y líneas base

**Modelo PU.** Bagging PU [@mordelet2014bagging] con 20 bolsas: cada bolsa contiene todas las P
del entrenamiento y el mismo número de U tomadas con reemplazo; la puntuación es la media de las
probabilidades de las bolsas. El aprendiz base (bosque aleatorio de 25 árboles o *gradient
boosting* de 50 árboles con tasa 0,1) y sus hiperparámetros se eligen en el bucle interno entre
15 configuraciones por semilla, sorteadas sin reemplazo de una rejilla fija. Todo el
preprocesamiento va dentro de un `Pipeline` de scikit-learn [@pedregosa2011sklearn] ajustado solo
con el entrenamiento de cada fold.

**Líneas base**, evaluadas en los mismos folds:

- τ < 4,18 [@bartel2019tolerance], umbral externo;
- ventana de Goldschmidt 0,825 < t < 1,059 (0,8 < t < 1,0 como sensibilidad);
- E_hull ≤ 0,05 eV/átomo y un modelo logístico de solo E_hull;
- un modelo logístico de **solo simetría** (grupo espacial y sistema cristalino de la entrada de
  `post_dft`): el control de procedencia de la estructura;
- balance de carga con los estados de oxidación observados en ICSD;
- un clasificador aleatorio.

**Prior de clase.** Se estima con Elkan–Noto [@elkan2008learning] y TIcE [@bekker2018tice], con
variantes como sensibilidad. Es descriptiva: ninguna métrica la necesita.

**Modelo de grafos (H3).** Se reevalúa el modelo de grafos de Gu et al. [@gu2022perovskite] en un
entorno aislado, con su propio código. Primero se reprodujo su inferencia con sus pesos publicados
(puntuaciones idénticas hasta 10⁻⁶; TPR del ensamble 0,957 en su partición) y se midió el efecto de
deduplicar su partición aleatoria por composición (S2: ΔTPR = +0,004 [−0,001, +0,010]); la fuga
entre polimorfos no explica su resultado.

Para H3 se fijó el protocolo antes de entrenar ningún grafo sobre el train pool (decisiones de la
autora del 20 de noviembre de 2026):

- **Arquitectura e hiperparámetros de Gu et al.:** red de convolución sobre grafos cristalinos con
  64 variables por átomo y una convolución, grafos construidos con su código (radio de vecinos de
  7 Å), Adam con tasa de aprendizaje 10⁻³, lote de 512, 50 épocas y la época con mejor ROC-AUC de
  validación.
- **Entrenamiento desde cero**, sin sus pesos preentrenados con datos de Materials Project, para que
  el grafo no aporte información de DFT a una comparación con un modelo solo composicional.
- **Bagging PU con 20 bolsas**, como el modelo composicional: todas las positivas del entrenamiento
  y el mismo número de no etiquetadas con reemplazo; el 10 % de cada clase de cada bolsa se aparta
  para validación. La puntuación es la media de las bolsas.
- **Sin bucle interno:** H3 compara a la P(ŷ = 1) del modelo composicional en cada fold, así que
  solo hacen falta las puntuaciones de prueba.
- **Dos criterios de estructura.** (A, confirmatorio) la entrada perovskita de menor energía de cada
  composición, la misma de `post_dft` y de la línea base de solo simetría: 780 composiciones (193 P,
  587 U); 49 de los 990 folds no tienen ninguna en prueba y se omiten. (S3, exploratorio) un
  prototipo cúbico ideal Pm-3m para las 924 composiciones, con a = 2 (r_B + 1,40 Å) a partir del
  radio de Shannon de B que usa t; donde t no está definido (343 composiciones, 342 U), a es la
  mediana del train pool (4,08 Å). S3 elimina la procedencia: todas las composiciones reciben una
  geometría igual de idealizada.
- **Ejecución:** una NVIDIA RTX 4090 del grupo, PyTorch 2.15.0 en modo determinista, 10 semillas,
  941 folds para A y 990 para S3, en 5,6 h. Sin el modo determinista, dos corridas del mismo fold
  diferían hasta 0,027 en la puntuación; con él son idénticas. Entre equipos, las puntuaciones
  difieren hasta 0,006 (dos GPU) y 0,024 (GPU frente a CPU), por lo que el dispositivo se registra
  con la corrida.

El contraste estadístico de H3 y el control de procedencia se describen en la Sección 3.8.

## 3.6 Esquemas de partición

| Esquema | Definición | Folds (semilla 0) | Papel |
|---|---|---|---|
| `random` | 5 folds aleatorios de composiciones | 5 | Referencia (interpolación) |
| `group_system` | GroupKFold por sistema A–B | 5 | Diagnóstico |
| `loeo_A` | Se reserva un elemento A | 69 (38 sin positivas) | Confirmatorio |
| `loeo_B` | Se reserva un elemento B (los B con < 5 positivas se fusionan por familia) | 16 | Confirmatorio |
| `family` | Se reserva una familia del elemento B (3d; 4d/5d; 4f/5f; grupos principales) | 4 | Confirmatorio |
| `cluster` | LOCO-CV [@meredig2018]: k-means (k = 5) sobre MAGPIE estandarizado | 5 | Confirmatorio |
| `temporal` | Positivas caracterizadas desde 2009 en prueba | 1 | Ampliación |

En ABO₃ cada sistema A–B contiene una sola composición, de modo que `group_system` coincide con
`random` por construcción. La silueta de k-means es plana entre k = 2 y k = 10 (0,15–0,17); se fijó
k = 5. Se usó una implementación propia y no MatFold [@witman2025matfold], que no ofrece
particiones por sitio A/B, por familia, por k-means ni temporales.

**¿Extrapolan los esquemas? (S1).** Para cada composición de prueba se calcula la distancia a la
composición de entrenamiento más cercana en el espacio MAGPIE estandarizado y proyectado por PCA
al 95 % de la varianza (ajustados con el entrenamiento). Un grupo es extrapolativo si su distancia
mediana supera el percentil 95 de las distancias en `random` (4,95). Solo `cluster` tiene todas
sus positivas en grupos extrapolativos; `loeo_A` (0 %), `loeo_B` (12 %) y `family` (25 %) son, por
la regla preregistrada, esquemas de **extrapolación débil**. El resultado se mantiene sin PCA
[@li2025ood].

## 3.7 Protocolo de entrenamiento y evaluación

**Validación cruzada anidada.** En cada fold externo, un bucle interno de 3 folds estratificados
produce puntuaciones fuera de fold para todo el entrenamiento. Para cada configuración, el umbral
t* es el percentil 10 de las puntuaciones fuera de fold de las positivas (**recall nominal
0,90**); se elige la configuración con menor P(ŷ = 1) interna en t*, se reentrena con todo el
entrenamiento externo y t* se aplica sin cambios a la prueba externa.

**Semillas.** Diez semillas (0–9). De cada una, `numpy.random.SeedSequence(seed).spawn(3)` da
flujos independientes para la asignación de folds, el muestreo PU y la inicialización de modelos;
cada tarea extiende esa clave con (esquema, fold, candidato), de modo que los resultados no
dependen del orden de ejecución. En los esquemas que dejan un grupo fuera, los folds son
deterministas y la semilla solo afecta al bagging y a los modelos.

**Métricas.**

- **Principal:** TPR en el punto de operación, micro-agregada sobre folds, con P(ŷ = 1 | U).
- **Comparaciones entre modelos:** a **igual P(ŷ = 1)** en cada fold; el comparador se umbraliza
  para igualar la tasa de la referencia, repartiendo los bloques de puntuaciones empatadas.
- **Secundarias:** TPR a P(ŷ = 1) fija (0,05; 0,10; 0,20), curvas TPR–P(ŷ = 1), Lee–Liu
  [@lee2003weighted] solo para ordenar, y exactitud, F1 y ROC-AUC con U como negativos solo como
  cotas inferiores.

## 3.8 Análisis estadístico

**Unidad.** Para cada positiva c, h_M,e(c) es la fracción de las diez semillas en que el modelo M
la recupera en el esquema e; su media sobre las positivas es la TPR micro-agregada. Todas las
diferencias son pareadas por composición. Márgenes: δ₁ = δ₂ = 0,05 en TPR absoluta.

| Hipótesis | Estadístico | Criterio por esquema | Conclusión global |
|---|---|---|---|
| H1 | ΔTPR_g = media[h_random − h_g] del PU `pre_dft` | p bilateral con Holm < 0,05 **y** ΔTPR_g ≥ δ₁ | Los 4 esquemas (intersección–unión) |
| H2 | Δ_g = media[h_PU − h_τ] a la P(ŷ = 1) de τ | p unilateral de H₀: Δ_g ≤ −δ₂, con Holm, < 0,025 | Los 4 esquemas |
| H3 | D_g = [ventaja del grafo en `random`] − [en g] | IC 95 % > 0, con Holm | Los 4 esquemas |

**H3 y control de procedencia.** Para cada positiva c, D(c) = [h_grafo,random(c) − h_PU,random(c)]
− [h_grafo,g(c) − h_PU,g(c)], con el grafo umbralizado a la P(ŷ = 1) del modelo composicional en
cada fold y este restringido a las mismas composiciones. D > 0 indica que la ventaja del grafo se
reduce al extrapolar. El mismo contraste se calcula para la línea base de solo simetría, y la regla
preregistrada dice que, si en `random` esa línea base alcanza al menos el 50 % de la ventaja del
grafo sobre el modelo composicional, la ventaja del grafo se interpreta como posiblemente debida a
la procedencia de la estructura. S3 se informa con el mismo contraste e intervalos, sin decisión ni
corrección de Holm.

**Bootstrap jerárquico.** B = 10 000 remuestreos e intervalos por percentiles. Primer nivel: las
unidades químicas (el elemento A en `loeo_A`, el elemento B en los demás, estratificado por familia
en `family`); segundo nivel: las positivas dentro de cada unidad elegida. Cada hipótesis y esquema
usa su propio flujo aleatorio, derivado de una semilla del bootstrap distinta de las demás. Holm
[@holm1979simple] corrige las cuatro pruebas de cada hipótesis.

**Potencia.** Un cálculo previo a los datos dio una potencia de 0,71–0,95 para detectar una caída
real de 0,10 en H1, y una potencia moderada para H2. Por eso un resultado no concluyente se
informa como tal, sin leerlo como inferioridad ni como equivalencia.

**Comparaciones secundarias.** En `random` y `cluster` (validación cruzada repetida con folds
aleatorios), el PU `pre_dft` se compara con cada línea base en la TPR a P(ŷ = 1) = 0,10 por fold,
con la prueba t corregida de Nadeau y Bengio [@nadeau2003inference] y Holm dentro de cada esquema.

**Validación de formabilidad.** Las 73 composiciones ABO₃ sintetizadas no perovskita del conjunto
principal (nuestro etiquetado más los negativos de Bartel et al., sin conflictos ni elementos B
reservados) son negativos verdaderos para la pregunta más estrecha de la *formabilidad*. Se
informa la tasa de falsos positivos de cada modelo y el ROC-AUC entre perovskitas conocidas y
esos negativos.

**Análisis de sensibilidad.** Catorce análisis preregistrados; diez como corridas propias con
las diez semillas, comparadas de forma pareada con el análisis principal: sin fases de alta
presión o metaestables; sin estados de oxidación ambiguos; r2SCAN en lugar de GGA/GGA+U; ángulo
B–O–B ≥ 140°; grupos pequeños de `loeo_B` sin fusionar; recall nominal 0,80 y 0,95; solo U con
balance de carga; sitios A/B asignados por tamaño; ambiguas como P; y `pre_dft` + τ.

**Interpretabilidad.** Para el modelo final de cada semilla (entrenado con todo el train pool),
TreeSHAP exacto [@lundberg2020trees] sobre la salida de cada bolsa, promediado sobre las bolsas, con
comprobación de aditividad. Importancia por variable y por grupo (los estadísticos de una misma
propiedad MAGPIE juntos), y estabilidad entre semillas con la correlación de Spearman de los
rankings y el solapamiento del top-k.

## 3.9 Componente exploratorio: estabilidad acuosa (OE4)

- **Composiciones:** las 780 del train pool con polimorfo perovskita GGA/GGA+U (193 P como
  referencia y 587 U).
- **Diagramas de Pourbaix** del sistema A–B–O–H de cada composición, con las entradas de Materials
  Project (GGA/GGA+U con correcciones acuosas) y los iones de referencia del proyecto
  `ion_ref_data` de MPContribs, en diagramas multielemento con A : B = 1 : 1
  [@patel2019efficient].
- **ΔG_pbx** [@singh2017electrochemical] de la entrada perovskita, en una rejilla de potenciales
  de −0,2 a +0,4 V frente al electrodo estándar de hidrógeno (paso 0,05 V), a pH 7,4, 6,5 y 5, con
  iones a 10⁻⁶ y 10⁻⁸ M. Se informa el peor caso (máximo en la ventana) y el mejor (mínimo), con la
  referencia de ~0,5 eV/átomo.
- **Toxicidad:** se marcan las composiciones con Pb, Co, Ni, Cd, Tl o elementos radiactivos, y las
  que liberan Ba²⁺ soluble o Cr⁶⁺ en la ventana.
- **Frente de Pareto** entre la puntuación PU fuera de fold (esquema `random`, media de 10 semillas)
  y el ΔG_pbx a pH 7,4 y 10⁻⁶ M, sobre las U sin marcas.
- **Lixiviación:** qué metal de cada sitio aparece disuelto en la ventana, como lectura
  termodinámica del diagrama.

Es un análisis de equilibrio, sin cinética ni medio biológico; sus limitaciones se discuten en el
Capítulo 7.

## 3.10 Reproducibilidad y consideraciones éticas

- **Entorno.** Python 3.12 con `uv`; dependencias fijadas en `uv.lock`. Cada corrida guarda en
  `run_metadata.json` el commit, el hash de la configuración, las versiones de los paquetes, el
  hash de `uv.lock`, las semillas, la versión de Materials Project, la CPU y los tiempos, y se
  niega a correr con cambios sin registrar en el repositorio.
- **Configuración.** Todo experimento se lanza desde un archivo YAML; no hay parámetros escritos
  en el código. Cada figura y tabla se genera con un script a partir de los resultados y guarda los
  hashes de sus entradas.
- **Pruebas automáticas** de fuga de información: sin solapamiento de composiciones ni de grupos
  entre entrenamiento y prueba, preprocesamiento ajustado solo con el entrenamiento, y prohibición
  de leer el conjunto de prueba desde el código de entrenamiento.
- **Licencias.** Las estructuras de ICSD no se redistribuyen; solo identificadores y variables
  derivadas. Las de Materials Project son de licencia CC BY 4.0.
- **Uso de inteligencia artificial.** El desarrollo del código y parte de la redacción se
  apoyaron en un asistente de programación (Claude Code). Todas las decisiones metodológicas las
  tomó la autora y quedan registradas con fecha en la bitácora del proyecto; el asistente no es
  autor.
- **Desviaciones del preregistro** (Anexo A): 20 bolsas en lugar de 50, por coste; el preregistro
  se congela después de la validación cruzada y antes de abrir el conjunto de prueba; el control S3
  y el protocolo del modelo de grafos se añadieron antes de entrenar ningún grafo; los pares y la
  métrica de Nadeau–Bengio se fijaron antes de calcularlos; SHAP *path-dependent* en lugar de
  intervencional, porque este no es aditivo con *gradient boosting*; el protocolo de la
  evaluación externa (§5.1 del preregistro) se precisó el 2026-12-07, antes de abrir el conjunto;
  el preregistro no se depositó en OSF, sino que se congeló como etiqueta de git y versión
  pública de GitHub (`preregistro-v1`, 2026-12-10) antes de abrir el conjunto reservado; y ese
  mismo día, antes de la evaluación, una orden de inspección mostró por error dos filas del
  archivo reservado (dos U), sin efecto sobre los modelos, que ya estaban registrados.
