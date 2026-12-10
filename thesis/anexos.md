<!--
Tesis de maestría — Anexos (borrador, F6.4). Fuentes: docs/preregistro.md (§12),
docs/revision_literatura.md, docs/validacion_manual.md, data/splits/HASHES.json,
data/MANIFEST.json y results/runs_index.csv. Escrito el 2026-12-10.
-->

# Anexos

## Anexo A. Preregistro y registro de desviaciones

El preregistro completo está en `docs/preregistro.md` del repositorio del proyecto, con su
versión en PDF en `docs/osf/preregistro_posada_rodas_ramirez_2026.pdf`. Fija, antes de entrenar
ningún modelo, la definición de positivo, los esquemas de partición, el conjunto de prueba
externo, el punto de operación, las hipótesis H1–H3 con sus márgenes (δ₁ = δ₂ = 0,05), las
pruebas estadísticas y los análisis de sensibilidad.

**Congelado.** No se depositó en OSF (véase la tabla). Se congeló con la etiqueta de git
`preregistro-v1`, sobre el commit `9750a92`, publicada como versión de GitHub el 2026-12-10 a las
01:57:26 UTC, antes de abrir el conjunto de prueba externo. Huellas SHA-256 de lo congelado:

| Archivo | SHA-256 |
|---|---|
| `docs/preregistro.md` (en `9750a92`) | `8529a4cac70308bac1b02b81abe532710a2cff4bf695da62d692eac097bf011a` |
| PDF del preregistro | `93fe30f8a2fc8534eab99e8d18208fa9bf19496de41e23863da2ceac3f8685d0` |
| `data/splits/holdout_frozen.csv` (forma canónica) | `8eb201620f3851b1e007afb22a1152f584ce344928752d663e65dfc381937e15` |

**Registro de desviaciones** (resumen de la §12 del preregistro, que tiene el texto completo):

| Fecha | Desviación | Efecto |
|---|---|---|
| 2026-11-14 | 20 bolsas en el bagging PU en lugar de 50, por coste, antes de analizar resultados | Ninguno detectable: ΔTPR +0,001 (`pre_dft`) en 100 folds de control |
| 2026-11-19 | Se añade el control exploratorio S3 de H3 (prototipos cúbicos ideales) | Ninguno sobre las decisiones confirmatorias |
| 2026-11-20 | Modelo de grafos entrenado desde cero, sin bucle interno y con 20 bolsas | El grafo puede rendir menos que en su artículo; la reproducción con sus pesos se informa aparte |
| 2026-11-20 | Pares y métrica de las comparaciones de Nadeau–Bengio fijados después de ver F3.3 y antes de calcularlas | Ninguno sobre H1–H3 (no confirmatorias) |
| 2026-11-20 | SHAP *path-dependent* en lugar de intervencional (no aditivo con *gradient boosting*) | Descriptivo; no afecta a H1–H3 |
| 2026-12-07 | Protocolo de la evaluación externa (§5.1) precisado después de la validación cruzada y antes de abrir el conjunto | La evaluación se declara descriptiva |
| 2026-12-10 | El preregistro se congela después de la validación cruzada, no antes de entrenar | Las reglas confirmatorias están fechadas en git antes de descargar los datos y no cambiaron |
| 2026-12-10 | Exposición accidental de dos filas del conjunto reservado (dos U) por una orden de consola, antes de la evaluación | Ninguno sobre los modelos, ya registrados; se declara |
| 2026-12-10 | Sin depósito en OSF; congelado como etiqueta de git y versión de GitHub | Marca de tiempo verificable, dependiente de la plataforma |

## Anexo B. Revisión de la literatura

La revisión del estado del arte (Sección 2.3) se hizo sobre 24 trabajos con metadatos verificados
en Crossref. Fuentes: Crossref (metadatos por DOI), arXiv y nature.com (texto completo de acceso
abierto), Semantic Scholar y OpenAlex (resúmenes) y Consensus (búsqueda semántica). Cada trabajo
tiene un nivel de verificación: **TC**, texto completo leído y cifras citadas textualmente;
**R**, solo resumen; **M**, solo metadatos. No es una revisión sistemática: la afirmación de que
"ningún trabajo hace X" vale para el conjunto revisado. Las fichas completas de los trabajos
núcleo están en `docs/revision_literatura.md`.

**Trabajos revisados**

| Clave BibTeX | Trabajo | Nivel | Papel en el proyecto |
|---|---|---|---|
| `gu2022perovskite` | Gu et al., *npj Comput. Mater.* 8:71 (2022) | TC | Modelo que se reevalúa (H3, F3.5) |
| `amariamir2025syncotrain` | SynCoTrain, *Digital Discovery* (2025) | TC (arXiv v1 y versión publicada) | PU para óxidos; "generalización" sin particiones por grupos |
| `desai2025bridging` | Desai et al., *MLST* (2025) | TC (arXiv) | PU para perovskitas haluro/calcogenuro |
| `antoniuk2023synthnn` | SynthNN, *npj Comput. Mater.* 9:155 (2023) | TC | Composicional; precedente de partición temporal |
| `chung2025solidstate` | Chung, Walsh y Payne, *Digital Discovery* 4:2439 (2025) | TC | **El más cercano: PU para óxidos ternarios**, solo CV aleatoria |
| `meredig2018` | Meredig et al., *MSDE* 3:819 (2018) | TC | LOCO-CV (esquema `cluster`) |
| `witman2025matfold` | Witman y Schindler, *Digital Discovery* 4:625 (2025) | TC + README | Herramienta de particiones (F1.7) |
| `bartel2019tolerance` | Bartel et al., *Sci. Adv.* 5:eaav0693 (2019) | TC | τ: línea base y comparador de H2 |
| `jang2020structure` | Jang et al., *JACS* 142:18836 (2020) | R | PU con grafos; precedente temporal |
| `jang2024stoichiometry` | Jang et al., *Matter* 7:2294 (2024) | R | PU por estequiometría (óxidos) |
| `frey2019mxenes` | Frey et al., *ACS Nano* 13:3031 (2019) | R | PU en materiales (MXenes) |
| `sun2025cpul` | Sun y Yuan, *Comput. Phys. Commun.* 308:109465 (2025) | R | Precedente: reserva todos los compuestos con Fe |
| `li2025ood` | Li et al., *Commun. Mater.* 6:9 (2025) | R | Las pruebas OOD suelen ser interpolación |
| `davariashtiyani2024bias` | Davariashtiyani et al., *MLST* 5:040501 (2024) | R | Sesgo por la fuente de los datos (apoya el control de H3) |
| `zhu2023synthesizability` | Zhu et al., *ACS Omega* 8:8210 (2023) | R | Partición temporal por fecha de MP |
| `schlesinger2026thermodynamic` | Schlesinger et al., *Mater. Horiz.* 13:8188 (2026) | R | Los modelos de sintetizabilidad sobrepredicen |
| `aydin2026tree` | Aydın et al., *Adv. Theory Simul.* 9:e70395 (2026) | R | Benchmark PU con árboles |
| `mordelet2014bagging` | Mordelet y Vert, *Pattern Recognit. Lett.* 37:201 (2014) | M | Bagging PU (F3.1) |
| `elkan2008learning` | Elkan y Noto, KDD 2008 | M | Prior de clase (F3.2) |
| `bekker2018tice` | Bekker y Davis, AAAI 2018 | M | TIcE, prior de clase (F3.2) |
| `nadeau2003inference` | Nadeau y Bengio, *Mach. Learn.* 52:239 (2003) | M | Test corregido (F4.2) |
| `singh2017electrochemical` | Singh et al., *Chem. Mater.* 29:10159 (2017) | M | ΔG_pbx (F5.1) |
| `lee2003weighted` | Lee y Liu (2003) | M (OpenAlex; sede ICML sin verificar) | Métrica de Lee–Liu (sin DOI) |
| `ramaswamy2016km2` | Ramaswamy, Scott y Tewari, ICML 2016 | M (OpenAlex/arXiv) | Prior de clase, KM2 (F3.2) |

**Matriz comparativa**

| Trabajo | Materiales | Representación | Evaluación | Extrapolación química sistemática | Perovskitas óxido | τ a igual P(ŷ=1) |
|---|---|---|---|---|---|---|
| Gu 2022 | Perovskitas (todas) | Grafo | 10 % aleatorio, 1 partición, por cristal | No | Subconjunto | No |
| SynCoTrain 2025 | Óxidos | Grafo | 5 % fijo + 10 % dinámico, aleatorios | No | No específico | — |
| Desai 2025 | Perovskitas haluro/calcogenuro | Descriptores | K-fold aleatorio repetido | No | No | — |
| SynthNN 2023 | Inorgánicos | Composición | 90:5:5 aleatorio + temporal | Temporal | No específico | — |
| Jang 2020 | Inorgánicos | Grafo | Aleatorio + temporal | Temporal | No específico | — |
| Zhu 2023 | Inorgánicos | FTCP | Aleatorio + temporal (fecha MP) | Temporal | No específico | — |
| CPUL 2025 | Inorgánicos | Grafo | Aleatorio + todos los compuestos con Fe | 1 elemento | No específico | — |
| Chung 2025 | Óxidos ternarios (estado sólido) | Composición | 10-fold aleatorio × 10 | No | No específico | — |
| **Este proyecto** | **Perovskitas óxido ABO₃** | Composición y grafo | **Aleatoria, por A, por B, por familia, por clúster y temporal; holdout por grupos** | **Sí** | **Sí** | **Sí (H2)** |

## Anexo C. Validación manual de la identificación de perovskitas

Para comprobar el clasificador por conectividad (Sección 3.3.1) se revisaron a mano 59 casos
límite, elegidos para cubrir diez categorías: perovskitas muy distorsionadas, politipos
hexagonales, estructuras tipo ilmenita y LiNbO₃, YMnO₃ hexagonal, post-perovskitas, polianiones
de fórmula ABO₃, estados de oxidación ambiguos, fases de alta presión, desacuerdos entre CrystalNN
y `StructureMatcher`, y casos con A pequeño o B no octaédrico. Cada caso se revisó en la
visualización de Materials Project con la pregunta clave de su categoría y las métricas
automáticas (número de coordinación de A, oxígenos a menos de 3,3 Å de A, compartición de los
octaedros y ángulo B–O–B mínimo).

- **Revisión:** 59 de 59 casos, por Valentina Posada Robledo, el 2026-11-13. La planilla con los
  veredictos está en `docs/validacion_manual_casos.csv` (solo identificadores de MP e ICSD y
  descriptores derivados; ninguna estructura de ICSD).
- **Concordancia** en las 42 clasificaciones firmes: 42/42 (IC 95 % de Clopper–Pearson:
  91,6–100 %).
- **Casos límite (17):** 3 perovskitas (InRhO₃, LaYO₃, ScCrO₃), 6 no perovskitas (tipo LiNbO₃ y
  pirocloros) y 8 dudosas (5 con los papeles de A y B invertidos en Materials Project, SrPrO₃,
  BiScO₃ y CoTeO₃).
- **Decisiones derivadas** (2026-11-14): en las entradas revisadas prevalece el veredicto manual;
  el criterio automático no se ajusta con estos casos, para no sobreajustarlo; y las 25
  composiciones ambiguas quedan fuera de P y de U en el análisis principal y cuentan como P en una
  sensibilidad.

## Anexo D. Reproducibilidad

**Entorno.** Python 3.12 con `uv`; dependencias fijadas en `uv.lock`. Todas las tareas se lanzan
con `uv run poe <tarea>` (`test`, `test-data`, `lint`, `figures`). Las 365 pruebas automáticas,
incluidas las de fuga de información, pasan sin ninguna saltada.

**Datos.** Materials Project, base de datos versión 2026.09.28, consultada el 2026-11-13 con
`mp-api` 0.47.2, `emmet-core` 0.88.3 y `pymatgen` 2026.10.24. Los archivos crudos no se versionan;
`data/MANIFEST.json` guarda su SHA-256 y los parámetros de la consulta.

**Particiones.** El conjunto externo y los folds se crearon una sola vez (código `22a471a`,
2026-11-14), con `holdout_seed = 2026`. Train pool: 924 composiciones y 193 P, SHA-256
`07d5c238e4fb3c2cb8e1d629d1eb334457a22fa89568e27b534120e5442a3b1b`. Semillas 0–9 para todos los
experimentos, con flujos independientes derivados de `numpy.random.SeedSequence`.

**Corridas.** Cada corrida guarda en su carpeta `run_metadata.json` (commit, hash de la
configuración, versiones de paquetes, hash de `uv.lock`, semillas, versión de MP, CPU y tiempos)
y se niega a correr con cambios sin registrar. Corridas finales:

| Experimento | Carpeta en `results/` |
|---|---|
| Líneas base (F2.4) | `f2_4_baselines/20261119T211726Z_131d75672dea` |
| Modelo PU (F3.3) | `f3_3_pu/20261119T211824Z_aacd15c3f6dd` |
| Prior de clase (F3.2) | `f3_2_prior/20261115T170049Z_19f79970b85a` |
| Formabilidad (F3.4) | `f3_4_formability/20261115T170454Z_b6b371e72440` |
| Sensibilidades (F3.6) | `f3_6_s*/` (diez corridas) |
| Modelo de grafos (F3.5) | `f3_5_gu/` |
| Pruebas confirmatorias (F4.2) | `f4_2_stats/` |
| SHAP (F4.3) | `f4_3_shap/20261120T180018Z_ff0dace0b37f` |
| Ranking (F4.4) | `f4_4_ranking/20261207T231611Z_3ece4b72ef0b` |
| Modelos finales (F4.1, paso 1) | `f4_1_final_models/20261208T010009Z_123e5c7928d0` |
| Evaluación externa (F4.1) | `f4_1_holdout/20261210T015829Z_b03a7f374cdf` |
| Pourbaix (F5.1) | `f5_1_pourbaix/20261120T200254Z_069e8fc918f9` |
| Frente de Pareto (F5.2) | `f5_2_pareto/20261124T152358Z_9cfd42873380` |
| Precipitación (F5.3) | `f5_3_precipitation/20261208T013930Z_f609f6eea6bc` |
| Búsqueda bibliográfica (F5.4) | `f5_4_literature/20261210T013854Z_8ff657d9cb73` |

**Figuras y tablas.** Cada una se genera con un script de `paper/scripts/` a partir de
`results/`, y guarda un `.json` con el SHA-256 de sus entradas y el commit; `uv run poe figures`
las regenera todas.

**Licencias.** Las estructuras de ICSD no se redistribuyen: solo identificadores y variables
derivadas. Los datos de Materials Project tienen licencia CC BY 4.0.

**Bitácora.** Todas las decisiones metodológicas, con fecha y justificación, están en la
"Bitácora de decisiones" de `ROADMAP.md`.

## Anexo E. Declaración de uso de inteligencia artificial

En esta investigación se usó Claude Code (Anthropic), un asistente de programación basado en
inteligencia artificial, para:

- escribir y probar el código del análisis, incluidas las pruebas automáticas;
- redactar borradores de la documentación, del artículo y de los capítulos de la tesis;
- comprobar que las cifras del texto coinciden con los archivos de resultados.

Todas las decisiones metodológicas, el preregistro, la interpretación de los resultados y el
texto final fueron tomados, revisados y aprobados por las autoras y el director, que responden
de su contenido. Las decisiones quedaron registradas con fecha en la bitácora del proyecto. El
asistente no es autor. Un error de operación del asistente (la exposición accidental de dos filas
del conjunto reservado, Anexo A) se detectó, se declaró y se registró como desviación.
