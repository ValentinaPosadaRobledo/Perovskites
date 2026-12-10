# F5.4: contraste retrospectivo con perovskitas óxido ABO₃ de interés biomédico

**Corrida:** `results/f5_4_literature/20261210T013854Z_8ff657d9cb73/`
- Código: commit `09797f5`. Salidas de la búsqueda en `data/MANIFEST.json`, commit `8c32adb`.
- Decisiones del cribado: `data/literature/f5_4_decisiones.csv`.

Es un análisis descriptivo y exploratorio, solo para la tesis (OE4). No se prueba ninguna
hipótesis.

## Protocolo

- **Búsqueda.** El 2026-12-10 se lanzaron 11 consultas fijas en Consensus, que indexa Semantic
  Scholar, OpenAlex y PubMed. Las consultas cubren aplicaciones generales, hueso e implantes,
  terapia tumoral, recubrimientos de titanato, hipertermia con manganitas, efecto antibacteriano,
  imagen, BiFeO₃, citotoxicidad, nanozimas y terapia sonodinámica, y liberación de fármacos.
  Se tomó la primera página de cada consulta (100 registros en Q01 y 50 en el resto). El texto
  de las consultas está en `configs/experiments/f5_4_literature.yaml`.
- **Etapa 1, automática.** Pasa el registro cuyo título o resumen nombra una fórmula, un
  nombre o una abreviatura de óxido ABO₃ y, además, un término biomédico.
- **Etapa 2, manual.** Se leyeron el título y el resumen de cada registro que pasó la etapa 1.
  También se revisaron los registros que la etapa 1 descartó pero hablaban de perovskitas con
  un término biomédico, para detectar falsos negativos.
- **Inclusión.** El material activo es un óxido ABO₃, solo o dentro de un compuesto o
  recubrimiento, y la aplicación es biomédica.
- **Exclusión:**
  - revisiones;
  - trabajos sin aplicación biomédica, incluidos los sensores ex vivo;
  - materiales que no son ABO₃;
  - perovskitas con orden en A o B que no tienen un padre ABO₃ simple;
  - resúmenes que no dan la composición.
- **Composición padre.** Las composiciones dopadas o en solución sólida se asignan a los
  extremos ABO₃ que ocupan al menos el 30 % de un sitio, como en la regla 2.1.2. Por ejemplo,
  La₀.₇Sr₀.₃MnO₃ se asigna a LaMnO₃ y SrMnO₃.
- **Nivel de evidencia.** Se detecta por palabras clave en el resumen: in vivo, in vitro,
  antibacteriano o sin ensayo. Es una aproximación reproducible, no una lectura del texto
  completo.
- **Conjunto reservado.** Una composición que no está en `train_pool` y cuyo B está en la
  lista del preregistro (§5) se marca `B_reservado` y no se consulta en ninguna tabla. Las
  etiquetas de F1.5 solo se buscan después de descartar todas las filas que contienen un
  elemento reservado.

## Flujo del cribado

| Etapa | Registros |
|---|---|
| Recuperados (11 consultas) | 600 |
| Únicos | 588 |
| Pasan la etapa 1 | 149 |
| Revisados entre los que no pasan la etapa 1 | 8 |
| Excluidos en la etapa 2: revisión / sin aplicación biomédica / no ABO₃ / sin composición / orden en A o B | 9 / 10 / 5 / 4 / 3 |
| **Estudios incluidos** | **126** |

**Aplicaciones de los 126 estudios:**

| Aplicación | Estudios |
|---|---|
| Hueso e implantes | 44 |
| Hipertermia magnética | 40 |
| Terapia tumoral | 18 |
| Antibacteriano | 13 |
| Toxicidad | 7 |
| Fármacos | 2 |
| Imagen | 2 |

**Evidencia:** 34 in vivo, 52 in vitro, 13 antibacteriano y 27 sin ensayo biológico en el
resumen. La mayoría son estudios de hipertermia que miden solo la tasa de absorción específica.

**Años:** de 2005 a 2026, con mediana en 2022. El 67 % es de 2020 o posterior.

La consulta Q03, sobre terapia fototérmica y fotodinámica, no aportó ningún estudio: sus
registros tratan de óxidos de hierro y de perovskitas de haluro.

## Resultado 1: la bibliografía se concentra en pocas composiciones conocidas

Los 126 estudios se reparten en 28 composiciones padre:

- **18 están en `train_pool`, y todas son P.** Ninguna es U.
- **6 tienen un B reservado.** Son LaMnO₃ (38 estudios), SrMnO₃ (37), CaZrO₃, CaMnO₃, KBiO₃ y
  PbZrO₃. Se evalúan, si acaso, en F4.1.
- **4 no están en `train_pool`:**
  - LiNbO₃ y LiTaO₃ tienen etiqueta ambigua en F1.5;
  - ZnSnO₃ está sintetizada, pero no como perovskita (es del tipo LiNbO₃);
  - BiNiO₃ contiene Bi y no se consulta.

Tres composiciones reúnen el 62 % de las 100 asignaciones de estudios a una P:

- BaTiO₃: 40 estudios;
- BiFeO₃: 13;
- SrTiO₃: 9.

Tras ellas vienen NaNbO₃ (8), CaTiO₃ (7) y KNbO₃ (7). Las manganitas con B reservado dominan
la hipertermia.

**Consecuencia:** ninguna perovskita biomédica de la bibliografía es una U de `train_pool`. El
contraste con el ranking de F4.4 queda **vacío**: ninguna candidata del ranking se ha
estudiado para un uso biomédico en esta búsqueda. Es un resultado nulo y se registra como tal.

## Resultado 2: el modelo recupera las P biomédicas, pero son casos fáciles

La puntuación fuera de fold del PU `pre_dft` (F3.3, 10 semillas) se usó para ver si el modelo
recupera estas 18 P. La recuperación es la fracción de semillas en que la composición supera
el umbral de su fold.

| Esquema | Recuperación de las 18 P de la bibliografía | TPR de todas las P |
|---|---|---|
| `random` | 0,944 | 0,895 |
| `family` | 0,878 | 0,689 |

- **17 de las 18 se recuperan en todas las semillas con `random`.**
- **Con `family` se pierden en parte:**
  - CaSnO₃, recuperada en 3 de 10 semillas;
  - SrSnO₃, en 5 de 10.
- **MnVO₃ no se recupera nunca** (puntuación ≈ 0,24). Es una perovskita de alta presión
  descrita en 2011, aunque la marca de alta presión no está activa en el conjunto de datos.

**Lectura:** las perovskitas biomédicas son prototipos muy conocidos, como los titanatos y
niobatos alcalinos o alcalinotérreos y las ortoferritas de La y tierras raras. El modelo las
recupera mejor que a la P media, sobre todo al extrapolar por familia. El contraste confirma
que el modelo no las pierde, pero **no aporta validación nueva**: la bibliografía biomédica
está sesgada hacia composiciones fáciles.

## Resultado 3: los filtros de F5 frente a la bibliografía

Contraste de las 18 P con la estabilidad acuosa (F5.1), la toxicidad (F5.2) y la lixiviación
(F5.3), a 1 µM.

**Estabilidad acuosa (F5.1).**

- Todas tienen ΔG_pbx < 0,5 eV/átomo a pH 7,4, el umbral de referencia de Singh et al.
- Van de 0,026 eV/átomo (BiFeO₃) a 0,48 eV/átomo (LaTiO₃).
- SrFeO₃, LaNiO₃ y LaTiO₃ son las menos estables (0,42–0,48), y a pH 5 superan el umbral.

**Toxicidad (F5.2).** El filtro marca:

- BaTiO₃, por Ba²⁺ soluble;
- LaCoO₃, por Co;
- LaNiO₃, por Ni;
- PbTiO₃, por Pb.

**BaTiO₃ es la perovskita biomédica más estudiada** (40 estudios, varios in vivo en
regeneración ósea), y el filtro preregistrado la descartaría. El filtro es conservador: no
tiene en cuenta la dosis, el recubrimiento ni que la lixiviación real de Ba²⁺ desde BaTiO₃
sinterizado es lenta. Esta tensión se discute en el capítulo 7 de la tesis.

**Lixiviación (F5.3).**

- A pH 7,4, las 18 liberan el catión A. Son `only_A` salvo NaNbO₃, KNbO₃, LaCoO₃, LaNiO₃ y
  MnVO₃, que son `both`.
- Las ortoferritas de La y tierras raras (LaFeO₃, GdFeO₃, EuFeO₃, TbFeO₃), BiFeO₃, LaCoO₃,
  LaNiO₃ y LaTiO₃ verían su catión A recapturado como fosfato.
- Un trabajo de la búsqueda, excluido por no dar la composición en el resumen, observa
  precisamente eso en perovskitas de La: en condiciones pulmonares simuladas a pH 4,5, el La se
  lixivia y reprecipita como LaPO₄. En el mismo trabajo, estudios in vivo en ratas y ratones
  siguen la eliminación pulmonar de esas partículas. Es independiente del cálculo y coherente
  con F5.3.

## Limitaciones

1. **Búsqueda.** Se usó un solo buscador, en el plan gratuito y solo con la primera página de
   cada consulta (600 registros), sin bola de nieve en las revisiones. La cobertura es
   indicativa, no exhaustiva.
2. **Cribado por título y resumen.** El nivel de evidencia sale de palabras clave y la
   composición padre se infiere del resumen. En la (Ba,Sr)TiO₃ de un estudio, la fracción de
   Sr no consta.
3. **Una sola persona hizo la revisión manual**, sin doble cribado ni medida de acuerdo. Las
   decisiones están versionadas para que se puedan revisar.
4. **El contraste con F4.4 queda vacío** porque ninguna U aparece en la bibliografía. El
   contraste con las P es de recuperación, no de descubrimiento.
5. **Las composiciones con B reservado** (la mayoría, por las manganitas) no se contrastan
   hasta F4.1.
