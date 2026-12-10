<!--
Tesis de maestría — Capítulo 7 (borrador, F6.4): aplicaciones biomédicas, alcance y limitaciones
(OE4, exploratorio). Construido a partir de docs/borradores/f5_3_lixiviacion.md (F5.3), con
results/f5_3_lixiviacion/, results/f5_3_precipitation/informe.md, results/f5_2_pareto/ y
results/f5_4_literature/informe.md. Las referencias de este capítulo, salvo Singh y Patel, aún no
están en paper/references.bib; se listan al final con su enlace de Consensus.
-->

# Capítulo 7. Aplicaciones biomédicas: alcance y limitaciones

El Capítulo 6 propuso candidatas que serían sintetizables como perovskita y estables en agua en la
ventana fisiológica. Este capítulo delimita qué significa eso para un uso biomédico: qué productos
liberaría cada material al descomponerse, cómo los retirarían de la disolución el fosfato y el
carbonato del medio, qué marca el filtro de toxicidad y qué queda fuera del análisis. Todo es
termodinámico y exploratorio.

## 7.1 Qué mide el análisis

El diagrama de Pourbaix de cada sistema A–B–O–H (GGA/GGA+U de Materials Project, con
`MaterialsProjectAqueousCompatibility`) da las fases que son estables en equilibrio a cada pH y
potencial [@patel2019efficient]. ΔG_pbx es la energía libre de la perovskita por encima de esa
combinación estable [@singh2017electrochemical]. Aquí se leen además **qué productos** forman esa
combinación en la ventana fisiológica (−0,2 a +0,4 V frente a SHE): si el metal de un sitio
aparece en una especie disuelta, el sitio "se lixivia" en sentido termodinámico.

Es una lectura de equilibrio, no una cinética. Una ΔG_pbx positiva no implica que el material se
disuelva a una velocidad apreciable: Singh et al. (2017) muestran que materiales con ΔG_pbx de
hasta ~0,5 eV/átomo pueden persistir, a menudo porque forman una capa pasivante.

## 7.2 Lixiviación de los sitios A y B

**La lixiviación del sitio A domina.** A pH 7,4 y 10⁻⁶ M, el 90 % de las perovskitas conocidas
(P) liberan el catión A: el 55 % solo A y el 35 % A y B. Solo el 2 % liberan únicamente B, y el
9 % no liberan ninguno. Las no etiquetadas (U) siguen el mismo patrón, con más casos de
liberación conjunta (44 %). A pH 5 (lisosomal), la liberación conjunta pasa a ser mayoritaria:
65 % en P y 66 % en U.

| Grupo (pH 7,4; 10⁻⁶ M) | n | Solo A | Solo B | A y B | Ninguno |
|---|---|---|---|---|---|
| P | 192 | 55 % | 2 % | 35 % | 9 % |
| U | 539 | 38 % | 8 % | 44 % | 10 % |
| U elegibles en F5.2 | 390 | 41 % | 6 % | 41 % | 12 % |
| Frente de F5.2 | 5 | 3 | 0 | 1 | 1 |

Es lo esperable para óxidos ABO₃: el sitio B suele ser un catión de carga alta (Ti⁴⁺, Hf⁴⁺,
Al³⁺, Ga³⁺) cuyo óxido o hidróxido es poco soluble a pH neutro, mientras que el sitio A es un
catión grande y de baja carga (alcalinotérreos, alcalinos, lantánidos) con una forma acuosa
estable. SrTiO₃ es el caso de referencia: se descompone en TiO₂ + Sr²⁺ (ΔG_pbx = 0,16
eV/átomo), y la liberación de Sr²⁺ desde SrTiO₃ sinterizado en tampón fosfato a 37 °C está
documentada experimentalmente [Sahoo et al., 2019].

**Frente de Pareto de F5.2** (pH 7,4; 10⁻⁶ M):

| Candidata | ΔG_pbx (eV/átomo) | Se libera | Productos sólidos |
|---|---|---|---|
| CaHfO₃ | 0,20 | Ca²⁺ | HfO₂ |
| ErAlO₃ | 0,04 | Er³⁺ | Er₃Al₅O₁₂ |
| EuVO₃ | 0,21 | Eu³⁺ y VO₃⁻ | V₃O₅, VO₂ |
| LuAlO₃ | 0,02 | ninguno | Lu₂O₃, Lu₃Al₅O₁₂ |
| TbGaO₃ | 0,07 | Tb³⁺ | Tb₃Ga₅O₁₂ |

Cuatro de las cinco liberan un catión del sitio A. En ErAlO₃ y TbGaO₃ el producto sólido es un
granate Ln₃B₅O₁₂, de modo que la descomposición sería parcial: un sólido rico en B más el
lantánido en disolución. LuAlO₃ es la única que no libera nada: se descompone por completo en
sólidos (Lu₂O₃ + Lu₃Al₅O₁₂), con ΔG_pbx de solo 0,02 eV/átomo.

## 7.3 Precipitación con fosfatos y carbonatos

El diagrama solo contiene los elementos A, B, O y H. En los fluidos fisiológicos hay además
fosfato (~1 mM en plasma) y carbonato/bicarbonato (~25 mM), que pueden **retirar de la
disolución** los cationes liberados y cambiar el balance de la descomposición. Esto no está en
ΔG_pbx y es la principal limitación química del análisis. Por grupos:

- **Lantánidos (Eu³⁺, Er³⁺, Tb³⁺; 3 de las 5 candidatas).** Los fosfatos de lantánido (LnPO₄)
  son muy poco solubles. En óxidos de tierras raras, la liberación de iones en el lisosoma
  ácido lleva a la complejación con fosfato biológico, a la transformación de la partícula y a
  daño lisosomal, con efectos pro-fibróticos [Li et al., 2014]; en nanopartículas de
  conversión ascendente se observa depósito de REPO₄ en la superficie en fluido lisosomal
  simulado [Li et al., 2015]. En medios con fosfato, el La³⁺ puede quedar sobresaturado durante
  días, pero acaba precipitando como LaPO₄ [Kastenhofer et al., 2024]. Para las candidatas con
  lantánidos, la lixiviación del sitio A tendería a acoplarse con una **precipitación de LnPO₄**,
  lo que puede reducir el ion libre pero también es el mecanismo de toxicidad descrito. El
  pretratamiento con fosfato a pH neutro evita esa biotransformación [Li et al., 2014], una
  posible estrategia de diseño.
  El cálculo con el hull extendido (Sección 7.3.1) lo confirma: a 1 µM, ErPO₄ y TbPO₄ son estables a los
  tres pH, con fuerzas impulsoras de −0,24 a −0,64 eV por átomo de A.
- **Alcalinotérreos (Ca²⁺, Sr²⁺; CaHfO₃ y SrTiO₃).** El Sr²⁺ liberado desde vidrios bioactivos
  sustituye al Ca²⁺ y participa en la formación de una capa de apatita en fluido corporal
  simulado [Lao et al., 2009; Fredholm et al., 2011]. En este caso la lixiviación del sitio A
  no es necesariamente un defecto: el Sr²⁺ estimula la formación de hueso [Fredholm et al.,
  2011], y SrTiO₃ se ha propuesto como biomaterial por eso [Sahoo et al., 2019]. La
  precipitación de carbonatos (CaCO₃, SrCO₃) **no** se sostiene a las concentraciones de
  lixiviación: con 1 µM de catión y 25 mM de carbonato total a pH 7,4, la disolución está
  subsaturada según los Ksp experimentales (ΔG ≈ +0,08 a +0,12 eV por átomo de A). DFT predice lo
  contrario, por un error sistemático de unos 0,15 eV (Sección 7.3.1). Tampoco precipita fosfato de
  calcio a 1 µM; la formación de apatita requiere Ca²⁺ milimolar y nucleación en superficie.
- **Vanadato (EuVO₃).** EuVO₃ es la única del frente que libera también el sitio B, como VO₃⁻
  (V⁵⁺). El vanadato es un análogo estructural del fosfato y compite con él en quinasas y
  fosfatasas [Sharfalddin et al., 2022]; los compuestos inorgánicos de vanadio son citotóxicos,
  genotóxicos e inmunotóxicos in vitro [Zwolak, 2013], aunque sus efectos dependen mucho de la
  especie, la dosis y el medio [Treviño et al., 2018]. El vanadio no estaba en el filtro de
  toxicidad preregistrado (Pb, Ba²⁺, Cr⁶⁺, Co, Ni, Cd, Tl); para un uso biomédico, EuVO₃
  debería marcarse o, al menos, discutirse aparte.

### 7.3.1 Cuantificación con el hull extendido

Se repitió el diagrama de Pourbaix de cada catión A con fosfato (1 mM) o carbonato (25 mM)
[`results/f5_3_precipitation/informe.md`]. Se usaron las mismas condiciones de F5.1 y se
comparó con el mismo diagrama sin los sólidos A–anión. Resultados a pH 7,4 y 1 µM:

- El **fosfato** recaptura 18 de los 61 cationes A: lantánidos, Y, Sc, Bi, Al, Fe y Ta. No
  recaptura Ca, Sr, Ba ni Mg.
- Entre las P que liberan A, el **58 %** quedaría retirado como fosfato. Contando el carbonato
  sin los alcalinotérreos, el **63 %**. En las U, el 28 % y el 36 %.
- En el frente de F5.2:
  - ErAlO₃ y TbGaO₃: su Ln³⁺ precipita como LnPO₄;
  - LuAlO₃: el Lu³⁺ liberado a pH ácido precipita como LuPO₄;
  - EuVO₃: recaptura el Eu, pero no el vanadato;
  - CaHfO₃: el Ca²⁺ sigue disuelto.
- El **carbonato** de DFT se contrastó con los Ksp de CaCO₃, SrCO₃ y BaCO₃. DFT favorece la
  precipitación unos 0,15 eV por átomo de A más que el experimento, y predice carbonatos
  donde la disolución está subsaturada. Por eso la recaptura por carbonato de los
  alcalinotérreos se trata como artefacto, y la del resto de los cationes como de baja
  confianza.

## 7.4 Toxicidad: lo que el filtro marca y lo que no

El filtro de F5.2 (Pb, Ba²⁺ soluble, Cr⁶⁺, Co, Ni, Cd, Tl y radiactivos) es binario y
conservador: marca un elemento o un ion por su toxicidad conocida, sin tener en cuenta la dosis, la
velocidad de liberación, la forma del material ni su recubrimiento. La búsqueda de F5.4 muestra
la tensión que eso crea:

- **BaTiO₃** es la perovskita biomédica más estudiada (40 de los 126 estudios incluidos, varios
  in vivo en regeneración ósea) y el filtro la descarta por liberar Ba²⁺ soluble. En equilibrio,
  BaTiO₃ se descompone en TiO₂ y Ba²⁺, y el Ba²⁺ libre es tóxico; pero la lixiviación real desde
  BaTiO₃ sinterizado es lenta y su uso en implantes se apoya en ensayos que miden la respuesta
  biológica, no el equilibrio. El filtro responde a una pregunta (¿qué liberaría el material si
  se disolviera?) distinta de la que responden esos ensayos (¿cuánto libera y con qué efecto?).
- **LaCoO₃, LaNiO₃ y PbTiO₃** también aparecen en la bibliografía biomédica y el filtro las marca
  por Co, Ni y Pb.
- **El vanadio no está en el filtro**, aunque EuVO₃, la candidata con mayor puntuación del
  frente, liberaría vanadato (Sección 7.3). Para un uso biomédico, EuVO₃ debería marcarse o, al
  menos, tratarse aparte.

La lectura correcta del filtro es la de un primer cribado que señala qué productos de
descomposición requieren un estudio de toxicidad específico, no la de un veredicto sobre la
biocompatibilidad.

## 7.5 Qué queda fuera del análisis

- **Cinética.** No hay velocidades de disolución, capas pasivantes ni efectos de tamaño de
  partícula o superficie. Una ΔG_pbx positiva no implica una disolución apreciable en el tiempo
  de uso [@singh2017electrochemical].
- **Medio biológico.** Fosfato y carbonato se tratan por separado y en equilibrio; no se modelan
  proteínas, citrato ni otros complejantes, ni la competencia entre aniones o la sobresaturación
  metaestable.
- **Composiciones reales.** Las aplicaciones usan sobre todo soluciones sólidas y perovskitas
  dopadas (La₀,₇Sr₀,₃MnO₃, (Ba,Sr)TiO₃), que están fuera del espacio de etiquetas del estudio.
- **Respuesta biológica.** Ninguna de las cantidades calculadas es una medida de citotoxicidad,
  inflamación o biodistribución.

## 7.6 Limitaciones

1. **Equilibrio, no cinética**: no hay velocidades de disolución ni capas pasivantes
   [@singh2017electrochemical].
2. **Circularidad con el hull**: ΔG_pbx sigue a la E_hull de la propia entrada (Spearman 0,83),
   y la diferencia entre P y U arrastra la circularidad del hull de MP (bitácora del
   2026-11-20).
3. **Fosfato y carbonato solo por separado** y en equilibrio (Sección 7.3). No se modela la
   competencia entre aniones ni la sobresaturación metaestable. El carbonato de DFT tiene un
   error de unos −0,15 eV por átomo de A frente a los Ksp experimentales.
4. **Datos de iones** de MPContribs (`ion_ref_data`), con energías experimentales de distintas
   fuentes; **una sola funcional** (GGA/GGA+U), aunque r2SCAN mejora las energías de los
   diagramas de Pourbaix [Wang et al., 2020].
5. **Concentraciones fijas** (10⁻⁶ y 10⁻⁸ M) y ventana de potencial aproximada; el medio
   biológico real (proteínas, complejantes) no se modela.

## Referencias del capítulo

- Fredholm, Y. C. et al. (2011). [Influence of strontium for calcium substitution in bioactive glasses on degradation, ion release and apatite formation](https://consensus.app/papers/details/w:9ee235a2-78f8-4fa7-a268-644b6cb20f18/). *J. R. Soc. Interface*.
- Kastenhofer, J. et al. (2024). [Roles of pH and phosphate in rare earth element biosorption with living acidophilic microalgae](https://consensus.app/papers/details/w:0becc755-a6ad-4d89-80cd-87175687f8ea/). *Appl. Microbiol. Biotechnol.*
- Lao, J. et al. (2009). [New strontium-based bioactive glasses: physicochemical reactivity and delivering capability of biologically active dissolution products](https://consensus.app/papers/details/w:c85d1a79-c656-4801-a5d2-f00eb0c7c3bd/). *J. Mater. Chem.*
- Li, R. et al. (2014). [Surface Interactions with Compartmentalized Cellular Phosphates Explain Rare Earth Oxide Nanoparticle Hazard and Provide Opportunities for Safer Design](https://consensus.app/papers/details/w:85a238bd-139a-4f40-94ab-a0d75b7d19bf/). *ACS Nano*.
- Li, R. et al. (2015). [Enhancing the Imaging and Biosafety of Upconversion Nanoparticles through Phosphonate Coating](https://consensus.app/papers/details/w:0bbcc293-a6ff-432a-bd1a-412e1dedef5f/). *ACS Nano*.
- Patel, A. M. et al. (2019). [Efficient Pourbaix diagrams of many-element compounds](https://consensus.app/papers/details/w:894ea555-b3eb-4ca1-9e76-2e3f96635615/). *Phys. Chem. Chem. Phys.*
- Sahoo, S. et al. (2019). [Synthesis, characterization and in vitro biocompatibility study of strontium titanate ceramic: A potential biomaterial](https://consensus.app/papers/details/w:d8b640ba-f437-4916-a2ee-bc4771be73a8/). *J. Mech. Behav. Biomed. Mater.*
- Sharfalddin, A. A. et al. (2022). [Therapeutic Properties of Vanadium Complexes](https://consensus.app/papers/details/w:659122ca-61bb-482c-b7f4-004025ec8b84/). *Inorganics*.
- Singh, A. K. et al. (2017). [Electrochemical Stability of Metastable Materials](https://consensus.app/papers/details/w:ccb3d78c-8740-410f-87ab-1eec4a68a2e6/). *Chem. Mater.*
- Treviño, S. et al. (2018). [Vanadium in Biological Action: Chemical, Pharmacological Aspects, and Metabolic Implications in Diabetes Mellitus](https://consensus.app/papers/details/w:83f03edb-0eb9-4ef1-b825-ea1da2d4c8f3/). *Biol. Trace Elem. Res.*
- Wang, Z. et al. (2020). [Predicting aqueous stability of solid with computed Pourbaix diagram using SCAN functional](https://consensus.app/papers/details/w:ecbb82ae-509e-4d79-8423-b2f84aeddfab/). *npj Comput. Mater.*
- Zwolak, I. (2013). [Vanadium carcinogenic, immunotoxic and neurotoxic effects: a review of in vitro studies](https://consensus.app/papers/details/w:19530bfd-a532-424d-831f-81d616e33f52/). *Toxicol. Mech. Methods*.
