<!--
Tesis de maestría — Capítulo 6 (borrador, F6.4): estabilidad acuosa de candidatas (OE4,
exploratorio). Fuentes: results/f5_1_pourbaix/ (corrida 20261120T200254Z_069e8fc918f9,
summary.csv), results/f5_2_pareto/ (corrida 20261124T152358Z_9cfd42873380), results/f4_4_ranking/
informe.md y results/f5_4_literature/informe.md; bitácora del ROADMAP (2026-11-20, 2026-11-24 y
2026-12-10). Figura: paper/figures/fig_pareto_pourbaix_es.
-->

# Capítulo 6. Estabilidad acuosa de candidatas (exploratorio)

Este capítulo responde al cuarto objetivo específico (OE4), que es exploratorio: entre las
composiciones que el modelo considera sintetizables como perovskita, ¿cuáles serían, además,
estables en un medio acuoso de interés fisiológico? No se prueba ninguna hipótesis. El análisis es
termodinámico, de equilibrio, y sus limitaciones químicas se discuten en el Capítulo 7.

## 6.1 Estabilidad electroquímica en la ventana fisiológica (F5.1)

Para las 780 composiciones del train pool con una entrada perovskita GGA/GGA+U se construyó el
diagrama de Pourbaix del sistema A–B–O–H y se calculó ΔG_pbx, la energía libre de la perovskita
por encima de la combinación de fases estables [@singh2017electrochemical; @patel2019efficient],
en la ventana de −0,2 a +0,4 V frente al electrodo estándar de hidrógeno (Sección 3.9). Se
calcularon 731 composiciones (192 P y 539 U); 49 no tenían una entrada consistente entre las del
diagrama.

**Peor caso en la ventana (máximo de ΔG_pbx), mediana en eV/átomo y fracción por debajo de la
referencia de 0,5 eV/átomo:**

| pH | Iones | P: mediana | P: ≤ 0,5 | U: mediana | U: ≤ 0,5 |
|---|---|---|---|---|---|
| 7,4 | 10⁻⁶ M | 0,26 | 93 % | 0,88 | 19 % |
| 7,4 | 10⁻⁸ M | 0,30 | 88 % | 0,92 | 17 % |
| 6,5 | 10⁻⁶ M | 0,29 | 89 % | 0,92 | 17 % |
| 5,0 | 10⁻⁶ M | 0,31 | 78 % | 1,00 | 14 % |

Las perovskitas conocidas son, en su gran mayoría, estables o metaestables en el sentido de Singh
et al.: casi todas quedan por debajo de 0,5 eV/átomo a pH 7,4. Las no etiquetadas quedan, en su
mayoría, muy por encima. La estabilidad empeora al bajar el pH (el medio lisosomal ronda pH 5) y
al reducir la concentración de iones, como se espera de una disolución que libera cationes. En el
18 % de las composiciones ΔG_pbx no cambia en la ventana. SrTiO₃, el caso de referencia, se
descompone en TiO₂ + Sr²⁺ con ΔG_pbx = 0,16 eV/átomo.

**Circularidad.** ΔG_pbx incluye la energía de la propia entrada y sigue a su E_hull (Spearman
0,83; 0,71 solo en las U). La diferencia entre P y U arrastra, por tanto, la circularidad del hull
de Materials Project discutida en el Capítulo 5: las entradas hipotéticas suelen ser prototipos
sin relajar, con energías más altas. Para separar la parte acuosa se calculó ΔG_pbx − E_hull: su
mediana es 0,23 eV/átomo en las P y 0,44 en las U. Aun descontando el hull, las U se descomponen
más en agua que las P.

## 6.2 Toxicidad y frente de Pareto (F5.2)

**Filtro de toxicidad.** Se marcaron 204 composiciones (de las 731) por contener Pb, Co, Ni, Cd,
Tl o un elemento radiactivo, o por liberar Ba²⁺ soluble en la ventana. El Cr⁶⁺ no aparece nunca,
porque la ventana solo llega a +0,4 V. Los radiactivos (Tc, Pm, Po, Ac, Th, Pa, U, Np, Pu, Am) se
añadieron al filtro **después de ver la primera corrida**, porque EuTcO₃ y KPuO₃ ocupaban los
puestos 2 y 3 del frente; es una decisión posterior a los datos y se declara como tal. Quedan 390
no etiquetadas elegibles.

**Frente de Pareto.** Sobre las U elegibles se buscó el frente entre la puntuación PU fuera de
fold (partición aleatoria, media de 10 semillas; la del modelo final es *in-sample*) y el
ΔG_pbx a pH 7,4 y 10⁻⁶ M (Figura 6.1):

| Candidata | Puntuación PU | ΔG_pbx (eV/átomo) | Condiciones en el frente (de 6) |
|---|---|---|---|
| EuVO₃ | 0,95 | 0,21 | 6 |
| CaHfO₃ | 0,90 | 0,20 | 2 |
| TbGaO₃ | 0,85 | 0,07 | 6 |
| ErAlO₃ | 0,80 | 0,04 | 5 |
| LuAlO₃ | 0,69 | 0,02 | 6 |

LuGaO₃ está en el frente en 5 de las 6 condiciones, aunque no en la principal. Todas las del
frente tienen ΔG_pbx ≤ 0,5 eV/átomo. Entre las U elegibles, la puntuación PU, que no usa ninguna
información de DFT, se correlaciona negativamente con la parte acuosa de la descomposición
(Spearman −0,55): el modelo puntúa más alto las composiciones que se descomponen menos en agua.

**Robustez frente a la extrapolación.** El frente usa la puntuación de la partición aleatoria. Con
la de familia (F4.4), TbGaO₃ solo supera el umbral en 2 de 10 semillas y las candidatas con B del
grupo principal bajan en el ranking (SmGaO₃ del 11 al 149, EuGaO₃ del 21 al 180). La pertenencia
al frente depende, por tanto, de cómo se mida la sintetizabilidad: las candidatas de Ga y Al son
más dudosas si se exige extrapolar a familias de B no vistas.

## 6.3 Contraste retrospectivo con perovskitas de interés biomédico (F5.4)

Para comprobar si el modelo y los filtros reconocen las perovskitas que ya se usan en biomedicina
se hizo una búsqueda sistemática en Consensus (11 consultas fijas, 600 registros, 588 únicos) con
cribado automático por fórmula ABO₃ y término biomédico, seguido de revisión manual de título y
resumen. Se incluyeron 126 estudios (de 2005 a 2026; mediana 2022): hueso e implantes (44),
hipertermia magnética (40), terapia tumoral (18), antibacterianos (13), toxicidad (7), fármacos
(2) e imagen (2). Por nivel de evidencia en el resumen: 34 in vivo, 52 in vitro, 13 antibacterianos
y 27 sin ensayo biológico.

**La bibliografía se concentra en pocas composiciones conocidas.** Los 126 estudios se reparten en
28 composiciones padre (extremos ABO₃ con al menos el 30 % de un sitio):

- 18 están en el train pool, **y todas son P**; ninguna es U;
- 6 tienen B reservado (LaMnO₃, SrMnO₃, CaZrO₃, CaMnO₃, KBiO₃ y PbZrO₃);
- 4 no están en el train pool (LiNbO₃ y LiTaO₃, ambiguas; ZnSnO₃, sintetizada no perovskita; y
  BiNiO₃).

Tres composiciones reúnen el 62 % de las asignaciones a una P: BaTiO₃ (40 estudios), BiFeO₃ (13) y
SrTiO₃ (9). **Ninguna perovskita biomédica publicada es una U del estudio**, así que el contraste
con el ranking de candidatas queda vacío. Es un resultado nulo y se registra como tal.

**El modelo recupera las P biomédicas, pero son casos fáciles.** Con la puntuación fuera de fold,
el modelo recupera el 94,4 % de estas 18 P con la partición aleatoria y el 87,8 % con la de
familia, frente al 89,5 % y el 68,9 % de todas las P. Se pierden en parte CaSnO₃ y SrSnO₃ con la
de familia, y MnVO₃, una perovskita de alta presión, no se recupera nunca. En el conjunto externo,
las cinco composiciones biomédicas con B reservado que estaban en él (LaMnO₃, SrMnO₃, CaMnO₃,
CaZrO₃ y PbZrO₃) son P y el modelo las recupera en las 10 semillas. En total, de las 23
composiciones biomédicas del espacio del estudio, el modelo recupera 22. El contraste confirma que
el modelo no pierde los prototipos, pero no valida el descubrimiento.

**Los filtros frente a la bibliografía.**

- **Estabilidad acuosa:** las 18 P tienen ΔG_pbx < 0,5 eV/átomo a pH 7,4, de 0,026 (BiFeO₃) a 0,48
  (LaTiO₃). SrFeO₃, LaNiO₃ y LaTiO₃ superan el umbral a pH 5.
- **Toxicidad:** el filtro marca BaTiO₃ (Ba²⁺ soluble), LaCoO₃ (Co), LaNiO₃ (Ni) y PbTiO₃ (Pb).
  **BaTiO₃, la perovskita biomédica más estudiada**, con varios estudios in vivo de regeneración
  ósea, quedaría descartada. Se discute en la Sección 7.4.
- **Lixiviación:** a pH 7,4 las 18 liberan el catión A (Capítulo 7).

## 6.4 Lectura de conjunto

1. La estabilidad acuosa separa con claridad las perovskitas conocidas de las hipotéticas, pero
   esa separación arrastra la circularidad del hull. Descontándola, la diferencia persiste.
2. El frente de Pareto propone cinco candidatas, todas con lantánidos o alcalinotérreos en el
   sitio A. Su pertenencia al frente depende de la partición con que se mida la sintetizabilidad.
3. La bibliografía biomédica está sesgada hacia unos pocos prototipos ya conocidos. El modelo los
   reconoce, y el filtro de toxicidad preregistrado descartaría el más estudiado. Ambos hechos
   advierten de que las candidatas del frente son hipótesis termodinámicas para un primer
   cribado, no recomendaciones de uso.
