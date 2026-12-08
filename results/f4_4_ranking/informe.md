# F4.4 — Ranking de las composiciones no etiquetadas

Corrida `20261207T231611Z_3ece4b72ef0b` (código `a1c8865`, árbol limpio), a partir de los
`raw/` de F3.3 (`20261119T211824Z_aacd15c3f6dd`, 10 semillas). Configuración:
`configs/experiments/f4_4_ranking.yaml`. Descriptivo; no es una prueba de hipótesis.

## Qué se ordena y con qué puntuación

Las **731 composiciones no etiquetadas** de `train_pool`, por la puntuación **fuera de fold** del
PU `pre_dft` (decisión de la autora, 2026-12-07):

- `random` (ranking principal; el mismo criterio que el frente de Pareto de F5.2);
- `family` (cada composición la puntúa un modelo que no vio ninguna composición de la familia
  de su elemento B: extrapolación a familias nuevas).

La puntuación del modelo final no se usa porque es in-sample para las no etiquetadas. Las
composiciones del conjunto reservado no están en `train_pool` y no se ordenan aquí.

Para cada candidata y cada esquema, `ranking.csv` da la puntuación media y su DE entre semillas,
el margen sobre el umbral del fold, la fracción de semillas en que supera el umbral y el rango
entre semillas: mediana, mínimo y máximo (rango 1 = la más alta).

## Resultados

| | `random` | `family` |
|---|---|---|
| Sobre el umbral en las 10 semillas | 68 | 71 |
| Sobre el umbral en más de la mitad de las semillas | 117 | 98 |
| Ancho mediano del intervalo de rango (máx − mín), todas | 184 | 160 |
| Ancho mediano del intervalo de rango, 20 primeras | 22,5 | 38,5 |
| DE mediana de la puntuación entre semillas | 0,052 | 0,047 |
| Spearman entre pares de semillas: media (mínimo) | 0,91 (0,85) | 0,93 (0,82) |
| Jaccard de las 20 primeras entre pares de semillas: media (mínimo) | 0,54 (0,33) | 0,45 (0,08) |
| Jaccard de las 50 primeras entre pares de semillas: media (mínimo) | 0,55 (0,43) | 0,60 (0,28) |

**Acuerdo entre esquemas** (rango de la puntuación media): Spearman 0,88; de las 20 primeras
coinciden 8 (Jaccard 0,25) y de las 50 primeras, 26 (Jaccard 0,35).

**Lectura.**

1. El orden global es estable entre semillas (Spearman ≥ 0,82 en todos los pares).
2. La **composición exacta de la cabeza del ranking no lo es**: dos semillas comparten, de
   media, la mitad de sus 20 primeras. Un ranking de "las 10 mejores candidatas" sin su
   intervalo de rango sobreinterpreta el modelo.
3. **Extrapolar cambia la cabeza del ranking.** Las candidatas con B del grupo principal caen
   con `family`: SmGaO₃ del 11 al 149, TbGaO₃ del 17 al 170 y EuGaO₃ del 21 al 180. Las de B
   4d/5d suben: CaWO₃ del 50 al 5 y BaHfO₃ del 37 al 6. TbGaO₃ está en el frente de Pareto
   de F5.2, que usa `random`; con `family` solo supera el umbral en 2 de 10 semillas.
4. 26 candidatas están entre las 50 primeras en ambos esquemas y superan el umbral en las 10
   semillas de ambos. Entre ellas: EuCoO₃, GdCoO₃, PrTiO₃, SrRhO₃, CeRhO₃, CeFeO₃, CaOsO₃,
   CaHfO₃, PrNbO₃, YRhO₃, NaRuO₃, NaReO₃, BaHfO₃ y CaWO₃. Lista completa en `ranking.csv`.
5. En las 50 primeras de `random` no hay ninguna composición con marca de alta presión,
   metaestable, estado de oxidación ambiguo o conflicto con Bartel. Hay una sin balance de
   carga según la regla de Bartel (NaTcO₃).
6. El ranking no filtra toxicidad ni radiactividad: eso es F5.2. Entre las 20 primeras de
   `random` hay 4 con elementos radiactivos (Tc, Pm) y 3 con Co o Ni.
7. Algunas candidatas de la cabeza tienen asignaciones de sitio poco habituales (VBiO₃, TiSnO₃,
   VSnO₃, CeBeO₃). Su revisión química queda para la discusión; la etiqueta solo dice que no
   están en ICSD como perovskita.

## Archivos

- `ranking.csv` (una fila por composición, ordenado por `random_rank_of_mean`).
- `seed_ranks_random.csv` y `seed_ranks_family.csv` (rango por semilla).
- `stability.csv`, `agreement.json`, `summary.csv` y `run_metadata.json`.
