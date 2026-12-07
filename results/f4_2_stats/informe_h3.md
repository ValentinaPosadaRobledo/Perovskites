# F4.2: H3 — grafo de Gu et al. frente al PU composicional

Entradas: grafo `results/f3_5_gu/h3/20261130T222306Z_utp_rtx4090`, PU `results/f3_3_pu/20261119T211824Z_aacd15c3f6dd`, líneas base `results/f2_4_baselines/20261119T211726Z_131d75672dea`; semillas 0–9; bootstrap jerárquico B = 10000, semilla 20261113; commit `5d76ef2`. Criterio A: 780 composiciones; S3: 924.

## H3 (criterio A, confirmatorio)

D = [grafo − PU]_random − [grafo − PU]_g a la P(ŷ=1) del PU. Criterio: D > 0 y p bilateral con Holm < 0.05.

| Esquema | D | IC 95 % | p | p (Holm) | Unidades / P | Cumple |
|---|---|---|---|---|---|---|
| `loeo_A` | +0.035 | [-0.009; +0.087] | 0.1178 | 0.3534 | 31 / 193 | no |
| `loeo_B` | +0.059 | [+0.008; +0.119] | 0.0250 | 0.1000 | 33 / 193 | no |
| `family` | -0.014 | [-0.100; +0.070] | 0.7284 | 0.7284 | 33 / 193 | no |
| `cluster` | -0.025 | [-0.073; +0.030] | 0.3510 | 0.7020 | 33 / 193 | no |

**Conclusión global (intersección-unión):** H3 no se sostiene en los 4 esquemas (0 de 4).

## Control de procedencia (solo simetría)

Ventaja sobre el PU en `random` a su P(ŷ=1): grafo +0.040, solo simetría -0.003 (cociente -0.07). La regla de procedencia no se activa.

| Esquema | D (simetría) | IC 95 % |
|---|---|---|
| `loeo_A` | +0.043 | [-0.017; +0.111] |
| `loeo_B` | +0.047 | [-0.001; +0.108] |
| `family` | -0.032 | [-0.111; +0.055] |
| `cluster` | -0.048 | [-0.098; +0.009] |

## S3 (prototipos cúbicos, exploratorio; sin decisión ni Holm)

| Esquema | D | IC 95 % | P |
|---|---|---|---|
| `loeo_A` | -0.008 | [-0.051; +0.034] | 193 |
| `loeo_B` | +0.092 | [+0.029; +0.149] | 193 |
| `family` | +0.215 | [+0.081; +0.334] | 193 |
| `cluster` | +0.119 | [+0.065; +0.179] | 193 |

## Descriptivo: TPR a la P(ŷ=1) del PU (mismas composiciones)

| Modelo | Esquema | TPR modelo | TPR PU | Ventaja | P |
|---|---|---|---|---|---|
| `graph_A` | `random` | 0.935 | 0.895 | +0.040 | 193 |
| `graph_A` | `loeo_A` | 0.856 | 0.852 | +0.005 | 193 |
| `graph_A` | `loeo_B` | 0.827 | 0.847 | -0.019 | 193 |
| `graph_A` | `family` | 0.743 | 0.689 | +0.054 | 193 |
| `graph_A` | `cluster` | 0.835 | 0.770 | +0.065 | 193 |
| `symmetry` | `random` | 0.893 | 0.895 | -0.003 | 193 |
| `symmetry` | `loeo_A` | 0.806 | 0.852 | -0.046 | 193 |
| `symmetry` | `loeo_B` | 0.797 | 0.847 | -0.050 | 193 |
| `symmetry` | `family` | 0.719 | 0.689 | +0.030 | 193 |
| `symmetry` | `cluster` | 0.815 | 0.770 | +0.045 | 193 |
| `graph_S3` | `random` | 0.847 | 0.895 | -0.048 | 193 |
| `graph_S3` | `loeo_A` | 0.812 | 0.852 | -0.040 | 193 |
| `graph_S3` | `loeo_B` | 0.706 | 0.847 | -0.140 | 193 |
| `graph_S3` | `family` | 0.426 | 0.689 | -0.263 | 193 |
| `graph_S3` | `cluster` | 0.603 | 0.770 | -0.167 | 193 |
