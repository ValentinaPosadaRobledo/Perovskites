# F4.1: evaluación única en el conjunto reservado

**Corrida:** `results/f4_1_holdout/20261210T015829Z_b03a7f374cdf/`
- Se ejecutó **una sola vez**, con `HOLDOUT_UNLOCK=1`, el 2026-12-10, desde el commit `1fe80fe`
  con el árbol limpio, y tardó 7 s.
- Antes de ejecutarla, el preregistro quedó congelado con la etiqueta `preregistro-v1`
  (`9750a92`), publicada el 2026-12-10 a las 01:57:26 UTC.
- Los modelos finales son los del paso 1 (`20261208T010009Z_123e5c7928d0`); sus hashes se
  comprobaron antes de puntuar.

Es una **validación externa descriptiva** (preregistro §5.1): H1–H3 no se vuelven a decidir
aquí. El conjunto reservado tiene 126 composiciones (33 P y 93 U) cuyo B es uno de estos
elementos: Mn, Mo, Pd, Zr, Np, Th, Bi, Ge. Los IC 95 % son de bootstrap jerárquico por
elemento B (B = 10 000).

## Resultados en el punto de operación preregistrado

El umbral se calibró en el bucle interno a un recall nominal de 0,90 y se aplicó sin cambios.

| Modelo | TPR (media ± DE entre 10 semillas) | IC 95 % | P(ŷ = 1 \| U) | P / U evaluadas |
|---|---|---|---|---|
| **PU `pre_dft`** | **0,885 ± 0,019** | 0,826–0,946 | **0,201** | 33 / 93 |
| PU `post_dft` | 0,897 ± 0,016 | 0,840–0,959 | 0,127 | 33 / 70 |
| τ (Bartel) | 1,000 | 1,000–1,000 | 0,394 | 31 / 66 |
| Ventana de t (Bartel) | 1,000 | 1,000–1,000 | 0,463 | 31 / 67 |
| E_hull < 0,05 eV | 0,818 | 0,655–1,000 | 0,143 | 33 / 70 |
| Modelo de E_hull | 0,848 | 0,697–1,000 | 0,180 | 33 / 70 |
| Modelo de simetría | 0,818 | 0,677–0,943 | 0,100 | 33 / 70 |
| Balance de carga (ICSD) | 0,909 | 0,800–1,000 | 0,774 | 33 / 93 |
| Azar | 0,882 | 0,842–0,919 | 0,887 | 33 / 93 |

τ y la ventana de t solo se pueden aplicar a las composiciones con balance de carga: dejan
fuera las 2 P con B = Bi. Las líneas base con DFT solo se aplican a las composiciones que
tienen entrada de MP.

La TPR sola no compara modelos: el azar alcanza 0,88 marcando como positivas el 89 % de las U.
Por eso la comparación se hace **a igual P(ŷ = 1)**.

## Comparación a igual P(ŷ = 1)

TPR media a cada P(ŷ = 1) fija, de `curve.csv`:

| Modelo | 0,05 | 0,10 | 0,20 | 0,30 | 0,50 |
|---|---|---|---|---|---|
| **PU `pre_dft`** | **0,191** | **0,377** | **0,673** | **0,875** | 0,939 |
| PU `post_dft` | 0,156 | 0,312 | 0,606 | 0,810 | **0,967** |
| E_hull (regla y modelo) | 0,121 | 0,241 | 0,482 | 0,697 | 0,939 |
| Simetría | 0,089 | 0,216 | 0,470 | 0,725 | 0,864 |
| τ | 0,129 | 0,252 | 0,465 | 0,584 | 0,855 |
| Ventana de t | 0,097 | 0,206 | 0,406 | 0,529 | 0,839 |
| Azar | 0,053 | 0,113 | 0,223 | 0,312 | 0,467 |

- **El PU `pre_dft` tiene la TPR más alta en todos los puntos hasta P(ŷ = 1) = 0,30.** A 0,20
  supera a τ en unos 0,21 y al modelo de E_hull en unos 0,19.
- **Frente a τ, al P(ŷ = 1) de τ** (comparación preregistrada, `vs_tau.csv`): ΔTPR = −0,013,
  con IC 95 % de −0,039 a 0, sobre 31 P. A ese punto (0,39) los dos están casi saturados, así
  que la diferencia está dentro del margen δ₂ = 0,05. Es coherente con la no inferioridad, pero
  **no es una prueba de H2**: H2 se decidió en validación cruzada.

## Por elemento B (PU `pre_dft`)

| B | Mn | Zr | Mo | Ge | Bi | Np | Pd | Th |
|---|---|---|---|---|---|---|---|---|
| Número de P | 16 | 5 | 3 | 4 | 2 | 1 | 1 | 1 |
| TPR | 1,00 | 1,00 | 1,00 | 0,55 | **0,00** | 1,00 | 1,00 | 1,00 |

Los fallos se concentran en dos grupos:

- **Bi en el sitio B.** Hay 2 P y ningún modelo composicional las recupera: ni el PU
  `pre_dft`, ni el `post_dft`, ni el balance de carga. Solo las líneas base de E_hull lo
  consiguen. Son perovskitas de Bi⁵⁺/valencia mixta, sin análogo en `train_pool`.
- **Ge, con 4 P.** El PU recupera 0,55 y τ, 1,00.

Las manganitas, que son la mitad de las P (16 de 33), se recuperan todas.

## Expectativa preregistrada

La TPR externa del PU `pre_dft` debía compararse con la de validación cruzada en `family`
(0,689) y `loeo_B` (0,847). La TPR externa es **0,885**, con IC de 0,826 a 0,946:

- **solapa** con el intervalo [0,689; 0,847], como se esperaba;
- pero la estimación puntual queda **por encima**.

Una lectura plausible: el conjunto reservado está dominado por manganitas (la mitad de las P),
una familia bien representada por análogos de A en `train_pool`. Con 33 P y 8 elementos no hay
potencia para separar esto de la variación entre conjuntos.

**P(ŷ = 1 | U) = 0,201**, algo mayor que en validación cruzada: 0,150 en `family`, 0,166 en
`loeo_B` y 0,171 en `random`. Parte de la mayor TPR externa viene, por tanto, de un umbral
algo más permisivo en este conjunto.

## Ranking de las 93 U reservadas

`ranking_unlabeled.csv` ordena las U por la media de la puntuación en las 10 semillas.
14 superan el umbral en las 10 semillas y 29 en al menos una. Las primeras son:

1. NdZrO₃
2. CdZrO₃
3. NaMoO₃
4. KNpO₃
5. EuMoO₃
6. PbMoO₃
7. SrPdO₃
8. BaPdO₃

## Complemento de F5.4

En F5.4 quedaron sin consultar varias composiciones biomédicas con B reservado. Las que están
en el conjunto reservado son todas P, y el PU `pre_dft` las recupera en las 10 semillas, con
puntuación media de 0,86 a 0,97:

- LaMnO₃ y SrMnO₃, padres de LSMO, la perovskita de hipertermia;
- CaMnO₃;
- CaZrO₃;
- PbZrO₃.

KBiO₃ y BiNiO₃ no están en el conjunto reservado. Con esto, las **23 composiciones
biomédicas** de la búsqueda que pertenecen al espacio del estudio **son P y el modelo
recupera 22**; la excepción es MnVO₃. Esto confirma la lectura de F5.4: la bibliografía
biomédica se centra en prototipos fáciles.

## Limitaciones

- **Tamaño:** 33 P en 8 elementos, y 4 de esos elementos con una sola P. Los IC son anchos y
  dependen del elemento.
- **Bases distintas por modelo:** τ y la ventana de t no se aplican a 2 P ni a 27 U, y las
  líneas base con DFT dejan fuera 23 U. Las comparaciones exactas son las de igual P(ŷ = 1),
  sobre las composiciones comunes en el caso de τ.
- **Preregistro sin OSF:** se congeló en git con la etiqueta `preregistro-v1` (§12).
- **Exposición accidental del 2026-12-10:** dos U del conjunto se vieron antes de la
  evaluación (§12). No afecta a los modelos, que ya estaban congelados.
