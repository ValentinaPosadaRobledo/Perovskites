# Preregistro en OSF: resumen para el visto bueno del director

**Para:** Delany Ramírez del Río · **De:** Valentina Posada Robledo y María Paula Rodas Villada
· **Fecha:** 2026-12-08 (actualizado el 2026-12-10)

**Documento que se depositará:** `docs/osf/preregistro_posada_rodas_ramirez_2026.pdf`
(13 páginas). Se genera desde `docs/preregistro.md` del commit `fa8495c`.

**Qué se pide:** el visto bueno para depositarlo en OSF. Una vez depositado queda congelado
con fecha. A partir de ese momento, y solo entonces, se puede abrir **una vez** el conjunto de
prueba reservado (F4.1).

---

## 1. Qué es y por qué ahora

El preregistro fija las reglas del estudio antes de mirar el conjunto de prueba reservado:
qué es un positivo, cómo se parte, qué hipótesis se prueban, con qué márgenes y tests, y qué
se hará en la evaluación final. Las reglas confirmatorias (§7–9) están en git desde el
**2026-11-13, antes de descargar los datos**. Lo que el depósito garantiza ahora es el
protocolo del conjunto reservado, que **sigue sin abrir**.

## 2. Lo esencial en una tabla

| Elemento | Qué fija | Sección |
|---|---|---|
| Positivo | Composición ABO₃ con al menos un polimorfo **perovskita** con registro experimental en ICSD (conectividad BO₆ por vértices). Las no etiquetadas no son negativas: el problema es PU | §2 |
| Particiones | `random` (solo referencia), `loeo_A`, `loeo_B`, `family` y `cluster` (confirmatorias); `group_system` y `temporal`, diagnósticas | §4 |
| Conjunto reservado | Todas las composiciones con B ∈ {Mn, Mo, Pd, Zr, Np, Th, Bi, Ge}: 126 composiciones, 33 P (14,6 % de las positivas). SHA-256 `8eb20162…7e15`. Solo se lee con `load_holdout()` y `HOLDOUT_UNLOCK=1` | §5 |
| Modelos | Bagging PU (RF o GB), features `pre_dft` (composición, t, μ) y `post_dft` (+ E_hull y ΔHf: cota superior informada por el hull); modelo de grafos de Gu et al.; 7 líneas base (τ, t, E_hull, simetría, balance de carga, azar) | §6 |
| Punto de operación | Umbral a recall nominal 0,90, calibrado en el bucle interno y aplicado sin cambios; las comparaciones entre modelos se hacen a igual P(ŷ = 1) | §7 |
| H1 | La TPR cae ≥ δ₁ = 0,05 de `random` a cada esquema por grupos | §8 |
| H2 | PU `pre_dft` no inferior a τ (δ₂ = 0,05) a igual P(ŷ = 1) | §8 |
| H3 | La ventaja del grafo sobre el modelo composicional se reduce al extrapolar; con un control de procedencia de la estructura | §8 |
| Estadística | Bootstrap jerárquico pareado por composición (B = 10 000) y Holm sobre los 4 esquemas; Nadeau–Bengio para las comparaciones secundarias | §9 |

## 3. Lo nuevo que conviene revisar (§5.1 y §12)

**§5.1, protocolo de la evaluación única (F4.1).** Es la parte que el depósito protege.

- **Descriptiva:** H1–H3 no se vuelven a decidir en el conjunto reservado. Con 33 P, el IC
  de la TPR tiene una anchura de ±0,14 y no hay potencia para δ = 0,05.
- **Dos pasos:**
  1. Los modelos finales de las 10 semillas, entrenados con todo `train_pool`, y sus
     umbrales **ya están escritos y en git** (corrida `20261208T010009Z_123e5c7928d0`).
     Coinciden exactamente con los modelos finales de F4.3.
  2. Después del depósito se desbloquea el conjunto, se puntúa y se aplican los umbrales sin
     cambios.
- **Qué se informa:** TPR y P(ŷ = 1 | U) de los modelos PU y las líneas base, con IC por
  bootstrap jerárquico por elemento B; TPR por elemento; ΔTPR frente a τ a su P(ŷ = 1);
  curva TPR–P(ŷ = 1); ranking de las 93 U reservadas.
- **Expectativa (no es regla de decisión):** la TPR externa del PU `pre_dft` debería
  parecerse a la de validación cruzada en `loeo_B` (0,847) y `family` (0,689). Se informa si
  el IC se solapa con ese intervalo.
- **Una sola ejecución:** cualquier repetición se declara como desviación.

**§12, desviaciones declaradas.** La más importante es la **D-1**: el preregistro se
deposita **después** de ver la validación cruzada (H1 se sostiene en 2 de 4 esquemas, H2 en
1 de 4 y H3 en 0 de 4), no antes de entrenar. Se declara así, con la fecha de git de las
reglas como respaldo. Las demás son:

- 20 bolsas en vez de 50, por coste y sin efecto detectable;
- S3, con prototipos cúbicos, como control exploratorio de H3;
- el modelo de grafos entrenado desde cero;
- el diseño de las comparaciones de Nadeau–Bengio;
- el propio §5.1.
- **nueva, del 2026-12-10:** una exposición accidental de dos filas del conjunto reservado.

**Incidente del 2026-12-10 (añadido a la §12; motivo de la nueva versión del PDF).** Al preparar
F5.4, el asistente de IA ejecutó un comando de consola que mostró la cabecera y las dos primeras
filas de `holdout_frozen.csv` sin pasar por `load_holdout()`: AcMnO3 y AcPdO3, ambas no
etiquetadas. No se vio ninguna positiva ni ninguna puntuación. Los modelos finales y sus umbrales
ya estaban en git desde el 2026-12-08, y el archivo y su SHA-256 no cambian. Se declara por
transparencia; no cambia el protocolo de §5.1.

## 4. Puntos que necesitan su decisión

1. **Visto bueno al protocolo §5.1**, en particular a que la evaluación externa sea
   descriptiva y no vuelva a decidir H1–H3.
2. **Embargo en OSF:** registro público de inmediato, o con embargo hasta la publicación del
   artículo. La fecha queda fijada en los dos casos.
3. **Autoría del registro:** los tres, con el director como tal. El cambio está registrado en
   la bitácora del 2026-12-08.

## 5. Después del visto bueno

1. Valentina deposita el PDF en OSF (guía: `docs/osf/guia_deposito_osf.md`) y anota el DOI.
2. Se cierra F4.0 en el ROADMAP.
3. Se ejecuta **una vez** el paso 2 de F4.1:
   `HOLDOUT_UNLOCK=1 uv run python scripts/run_holdout_eval.py configs/experiments/f4_1_holdout.yaml`.

**Nota sobre el historial de git.** El 2026-12-08 se reescribió la autoría de todos los
commits. Los hashes cambiaron, pero el contenido y las fechas son idénticos. La
correspondencia entre hashes viejos y nuevos está en `docs/reescritura_historial_2026-12-08.csv`;
por ejemplo, el commit de las reglas del 2026-11-13 (antes `e9ff6bc`) es ahora `d5c4862`.
