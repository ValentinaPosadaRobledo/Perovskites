"""F4.4: ranking de las composiciones no etiquetadas con su incertidumbre entre semillas.

Decisión de la autora (2026-12-07): la puntuación es la FUERA DE FOLD del PU `pre_dft` de F3.3
(cada composición se puntúa una vez por semilla, en el fold donde es de test), en dos esquemas:

- `random`: el mismo criterio que el frente de Pareto de F5.2 (interpolación);
- `family`: la composición se puntúa con un modelo que no vio ninguna composición de la familia
  de su elemento B (extrapolación a familias nuevas).

La puntuación del modelo final no se usa: las no etiquetadas forman parte de su entrenamiento y
sus puntuaciones son in-sample.

Incertidumbre entre semillas. En cada semilla se ordenan las no etiquetadas por puntuación
(rango 1 = la más alta; empates con el rango medio) y se resume la distribución de los 10
rangos (mediana, mínimo y máximo). Con 10 semillas, el intervalo [mín, máx] es el único
intervalo de rango que no depende de interpolar cuantiles.

Advertencia: en un mismo esquema, las puntuaciones fuera de fold vienen de modelos distintos
(uno por fold), con umbrales distintos. Por eso se informa también el margen sobre el umbral
del fold (puntuación − umbral) y la fracción de semillas en que se supera; con `family` los
umbrales varían más entre folds que con `random`.

Descriptivo: no es una prueba de hipótesis.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations

import numpy as np
import pandas as pd


def _scheme_rows(raw: pd.DataFrame, model: str, scheme: str, keep: Sequence[str]) -> pd.DataFrame:
    """Filas de un modelo y un esquema para las composiciones `keep`, una por semilla.

    Raises:
        ValueError: si alguna composición de `keep` falta o no se puntúa una vez por semilla.
    """
    d = raw[(raw["baseline"] == model) & (raw["scheme"] == scheme)]
    d = d[d["composition"].isin(set(keep))]
    seeds = sorted(d["seed"].unique())
    counts = d.groupby(["composition", "seed"]).size()
    full = pd.MultiIndex.from_product([sorted(set(keep)), seeds], names=["composition", "seed"])
    if not seeds or not counts.reindex(full).eq(1).all():
        raise ValueError(f"{model}/{scheme}: cada composición debe puntuarse una vez por semilla.")
    return d


def seed_ranks(raw: pd.DataFrame, model: str, scheme: str, keep: Sequence[str]) -> pd.DataFrame:
    """Rango de cada composición de `keep` en cada semilla (filas: composición; columnas: semilla).

    El rango se calcula solo entre las composiciones de `keep` (1 = puntuación más alta; empates
    con el rango medio).
    """
    d = _scheme_rows(raw, model, scheme, keep)
    wide = d.pivot(index="composition", columns="seed", values="score")
    return wide.rank(axis=0, ascending=False, method="average")


def rank_table(raw: pd.DataFrame, model: str, scheme: str, keep: Sequence[str]) -> pd.DataFrame:
    """Resumen por composición: puntuación, margen sobre el umbral y distribución del rango.

    Columnas: `score_mean`, `score_sd`, `margin_mean` (puntuación − umbral del fold, media entre
    semillas), `frac_above_threshold`, `rank_median`, `rank_min`, `rank_max` y `rank_of_mean`
    (rango de `score_mean` entre las composiciones de `keep`).
    """
    d = _scheme_rows(raw, model, scheme, keep).assign(margin=lambda x: x["score"] - x["threshold"])
    g = d.groupby("composition")
    ranks = seed_ranks(raw, model, scheme, keep)
    out = pd.DataFrame({
        "score_mean": g["score"].mean(), "score_sd": g["score"].std(ddof=1),
        "margin_mean": g["margin"].mean(), "frac_above_threshold": g["pred"].mean(),
        "rank_median": ranks.median(axis=1), "rank_min": ranks.min(axis=1),
        "rank_max": ranks.max(axis=1)})  # fmt: skip
    out["rank_of_mean"] = out["score_mean"].rank(ascending=False, method="average")
    return out


def top_k_jaccard(a: pd.Series, b: pd.Series, k: int) -> float:
    """Jaccard entre las k composiciones de menor rango de dos rankings (rango 1 = mejor)."""
    ta, tb = set(a.nsmallest(k).index), set(b.nsmallest(k).index)
    return len(ta & tb) / len(ta | tb)


def seed_stability(ranks: pd.DataFrame, top_k: Sequence[int]) -> dict[str, float]:
    """Estabilidad del ranking entre pares de semillas: Spearman y Jaccard de los k primeros.

    Spearman entre rangos = Pearson entre rangos, porque las columnas ya son rangos.
    """
    pairs = list(combinations(ranks.columns, 2))
    rho = [float(np.corrcoef(ranks[a], ranks[b])[0, 1]) for a, b in pairs]
    out = {"n_pairs": len(pairs), "spearman_mean": float(np.mean(rho)),
           "spearman_min": float(np.min(rho))}  # fmt: skip
    for k in top_k:
        jac = [top_k_jaccard(ranks[a], ranks[b], k) for a, b in pairs]
        out[f"jaccard_top{k}_mean"] = float(np.mean(jac))
        out[f"jaccard_top{k}_min"] = float(np.min(jac))
    return out


def scheme_agreement(
    a: pd.DataFrame, b: pd.DataFrame, top_k: Sequence[int], column: str = "rank_of_mean"
) -> dict[str, float]:
    """Acuerdo entre los rankings de dos esquemas sobre las mismas composiciones.

    Raises:
        ValueError: si los dos rankings no tienen las mismas composiciones.
    """
    if set(a.index) != set(b.index):
        raise ValueError("Los dos rankings deben tener las mismas composiciones.")
    x, y = a[column], b[column].reindex(a.index)
    out = {"spearman": float(np.corrcoef(x.rank(), y.rank())[0, 1])}
    for k in top_k:
        out[f"jaccard_top{k}"] = top_k_jaccard(x, y, k)
        out[f"overlap_top{k}"] = len(set(x.nsmallest(k).index) & set(y.nsmallest(k).index))
    return out
