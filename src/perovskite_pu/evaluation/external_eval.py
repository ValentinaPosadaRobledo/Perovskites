"""F4.1, paso 2: métricas de la evaluación única en el conjunto reservado (preregistro §5.1).

Funciones puras sobre las filas crudas de la evaluación externa (formato de `raw/seed_n.csv`,
con `scheme = "holdout"` y un único fold 0 por semilla). Se prueban con datos sintéticos; el
conjunto real solo lo lee `external_eval_run` con `load_holdout()` y `HOLDOUT_UNLOCK=1`.

Validación externa DESCRIPTIVA: no se vuelven a decidir H1–H3.

- TPR micro-agregada sobre las P y P(ŷ = 1 | U), por modelo y semilla (umbral del paso 1,
  aplicado sin cambios).
- IC 95 % por bootstrap jerárquico por elemento B (estratificado por familia) de la TPR, con
  h(c) = media sobre semillas de ŷ(c) en cada positiva.
- TPR por elemento B.
- ΔTPR del PU frente a τ a la P(ŷ = 1) de τ (§7.2), con su IC.
- Curva TPR frente a P(ŷ = 1).
- Comparación con la expectativa preregistrada (intervalo de TPR de validación cruzada).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from perovskite_pu.evaluation.metrics import hit_probability_at_ppr
from perovskite_pu.evaluation.stats import hierarchical_bootstrap

SCHEME = "holdout"
# Índice propio de F4.1 en el spawn_key del bootstrap: no coincide con ninguno de H1–H3 (que
# usan el índice de la hipótesis en `stats.HYPOTHESES`, < 100).
BOOTSTRAP_KEY = 100


def external_rng(seed: int, model_index: int) -> np.random.Generator:
    """Flujo aleatorio del bootstrap de un modelo, derivado de `bootstrap_seed`."""
    seq = np.random.SeedSequence(seed, spawn_key=(BOOTSTRAP_KEY, model_index))
    return np.random.default_rng(seq)


def metrics_by_seed(raw: pd.DataFrame) -> pd.DataFrame:
    """TPR sobre las P y P(ŷ = 1 | U) por modelo y semilla, con los tamaños."""
    rows = []
    for (model, seed), d in raw.groupby(["baseline", "seed"], sort=True):
        p, u = d[d["label"] == 1], d[d["label"] == 0]
        rows.append({"baseline": model, "seed": seed, "n_positive": len(p), "n_unlabeled": len(u),
                     "tpr": float(p["pred"].mean()) if len(p) else np.nan,
                     "ppr_unlabeled": float(u["pred"].mean()) if len(u) else np.nan,
                     "ppr_all": float(d["pred"].mean())})  # fmt: skip
    return pd.DataFrame(rows)


def positive_hits(raw: pd.DataFrame, model: str) -> pd.Series:
    """h(c): fracción de semillas en que cada positiva se predice positiva.

    Raises:
        ValueError: si una positiva no se puntúa exactamente una vez por semilla.
    """
    d = raw[(raw["baseline"] == model) & (raw["label"] == 1)]
    counts = d.groupby(["composition", "seed"]).size()
    if d.empty or (counts != 1).any() or d.groupby("composition")["seed"].nunique().nunique() != 1:
        raise ValueError(f"{model}: cada positiva debe puntuarse una vez por semilla.")
    return d.groupby("composition")["pred"].mean().astype(float).rename("h")


def tpr_bootstrap(
    h: pd.Series,
    element: pd.Series,
    family: pd.Series,
    n_boot: int,
    rng: np.random.Generator,
) -> dict[str, float]:
    """TPR (media de h) con IC 95 % por bootstrap jerárquico por elemento B.

    Nivel 1: elementos B con reemplazo dentro de cada familia; nivel 2: positivas dentro de
    cada elemento elegido (`stats.hierarchical_bootstrap`).
    """
    res = hierarchical_bootstrap(h, element, family, n_boot=n_boot, rng=rng)
    return {"estimate": res.estimate, "ci_low": res.ci_low, "ci_high": res.ci_high,
            "n_elements": res.n_units, "n_positive": res.n_compositions,
            "n_boot": res.n_boot}  # fmt: skip


def tpr_by_element(raw: pd.DataFrame, model: str, element: pd.Series) -> pd.DataFrame:
    """TPR por elemento B (media de h sobre sus positivas) y número de positivas."""
    h = positive_hits(raw, model)
    g = pd.DataFrame({"h": h, "B": element.reindex(h.index)}).groupby("B")["h"]
    return pd.DataFrame({"tpr": g.mean(), "n_positive": g.size()}).reset_index()


def matched_hits_vs_reference(raw_model: pd.DataFrame, raw_ref: pd.DataFrame) -> pd.DataFrame:
    """h(c) del modelo a la P(ŷ = 1) de la referencia, en cada semilla (§7.2).

    Sobre las composiciones donde la referencia está definida, el modelo se umbraliza para
    igualar la P(ŷ = 1) de la referencia (empates repartidos con `hit_probability_at_ppr`).
    Devuelve una fila por positiva con `h_model` y `h_ref` (media sobre semillas).

    Raises:
        ValueError: si en una semilla el modelo no puntúa todas las composiciones de la
            referencia.
    """
    rows = []
    for seed, rf in raw_ref.groupby("seed", sort=True):
        mf = raw_model[(raw_model["seed"] == seed)
                       & raw_model["composition"].isin(rf["composition"])]  # fmt: skip
        if set(mf["composition"]) != set(rf["composition"]) or len(mf) != len(rf):
            raise ValueError(f"Semilla {seed}: el modelo no puntúa las composiciones de la "
                             "referencia.")  # fmt: skip
        prob = hit_probability_at_ppr(mf["score"].to_numpy(float), float(rf["pred"].mean()))
        pos = mf["label"].to_numpy(int) == 1
        hm = pd.Series(prob[pos], index=mf["composition"].to_numpy()[pos])
        hr = rf[rf["label"] == 1].set_index("composition")["pred"].astype(float)
        rows.append(pd.DataFrame({"h_model": hm, "h_ref": hr}).assign(seed=seed))
    long = pd.concat(rows).rename_axis("composition").reset_index()
    return long.groupby("composition")[["h_model", "h_ref"]].mean()


def tpr_curve(raw: pd.DataFrame, model: str, ppr_grid: Sequence[float]) -> pd.DataFrame:
    """TPR a cada P(ŷ = 1) de la rejilla (umbral por semilla sobre todas las composiciones).

    Devuelve la media y la DE entre semillas.
    """
    rows = []
    for seed, d in raw[raw["baseline"] == model].groupby("seed", sort=True):
        pos = d["label"].to_numpy(int) == 1
        for ppr in ppr_grid:
            prob = hit_probability_at_ppr(d["score"].to_numpy(float), float(ppr))
            rows.append({"seed": seed, "ppr": float(ppr), "tpr": float(prob[pos].mean())})
    t = pd.DataFrame(rows).groupby("ppr")["tpr"].agg(["mean", "std"]).reset_index()
    return t.rename(columns={"mean": "tpr_mean", "std": "tpr_sd"}).assign(baseline=model)


def expectation_check(ci_low: float, ci_high: float, interval: Sequence[float]) -> dict:
    """¿El IC 95 % externo se solapa con el intervalo de validación cruzada preregistrado?

    Devuelve el solapamiento y la posición del IC respecto al intervalo ("dentro", "solapa",
    "por debajo", "por encima").
    """
    lo, hi = float(interval[0]), float(interval[1])
    if not lo <= hi:
        raise ValueError("El intervalo de la expectativa debe estar ordenado.")
    overlaps = ci_high >= lo and ci_low <= hi
    if ci_low >= lo and ci_high <= hi:
        where = "dentro"
    elif overlaps:
        where = "solapa"
    elif ci_high < lo:
        where = "por debajo"
    else:
        where = "por encima"
    return {"interval_low": lo, "interval_high": hi, "overlaps": bool(overlaps),
            "position": where}  # fmt: skip
