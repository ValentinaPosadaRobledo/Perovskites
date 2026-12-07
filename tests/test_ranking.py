"""Tests de F4.4 (`perovskite_pu.evaluation.ranking`), con datos sintéticos."""

from __future__ import annotations

import pandas as pd
import pytest

from perovskite_pu.evaluation.ranking import (
    rank_table,
    scheme_agreement,
    seed_ranks,
    seed_stability,
    top_k_jaccard,
)


def _raw() -> pd.DataFrame:
    """Tres no etiquetadas (X, Y, Z) y una positiva (P) en dos semillas de `random`."""
    rows = [
        # semilla 0: Y > X > Z; umbral 0,5
        (0, "X", 0, 0.6, 0.5), (0, "Y", 0, 0.9, 0.5), (0, "Z", 0, 0.1, 0.5), (0, "P", 1, 0.95, 0.5),
        # semilla 1: X > Y > Z; umbral 0,7
        (1, "X", 0, 0.8, 0.7), (1, "Y", 0, 0.7, 0.7), (1, "Z", 0, 0.2, 0.7), (1, "P", 1, 0.99, 0.7),
    ]  # fmt: skip
    d = pd.DataFrame(rows, columns=["seed", "composition", "label", "score", "threshold"])
    d["pred"] = (d["score"] >= d["threshold"]).astype(int)
    return d.assign(baseline="pu", scheme="random", fold=0)


def test_seed_ranks_only_among_kept():
    """La positiva no entra en el ranking; rango 1 = puntuación más alta en cada semilla."""
    r = seed_ranks(_raw(), "pu", "random", ["X", "Y", "Z"])
    assert r.loc[["X", "Y", "Z"], 0].tolist() == [2.0, 1.0, 3.0]
    assert r.loc[["X", "Y", "Z"], 1].tolist() == [1.0, 2.0, 3.0]


def test_rank_table_margin_and_interval():
    """Margen sobre el umbral del fold, fracción sobre el umbral e intervalo de rango."""
    t = rank_table(_raw(), "pu", "random", ["X", "Y", "Z"])
    assert t.loc["X", "margin_mean"] == pytest.approx((0.1 + 0.1) / 2)
    assert t.loc["Y", "frac_above_threshold"] == 1.0
    assert (t.loc["X", "rank_min"], t.loc["X", "rank_max"]) == (1.0, 2.0)
    # Media de X = 0,70 y de Y = 0,80: Y primera por la media.
    assert t.loc["Y", "rank_of_mean"] == 1.0 and t.loc["Z", "rank_of_mean"] == 3.0


def test_missing_or_duplicated_scores_raise():
    """Una composición sin puntuación en una semilla, o con dos, es un error."""
    raw = _raw()
    with pytest.raises(ValueError, match="una vez por semilla"):
        rank_table(raw[~((raw["composition"] == "Z") & (raw["seed"] == 1))], "pu", "random",
                   ["X", "Y", "Z"])  # fmt: skip
    with pytest.raises(ValueError, match="una vez por semilla"):
        rank_table(pd.concat([raw, raw.iloc[[0]]]), "pu", "random", ["X", "Y", "Z"])


def test_stability_and_agreement():
    """Spearman entre semillas y Jaccard de los k primeros; acuerdo entre esquemas."""
    r = seed_ranks(_raw(), "pu", "random", ["X", "Y", "Z"])
    s = seed_stability(r, top_k=[1, 2])
    assert s["n_pairs"] == 1 and s["spearman_mean"] == pytest.approx(0.5)
    assert s["jaccard_top1_mean"] == 0.0 and s["jaccard_top2_mean"] == 1.0
    t = rank_table(_raw(), "pu", "random", ["X", "Y", "Z"])
    a = scheme_agreement(t, t, top_k=[2])
    assert a["spearman"] == pytest.approx(1.0) and a["overlap_top2"] == 2
    with pytest.raises(ValueError, match="mismas composiciones"):
        scheme_agreement(t, t.iloc[:2], top_k=[1])
    assert top_k_jaccard(pd.Series({"a": 1, "b": 2}), pd.Series({"a": 2, "b": 1}), 1) == 0.0
