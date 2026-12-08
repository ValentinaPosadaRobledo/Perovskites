"""Tests de F4.1 (`external_eval` y la guarda de `external_eval_run`), con datos sintéticos.

Ningún test abre el conjunto reservado real: el de la guarda comprueba que, sin
`HOLDOUT_UNLOCK=1`, la evaluación se detiene antes de leer nada (con el guardián armado).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from perovskite_pu.evaluation.external_eval import (
    expectation_check,
    external_rng,
    matched_hits_vs_reference,
    metrics_by_seed,
    positive_hits,
    tpr_bootstrap,
    tpr_by_element,
    tpr_curve,
)


def _raw(model: str = "pu", seeds=(0, 1)) -> pd.DataFrame:
    """Cuatro P (dos elementos B) y cuatro U; la puntuación ordena P por encima de U."""
    comps = ["P1", "P2", "P3", "P4", "U1", "U2", "U3", "U4"]
    labels = [1, 1, 1, 1, 0, 0, 0, 0]
    rows = []
    for seed in seeds:
        scores = np.array([0.9, 0.8, 0.6, 0.3, 0.7, 0.2, 0.1, 0.05]) + 0.01 * seed
        thr = 0.5
        rows.append(pd.DataFrame({
            "baseline": model, "scheme": "holdout", "seed": seed, "fold": 0,
            "composition": comps, "label": labels, "score": scores, "threshold": thr,
            "pred": (scores >= thr).astype(int)}))  # fmt: skip
    return pd.concat(rows, ignore_index=True)


ELEMENT = pd.Series({"P1": "Mn", "P2": "Mn", "P3": "Zr", "P4": "Zr"})
FAMILY = pd.Series({"P1": "3d", "P2": "3d", "P3": "4d_5d", "P4": "4d_5d"})


def test_metrics_by_seed_tpr_and_ppr():
    """TPR = 3/4 (P4 bajo el umbral) y P(ŷ=1|U) = 1/4 (U1) en cada semilla."""
    m = metrics_by_seed(_raw())
    assert m["tpr"].tolist() == [0.75, 0.75]
    assert m["ppr_unlabeled"].tolist() == [0.25, 0.25]
    assert m["n_positive"].tolist() == [4, 4] and m["n_unlabeled"].tolist() == [4, 4]


def test_positive_hits_once_per_seed():
    """h(c) por positiva; una positiva repetida en una semilla es un error."""
    h = positive_hits(_raw(), "pu")
    assert h.to_dict() == {"P1": 1.0, "P2": 1.0, "P3": 1.0, "P4": 0.0}
    raw = _raw()
    with pytest.raises(ValueError, match="una vez por semilla"):
        positive_hits(pd.concat([raw, raw.iloc[[0]]]), "pu")


def test_bootstrap_degenerate_and_reproducible():
    """Si todas las P aciertan, el IC es [1, 1]; con la misma semilla, el mismo IC."""
    ones = pd.Series(1.0, index=ELEMENT.index)
    ci = tpr_bootstrap(ones, ELEMENT, FAMILY, 200, external_rng(7, 0))
    assert (ci["ci_low"], ci["ci_high"]) == (1.0, 1.0)
    assert ci["n_elements"] == 2 and ci["n_positive"] == 4
    h = positive_hits(_raw(), "pu")
    a = tpr_bootstrap(h, ELEMENT, FAMILY, 500, external_rng(7, 0))
    b = tpr_bootstrap(h, ELEMENT, FAMILY, 500, external_rng(7, 0))
    assert a == b and a["estimate"] == pytest.approx(0.75)
    assert a["ci_low"] <= 0.75 <= a["ci_high"]


def test_tpr_by_element():
    """Mn: P1 y P2 aciertan; Zr: P3 acierta y P4 no."""
    t = tpr_by_element(_raw(), "pu", ELEMENT).set_index("B")
    assert t.loc["Mn", "tpr"] == 1.0 and t.loc["Zr", "tpr"] == 0.5
    assert t["n_positive"].tolist() == [2, 2]


def test_matched_hits_at_reference_ppr():
    """La referencia predice positivas P1 y U1 (P(ŷ=1) = 1/4): el modelo, a esa tasa, acierta
    sus 2 mejores puntuaciones (P1, P2)."""
    model = _raw("pu")
    ref = _raw("tau").assign(pred=lambda d: d["composition"].isin(["P1", "U1"]).astype(int))
    hits = matched_hits_vs_reference(model, ref)
    assert hits["h_model"].to_dict() == {"P1": 1.0, "P2": 1.0, "P3": 0.0, "P4": 0.0}
    assert hits["h_ref"].to_dict() == {"P1": 1.0, "P2": 0.0, "P3": 0.0, "P4": 0.0}
    with pytest.raises(ValueError, match="no puntúa"):
        matched_hits_vs_reference(model[model["composition"] != "U4"], ref)


def test_tpr_curve_is_monotone():
    """A mayor P(ŷ=1), la TPR no baja; a P(ŷ=1) = 1, TPR = 1."""
    c = tpr_curve(_raw(), "pu", [0.125, 0.25, 0.5, 1.0])
    assert np.all(np.diff(c["tpr_mean"].to_numpy()) >= 0)
    assert c["tpr_mean"].iloc[-1] == pytest.approx(1.0)


@pytest.mark.parametrize(("ci", "where", "overlaps"), [
    ((0.70, 0.80), "dentro", True), ((0.60, 0.75), "solapa", True),
    ((0.40, 0.60), "por debajo", False), ((0.90, 0.95), "por encima", False),
])  # fmt: skip
def test_expectation_check(ci, where, overlaps):
    """Posición del IC externo respecto al intervalo de validación cruzada [0,689; 0,847]."""
    out = expectation_check(*ci, [0.689, 0.847])
    assert out["position"] == where and out["overlaps"] is overlaps
    with pytest.raises(ValueError, match="ordenado"):
        expectation_check(0.5, 0.6, [0.8, 0.7])


def test_external_eval_refuses_without_unlock(tmp_path, monkeypatch, guard_holdout):
    """Sin HOLDOUT_UNLOCK=1 la evaluación se detiene en `load_holdout()`, sin abrir el archivo
    ni crear ninguna corrida."""
    from perovskite_pu.evaluation.external_eval_run import run_external_eval
    from perovskite_pu.evaluation.holdout import HoldoutLockedError
    from perovskite_pu.utils.paths import RESULTS_DIR

    monkeypatch.delenv("HOLDOUT_UNLOCK", raising=False)
    cfg = tmp_path / "f4_1_holdout.yaml"
    cfg.write_text("name: f4_1_holdout_test\n", "utf-8")
    with guard_holdout(), pytest.raises(HoldoutLockedError):
        run_external_eval(cfg)
    assert not (RESULTS_DIR / "f4_1_holdout_test").exists()
