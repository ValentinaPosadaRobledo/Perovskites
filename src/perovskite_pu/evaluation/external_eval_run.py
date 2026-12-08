"""F4.1, paso 2: evaluación ÚNICA en el conjunto reservado (preregistro §5.1).

Requiere `HOLDOUT_UNLOCK=1` y la corrida del paso 1 (`f4_1_final_models`) registrada en
results/runs_index.csv. Orden de las operaciones:

1. `load_holdout()` (falla si no hay desbloqueo o si el hash no coincide con HASHES.json);
   es lo PRIMERO que se hace, para no ajustar ni leer nada si el conjunto sigue bloqueado.
2. Carga de los modelos del paso 1, con comprobación del SHA-256 de cada archivo.
3. Puntuación con los umbrales del paso 1, sin cambios; reglas con sus umbrales externos.
4. Métricas descriptivas (`external_eval`): TPR y P(ŷ = 1 | U) por semilla, IC por bootstrap
   jerárquico por elemento B, TPR por elemento, ΔTPR frente a τ a su P(ŷ = 1), curva TPR
   frente a P(ŷ = 1), expectativa preregistrada y ranking de las no etiquetadas.

Salidas: results/f4_1_holdout/<timestamp>_<hash>/ con `scores.csv` (todas las puntuaciones;
solo composiciones, nada licenciado por ICSD), `metrics_by_seed.csv`, `summary.csv`,
`tpr_by_element.csv`, `vs_tau.csv`, `curve.csv`, `ranking_unlabeled.csv`, `expectation.json`,
`run_metadata.json` y una fila en results/runs_index.csv.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from perovskite_pu.evaluation.external_eval import (
    SCHEME,
    expectation_check,
    external_rng,
    matched_hits_vs_reference,
    metrics_by_seed,
    positive_hits,
    tpr_bootstrap,
    tpr_by_element,
    tpr_curve,
)
from perovskite_pu.evaluation.ranking import rank_table


def _rows(model, seed, comps, labels, scores, thr) -> pd.DataFrame:
    """Filas crudas de un bloque de puntuaciones con su umbral (formato de `raw/`)."""
    scores = np.asarray(scores, float)
    return pd.DataFrame({"baseline": model, "scheme": SCHEME, "seed": seed, "fold": 0,
                         "composition": list(comps), "label": np.asarray(labels, int),
                         "score": scores, "threshold": thr,
                         "pred": (scores >= thr).astype(int)})  # fmt: skip


def verified_models(step1_dir: Path) -> pd.DataFrame:
    """Tabla de modelos del paso 1 tras comprobar el SHA-256 de cada archivo.

    Raises:
        RuntimeError: si falta un modelo o su hash no coincide con `final_models.csv`.
    """
    table = pd.read_csv(step1_dir / "final_models.csv")
    for row in table.itertuples(index=False):
        path = step1_dir / "raw" / "models" / row.file
        if not path.exists():
            raise RuntimeError(f"Falta el modelo {path}.")
        if hashlib.sha256(path.read_bytes()).hexdigest() != row.sha256:
            raise RuntimeError(f"El hash de {path.name} no coincide con final_models.csv.")
    return table


def score_external(
    step1_dir: Path,
    models: pd.DataFrame,
    resolved: dict,
    rules: dict,
    comps: list[str],
    s: np.ndarray,
    seeds: list[int],
) -> pd.DataFrame:
    """Puntúa composiciones FUERA de `train_pool` con los modelos del paso 1 y las reglas.

    Las features salen de las tablas de F2.1/F2.2 (calculadas para todas las composiciones de
    F1.5) y la marca de balance de carga, de `f1_5_labels`. Cada modelo se evalúa en su
    subconjunto (post_dft y las líneas base termodinámicas y de simetría, solo donde hay
    polimorfo perovskita en MP); las reglas, donde su entrada está definida, repetidas por
    semilla. Los umbrales son los del paso 1, sin cambios.

    Raises:
        ValueError: si alguna composición no tiene etiqueta de F1.5.
    """
    import joblib

    from perovskite_pu.training.baselines import baseline_inputs, model_matrix, rule_scores
    from perovskite_pu.training.runner import _family_matrices
    from perovskite_pu.utils.paths import INTERIM_DIR

    labels = pd.read_parquet(INTERIM_DIR / "f1_5_labels.parquet").set_index("reduced_formula")
    flags = labels["flag_no_charge_balance"].reindex(comps)
    if flags.isna().any():
        raise ValueError("Composiciones sin etiqueta de F1.5.")
    pool_like = pd.DataFrame({"composition": comps, "flag_no_charge_balance": flags.to_numpy()})
    inputs = baseline_inputs(comps, pool=pool_like)
    arr = np.array(comps)
    parts = []
    for row in models.itertuples(index=False):
        est = joblib.load(step1_dir / "raw" / "models" / row.file)
        if row.kind == "pu_bagging":
            spec = resolved["pu_models"][row.model]
            X, ok = _family_matrices({row.model: spec}, comps)[spec["family"]]
        else:
            spec = resolved["learned_baselines"][row.model]
            X, ok = model_matrix(inputs, spec["inputs"]), inputs[spec["subset"]].to_numpy(bool)
        sc = np.asarray(est.predict_proba(X[ok]))[:, 1]
        parts.append(_rows(row.model, row.seed, arr[ok], s[ok], sc, row.threshold))
    for name, spec in rules.items():
        x = inputs[spec["input"]].to_numpy(float)
        ok = inputs[spec["subset"]].to_numpy(bool) & ~np.isnan(x)
        sc, thr = rule_scores(x[ok], spec["rule"])
        # Las reglas no dependen de la semilla: se repiten por semilla para las comparaciones.
        parts += [_rows(name, seed, arr[ok], s[ok], sc, thr) for seed in seeds]
    return pd.concat(parts, ignore_index=True)


def run_external_eval(config_path: Path | str, allow_dirty: bool = False) -> Path:
    """Ejecuta el paso 2 de F4.1 desde su YAML y devuelve el directorio de la corrida."""
    import yaml

    from perovskite_pu.evaluation.holdout import load_holdout
    from perovskite_pu.utils.hashing import config_hash
    from perovskite_pu.utils.paths import RESULTS_DIR, ROOT
    from perovskite_pu.utils.run_metadata import (
        append_runs_index,
        build_run_metadata,
        make_run_dir,
        write_run_metadata,
    )
    from perovskite_pu.utils.seeds import load_seed_config

    t0 = time.perf_counter()
    cfg = yaml.safe_load(Path(config_path).read_text("utf-8"))
    hold = load_holdout()  # primero: sin desbloqueo no se hace nada más

    index = pd.read_csv(RESULTS_DIR / "runs_index.csv")
    rows = index[index["experiment"] == cfg["inputs"]["final_models_experiment"]]
    if rows.empty:
        raise FileNotFoundError("No hay corrida del paso 1 (modelos finales) en runs_index.csv.")
    step1_dir = ROOT / rows.iloc[-1]["run_dir"]
    models = verified_models(step1_dir)
    step1_cfg = json.loads((step1_dir / "run_metadata.json").read_text("utf-8"))["config"]
    src_bl = yaml.safe_load((ROOT / cfg["rules_source"]).read_text("utf-8"))
    rules = {r: src_bl["baselines"][r] for r in cfg["rules"]}
    seeds_cfg = load_seed_config()
    seeds = sorted(models["seed"].unique().tolist())

    full_cfg = {**cfg, "resolved": {"rules": rules,
                                    "final_models_run": step1_dir.relative_to(ROOT).as_posix(),
                                    "final_models_sha256": hashlib.sha256(
                                        (step1_dir / "final_models.csv").read_bytes()
                                    ).hexdigest()}}  # fmt: skip
    meta = build_run_metadata(full_cfg, seeds, n_jobs=1, allow_dirty=allow_dirty)
    meta["config_hash"] = config_hash(full_cfg)
    meta["status"] = "running"
    run_dir = make_run_dir(cfg["name"], meta["config_hash"])
    write_run_metadata(dict(meta), run_dir)

    # Puntuaciones de las composiciones reservadas con los modelos del paso 1 y las reglas.
    comps = hold["composition"].tolist()
    s = hold["label"].to_numpy(int)
    raw = score_external(step1_dir, models, step1_cfg["resolved"], rules, comps, s, seeds)
    raw = raw.merge(hold[["composition", "B", "family"]], on="composition", validate="many_to_one")
    lt = {"lineterminator": "\n", "index": False}
    raw.to_csv(run_dir / "scores.csv", float_format="%.8g", **lt)

    # Métricas.
    by_seed = metrics_by_seed(raw)
    by_seed.to_csv(run_dir / "metrics_by_seed.csv", float_format="%.6g", **lt)
    element = hold.set_index("composition")["B"]
    family = hold.set_index("composition")["family"]
    n_boot = int(cfg["bootstrap"]["n_boot"])
    summary, by_element, curves = [], [], []
    order = list(dict.fromkeys(cfg["report_order"] + raw["baseline"].unique().tolist()))
    for i, model in enumerate(order):
        if model not in set(raw["baseline"]):
            continue
        h = positive_hits(raw, model)
        ci = tpr_bootstrap(h, element, family, n_boot, external_rng(seeds_cfg.bootstrap_seed, i))
        g = by_seed[by_seed["baseline"] == model]
        summary.append({"baseline": model, "tpr_mean": g["tpr"].mean(), "tpr_sd": g["tpr"].std(),
                        "tpr_ci_low": ci["ci_low"], "tpr_ci_high": ci["ci_high"],
                        "ppr_unlabeled_mean": g["ppr_unlabeled"].mean(),
                        "ppr_unlabeled_sd": g["ppr_unlabeled"].std(),
                        "n_positive": ci["n_positive"], "n_elements": ci["n_elements"],
                        "n_unlabeled": int(g["n_unlabeled"].iloc[0])})  # fmt: skip
        by_element.append(tpr_by_element(raw, model, element).assign(baseline=model))
        curves.append(tpr_curve(raw, model, cfg["curve_ppr"]))
    summ = pd.DataFrame(summary)
    summ.to_csv(run_dir / "summary.csv", float_format="%.6g", **lt)
    (RESULTS_DIR / cfg["name"]).mkdir(parents=True, exist_ok=True)
    summ.to_csv(RESULTS_DIR / cfg["name"] / "summary.csv", float_format="%.6g", **lt)
    pd.concat(by_element).to_csv(run_dir / "tpr_by_element.csv", float_format="%.6g", **lt)
    pd.concat(curves).to_csv(run_dir / "curve.csv", float_format="%.6g", **lt)

    # PU frente a τ a la P(ŷ = 1) de τ (§7.2), descriptivo.
    cmp = cfg["vs_reference"]
    hits = matched_hits_vs_reference(raw[raw["baseline"] == cmp["model"]],
                                     raw[raw["baseline"] == cmp["reference"]])  # fmt: skip
    d = (hits["h_model"] - hits["h_ref"]).rename("d")
    ci_d = tpr_bootstrap(d, element, family, n_boot,
                         external_rng(seeds_cfg.bootstrap_seed, len(order)))  # fmt: skip
    pd.DataFrame([{"model": cmp["model"], "reference": cmp["reference"],
                   "tpr_model": hits["h_model"].mean(), "tpr_reference": hits["h_ref"].mean(),
                   "delta": ci_d["estimate"], "ci_low": ci_d["ci_low"], "ci_high": ci_d["ci_high"],
                   "n_positive": ci_d["n_positive"]}]).to_csv(
        run_dir / "vs_tau.csv", float_format="%.6g", **lt)  # fmt: skip

    # Expectativa preregistrada y ranking de las no etiquetadas reservadas.
    exp_cfg = cfg["expectation"]
    main = summ.set_index("baseline").loc[exp_cfg["model"]]
    expectation = {"model": exp_cfg["model"],
                   **expectation_check(main["tpr_ci_low"], main["tpr_ci_high"],
                                       exp_cfg["cv_interval"])}  # fmt: skip
    (run_dir / "expectation.json").write_text(json.dumps(expectation, indent=2) + "\n", "utf-8")
    unl = sorted(hold.loc[hold["label"] == 0, "composition"])
    rank = rank_table(raw, exp_cfg["model"], SCHEME, unl)
    rank.join(hold.set_index("composition")[["A", "B", "family"]]).sort_values(
        "rank_of_mean").reset_index().to_csv(run_dir / "ranking_unlabeled.csv",
                                             float_format="%.6g", **lt)  # fmt: skip

    meta["status"] = "completed"
    meta["counts"] = {"n_compositions": len(hold), "n_positive": int(s.sum()),
                      "n_unlabeled": int((s == 0).sum()), "expectation": expectation}  # fmt: skip
    meta["timings"] = {"total_s": round(time.perf_counter() - t0, 3)}
    write_run_metadata(meta, run_dir)
    append_runs_index(RESULTS_DIR / "runs_index.csv", cfg["name"], run_dir, meta)
    print(summ.to_string(index=False))
    print(json.dumps(expectation, indent=2))
    return run_dir
