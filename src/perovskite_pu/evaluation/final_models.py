"""F4.1, paso 1: modelos finales de cada semilla ajustados con TODO `train_pool`.

Es la mitad de F4.1 que NO toca el conjunto reservado (preregistro §5.1): para cada semilla se
ajustan los modelos de la evaluación externa y se fija su umbral, y todo queda escrito y
registrado en git ANTES del desbloqueo. El paso 2 (`external_eval_run`) solo los carga,
comprueba su hash y puntúa.

- **Modelos PU** (`pu_pre_dft`, `pu_post_dft`): bucle interno de §7.1 (15 candidatos y umbral a
  recall nominal 0,90 sobre puntuaciones fuera de fold), con el esquema `final` y las mismas
  semillas que F3.4 y F4.3 (`fit_final_model`). `pu_post_dft` solo con las composiciones
  elegibles (polimorfo perovskita en MP).
- **Líneas base aprendidas** (solo E_hull, solo simetría, trivial): el mismo procedimiento que
  en cada fold de F2.4 (umbral a recall 0,90 en un CV interno y reajuste con todo el train),
  con las semillas del esquema `final`.
- Las **reglas** (τ, t, E_hull ≤ 0,05, balance de carga) no se ajustan: se evalúan en el paso 2
  con sus umbrales externos.

Salidas: results/f4_1_final_models/<timestamp>_<hash>/ con `raw/models/seed_<n>__<modelo>.joblib`
(no versionados: se regeneran con el mismo código y semillas), `final_models.csv` (umbral,
candidato elegido, tamaño del train y SHA-256 de cada modelo; versionado), `run_metadata.json`
y una fila en results/runs_index.csv.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def fit_learned_baseline(
    spec: Mapping[str, Any],
    inputs: pd.DataFrame,
    s: np.ndarray,
    seed: int,
    inner_cfg: Mapping[str, Any],
) -> tuple[Any, float, int]:
    """Línea base aprendida con todo el subconjunto de `train_pool` donde está definida.

    Mismo procedimiento que la rama `model` de `evaluate_fold` (F2.4), con el esquema `final` y
    el fold 0. Devuelve (modelo ajustado, umbral, número de composiciones de entrenamiento).
    """
    from sklearn.base import clone

    from perovskite_pu.training.baselines import make_estimator, model_matrix
    from perovskite_pu.training.runner import inner_threshold, task_seed
    from perovskite_pu.utils.seeds import sklearn_random_state

    tr = np.flatnonzero(inputs[spec["subset"]].to_numpy(bool))
    X = model_matrix(inputs, spec["inputs"])
    rs = sklearn_random_state(task_seed(seed, "model_init", "final", 0))
    est = make_estimator(spec["estimator"], spec["inputs"], spec.get("params", {}), rs)
    inner_rs = sklearn_random_state(task_seed(seed, "fold_assignment", "final", 0))
    thr = inner_threshold(est, X[tr], s[tr], inner_cfg["n_splits"], inner_cfg["target_recall"],
                          inner_rs)  # fmt: skip
    return clone(est).fit(X[tr], s[tr]), float(thr), int(tr.size)


def _seed_task(name, spec, kind, X_or_inputs, s, ok, seed, inner_cfg, out_dir):
    """Ajusta un modelo de una semilla, lo guarda y devuelve su fila de `final_models.csv`."""
    import joblib

    from perovskite_pu.evaluation.shap_run import fit_final_model
    from perovskite_pu.training.runner import sample_candidates

    t0 = time.perf_counter()
    if kind == "pu_bagging":
        cands = sample_candidates(spec["search"], seed)  # los mismos que en F3.3
        est, c_best, thr = fit_final_model(spec, cands, X_or_inputs[ok], s[ok], seed, inner_cfg)
        learner, n_train = cands[c_best]["learner"], int(ok.sum())
        n_pos = int(s[ok].sum())
    else:
        est, thr, n_train = fit_learned_baseline(spec, X_or_inputs, s, seed, inner_cfg)
        c_best, learner = -1, spec["estimator"]
        n_pos = int(s[X_or_inputs[spec["subset"]].to_numpy(bool)].sum())
    path = Path(out_dir) / f"seed_{seed}__{name}.joblib"
    joblib.dump(est, path)
    return {"seed": seed, "model": name, "kind": kind, "candidate": c_best, "learner": learner,
            "threshold": thr, "n_train": n_train, "n_train_positive": n_pos,
            "file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "seconds": round(time.perf_counter() - t0, 1)}  # fmt: skip


def run_final_models(
    config_path: Path | str, allow_dirty: bool = False, dev_mode: bool | None = None
) -> Path:
    """Ejecuta el paso 1 de F4.1 desde su YAML y devuelve el directorio de la corrida."""
    import json

    import yaml
    from joblib import Parallel, delayed

    from perovskite_pu.training.baselines import baseline_inputs
    from perovskite_pu.training.runner import _family_matrices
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
    # Modelos y protocolo se toman de sus experimentos de origen y se guardan resueltos.
    src_pu = yaml.safe_load((ROOT / cfg["pu_source"]).read_text("utf-8"))
    src_bl = yaml.safe_load((ROOT / cfg["baselines_source"]).read_text("utf-8"))
    resolved = {
        "pu_models": {m: src_pu["models"][m] for m in cfg["pu_models"]},
        "pu_inner_cv": src_pu["inner_cv"],
        "learned_baselines": {m: src_bl["baselines"][m] for m in cfg["learned_baselines"]},
        "baselines_inner_cv": src_bl["inner_cv"],
    }
    dev = cfg["execution"].get("dev_mode", False) if dev_mode is None else dev_mode
    seeds = load_seed_config().active_seeds(dev)
    n_jobs = int(cfg["execution"].get("n_jobs", 1))
    manifest = json.loads((ROOT / "data" / "MANIFEST.json").read_text("utf-8"))
    full_cfg = {**cfg, "resolved": resolved}
    meta = build_run_metadata(full_cfg, seeds, n_jobs=n_jobs, allow_dirty=allow_dirty,
                              mp_database_version=manifest.get("mp_database_version"))  # fmt: skip
    meta["config_hash"] = config_hash({k: v for k, v in full_cfg.items() if k != "execution"})
    meta["dev_mode"] = bool(dev)
    meta["status"] = "running"
    run_dir = make_run_dir(cfg["name"], meta["config_hash"])
    write_run_metadata(dict(meta), run_dir)
    model_dir = run_dir / "raw" / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    pool = pd.read_parquet(ROOT / cfg["data"]["input"])
    comps = pool["composition"].tolist()
    s = pool["label"].to_numpy(int)
    inputs = baseline_inputs(comps)

    tasks = []
    for name, spec in resolved["pu_models"].items():
        X, ok = _family_matrices({name: spec}, comps)[spec["family"]]
        tasks += [delayed(_seed_task)(name, spec, "pu_bagging", X, s, ok, seed,
                                      resolved["pu_inner_cv"], model_dir)
                  for seed in seeds]  # fmt: skip
    for name, spec in resolved["learned_baselines"].items():
        tasks += [delayed(_seed_task)(name, spec, "model", inputs, s, None, seed,
                                      resolved["baselines_inner_cv"], model_dir)
                  for seed in seeds]  # fmt: skip
    rows = Parallel(n_jobs=n_jobs, backend="loky")(tasks)
    table = pd.DataFrame(rows).sort_values(["model", "seed"]).reset_index(drop=True)
    table.to_csv(run_dir / "final_models.csv", index=False, lineterminator="\n")

    # Coherencia: el modelo final PU pre_dft es el mismo procedimiento que el de F4.3.
    check = {}
    shap_runs = pd.read_csv(RESULTS_DIR / "runs_index.csv").query("experiment == 'f4_3_shap'")
    if not shap_runs.empty and "pu_pre_dft" in resolved["pu_models"]:
        sel = pd.read_csv(ROOT / shap_runs.iloc[-1]["run_dir"] / "selected.csv")
        mine = table[table["model"] == "pu_pre_dft"].set_index("seed")
        both = sel.set_index("seed").join(mine, rsuffix="_f41", how="inner")
        check = {"f4_3_run": shap_runs.iloc[-1]["run_dir"], "n_seeds": len(both),
                 "same_candidate": bool((both["candidate"] == both["candidate_f41"]).all()),
                 "max_threshold_diff": float((both["threshold"] - both["threshold_f41"])
                                             .abs().max())}  # fmt: skip

    meta["status"] = "completed"
    meta["n_tasks"] = len(tasks)
    meta["consistency_with_f4_3"] = check
    meta["timings"] = {"total_s": round(time.perf_counter() - t0, 3)}
    write_run_metadata(meta, run_dir)
    append_runs_index(RESULTS_DIR / "runs_index.csv", cfg["name"], run_dir, meta)
    print(table.groupby("model")[["threshold", "n_train", "n_train_positive"]].mean())
    print(json.dumps(check, indent=2))
    return run_dir
