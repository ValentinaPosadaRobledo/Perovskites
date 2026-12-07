"""F4.4: ejecución del ranking de no etiquetadas desde su YAML.

Lee los `raw/` de la última corrida de F3.3 (las 10 semillas) y `train_pool.parquet`, y escribe
en results/f4_4_ranking/<timestamp>_<hash>/:

- `ranking.csv`: una fila por composición no etiquetada, con las marcas de contexto y, por
  esquema, puntuación media y DE, margen sobre el umbral, fracción de semillas sobre el umbral
  y mediana, mínimo y máximo del rango; ordenado por el rango de la media en el primer esquema.
- `seed_ranks_<esquema>.csv`: el rango de cada composición en cada semilla.
- `stability.csv`: estabilidad entre pares de semillas, por esquema.
- `agreement.json`: acuerdo entre los esquemas (Spearman y solapamiento de los k primeros).
- `summary.csv` (también en results/f4_4_ranking/summary.csv), `run_metadata.json` y una fila
  en results/runs_index.csv.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import pandas as pd

from perovskite_pu.evaluation.ranking import (
    rank_table,
    scheme_agreement,
    seed_ranks,
    seed_stability,
)


def _last_run(index: pd.DataFrame, experiment: str, root: Path) -> Path:
    """Carpeta de la última corrida de un experimento en `runs_index.csv`."""
    rows = index[index["experiment"] == experiment]
    if rows.empty:
        raise FileNotFoundError(f"No hay corridas de {experiment} en runs_index.csv.")
    return root / rows.iloc[-1]["run_dir"]


def run_ranking_experiment(config_path: Path | str, allow_dirty: bool = False) -> Path:
    """Ejecuta F4.4 desde su YAML y devuelve el directorio de la corrida."""
    import yaml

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
    inp, rk = cfg["inputs"], cfg["ranking"]
    index = pd.read_csv(RESULTS_DIR / "runs_index.csv")
    score_dir = _last_run(index, inp["score_experiment"], ROOT)
    seeds = list(load_seed_config().seeds)
    paths = [score_dir / "raw" / f"seed_{s}.csv" for s in seeds]
    digest = hashlib.sha256()
    for p in paths:
        digest.update(p.read_bytes())

    full_cfg = {**cfg, "resolved_inputs": {
        "score_run": score_dir.relative_to(ROOT).as_posix(),
        "score_raw_sha256": digest.hexdigest()}}  # fmt: skip
    meta = build_run_metadata(full_cfg, seeds, n_jobs=1, allow_dirty=allow_dirty)
    meta["config_hash"] = config_hash(full_cfg)
    meta["status"] = "running"
    run_dir = make_run_dir(cfg["name"], meta["config_hash"])
    write_run_metadata(dict(meta), run_dir)

    pool = pd.read_parquet(ROOT / cfg["data"]["input"]).set_index("composition")
    unlabeled = sorted(pool.index[pool["label"] == 0])
    raw = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)

    lt = {"lineterminator": "\n", "index": False}
    table = pool.loc[unlabeled, cfg["data"]["context_columns"]].copy()
    stability, tables = [], {}
    for scheme in rk["schemes"]:
        tab = rank_table(raw, inp["score_model"], scheme, unlabeled)
        tables[scheme] = tab
        table = table.join(tab.add_prefix(f"{scheme}_"), validate="one_to_one")
        ranks = seed_ranks(raw, inp["score_model"], scheme, unlabeled)
        ranks.columns = [f"seed_{c}" for c in ranks.columns]
        ranks.reset_index().to_csv(run_dir / f"seed_ranks_{scheme}.csv", **lt)
        stability.append({"scheme": scheme, **seed_stability(ranks, rk["top_k"])})

    first = rk["schemes"][0]
    table = table.sort_values([f"{first}_rank_of_mean"]).reset_index()
    table.to_csv(run_dir / "ranking.csv", float_format="%.6g", **lt)
    pd.DataFrame(stability).to_csv(run_dir / "stability.csv", float_format="%.6g", **lt)

    agreement = {}
    for i, a in enumerate(rk["schemes"]):
        for b in rk["schemes"][i + 1 :]:
            agreement[f"{a}_vs_{b}"] = scheme_agreement(tables[a], tables[b], rk["top_k"])
    (run_dir / "agreement.json").write_text(json.dumps(agreement, indent=2) + "\n", "utf-8")

    summary = []
    for scheme, tab in tables.items():
        width = tab["rank_max"] - tab["rank_min"]
        summary.append({
            "scheme": scheme, "n_unlabeled": len(tab),
            "n_above_threshold_all_seeds": int((tab["frac_above_threshold"] == 1).sum()),
            "n_above_threshold_majority": int((tab["frac_above_threshold"] > 0.5).sum()),
            "rank_width_median": float(width.median()),
            "rank_width_median_top20": float(width[tab["rank_of_mean"] <= 20].median()),
            "score_sd_median": float(tab["score_sd"].median())})  # fmt: skip
    summ = pd.DataFrame(summary)
    summ.to_csv(run_dir / "summary.csv", float_format="%.6g", **lt)
    (RESULTS_DIR / cfg["name"]).mkdir(parents=True, exist_ok=True)
    summ.to_csv(RESULTS_DIR / cfg["name"] / "summary.csv", float_format="%.6g", **lt)

    meta["status"] = "completed"
    meta["counts"] = {"n_unlabeled": len(unlabeled), "agreement": agreement}
    meta["timings"] = {"total_s": round(time.perf_counter() - t0, 3)}
    write_run_metadata(meta, run_dir)
    append_runs_index(RESULTS_DIR / "runs_index.csv", cfg["name"], run_dir, meta)
    print(summ.to_string(index=False))
    print(json.dumps(agreement, indent=2))
    return run_dir
