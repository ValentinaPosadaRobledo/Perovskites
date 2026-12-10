"""F5.4: ingesta de la búsqueda, cribado y contraste retrospectivo desde su YAML (solo tesis).

Dos pasos, para que la corrida se haga con el árbol de git limpio:

1. `ingest_search`: copia las salidas crudas de Consensus a data/raw/literature/f5_4/<Q>.json
   (no se versionan: los resúmenes tienen derechos de autor) y registra sus SHA-256 en la
   sección `literature_f5_4` de data/MANIFEST.json.
2. `run_literature_experiment`: comprueba los hashes, hace la etapa 1 del cribado, une las
   decisiones manuales (data/literature/f5_4_decisiones.csv) y escribe en
   results/f5_4_literature/<timestamp>_<hash>/:
   - `screening.csv`: un registro por fila (sin resumen), con su decisión;
   - `flow.json`: recuento de registros en cada etapa (diagrama de flujo);
   - `studies_by_parent.csv`: estudios por composición padre (aplicaciones, evidencia, años);
   - `contrast.csv`: cada composición padre frente a train_pool, F3.3, F4.4, F5.1, F5.2 y F5.3;
   - `summary.csv` (también en results/f5_4_literature/summary.csv), `run_metadata.json` y una
     fila en results/runs_index.csv.

No lee el conjunto reservado: las composiciones fuera de train_pool cuyo B está en la lista del
preregistro (§5) se marcan `B_reservado` y no se buscan en ninguna otra tabla.
"""

from __future__ import annotations

import json
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from perovskite_pu.evaluation.literature import (
    merge_decisions,
    oof_summary,
    outside_pool_labels,
    parent_table,
    parse_consensus,
    pool_status,
    stage1,
)

MANIFEST_KEY = "literature_f5_4"
EVIDENCE_ORDER = ["in_vivo", "in_vitro", "antibacteriano", "sin_ensayo"]


def _last_run(index: pd.DataFrame, experiment: str, root: Path) -> Path:
    """Carpeta de la última corrida de un experimento en `runs_index.csv`."""
    rows = index[index["experiment"] == experiment]
    if rows.empty:
        raise FileNotFoundError(f"No hay corridas de {experiment} en runs_index.csv.")
    return root / rows.iloc[-1]["run_dir"]


def ingest_search(config_path: Path | str, sources: dict[str, Path]) -> dict[str, str]:
    """Copia las salidas de Consensus (`{id de consulta: ruta}`) y registra sus hashes."""
    import yaml

    from perovskite_pu.utils.hashing import sha256_file
    from perovskite_pu.utils.paths import DATA_DIR, ROOT

    cfg = yaml.safe_load(Path(config_path).read_text("utf-8"))
    out = ROOT / cfg["search"]["raw_dir"]
    out.mkdir(parents=True, exist_ok=True)
    expected = {q["id"] for q in cfg["search"]["queries"]}
    if set(sources) != expected:
        raise ValueError(f"Faltan o sobran consultas: {sorted(expected ^ set(sources))}")
    for qid, src in sources.items():
        json.loads(Path(src).read_text("utf-8"))  # debe ser el JSON que devuelve la herramienta
        shutil.copyfile(src, out / f"{qid}.json")
    manifest_path = DATA_DIR / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text("utf-8"))
    manifest[MANIFEST_KEY] = {
        "dir": cfg["search"]["raw_dir"], "engine": cfg["search"]["engine"],
        "search_date": cfg["search"]["date"],
        "ingest_date_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "files": {f"{q}.json": sha256_file(out / f"{q}.json") for q in sorted(sources)},
    }  # fmt: skip
    with open(manifest_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    return manifest[MANIFEST_KEY]["files"]


def _records(cfg: dict[str, Any], raw_dir: Path) -> pd.DataFrame:
    """Registros de todas las consultas, con su identificador y el número esperado."""
    parts = []
    for q in cfg["search"]["queries"]:
        payload = json.loads((raw_dir / f"{q['id']}.json").read_text("utf-8"))
        rec = parse_consensus("\n".join(x["text"] for x in payload))
        if len(rec) != int(q["page_size"]):
            raise ValueError(f"{q['id']}: {len(rec)} registros, se esperaban {q['page_size']}.")
        parts.append(rec.assign(query_id=q["id"]))
    return pd.concat(parts, ignore_index=True)


def _flow(records: pd.DataFrame, screened: pd.DataFrame) -> dict[str, Any]:
    """Recuentos del diagrama de flujo del cribado."""
    dec = screened["decision"].value_counts().to_dict()
    second = screened[~screened["stage1_pass"] & screened["stage"].eq("revision_falsos_negativos")]
    return {
        "records_total": len(records), "records_unique": int(screened["paper_id"].nunique()),
        "stage1_pass": int(screened["stage1_pass"].sum()),
        "stage1_fail_reviewed": len(second),
        "decisions": {k: int(v) for k, v in sorted(dec.items())},
        "included_studies": int(dec.get("incluido", 0)),
    }  # fmt: skip


def _by_parent(parents: pd.DataFrame) -> pd.DataFrame:
    """Estudios por composición padre: número, aplicaciones, mejor evidencia y años."""
    rank = {e: i for i, e in enumerate(EVIDENCE_ORDER)}
    g = parents.groupby("parent")
    out = pd.DataFrame({
        "n_studies": g["paper_id"].nunique(),
        "applications": g["application"].agg(lambda s: "; ".join(sorted(set(s)))),
        "best_evidence": g["evidence"].agg(lambda s: min(s, key=rank.__getitem__)),
        "n_in_vivo": g["evidence"].agg(lambda s: int((s == "in_vivo").sum())),
        "year_min": g["year"].min(), "year_max": g["year"].max(),
    })  # fmt: skip
    return out.reset_index().sort_values(["n_studies", "parent"], ascending=[False, True])


def run_literature_experiment(config_path: Path | str, allow_dirty: bool = False) -> Path:
    """Ejecuta el cribado y el contraste desde su YAML y devuelve el directorio de la corrida."""
    import yaml

    from perovskite_pu.utils.hashing import config_hash, sha256_file
    from perovskite_pu.utils.paths import DATA_DIR, RESULTS_DIR, ROOT
    from perovskite_pu.utils.run_metadata import (
        append_runs_index,
        build_run_metadata,
        make_run_dir,
        write_run_metadata,
    )

    t0 = time.perf_counter()
    cfg = yaml.safe_load(Path(config_path).read_text("utf-8"))
    manifest = json.loads((DATA_DIR / "MANIFEST.json").read_text("utf-8")).get(MANIFEST_KEY)
    if manifest is None:
        raise FileNotFoundError(f"Sin sección `{MANIFEST_KEY}` en MANIFEST.json: falta la ingesta.")
    raw_dir = ROOT / cfg["search"]["raw_dir"]
    bad = [n for n, h in manifest["files"].items() if sha256_file(raw_dir / n) != h]
    if bad:
        raise RuntimeError(f"Salidas de búsqueda distintas de las del MANIFEST: {bad}")
    inp = cfg["inputs"]
    index = pd.read_csv(RESULTS_DIR / "runs_index.csv")
    dirs = {k: _last_run(index, inp[k], ROOT) for k in
            ["score_experiment", "ranking_experiment", "pourbaix_experiment",
             "pareto_experiment", "precipitation_experiment"]}  # fmt: skip
    decisions_path = ROOT / cfg["screening"]["decisions"]
    leach_path = ROOT / inp["leaching_table"]

    full_cfg = {**cfg, "resolved": {
        "search_files": manifest["files"], "decisions_sha256": sha256_file(decisions_path),
        "leaching_sha256": sha256_file(leach_path),
        "input_runs": {k: str(v.relative_to(ROOT)) for k, v in dirs.items()}}}  # fmt: skip
    meta = build_run_metadata(full_cfg, [], n_jobs=1, allow_dirty=allow_dirty)
    meta["config_hash"] = config_hash(full_cfg)
    meta["status"] = "running"
    run_dir = make_run_dir(cfg["name"], meta["config_hash"])
    write_run_metadata(dict(meta), run_dir)
    lt = {"lineterminator": "\n", "index": False}

    # Cribado.
    records = _records(cfg, raw_dir)
    decisions = pd.read_csv(decisions_path, keep_default_na=False)
    screened = merge_decisions(stage1(records), decisions)
    keep = ["paper_id", "query_ids", "rank", "year", "title", "journal", "citations", "url",
            "formulas", "biomedical", "stage1_pass", "evidence", "stage", "decision",
            "application", "compositions_reported", "parents", "notes"]  # fmt: skip
    screened[keep].sort_values(["query_ids", "rank"]).to_csv(run_dir / "screening.csv", **lt)
    flow = _flow(records, screened)
    (run_dir / "flow.json").write_text(
        json.dumps(flow, indent=2, ensure_ascii=False) + "\n", "utf-8"
    )
    parents = parent_table(screened)
    by_parent = _by_parent(parents)

    # Estado frente a train_pool (nunca el conjunto reservado).
    pool = pd.read_parquet(ROOT / inp["train_pool"])
    status = pool_status(by_parent["parent"], pool, cfg["reserved_b_elements"])
    con = by_parent.merge(status, on="parent")
    inpool = con.loc[con["status"].isin(["P", "U"]), "composition"].tolist()
    # Fuera de train_pool y sin elementos reservados: etiqueta de F1.5 (p. ej., ambigua o
    # sintetizada no perovskita), que explica por qué no está en train_pool.
    outside = con.loc[con["status"] == "ausente", "parent"]
    labels = pd.read_parquet(ROOT / inp["labels"])
    con = con.merge(outside_pool_labels(outside, labels, cfg["reserved_b_elements"]),
                    on="parent", how="left")  # fmt: skip

    # F3.3: puntuación fuera de fold (todas las composiciones de train_pool, para comparar).
    seed_files = sorted((dirs["score_experiment"] / "raw").glob("seed_*.csv"))
    raw = pd.concat([pd.read_csv(p) for p in seed_files], ignore_index=True)
    con = con.merge(oof_summary(raw, inp["score_model"], inpool), on="composition", how="left")
    # F4.4: rango de las no etiquetadas.
    rk = pd.read_csv(dirs["ranking_experiment"] / "ranking.csv")
    rk_cols = ["random_rank_of_mean", "family_rank_of_mean", "random_frac_above_threshold",
               "family_frac_above_threshold"]  # fmt: skip
    con = con.merge(rk[["composition", *rk_cols]], on="composition", how="left")
    # F5.1: ΔG_pbx máximo en la ventana en cada condición.
    cond = cfg["conditions"]
    pbx = pd.read_csv(dirs["pourbaix_experiment"] / "pourbaix.csv")
    pbx = pbx[pbx["ion_conc_M"] == cond["ion_conc_M"]]
    for ph in cond["pH"]:
        sel = pbx[pbx["pH"] == ph][["composition", "dg_max"]]
        con = con.merge(
            sel.rename(columns={"dg_max": f"dg_pbx_pH{ph}"}), on="composition", how="left"
        )
    # F5.2: toxicidad, rango de Pareto y frente (condición principal de F5.2).
    cand = pd.read_csv(dirs["pareto_experiment"] / "candidates.csv")
    con = con.merge(cand[["composition", "toxicity", "pareto_rank", "on_front"]],
                    on="composition", how="left")  # fmt: skip
    # F5.3: patrón de lixiviación y recaptura por fosfato.
    leach = pd.read_csv(leach_path)
    prec = pd.read_csv(dirs["precipitation_experiment"] / "by_composition.csv")
    for ph in cond["pH"]:
        lsel = leach[(leach["pH"] == ph) & (leach["ion_conc_M"] == cond["ion_conc_M"])]
        psel = prec[(prec["pH"] == ph) & (prec["ion_conc_M"] == cond["ion_conc_M"])]
        lsel = lsel[["composition", "pattern"]].rename(columns={"pattern": f"leaching_pH{ph}"})
        psel = psel[["composition", "recaptured_P"]].rename(
            columns={"recaptured_P": f"recaptured_P_pH{ph}"}
        )
        con = con.merge(lsel, on="composition", how="left").merge(
            psel, on="composition", how="left"
        )
    con = con.sort_values(["status", "n_studies", "parent"], ascending=[True, False, True])
    con.to_csv(run_dir / "contrast.csv", float_format="%.4g", **lt)
    by_parent.to_csv(run_dir / "studies_by_parent.csv", **lt)

    # Resumen: estado de las composiciones y recuperación de las P frente a todas las P.
    p_all = raw[(raw["baseline"] == inp["score_model"]) & (raw["label"] == 1)]
    rows = [{"metric": f"n_parent_{s}", "value": int((con["status"] == s).sum())}
            for s in ["P", "U", "B_reservado", "ausente"]]  # fmt: skip
    rows.append({"metric": "n_parent_total", "value": len(con)})
    for scheme in ["random", "family"]:
        lit = con.loc[con["status"] == "P", f"{scheme}_frac_pred"]
        rows += [{"metric": f"tpr_literature_P_{scheme}", "value": float(lit.mean())},
                 {"metric": f"tpr_all_P_{scheme}",
                  "value": float(p_all.loc[p_all["scheme"] == scheme, "pred"].mean())}]  # fmt: skip
    summ = pd.DataFrame(rows)
    summ.to_csv(run_dir / "summary.csv", float_format="%.4g", **lt)
    (RESULTS_DIR / cfg["name"]).mkdir(parents=True, exist_ok=True)
    summ.to_csv(RESULTS_DIR / cfg["name"] / "summary.csv", float_format="%.4g", **lt)

    meta["status"] = "completed"
    meta["counts"] = flow
    meta["timings"] = {"total_s": round(time.perf_counter() - t0, 3)}
    write_run_metadata(meta, run_dir)
    append_runs_index(RESULTS_DIR / "runs_index.csv", cfg["name"], run_dir, meta)
    print(json.dumps(flow, indent=2, ensure_ascii=False))
    print(summ.to_string(index=False))
    return run_dir
