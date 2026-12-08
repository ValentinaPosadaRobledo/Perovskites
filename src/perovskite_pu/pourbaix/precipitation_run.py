"""F5.3, parte opcional: descarga y ejecución del "hull extendido" (fosfatos y carbonatos).

Dos pasos, para que la corrida se haga con el árbol de git limpio:

1. `download_precipitation`: para cada elemento A de F5.1 y cada anión X (P, C), descarga las
   entradas de Pourbaix del sistema {A, X} (`MPRester.get_pourbaix_entries`, como F5.1, con la
   tabla de iones de F5.1) en data/raw/pourbaix/precipitation/<A>-<X>.json.gz (reanudable) y
   registra los SHA-256 en la sección `pourbaix_precipitation` de data/MANIFEST.json.
2. `run_precipitation_experiment`: comprueba los hashes, calcula el perfil de precipitación de
   cada sistema en cada pH y concentración de A de F5.1 y escribe en
   results/f5_3_precipitation/<timestamp>_<hash>/:
   - `precipitation.csv`: una fila por A × anión × pH × concentración;
   - `benchmark.csv`: CaCO₃, SrCO₃ y BaCO₃ con DFT frente a su Ksp experimental;
   - `by_composition.csv`: cada composición de F5.3 (lixiviación) con su catión A disuelto y
     si el fosfato o el carbonato lo retirarían según DFT;
   - `summary.csv` (también en results/f5_3_precipitation/summary.csv), `run_metadata.json` y
     una fila en results/runs_index.csv.

Descriptivo y exploratorio (solo tesis).
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from perovskite_pu.pourbaix.precipitation import (
    build_diagrams,
    ksp_driving_force,
    precipitation_profile,
)

MANIFEST_KEY = "pourbaix_precipitation"


def _last_run(index: pd.DataFrame, experiment: str, root: Path) -> Path:
    """Carpeta de la última corrida de un experimento en `runs_index.csv`."""
    rows = index[index["experiment"] == experiment]
    if rows.empty:
        raise FileNotFoundError(f"No hay corridas de {experiment} en runs_index.csv.")
    return root / rows.iloc[-1]["run_dir"]


def _a_elements(cfg: dict[str, Any]) -> list[str]:
    """Elementos A de las composiciones de la última corrida de F5.1."""
    from perovskite_pu.utils.paths import RESULTS_DIR, ROOT

    index = pd.read_csv(RESULTS_DIR / "runs_index.csv")
    pbx_dir = _last_run(index, cfg["inputs"]["pourbaix_experiment"], ROOT)
    return sorted(pd.read_csv(pbx_dir / "pourbaix.csv", usecols=["A"])["A"].unique())


def download_precipitation(config_path: Path | str) -> dict[str, int]:
    """Descarga (o reanuda) las entradas {A, X} y registra sus hashes en MANIFEST.json."""
    import yaml
    from monty.json import jsanitize
    from mp_api.client import MPRester

    from perovskite_pu.pourbaix.download import ION_FILE, MANIFEST_PATH, _write_atomic
    from perovskite_pu.utils.hashing import sha256_file
    from perovskite_pu.utils.paths import RAW_DIR
    from perovskite_pu.utils.run_metadata import git_commit, git_is_dirty

    cfg = yaml.safe_load(Path(config_path).read_text("utf-8"))
    out = RAW_DIR / cfg["download"]["raw_subdir"]
    out.mkdir(parents=True, exist_ok=True)
    ion_path = RAW_DIR / "pourbaix" / ION_FILE  # la misma tabla de iones que F5.1
    ion = json.loads(ion_path.read_text("utf-8"))
    systems = [f"{a}-{x}" for a in _a_elements(cfg) for x in cfg["anions"]]
    done = 0
    with MPRester(mute_progress_bars=True) as mpr:
        mpr.get_ion_reference_data = lambda: ion  # evita el cliente de MPContribs
        db_version = mpr.get_database_version()
        for k, system in enumerate(systems, 1):
            path = out / f"{system}.json.gz"
            if path.exists():  # reanudable
                continue
            compat = cfg["download"]["solid_compat"]
            entries = mpr.get_pourbaix_entries(system.split("-"), solid_compat=compat)
            _write_atomic(path, jsanitize([e.as_dict() for e in entries], strict=True))
            done += 1
            if done % 20 == 0:
                print(f"  {k}/{len(systems)}", flush=True)
    files = sorted(out.glob("*.json.gz"))
    manifest = json.loads(MANIFEST_PATH.read_text("utf-8"))
    manifest[MANIFEST_KEY] = {
        "dir": f"data/raw/{cfg['download']['raw_subdir']}", "mp_database_version": db_version,
        "mp_api_version": metadata.version("mp-api"),
        "emmet_core_version": metadata.version("emmet-core"),
        "pymatgen_version": metadata.version("pymatgen"),
        "query_date_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(), "git_dirty": git_is_dirty(),
        "solid_compat": cfg["download"]["solid_compat"],
        "ion_reference_sha256": sha256_file(ion_path),
        "n_systems": len(files), "files": {p.name: sha256_file(p) for p in files},
    }  # fmt: skip
    with open(MANIFEST_PATH, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    return {"systems": len(systems), "downloaded_now": done, "files": len(files)}


def _system_task(
    path: Path,
    a_el: str,
    x_el: str,
    conc_x: float,
    ratio: float,
    conds: dict[str, Any],
    potentials: np.ndarray,
) -> list[dict[str, Any]]:
    """Perfiles de un sistema {A, X} en todas las condiciones (fila de error si falla)."""
    from perovskite_pu.pourbaix.stability import load_entries

    entries = load_entries(path)
    rows = []
    for conc_a in conds["ion_concentration_M"]:
        base = {"A": a_el, "anion": x_el, "anion_conc_M": conc_x, "ion_conc_M": conc_a}
        try:
            full, ref = build_diagrams(entries, a_el, x_el, ratio, conc_a, conc_x)
        except Exception as exc:  # pymatgen falla en algunos sistemas; se registra
            rows += [{**base, "pH": ph, "error": f"{type(exc).__name__}: {exc}"}
                     for ph in conds["pH"]]  # fmt: skip
            continue
        for ph in conds["pH"]:
            prof = precipitation_profile(full, ref, a_el, x_el, ratio, ph, potentials)
            rows.append({**base, "pH": ph, **prof, "error": ""})
    return rows


def run_precipitation_experiment(config_path: Path | str, allow_dirty: bool = False) -> Path:
    """Ejecuta el cálculo de precipitación desde su YAML y devuelve el directorio de la corrida."""
    import yaml
    from joblib import Parallel, delayed

    from perovskite_pu.pourbaix.stability import potential_grid
    from perovskite_pu.utils.hashing import config_hash, sha256_file
    from perovskite_pu.utils.paths import DATA_DIR, RAW_DIR, RESULTS_DIR, ROOT
    from perovskite_pu.utils.run_metadata import (
        append_runs_index,
        build_run_metadata,
        make_run_dir,
        write_run_metadata,
    )

    t0 = time.perf_counter()
    cfg = yaml.safe_load(Path(config_path).read_text("utf-8"))
    pcfg = yaml.safe_load((ROOT / cfg["inputs"]["pourbaix_config"]).read_text("utf-8"))
    conds = pcfg["conditions"]
    manifest = json.loads((DATA_DIR / "MANIFEST.json").read_text("utf-8")).get(MANIFEST_KEY)
    if manifest is None:
        raise FileNotFoundError(f"Sin sección `{MANIFEST_KEY}` en MANIFEST.json: falta descargar.")
    src = RAW_DIR / cfg["download"]["raw_subdir"]
    bad = [n for n, h in manifest["files"].items() if sha256_file(src / n) != h]
    if bad:
        raise RuntimeError(f"Entradas distintas de las del MANIFEST: {bad[:5]}")
    leach_path = ROOT / cfg["inputs"]["leaching_table"]

    full_cfg = {**cfg, "resolved": {"conditions": conds, "manifest_files": manifest["files"],
                                    "leaching_sha256": sha256_file(leach_path)}}  # fmt: skip
    meta = build_run_metadata(full_cfg, [], n_jobs=int(cfg["execution"]["n_jobs"]),
                              allow_dirty=allow_dirty,
                              mp_database_version=manifest["mp_database_version"])  # fmt: skip
    meta["config_hash"] = config_hash({k: v for k, v in full_cfg.items() if k != "execution"})
    meta["status"] = "running"
    run_dir = make_run_dir(cfg["name"], meta["config_hash"])
    write_run_metadata(dict(meta), run_dir)

    potentials = potential_grid(conds["potential_window_V_SHE"], conds["potential_step_V"])
    ratio = float(cfg["excess_ratio"])
    tasks = [delayed(_system_task)(src / f"{a}-{x}.json.gz", a, x, float(cx), ratio, conds,
                                   potentials)
             for a in _a_elements(cfg) for x, cx in cfg["anions"].items()]  # fmt: skip
    parts = Parallel(n_jobs=int(cfg["execution"]["n_jobs"]), backend="loky")(tasks)
    prec = pd.DataFrame([r for p in parts for r in p]).sort_values(
        ["A", "anion", "pH", "ion_conc_M"], ascending=[True, True, False, False]
    )
    lt = {"lineterminator": "\n", "index": False}
    prec.to_csv(run_dir / "precipitation.csv", float_format="%.6g", **lt)

    # Contraste con Ksp experimentales (carbonatos de Ca, Sr y Ba).
    bm = cfg["benchmark"]
    bench = []
    for el, ksp in bm["carbonates_ksp"].items():
        sel = prec[(prec["A"] == el) & (prec["anion"] == "C")]
        for r in sel.itertuples(index=False):
            exp = ksp_driving_force(ksp, r.ion_conc_M, r.anion_conc_M, r.pH, bm["carbonic_pka"])
            bench.append({"A": el, "pH": r.pH, "ion_conc_M": r.ion_conc_M, "ksp": ksp,
                          "dg_dft_min": r.dg_precip_min, "dg_exp": exp,
                          "dft_minus_exp": r.dg_precip_min - exp,
                          "dft_precipitates": r.frac_window_ax_solid > 0,
                          "exp_precipitates": exp < 0})  # fmt: skip
    pd.DataFrame(bench).to_csv(run_dir / "benchmark.csv", float_format="%.6g", **lt)

    # Composiciones de F5.3: ¿se retiraría el catión A disuelto?
    leach = pd.read_csv(leach_path)
    leach["A_leached"] = leach["pattern"].isin(["only_A", "both"])
    wide = prec.assign(recaptured=prec["frac_window_ax_solid"].fillna(0) > 0).pivot_table(
        index=["A", "pH", "ion_conc_M"], columns="anion", values="recaptured", aggfunc="first"
    )
    wide.columns = [f"recaptured_{c}" for c in wide.columns]
    byc = leach.merge(wide.reset_index(), on=["A", "pH", "ion_conc_M"], how="left")
    for c in cfg["anions"]:
        byc[f"recaptured_{c}"] = byc[f"recaptured_{c}"].astype("boolean") & byc["A_leached"]
    byc["recaptured_any"] = byc[[f"recaptured_{c}" for c in cfg["anions"]]].any(axis=1)
    keep = [
        "composition",
        "label",
        "A",
        "B",
        "pH",
        "ion_conc_M",
        "pattern",
        "A_species",
        "A_leached",
        *[f"recaptured_{c}" for c in cfg["anions"]],
        "recaptured_any",
    ]
    byc[keep].to_csv(run_dir / "by_composition.csv", **lt)

    summ = (byc[byc["A_leached"]].groupby(["label", "pH", "ion_conc_M"])
            .agg(n_A_leached=("composition", "size"),
                 frac_recaptured_P=("recaptured_P", "mean"),
                 frac_recaptured_C=("recaptured_C", "mean"),
                 frac_recaptured_any=("recaptured_any", "mean"))
            .reset_index())  # fmt: skip
    summ.to_csv(run_dir / "summary.csv", float_format="%.4g", **lt)
    (RESULTS_DIR / cfg["name"]).mkdir(parents=True, exist_ok=True)
    summ.to_csv(RESULTS_DIR / cfg["name"] / "summary.csv", float_format="%.4g", **lt)

    meta["status"] = "completed"
    meta["counts"] = {"n_systems": len(tasks), "n_errors": int((prec["error"] != "").sum())}
    meta["timings"] = {"total_s": round(time.perf_counter() - t0, 3)}
    write_run_metadata(meta, run_dir)
    append_runs_index(RESULTS_DIR / "runs_index.csv", cfg["name"], run_dir, meta)
    print(summ.to_string(index=False))
    return run_dir
