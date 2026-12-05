"""F4.2 (H3): grafo de Gu et al. frente al PU composicional bajo extrapolación (preregistro §8).

Lee los `raw/` de la corrida del grafo en GPU (`results/f3_5_gu/h3/<corrida>/raw/seed_n.csv`,
verificados contra los SHA-256 de su `run_metadata.json`), los del PU `pre_dft` (F3.3) y los de
la línea base de solo simetría (F2.4), y calcula:

- **H3 (criterio A, confirmatorio):** D(c) = [h_graf,random − h_PU,random] − [h_graf,g − h_PU,g]
  a la P(ŷ=1) del PU en cada fold, sobre las composiciones con estructura A (el PU se toma en esas
  mismas composiciones). Bootstrap jerárquico (B = 10 000) y Holm sobre los 4 esquemas; criterio
  D > 0 con p de Holm < α (`h3_decision`).
- **Control de procedencia:** el mismo contraste con la línea base de solo simetría
  (descriptivo) y la regla preregistrada: si en `random` la ventaja de la simetría sobre el PU es
  ≥ 50 % de la del grafo, la ventaja del grafo se interpreta como posiblemente debida a la
  procedencia de la estructura.
- **S3 (exploratorio):** el mismo D(c) con los prototipos cúbicos, en todas las composiciones,
  con su IC; sin decisión ni Holm.
- Descriptivo: TPR del grafo, del PU y de la simetría a la P(ŷ=1) del PU, por esquema.

Escribe en `results/f4_2_stats/`: `h3.csv`, `h3_symmetry.csv`, `h3_s3.csv`,
`h3_descriptive.csv`, `h3_run_metadata.json` e `informe_h3.md`. No entrena nada y no lee el
conjunto reservado.

Uso:
    uv run python scripts/report_h3.py [--graph-run-dir ...] [--out-dir ...] [--no-hash-check]

`--no-hash-check` solo sirve para pruebas en seco con puntuaciones sustitutas; el informe lo
declara y no se cita como resultado.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_f4_2 import family_map, fmt_p, last_completed_run, load_raw

from perovskite_pu.evaluation.stats import (
    advantage_hits,
    bootstrap_rng,
    bootstrap_units,
    h3_contrast,
    h3_decision,
    hierarchical_bootstrap,
    matched_ppr_hits,
)
from perovskite_pu.utils.hashing import sha256_file
from perovskite_pu.utils.paths import RESULTS_DIR, ROOT
from perovskite_pu.utils.run_metadata import git_commit, git_is_dirty
from perovskite_pu.utils.seeds import load_seed_config


def latest_graph_run(runs_dir: Path) -> Path:
    """Carpeta más reciente de corridas del grafo (por nombre, que empieza por la fecha)."""
    runs = sorted(p for p in runs_dir.iterdir() if (p / "run_metadata.json").exists())
    if not runs:
        raise FileNotFoundError(f"No hay corridas del grafo en {runs_dir}.")
    return runs[-1]


def check_graph_hashes(run_dir: Path, seeds: list[int]) -> None:
    """Los `raw/seed_n.csv` deben coincidir con los SHA-256 de `run_metadata.json`.

    Raises:
        RuntimeError: si falta algún hash o alguno no coincide.
    """
    meta = json.loads((run_dir / "run_metadata.json").read_text("utf-8"))
    expected = meta.get("raw_sha256", {})
    bad = [f"seed_{s}.csv" for s in seeds
           if expected.get(f"seed_{s}.csv") != sha256_file(run_dir / "raw" / f"seed_{s}.csv")]  # fmt: skip
    if bad:
        raise RuntimeError(f"raw/ del grafo distintos de run_metadata.json: {bad}")


def scheme_contrasts(raw_graph, raw_comp, schemes, pool, b_families, hyp, seed, n_boot, ci):
    """Bootstrap jerárquico de D(c) en cada esquema; devuelve {esquema: BootstrapResult}."""
    out = {}
    for g in schemes:
        d = h3_contrast(raw_graph, raw_comp, g)
        units, strata = bootstrap_units(pool.loc[d.index], g, b_families)
        out[g] = hierarchical_bootstrap(d, units, strata, margin=0.0, n_boot=n_boot,
                                        rng=bootstrap_rng(seed, hyp, g), ci=ci)  # fmt: skip
    return out


def descriptive(models: dict[str, pd.DataFrame], raw_comp: pd.DataFrame, schemes) -> pd.DataFrame:
    """TPR de cada modelo a la P(ŷ=1) del PU y la del propio PU, por esquema."""
    rows = []
    for name, raw in models.items():
        comps = set(raw["composition"])
        ref = raw_comp[raw_comp["composition"].isin(comps)]
        for g in schemes:
            m = matched_ppr_hits(raw, ref, g)
            rows.append({"model": name, "scheme": g, "n_positives": len(m),
                         "tpr_model_at_pu_ppr": float(m["h_model"].mean()),
                         "tpr_pu_same_compositions": float(m["h_ref"].mean()),
                         "advantage": float((m["h_model"] - m["h_ref"]).mean())})  # fmt: skip
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=ROOT / "configs/experiments/f4_2_stats.yaml")
    ap.add_argument("--graph-run-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--no-hash-check", action="store_true", help="solo pruebas en seco")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text("utf-8"))
    st, inp, h3c = cfg["stats"], cfg["inputs"], cfg["h3"]
    seed_cfg = load_seed_config()
    seeds = list(seed_cfg.seeds)
    index = pd.read_csv(RESULTS_DIR / "runs_index.csv")
    graph_dir = (args.graph_run_dir or latest_graph_run(ROOT / h3c["graph_runs_dir"])).resolve()
    if not args.no_hash_check:
        check_graph_hashes(graph_dir, seeds)
    pu_dir = last_completed_run(index, inp["pu_experiment"]).resolve()
    base_dir = last_completed_run(index, inp["tau_experiment"]).resolve()
    out_dir = args.out_dir or RESULTS_DIR / cfg["name"]
    out_dir.mkdir(parents=True, exist_ok=True)

    graph_raw, graph_sha = load_raw(graph_dir, seeds)
    pu_raw, pu_sha = load_raw(pu_dir, seeds)
    base_raw, base_sha = load_raw(base_dir, seeds)
    pu = pu_raw[pu_raw["baseline"] == inp["pu_model"]]
    sym = base_raw[base_raw["baseline"] == h3c["symmetry_model"]]
    graphs = {k: graph_raw[graph_raw["baseline"] == v] for k, v in h3c["graph_models"].items()}
    for k, g in graphs.items():
        if g.empty:
            raise ValueError(f"Sin filas de {h3c['graph_models'][k]} en {graph_dir}.")

    pool = pd.read_parquet(ROOT / cfg["data"]["input"]).set_index("composition")[["A", "B"]]
    data_cfg = yaml.safe_load((ROOT / cfg["data"]["config"]).read_text("utf-8"))
    fam = family_map(data_cfg)
    b_families = {b: fam.get(b, fam["__default__"]) for b in pool["B"].unique()}
    schemes = list(st["confirmatory_schemes"])
    n_boot, ci, bseed = int(st["n_boot"]), float(st["ci"]), seed_cfg.bootstrap_seed

    # Criterio A: el PU (y la simetría) en las mismas composiciones que el grafo.
    comps_a = set(graphs["A"]["composition"])
    pu_a = pu[pu["composition"].isin(comps_a)]
    h3_res = scheme_contrasts(graphs["A"], pu_a, schemes, pool, b_families, "H3", bseed, n_boot, ci)
    h3 = h3_decision(h3_res, alpha=float(st["alpha_h1"]))
    sym_a = sym[sym["composition"].isin(comps_a)]
    sym_res = scheme_contrasts(sym_a, pu_a, schemes, pool, b_families, "H3_symmetry", bseed,
                               n_boot, ci)  # fmt: skip
    h3_sym = pd.DataFrame({g: r.__dict__ for g, r in sym_res.items()}).T.rename_axis("scheme")
    # Regla de procedencia (§8): ventajas sobre el PU en `random`, a la P(ŷ=1) del PU.
    adv_graph = float(advantage_hits(graphs["A"], pu_a, "random").mean())
    adv_sym = float(advantage_hits(sym_a, pu_a, "random").mean())
    ratio = adv_sym / adv_graph if adv_graph > 0 else float("nan")
    provenance = {"advantage_graph_random": adv_graph, "advantage_symmetry_random": adv_sym,
                  "ratio": ratio, "threshold": float(h3c["provenance_ratio"]),
                  "graph_has_advantage": adv_graph > 0,
                  "provenance_flag": bool(adv_graph > 0 and ratio >= float(h3c["provenance_ratio"]))}  # fmt: skip
    # S3: prototipos cúbicos en todas las composiciones; descriptivo.
    s3_res = scheme_contrasts(graphs["S3"], pu[pu["composition"].isin(set(graphs["S3"]["composition"]))],
                              schemes, pool, b_families, "H3_S3", bseed, n_boot, ci)  # fmt: skip
    h3_s3 = pd.DataFrame({g: r.__dict__ for g, r in s3_res.items()}).T.rename_axis("scheme")
    desc = descriptive({"graph_A": graphs["A"], "symmetry": sym_a, "graph_S3": graphs["S3"]}, pu,
                       ["random", *schemes])  # fmt: skip

    h3.to_csv(out_dir / "h3.csv", lineterminator="\n")
    h3_sym.to_csv(out_dir / "h3_symmetry.csv", lineterminator="\n")
    h3_s3.to_csv(out_dir / "h3_s3.csv", lineterminator="\n")
    desc.to_csv(out_dir / "h3_descriptive.csv", index=False, lineterminator="\n")
    meta = {"date_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_commit": git_commit(), "git_dirty": git_is_dirty(),
            "dry_run": bool(args.no_hash_check), "seeds": seeds, "bootstrap_seed": bseed,
            "graph_run_dir": graph_dir.relative_to(ROOT).as_posix() if graph_dir.is_relative_to(ROOT)
            else str(graph_dir), "graph_raw_sha256": graph_sha,
            "pu_run_dir": pu_dir.relative_to(ROOT).as_posix(), "pu_raw_sha256": pu_sha,
            "baselines_run_dir": base_dir.relative_to(ROOT).as_posix(),
            "baselines_raw_sha256": base_sha, "provenance": provenance,
            "n_compositions": {"A": len(comps_a), "S3": int(graphs["S3"]["composition"].nunique())}}  # fmt: skip
    (out_dir / "h3_run_metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False)
                                                 + "\n", "utf-8")  # fmt: skip
    write_report(out_dir, h3, h3_sym, h3_s3, desc, meta, n_boot, float(st["alpha_h1"]))
    print((out_dir / "informe_h3.md").read_text("utf-8"))


def write_report(out_dir, h3, h3_sym, h3_s3, desc, meta, n_boot, alpha) -> None:
    """Informe en Markdown: decisión de H3, control de procedencia, S3 y descriptivos."""
    pv = meta["provenance"]
    lines = ["# F4.2: H3 — grafo de Gu et al. frente al PU composicional", ""]
    if meta["dry_run"]:
        lines += ["> **Prueba en seco** sin verificar los hashes del grafo: no se cita como "
                  "resultado.", ""]  # fmt: skip
    lines += [f"Entradas: grafo `{meta['graph_run_dir']}`, PU `{meta['pu_run_dir']}`, líneas base "
              f"`{meta['baselines_run_dir']}`; semillas {meta['seeds'][0]}–{meta['seeds'][-1]}; "
              f"bootstrap jerárquico B = {n_boot}, semilla {meta['bootstrap_seed']}; commit "
              f"`{meta['git_commit'][:7]}`. Criterio A: {meta['n_compositions']['A']} "
              f"composiciones; S3: {meta['n_compositions']['S3']}.", "",
              "## H3 (criterio A, confirmatorio)", "",
              f"D = [grafo − PU]_random − [grafo − PU]_g a la P(ŷ=1) del PU. Criterio: D > 0 y p "
              f"bilateral con Holm < {alpha}.", "",
              "| Esquema | D | IC 95 % | p | p (Holm) | Unidades / P | Cumple |",
              "|---|---|---|---|---|---|---|"]  # fmt: skip
    for g, r in h3.iterrows():
        lines.append(f"| `{g}` | {r.estimate:+.3f} | [{r.ci_low:+.3f}; {r.ci_high:+.3f}] | "
                     f"{fmt_p(r.p_two_sided, n_boot)} | {fmt_p(r.p_holm, n_boot)} | "
                     f"{int(r.n_units)} / {int(r.n_compositions)} | "
                     f"{'sí' if r.criterion else 'no'} |")  # fmt: skip
    lines += ["", f"**Conclusión global (intersección-unión):** H3 "
              f"{'se sostiene' if bool(h3['global'].iloc[0]) else 'no se sostiene en los 4 esquemas'} "
              f"({int(h3['criterion'].sum())} de {len(h3)}).", "",
              "## Control de procedencia (solo simetría)", "",
              f"Ventaja sobre el PU en `random` a su P(ŷ=1): grafo {pv['advantage_graph_random']:+.3f}, "
              f"solo simetría {pv['advantage_symmetry_random']:+.3f}"
              + (f" (cociente {pv['ratio']:.2f})." if pv["graph_has_advantage"] else ".")
              + (" **Regla preregistrada activada:** la ventaja del grafo se interpreta como "
                 "posiblemente debida a la procedencia de la estructura." if pv["provenance_flag"]
                 else " La regla de procedencia no se activa"
                 + ("." if pv["graph_has_advantage"] else ": el grafo no tiene ventaja en `random`.")),
              "", "| Esquema | D (simetría) | IC 95 % |", "|---|---|---|"]  # fmt: skip
    for g, r in h3_sym.iterrows():
        lines.append(f"| `{g}` | {float(r.estimate):+.3f} | [{float(r.ci_low):+.3f}; "
                     f"{float(r.ci_high):+.3f}] |")  # fmt: skip
    lines += ["", "## S3 (prototipos cúbicos, exploratorio; sin decisión ni Holm)", "",
              "| Esquema | D | IC 95 % | P |", "|---|---|---|---|"]  # fmt: skip
    for g, r in h3_s3.iterrows():
        lines.append(f"| `{g}` | {float(r.estimate):+.3f} | [{float(r.ci_low):+.3f}; "
                     f"{float(r.ci_high):+.3f}] | {int(r.n_compositions)} |")  # fmt: skip
    lines += ["", "## Descriptivo: TPR a la P(ŷ=1) del PU (mismas composiciones)", "",
              "| Modelo | Esquema | TPR modelo | TPR PU | Ventaja | P |",
              "|---|---|---|---|---|---|"]  # fmt: skip
    for _, r in desc.iterrows():
        lines.append(f"| `{r.model}` | `{r.scheme}` | {r.tpr_model_at_pu_ppr:.3f} | "
                     f"{r.tpr_pu_same_compositions:.3f} | {r.advantage:+.3f} | {r.n_positives} |")  # fmt: skip
    lines.append("")
    (out_dir / "informe_h3.md").write_text("\n".join(lines), "utf-8")


if __name__ == "__main__":  # requisito en Windows (regla 2.2)
    main()
