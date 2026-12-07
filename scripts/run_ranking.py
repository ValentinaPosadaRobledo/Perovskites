"""Punto de entrada de F4.4: ranking de no etiquetadas desde su YAML (regla 2.4).

Fija OMP_NUM_THREADS=1 ANTES de importar numpy (regla 2.2). Requiere la corrida de F3.3
registrada en results/runs_index.csv con sus raw/.

Uso:
    uv run python scripts/run_ranking.py configs/experiments/f4_4_ranking.yaml
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # antes de cualquier import numérico

import argparse

from perovskite_pu.evaluation.ranking_run import run_ranking_experiment


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Ranking de no etiquetadas (F4.4).")
    parser.add_argument("config", help="YAML en configs/experiments/")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="permite el árbol de git sucio (guarda el diff)")  # fmt: skip
    args = parser.parse_args(argv)
    run_dir = run_ranking_experiment(args.config, allow_dirty=args.allow_dirty)
    print(f"Resultados en {run_dir}")


if __name__ == "__main__":  # requisito en Windows (regla 2.2)
    main()
