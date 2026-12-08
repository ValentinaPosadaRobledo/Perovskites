"""Punto de entrada de F4.1, paso 2: evaluación ÚNICA en el conjunto reservado (regla 2.4).

Solo se ejecuta UNA vez, después de depositar el preregistro en OSF y de registrar el paso 1,
con HOLDOUT_UNLOCK=1 (preregistro §5.1). Sin esa variable, `load_holdout()` falla antes de
hacer nada. Fija OMP_NUM_THREADS=1 ANTES de importar numpy (regla 2.2).

Uso (solo en F4.1):
    HOLDOUT_UNLOCK=1 uv run python scripts/run_holdout_eval.py configs/experiments/f4_1_holdout.yaml
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # antes de cualquier import numérico

import argparse

from perovskite_pu.evaluation.external_eval_run import run_external_eval


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluación única en el conjunto reservado.")
    parser.add_argument("config", help="YAML en configs/experiments/")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="permite el árbol de git sucio (guarda el diff)")  # fmt: skip
    args = parser.parse_args(argv)
    run_dir = run_external_eval(args.config, allow_dirty=args.allow_dirty)
    print(f"Resultados en {run_dir}")


if __name__ == "__main__":  # requisito en Windows (regla 2.2)
    main()
