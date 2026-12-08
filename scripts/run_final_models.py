"""Punto de entrada de F4.1, paso 1: modelos finales con todo train_pool (regla 2.4).

No lee el conjunto reservado. Fija OMP_NUM_THREADS=1 ANTES de importar numpy (regla 2.2).

Uso:
    uv run python scripts/run_final_models.py configs/experiments/f4_1_final_models.yaml
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # antes de cualquier import numérico

import argparse

from perovskite_pu.evaluation.final_models import run_final_models


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Modelos finales de F4.1 (paso 1).")
    parser.add_argument("config", help="YAML en configs/experiments/")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="permite el árbol de git sucio (guarda el diff)")  # fmt: skip
    parser.add_argument("--dev-mode", action="store_true", help="solo 3 semillas (tiempos)")
    args = parser.parse_args(argv)
    run_dir = run_final_models(args.config, allow_dirty=args.allow_dirty,
                               dev_mode=True if args.dev_mode else None)  # fmt: skip
    print(f"Resultados en {run_dir}")


if __name__ == "__main__":  # requisito en Windows (regla 2.2)
    main()
