"""Punto de entrada de F5.3 (parte opcional): fosfatos y carbonatos desde su YAML (regla 2.4).

Fija OMP_NUM_THREADS=1 ANTES de importar numpy (regla 2.2). Primero se descarga (`--download`,
modifica data/MANIFEST.json, que se versiona) y, con el árbol limpio, se ejecuta.

Uso (CFG = configs/experiments/f5_3_precipitation.yaml):
    uv run python scripts/run_precipitation.py CFG --download
    uv run python scripts/run_precipitation.py CFG
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # antes de cualquier import numérico

import argparse
import json

from perovskite_pu.pourbaix.precipitation_run import (
    download_precipitation,
    run_precipitation_experiment,
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Precipitación con fosfato y carbonato (F5.3).")
    parser.add_argument("config", help="YAML en configs/experiments/")
    parser.add_argument(
        "--download", action="store_true", help="solo descarga de MP y actualiza el MANIFEST"
    )
    parser.add_argument(
        "--allow-dirty", action="store_true", help="permite el árbol sucio (guarda el diff)"
    )
    args = parser.parse_args(argv)
    if args.download:
        print(json.dumps(download_precipitation(args.config), indent=2))
        return
    run_dir = run_precipitation_experiment(args.config, allow_dirty=args.allow_dirty)
    print(f"Resultados en {run_dir}")


if __name__ == "__main__":  # requisito en Windows (regla 2.2)
    main()
