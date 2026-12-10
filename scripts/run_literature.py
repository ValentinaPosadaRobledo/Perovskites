"""Punto de entrada de F5.4: búsqueda bibliográfica, cribado y contraste desde su YAML (regla 2.4).

Primero se ingieren las salidas de Consensus (`--ingest Q01=ruta ...`, modifica
data/MANIFEST.json, que se versiona) y, con el árbol limpio, se ejecuta.

Uso (CFG = configs/experiments/f5_4_literature.yaml):
    uv run python scripts/run_literature.py CFG --ingest Q01=/ruta/Q01.json Q02=...
    uv run python scripts/run_literature.py CFG
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # antes de cualquier import numérico

import argparse
import json
from pathlib import Path

from perovskite_pu.evaluation.literature_run import ingest_search, run_literature_experiment


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Contraste con la bibliografía biomédica (F5.4).")
    parser.add_argument("config", help="YAML en configs/experiments/")
    parser.add_argument("--ingest", nargs="+", metavar="Q=RUTA",
                        help="copia las salidas de Consensus y actualiza el MANIFEST")  # fmt: skip
    parser.add_argument(
        "--allow-dirty", action="store_true", help="permite el árbol sucio (guarda el diff)"
    )
    args = parser.parse_args(argv)
    if args.ingest:
        sources = {k: Path(v) for k, v in (item.split("=", 1) for item in args.ingest)}
        print(json.dumps(ingest_search(args.config, sources), indent=2))
        return
    run_dir = run_literature_experiment(args.config, allow_dirty=args.allow_dirty)
    print(f"Resultados en {run_dir}")


if __name__ == "__main__":  # requisito en Windows (regla 2.2)
    main()
