"""Figura: H3, modelo de grafos frente al PU composicional y control de procedencia (F4.2).

Entradas (`results/f4_2_stats/`, de `scripts/report_h3.py`): `h3_descriptive.csv`, `h3.csv`,
`h3_symmetry.csv` y `h3_s3.csv`.

- (a) Ventaja sobre el PU `pre_dft` a su P(ŷ = 1) en cada fold (TPR del modelo − TPR del PU, en
  las mismas composiciones), por esquema: grafo con la estructura de MP (criterio A), línea base
  de solo simetría y grafo con prototipos cúbicos (S3). Medias de 10 semillas.
- (b) D_g = ventaja en `random` − ventaja en el esquema g, con su IC 95 % (bootstrap jerárquico,
  B = 10 000). D > 0: la ventaja se reduce al extrapolar. Criterio A: marcador lleno si cumple el
  criterio de H3 (Holm); simetría y S3 son descriptivos (marcador vacío).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (
    CONFIRMATORY,
    FIG_DIR,
    INK,
    ROOT,
    SCHEME_LABEL,
    SERIES,
    plt,
    save,
    setup_style,
    write_provenance,
)

NAME = "fig_h3_graph"
SRC = ROOT / "results" / "f4_2_stats"
INPUTS = {k: SRC / f"{k}.csv" for k in ("h3_descriptive", "h3", "h3_symmetry", "h3_s3")}
ORDER = ["random", *CONFIRMATORY]
MODELS = [("graph_A", "h3"), ("symmetry", "h3_symmetry"), ("graph_S3", "h3_s3")]
TEXT = {
    "en": {"a": "a  Advantage over the PU model at its P(ŷ = 1)",
           "b": "b  Reduction of the advantage, D (95 % CI)",
           "ya": "ΔTPR (model − PU)", "yb": "D (random − scheme)",
           "graph_A": "graph, MP structures (A)", "symmetry": "symmetry only",
           "graph_S3": "graph, cubic prototypes (S3)"},
    "es": {"a": "a  Ventaja sobre el PU a su P(ŷ = 1)",
           "b": "b  Reducción de la ventaja, D (IC 95 %)",
           "ya": "ΔTPR (modelo − PU)", "yb": "D (aleatorio − esquema)",
           "graph_A": "grafo, estructuras de MP (A)", "symmetry": "solo simetría",
           "graph_S3": "grafo, prototipos cúbicos (S3)"},
}  # fmt: skip


def draw(tabs: dict[str, pd.DataFrame], lang: str) -> plt.Figure:
    """Dos paneles: ventajas por esquema y D_g con su IC."""
    t = TEXT[lang]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.0))
    desc = tabs["h3_descriptive"]
    x = np.arange(len(ORDER))
    i0, i1 = ORDER.index(CONFIRMATORY[0]), ORDER.index(CONFIRMATORY[-1])
    ax1.axvspan(i0 - 0.45, i1 + 0.45, color="#f3f2ef", zorder=0.1, lw=0)
    ax1.axhline(0, color=INK["secondary"], lw=0.7, zorder=1)
    for k, (model, _) in enumerate(MODELS):
        d = desc[desc["model"] == model].set_index("scheme").reindex(ORDER)
        ax1.plot(x + (k - 1) * 0.18, d["advantage"], "o", ms=5, color=SERIES[k], mec="#ffffff",
                 mew=0.8, zorder=3, label=t[model])  # fmt: skip
    ax1.set_xticks(x, [SCHEME_LABEL[lang][s] for s in ORDER])
    ax1.set_ylabel(t["ya"])
    ax1.set_title(t["a"], loc="left")
    ax1.grid(axis="x", visible=False)
    ax1.legend(loc="lower left", handletextpad=0.3)

    xb = np.arange(len(CONFIRMATORY))
    ax2.axhline(0, color=INK["secondary"], lw=0.7, zorder=1)
    for k, (_model, key) in enumerate(MODELS):
        r = tabs[key].set_index("scheme").reindex(CONFIRMATORY)
        est = r["estimate"].astype(float).to_numpy()
        lo, hi = r["ci_low"].astype(float).to_numpy(), r["ci_high"].astype(float).to_numpy()
        filled = r["criterion"].astype(bool).to_numpy() if key == "h3" else np.zeros(len(r), bool)
        for i in range(len(xb)):
            ax2.errorbar(xb[i] + (k - 1) * 0.2, est[i], yerr=[[est[i] - lo[i]], [hi[i] - est[i]]],
                         fmt="o", ms=5, color=SERIES[k], lw=1.2, capsize=0, mec=SERIES[k],
                         mfc=SERIES[k] if filled[i] else "#ffffff", mew=1.2, zorder=3)  # fmt: skip
    ax2.set_xticks(xb, [SCHEME_LABEL[lang][s] for s in CONFIRMATORY])
    ax2.set_ylabel(t["yb"])
    ax2.set_title(t["b"], loc="left")
    ax2.grid(axis="x", visible=False)
    fig.tight_layout(w_pad=1.5)
    return fig


def main() -> None:
    setup_style()
    tabs = {k: pd.read_csv(p) for k, p in INPUTS.items()}
    for lang in TEXT:
        save(draw(tabs, lang), NAME, lang)
    note = ("Ventajas y D a la P(ŷ=1) del PU; medias de 10 semillas; IC por bootstrap jerárquico "
            "(B = 10 000).")  # fmt: skip
    write_provenance(FIG_DIR / f"{NAME}.json", list(INPUTS.values()), note)


if __name__ == "__main__":
    main()
