"""Figura: validación externa en el conjunto reservado por elemento B (F4.1, descriptiva).

Entradas (una sola corrida, ejecutada una vez; preregistro §5.1):
- `curve.csv`: TPR media (y DE entre 10 semillas) a P(ŷ = 1) fija para cada modelo.
- `tpr_by_element.csv`: TPR por elemento B en el punto de operación preregistrado.

Panel (a): TPR frente a P(ŷ = 1) del PU `pre_dft`, τ y el modelo de E_hull, con el azar como
referencia (diagonal gris). Panel (b): TPR por elemento B del PU `pre_dft` y de τ; el número de
positivas de cada elemento va en la etiqueta, porque con 1–2 P la TPR solo puede ser 0 o 1.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import FIG_DIR, INK, ROOT, SERIES, plt, save, setup_style, write_provenance

NAME = "fig_holdout"
RUN = ROOT / "results" / "f4_1_holdout" / "20261210T015829Z_b03a7f374cdf"
SRC_CURVE = RUN / "curve.csv"
SRC_ELEMENT = RUN / "tpr_by_element.csv"
# Tres series como máximo, en el orden fijo de la paleta; el azar va en gris.
MODELS = [("pu_pre_dft", "pu"), ("tau_bartel", "tau"), ("ehull_model", "ehull")]
TEXT = {
    "en": {"x": "P(ŷ = 1)", "y": "TPR on held-out positives", "a": "(a) TPR at fixed P(ŷ = 1)",
           "b": "(b) TPR by B element (operating point)", "pu": "PU pre-DFT",
           "tau": "τ (Bartel et al.)", "ehull": "E_hull model", "random": "random",
           "na": "n/a"},
    "es": {"x": "P(ŷ = 1)", "y": "TPR en las positivas reservadas",
           "a": "(a) TPR a P(ŷ = 1) fija", "b": "(b) TPR por elemento B (punto de operación)",
           "pu": "PU pre-DFT", "tau": "τ (Bartel et al.)", "ehull": "modelo de E_hull",
           "random": "azar", "na": "n. a."},
}  # fmt: skip


def draw(curve: pd.DataFrame, element: pd.DataFrame, lang: str) -> plt.Figure:
    """Dos paneles: curva TPR–P(ŷ = 1) y TPR por elemento B."""
    t = TEXT[lang]
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.0, 2.7),
                                     gridspec_kw={"width_ratios": [1.0, 1.25]})  # fmt: skip

    # (a) Curvas: banda de ±1 DE entre semillas (solo el PU varía con la semilla).
    rnd = curve[curve["baseline"] == "trivial_random"].sort_values("ppr")
    ax_a.plot(rnd["ppr"], rnd["tpr_mean"], color=INK["muted"], lw=1.0, ls="--",
              label=t["random"], zorder=2)  # fmt: skip
    for k, (model, key) in enumerate(MODELS):
        d = curve[curve["baseline"] == model].sort_values("ppr")
        ax_a.fill_between(d["ppr"], d["tpr_mean"] - d["tpr_sd"], d["tpr_mean"] + d["tpr_sd"],
                          color=SERIES[k], alpha=0.18, lw=0)  # fmt: skip
        ax_a.plot(d["ppr"], d["tpr_mean"], "o-", color=SERIES[k], ms=3.2, lw=1.2,
                  mec="#ffffff", mew=0.6, label=t[key], zorder=3)  # fmt: skip
    ax_a.set_xlabel(t["x"])
    ax_a.set_ylabel(t["y"])
    ax_a.set_xlim(0, 0.52)
    ax_a.set_ylim(0, 1.02)
    ax_a.set_title(t["a"], loc="left")
    ax_a.legend(loc="lower right", handletextpad=0.3)

    # (b) Por elemento: ordenado por número de positivas (de más a menos).
    pu = element[element["baseline"] == "pu_pre_dft"].sort_values(
        ["n_positive", "B"], ascending=[False, True]
    )
    order = pu["B"].tolist()
    x = np.arange(len(order))
    for k, (model, key) in enumerate(MODELS[:2]):
        d = element[element["baseline"] == model].set_index("B").reindex(order)
        ax_b.plot(x + (k - 0.5) * 0.24, d["tpr"], "o", color=SERIES[k], ms=4.5,
                  mec="#ffffff", mew=0.7, label=t[key], zorder=3)  # fmt: skip
        # τ no se define sin balance de carga de Bartel (las P con B = Bi): se marca.
        for xi in x[d["tpr"].isna().to_numpy()]:
            ax_b.text(xi + (k - 0.5) * 0.24, 0.04, t["na"], color=INK["muted"], fontsize=6.5,
                      ha="center", rotation=90)  # fmt: skip
    labels = [f"{b}\n({n})" for b, n in zip(pu["B"], pu["n_positive"], strict=True)]
    ax_b.set_xticks(x, labels)
    ax_b.set_xlim(-0.6, len(order) - 0.4)
    ax_b.set_ylim(-0.05, 1.08)
    ax_b.grid(axis="x", visible=False)
    ax_b.set_title(t["b"], loc="left")
    ax_b.legend(loc="center right", handletextpad=0.3)
    fig.tight_layout(w_pad=1.5)
    return fig


def main() -> None:
    setup_style()
    curve = pd.read_csv(SRC_CURVE)
    element = pd.read_csv(SRC_ELEMENT)
    for lang in TEXT:
        save(draw(curve, element, lang), NAME, lang)
    write_provenance(FIG_DIR / f"{NAME}.json", [SRC_CURVE, SRC_ELEMENT],
                     "F4.1, una sola corrida; curva: media ± DE de 10 semillas; por elemento: "
                     "punto de operación preregistrado (n de P entre paréntesis).")  # fmt: skip


if __name__ == "__main__":
    main()
