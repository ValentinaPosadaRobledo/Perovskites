"""F5.3 (parte opcional): precipitación del catión A lixiviado con fosfato y carbonato.

Pregunta: si el catión A pasa a disolución (F5.3, lixiviación), ¿lo retira del medio el
fosfato (~1 mM en plasma) o el carbonato/bicarbonato (~25 mM) como un sólido A–P–O o A–C–O?

Método ("hull extendido", decisión registrada en la bitácora el 2026-12-08). Diagrama de
Pourbaix de dos metales {A, X} con X = P o C, con las entradas de Materials Project
(GGA/GGA+U con MaterialsProject2020Compatibility y MaterialsProjectAqueousCompatibility, como
en F5.1):

- X en exceso: la proporción X:A del diagrama es `excess_ratio`. Con exceso, el resultado no
  depende de la proporción, porque X sobra en forma de ion. Se comprueba en el informe.
- Actividades: A a la concentración de F5.1 (1e-6 y 1e-8 M) y X a la del plasma.
- En cada potencial de la ventana de F5.1 y en cada pH se compara la energía del estado más
  estable con la del más estable SIN los sólidos que contienen A y X a la vez. La diferencia,
  por átomo de A, es la **fuerza impulsora de precipitación** (eV; negativa = el sólido A–X es
  más estable que dejar A disuelto u oxidado).

Limitaciones:

- Es termodinámica de equilibrio: no hay cinética, nucleación ni complejación con proteínas.
- Los errores de DFT en fosfatos y carbonatos son de decenas de meV/átomo, el mismo orden que
  el margen de solubilidad. Por eso el informe contrasta el método con los productos de
  solubilidad experimentales de CaCO₃, SrCO₃ y BaCO₃ (`ksp_driving_force`).

Descriptivo y exploratorio (solo tesis).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

KT_LN10_EV = 0.05916  # (kT ln 10)/e a 298,15 K, en eV


def species_list(name: str) -> list[str]:
    """Especies de una entrada de Pourbaix (las combinaciones vienen unidas por " + ")."""
    return [s.strip() for s in name.split(" + ") if s.strip()]


def species_elements(species: str) -> tuple[bool, frozenset[str]]:
    """(¿es sólida?, elementos sin H ni O) de una especie con nombre de pymatgen."""
    from perovskite_pu.pourbaix.leaching import species_metals

    # `species_metals` quita H y O; P y C se tratan aquí como cualquier otro elemento.
    return species_metals(species)


def a_state(name: str, a_el: str, x_el: str) -> str:
    """Estado del catión A en una entrada estable.

    "AX_solid" si A está en un sólido que también contiene X, "solid" si está en otro sólido
    (óxido, hidróxido o metal) y "dissolved" si está en una especie disuelta. Si A aparece en
    varias especies, manda el orden anterior.

    Raises:
        ValueError: si A no aparece en ninguna especie de la entrada.
    """
    states = set()
    for sp in species_list(name):
        solid, els = species_elements(sp)
        if a_el not in els:
            continue
        states.add("AX_solid" if solid and x_el in els else "solid" if solid else "dissolved")
    for s in ("AX_solid", "solid", "dissolved"):
        if s in states:
            return s
    raise ValueError(f"{a_el} no aparece en la entrada estable {name!r}.")


def is_ax_solid(entry_name: str, a_el: str, x_el: str) -> bool:
    """True si la entrada es un sólido que contiene A y X a la vez."""
    if not entry_name.endswith("(s)"):
        return False
    _, els = species_elements(entry_name)
    return a_el in els and x_el in els


def carbonate_fraction(pH: float, pka1: float, pka2: float) -> float:
    """Fracción α₂ del carbonato total que está como CO₃²⁻ a un pH dado."""
    h = 10.0**-pH
    k1, k2 = 10.0**-pka1, 10.0**-pka2
    return 1.0 / (1.0 + h / k2 + h * h / (k1 * k2))


def ksp_driving_force(
    ksp: float, cation_M: float, carbonate_total_M: float, pH: float, pka: Sequence[float]
) -> float:
    """Fuerza impulsora experimental de precipitación de un carbonato MCO₃ (eV por M).

    ΔG = kT ln(Ksp / PAI), con PAI = [M²⁺]·[CO₃²⁻] y [CO₃²⁻] = C_T·α₂(pH); coeficientes de
    actividad iguales a 1. Mismo signo que la de DFT: negativa = sobresaturado (precipita);
    positiva = subsaturado (el catión queda disuelto).
    """
    iap = cation_M * carbonate_total_M * carbonate_fraction(pH, pka[0], pka[1])
    return float(KT_LN10_EV * np.log10(ksp / iap))


def build_diagrams(
    entries: Sequence, a_el: str, x_el: str, excess_ratio: float, conc_a: float, conc_x: float
) -> tuple:
    """Diagramas {A, X} con todas las entradas y sin los sólidos A–X (mismas condiciones)."""
    from pymatgen.analysis.pourbaix_diagram import PourbaixDiagram

    comp = {a_el: 1.0 / (1.0 + excess_ratio), x_el: excess_ratio / (1.0 + excess_ratio)}
    conc = {a_el: conc_a, x_el: conc_x}
    full = PourbaixDiagram(entries, comp_dict=comp, conc_dict=conc, filter_solids=True)
    rest = [e for e in entries if not is_ax_solid(e.name, a_el, x_el)]
    ref = PourbaixDiagram(rest, comp_dict=comp, conc_dict=conc, filter_solids=True)
    return full, ref


def precipitation_profile(
    full, ref, a_el: str, x_el: str, excess_ratio: float, pH: float, potentials: np.ndarray
) -> dict[str, object]:
    """Estado de A y fuerza impulsora de precipitación en la ventana de potencial.

    `full` y `ref` vienen de :func:`build_diagrams`. Devuelve la fracción de la ventana en que
    A queda en un sólido A–X o disuelto y el mínimo y el máximo de la fuerza impulsora por
    átomo de A (eV).
    """
    states, dgs, names = [], [], []
    for v in potentials:
        st = full.get_stable_entry(pH, float(v))
        names.append(st.name)
        states.append(a_state(st.name, a_el, x_el))
        # Energías por átomo de metal (A + X); por átomo de A, × (1 + exceso).
        dg = float(full.get_hull_energy(pH, float(v)) - ref.get_hull_energy(pH, float(v)))
        dgs.append(dg * (1.0 + excess_ratio))
    states_arr = np.array(states)
    return {"frac_window_ax_solid": float(np.mean(states_arr == "AX_solid")),
            "frac_window_dissolved": float(np.mean(states_arr == "dissolved")),
            "dg_precip_min": float(np.min(dgs)), "dg_precip_max": float(np.max(dgs)),
            "stable_at_min": names[int(np.argmin(dgs))],
            "states": " | ".join(dict.fromkeys(states)),
            "stable_in_window": " | ".join(dict.fromkeys(names))}  # fmt: skip
