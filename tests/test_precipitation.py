"""Tests de F5.3, parte opcional (`perovskite_pu.pourbaix.precipitation`), sin datos."""

from __future__ import annotations

import pytest

from perovskite_pu.pourbaix.precipitation import (
    a_state,
    carbonate_fraction,
    is_ax_solid,
    ksp_driving_force,
    species_list,
)


def test_species_list_splits_combinations():
    """Las entradas combinadas de pymatgen vienen unidas por " + "."""
    assert species_list("HCO3[-1] + SrCO3(s)") == ["HCO3[-1]", "SrCO3(s)"]
    assert species_list("LaPO4(s)") == ["LaPO4(s)"]


@pytest.mark.parametrize(("name", "expected"), [
    ("SrCO3(s) + HCO3[-1]", "AX_solid"), ("LaPO4(s) + HPO4[-2]", "AX_solid"),
    ("HPO4[-2] + Sr[+2]", "dissolved"), ("SrO(s) + HCO3[-1]", "solid"),
    ("Sr[+2] + SrCO3(s)", "AX_solid"),
])  # fmt: skip
def test_a_state(name, expected):
    """Sólido A–X, otro sólido o disuelto; si A está en varias especies, manda el sólido A–X."""
    a = "La" if "La" in name else "Sr"
    x = "P" if "P" in name else "C"
    assert a_state(name, a, x) == expected


def test_a_state_requires_a():
    """Si A no aparece en la entrada estable, es un error (diagrama mal construido)."""
    with pytest.raises(ValueError, match="no aparece"):
        a_state("HCO3[-1]", "Sr", "C")


def test_is_ax_solid():
    """Solo sólidos con A y X a la vez."""
    assert is_ax_solid("SrCO3(s)", "Sr", "C")
    assert not is_ax_solid("SrO(s)", "Sr", "C")
    assert not is_ax_solid("CO2(s)", "Sr", "C")
    assert not is_ax_solid("HCO3[-1]", "Sr", "C")


def test_carbonate_fraction_limits():
    """α₂ = 1/2 a pH = pKa₂ si pKa₁ ≪ pKa₂; tiende a 1 a pH alto y a 0 a pH bajo."""
    assert carbonate_fraction(10.33, 6.35, 10.33) == pytest.approx(0.5, abs=1e-3)
    assert carbonate_fraction(14.0, 6.35, 10.33) > 0.99
    assert carbonate_fraction(4.0, 6.35, 10.33) < 1e-8


def test_ksp_driving_force_sign():
    """Subsaturado → positiva (queda disuelto); sobresaturado → negativa (precipita)."""
    pka = (6.35, 10.33)
    # SrCO3 (Ksp 5,6e-10) con 1 µM de Sr y 25 mM de carbonato a pH 7,4: subsaturado.
    assert ksp_driving_force(5.6e-10, 1e-6, 2.5e-2, 7.4, pka) > 0
    # Con 10 mM de Sr: sobresaturado.
    assert ksp_driving_force(5.6e-10, 1e-2, 2.5e-2, 7.4, pka) < 0
    # Una década de concentración cambia la fuerza impulsora en kT ln 10 ≈ 0,059 eV.
    d = ksp_driving_force(5.6e-10, 1e-6, 2.5e-2, 7.4, pka) - ksp_driving_force(
        5.6e-10, 1e-5, 2.5e-2, 7.4, pka
    )
    assert d == pytest.approx(0.05916, abs=1e-4)
