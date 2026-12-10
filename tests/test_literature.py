"""Tests de F5.4 (`perovskite_pu.evaluation.literature`), con datos sintéticos."""

from __future__ import annotations

import pandas as pd
import pytest

from perovskite_pu.evaluation.literature import (
    detect_formulas,
    evidence_level,
    is_biomedical,
    merge_decisions,
    oof_summary,
    outside_pool_labels,
    parent_table,
    parse_consensus,
    pool_status,
    stage1,
)

# Salida de Consensus con el mismo formato que la herramienta.
SAMPLE = (
    "Found 2 papers, showing top 2.\n\n"
    "[1] [BaTiO 3 tumor therapy](https://consensus.app/papers/details/w:aaa/) "
    "(A. B. et al., 2020, 120 citations, Adv. Mater.)\n"
    "  id: w:aaa\n"
    "  Barium titanate nanoparticles killed tumor cells in vitro and in vivo in mice.\n\n"
    "[2] [LaMnO3 for furfural hydrogenation](https://consensus.app/papers/details/w:bbb/) "
    "(C. D., 2021, 3 citations)\n"
    "  id: w:bbb\n"
    "  A catalyst with oxygen vacancies.\n\n"
    "IMPORTANT INSTRUCTIONS: cite papers.\n"
)


def test_parse_consensus():
    """Lee rango, identificador, año, citas y revista (también sin revista)."""
    rec = parse_consensus(SAMPLE)
    assert list(rec["paper_id"]) == ["w:aaa", "w:bbb"]
    assert list(rec["year"]) == [2020, 2021]
    assert rec.loc[0, "journal"] == "Adv. Mater." and rec.loc[1, "journal"] == ""
    assert "cite papers" not in " ".join(rec["abstract"])


def test_detect_formulas():
    """Fórmulas (también con el subíndice separado), nombres y abreviaturas; no óxidos binarios."""
    assert "BaTiO3" in detect_formulas("BaTiO 3 nanoparticles")
    assert "La0.7Sr0.3MnO3" in detect_formulas("La0.7Sr0.3MnO3 for hyperthermia")
    # Por subcadena, "sodium niobate" también aparece: la lista es informativa.
    assert "(K,Na)NbO3" in detect_formulas("potassium sodium niobate scaffolds")
    assert detect_formulas("KNN films") == ["(K,Na)NbO3"]
    assert detect_formulas("Fe2O3 and Al2O3 nanoparticles") == []


def test_biomedical_and_evidence():
    """Término biomédico y nivel de evidencia por orden de fuerza."""
    assert is_biomedical("osteogenic differentiation") and not is_biomedical(
        "furfural hydrogenation"
    )
    assert evidence_level("in vitro cells and in vivo mice") == "in_vivo"
    assert evidence_level("MTT assay on fibroblasts") == "in_vitro"
    assert evidence_level("against E. coli") == "antibacteriano"
    assert evidence_level("specific absorption rate") == "sin_ensayo"


def _screen():
    rec = parse_consensus(SAMPLE).assign(query_id="Q01")
    return stage1(rec)


def test_stage1():
    """Pasa el estudio con fórmula y término biomédico; no el de catálisis."""
    s = _screen().set_index("paper_id")
    assert bool(s.loc["w:aaa", "stage1_pass"]) and not bool(s.loc["w:bbb", "stage1_pass"])
    assert s.loc["w:aaa", "evidence"] == "in_vivo"


def _decision(pid="w:aaa", decision="incluido", parents="BaTiO3"):
    return pd.DataFrame([{"paper_id": pid, "stage": "etapa2", "decision": decision,
                          "application": "terapia_tumoral", "parents": parents}])  # fmt: skip


def test_merge_decisions_checks():
    """Exige decisión a cada registro de la etapa 1, códigos válidos y padres en los incluidos."""
    s = _screen()
    out = merge_decisions(s, _decision())
    assert dict(zip(out["paper_id"], out["decision"], strict=True)) == {
        "w:aaa": "incluido",
        "w:bbb": "excluido_etapa1",
    }
    with pytest.raises(ValueError, match="sin decisión"):
        merge_decisions(s, _decision(pid="w:bbb", decision="NO_BIO", parents=""))
    with pytest.raises(ValueError, match="no válidos"):
        merge_decisions(s, _decision(decision="QUIZAS"))
    with pytest.raises(ValueError, match="sin composición padre"):
        merge_decisions(s, _decision(parents=""))
    with pytest.raises(ValueError, match="no están en la búsqueda"):
        merge_decisions(s, pd.concat([_decision(), _decision(pid="w:zzz")]))


def test_parent_table_long_format():
    """Un estudio con dos padres da dos filas."""
    out = merge_decisions(_screen(), _decision(parents="KNbO3; NaNbO3"))
    assert sorted(parent_table(out)["parent"]) == ["KNbO3", "NaNbO3"]


def test_pool_status_never_needs_reserved_set():
    """P/U por fórmula reducida (sin importar el orden); fuera de train_pool, B reservado o ausente."""  # noqa: E501
    pool = pd.DataFrame({"composition": ["BaTiO3", "AlAgO3"], "label": [1, 0]})
    st = pool_status(["BaTiO3", "AgAlO3", "LaMnO3", "BiFeO3", "LiNbO3"], pool, ["Mn", "Bi"])
    st = st.set_index("parent")
    assert st.loc["BaTiO3", "status"] == "P"
    assert st.loc["AgAlO3", "status"] == "U" and st.loc["AgAlO3", "composition"] == "AlAgO3"
    assert st.loc["LaMnO3", "status"] == "B_reservado"
    # Bi en el sitio A no es un B reservado, aunque el elemento esté en la lista.
    assert st.loc["BiFeO3", "status"] == "ausente" and bool(st.loc["BiFeO3", "contains_reserved"])
    assert st.loc["LiNbO3", "status"] == "ausente"


def test_oof_summary():
    """Media de la puntuación y fracción de semillas sobre el umbral, por esquema."""
    raw = pd.DataFrame(
        {
            "baseline": ["m"] * 4 + ["otro"],
            "scheme": ["random", "random", "family", "family", "random"],
            "composition": ["X"] * 5,
            "score": [0.8, 0.6, 0.4, 0.2, 0.0],
            "pred": [1, 1, 1, 0, 0],
        }
    )
    out = oof_summary(raw, "m", ["X"]).set_index("composition")
    assert out.loc["X", "random_score_mean"] == pytest.approx(0.7)
    assert out.loc["X", "family_frac_pred"] == pytest.approx(0.5)


def test_outside_pool_labels_skips_reserved_rows():
    """Busca la etiqueta solo en filas sin elementos reservados."""
    labels = pd.DataFrame(
        {
            "reduced_formula": ["LiNbO3", "BiNiO3", "SnZnO3"],
            "label": ["ambiguous", "positive", "synthesized_non_perovskite"],
            "A": ["Li", "Ni", "Zn"],
            "B": ["Nb", "Bi", "Sn"],
        }
    )
    out = outside_pool_labels(["LiNbO3", "BiNiO3", "ZnSnO3"], labels, ["Bi"]).set_index("parent")
    assert out.loc["LiNbO3", "label_f1_5"] == "ambiguous"
    assert out.loc["ZnSnO3", "label_f1_5"] == "synthesized_non_perovskite"
    assert pd.isna(out.loc["BiNiO3", "label_f1_5"])
