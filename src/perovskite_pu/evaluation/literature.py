"""F5.4: contraste retrospectivo con perovskitas óxido ABO3 de interés biomédico (solo tesis).

Búsqueda sistemática en Consensus (Semantic Scholar, OpenAlex y PubMed) con consultas fijas
(`configs/experiments/f5_4_literature.yaml`) y cribado en dos etapas:

1. **Automática** (`stage1`): pasa un registro si el título o el resumen nombran al menos una
   fórmula o un nombre de óxido ABO3 (`detect_formulas`) y al menos un término biomédico
   (`is_biomedical`).
2. **Manual** (archivo de decisiones versionado): título y resumen de cada registro que pasa la
   etapa 1, más una revisión de los falsos negativos de la etapa 1. Cada estudio incluido se
   asigna a una o varias composiciones ABO3 "padre" (las dopadas o en solución sólida se agrupan
   con los extremos que forman al menos el 30 % de un sitio, como la regla 2.1.2).

El nivel de evidencia (`evidence_level`) se detecta por palabras clave en el resumen: es una
aproximación reproducible, no una lectura del texto completo.

El contraste (`contrast_table`) cruza cada composición padre con `train_pool` y con los
resultados de F3.3 (puntuación fuera de fold de las P), F4.4 (rango de las U), F5.1 (ΔG_pbx),
F5.2 (toxicidad y frente de Pareto) y F5.3 (lixiviación y recaptura por fosfato). Las
composiciones que no están en `train_pool` y contienen un elemento B reservado no se consultan
en ninguna parte: su B está en la lista del preregistro (§5) y se evalúan, si acaso, en F4.1.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

import pandas as pd

# Abreviaturas habituales en la bibliografía → fórmula (se detectan como palabra completa).
ABBREVIATIONS = {
    "BTO": "BaTiO3", "BFO": "BiFeO3", "LSMO": "La1-xSrxMnO3", "KNN": "(K,Na)NbO3",
    "STO": "SrTiO3", "BST": "(Ba,Sr)TiO3", "BSTO": "(Ba,Sr)TiO3", "PZT": "Pb(Zr,Ti)O3",
    "LFO": "LaFeO3", "NBT": "(Na,Bi)TiO3", "BZT": "Ba(Zr,Ti)O3", "BCZT": "(Ba,Ca)(Zr,Ti)O3",
    "LCMO": "La1-xCaxMnO3", "LMO": "LaMnO3",
}  # fmt: skip

# Nombres químicos frecuentes → fórmula (en minúsculas; búsqueda por subcadena).
NAMES = {
    "barium titanate": "BaTiO3", "strontium titanate": "SrTiO3", "calcium titanate": "CaTiO3",
    "bismuth ferrite": "BiFeO3", "lanthanum ferrite": "LaFeO3", "lanthanum orthoferrite": "LaFeO3",
    "potassium sodium niobate": "(K,Na)NbO3", "sodium potassium niobate": "(K,Na)NbO3",
    "sodium niobate": "NaNbO3", "potassium niobate": "KNbO3", "lithium niobate": "LiNbO3",
    "potassium tantalate": "KTaO3", "sodium tantalate": "NaTaO3", "lithium tantalate": "LiTaO3",
    "lanthanum strontium manganite": "La1-xSrxMnO3",
    "lanthanum-strontium manganite": "La1-xSrxMnO3",
    "strontium doped lanthanum manganite": "La1-xSrxMnO3", "lanthanum manganite": "LaMnO3",
    "calcium zirconate": "CaZrO3", "barium zirconate": "BaZrO3", "strontium zirconate": "SrZrO3",
    "zinc stannate": "ZnSnO3", "calcium stannate": "CaSnO3", "barium stannate": "BaSnO3",
    "yttrium aluminate": "YAlO3", "lutetium aluminate": "LuAlO3", "lanthanum aluminate": "LaAlO3",
    "gadolinium orthoferrite": "GdFeO3", "gadolinium ferrite": "GdFeO3",
    "lanthanum cobaltite": "LaCoO3", "barium strontium titanate": "(Ba,Sr)TiO3",
    "magnesium titanate": "MgTiO3", "zinc titanate": "ZnTiO3",
}  # fmt: skip

# Fórmula con dos a seis bloques catiónicos y O3 al final (admite x, δ y paréntesis).
_FORMULA = re.compile(
    r"(?<![A-Za-z])((?:\(?[A-Z][a-z]?[0-9.]*[xyz]?[,]?\)?[0-9.]*(?:[-–−][0-9.]*[xyz])?){2,6}"
    r"O3(?:[-–−±]?\s?[δdxy])?)(?![a-z])"
)
# Fórmula con el subíndice separado por un espacio ("BaTiO 3"), frecuente al exportar resúmenes.
_FORMULA_SPACED = re.compile(r"(?<![A-Za-z])((?:[A-Z][a-z]?[0-9.]*){2,4}O) ?3(?![0-9])")

_BIOMEDICAL = re.compile(
    r"biomed|cell|cyto|bone|osteo|tissue|implant|tumou?r|cancer|antibacter|bacteri|microb|"
    r"hyperthermia|in vivo|mice|\brats?\b|biocompat|\bMRI\b|bioimag|drug|therap|wound|dental|"
    r"hemoly|haemoly|blood|neur|biosaf|toxic",
    re.IGNORECASE,
)

# Niveles de evidencia, del más fuerte al más débil (se toma el primero que aparece).
EVIDENCE_PATTERNS = [
    ("in_vivo", r"in vivo|mice|\brats?\b|rabbit|animal|rodent"),
    ("in_vitro", r"\bcells?\b|cytotox|viabilit|\bmtt\b|osteoblast|fibroblast|stem cell|hemoly|"
                 r"haemoly|in vitro"),
    ("antibacteriano", r"antibacter|bacteri|e\. coli|aureus|antimicrob"),
]  # fmt: skip

DECISIONS = {"incluido", "REV", "NO_BIO", "NO_ABO3", "SIN_COMPOSICION", "COMPLEJA"}
_HEADER = re.compile(
    r"^\[(\d+)\] \[(.*?)\]\((https://consensus\.app/papers/details/[^)]*)\) \((.*)\)\s*$"
)
_META = re.compile(r"^(.*), (\d{4}), (\d+) citations?(?:, (.*))?$")


def _elements() -> set[str]:
    """Símbolos de los elementos químicos (de pymatgen)."""
    from pymatgen.core import Element

    return {e.symbol for e in Element}


def parse_consensus(text: str) -> pd.DataFrame:
    """Registros de una salida de texto de Consensus: rango, título, enlace, autores, año, etc.

    El bloque de instrucciones que Consensus añade al final se descarta.
    """
    body = text.split("IMPORTANT INSTRUCTIONS")[0]
    rows = []
    for block in re.split(r"\n(?=\[\d+\] \[)", body):
        lines = block.strip("\n").split("\n")
        head = _HEADER.match(lines[0])
        if not head:
            continue
        meta = _META.match(head.group(4))
        pid = lines[1].strip().removeprefix("id: ") if len(lines) > 1 and "id:" in lines[1] else ""
        rows.append({
            "rank": int(head.group(1)), "paper_id": pid, "title": head.group(2),
            "url": head.group(3), "authors": meta.group(1) if meta else head.group(4),
            "year": int(meta.group(2)) if meta else None,
            "citations": int(meta.group(3)) if meta else None,
            "journal": (meta.group(4) or "") if meta else "",
            "abstract": " ".join(x.strip() for x in lines[2:]).strip(),
        })  # fmt: skip
    return pd.DataFrame(rows)


def detect_formulas(text: str) -> list[str]:
    """Fórmulas ABO3 (o nombres y abreviaturas de óxidos ABO3) mencionadas en el texto.

    Una fórmula cuenta si tiene al menos dos elementos distintos además del O.
    """
    elements = _elements()
    found: set[str] = set()
    for pattern in (_FORMULA, _FORMULA_SPACED):
        for match in pattern.findall(text):
            cations = {e for e in re.findall(r"[A-Z][a-z]?", match) if e in elements and e != "O"}
            if len(cations) >= 2:
                found.add(match.strip() if pattern is _FORMULA else match + "3")
    lower = text.lower()
    found |= {f for n, f in NAMES.items() if n in lower}
    found |= {f for a, f in ABBREVIATIONS.items() if re.search(rf"\b{a}s?\b", text)}
    return sorted(found)


def is_biomedical(text: str) -> bool:
    """Verdadero si el texto contiene algún término biomédico de la lista de la etapa 1."""
    return bool(_BIOMEDICAL.search(text))


def evidence_level(text: str) -> str:
    """Nivel de evidencia por palabras clave: in_vivo > in_vitro > antibacteriano > sin_ensayo."""
    low = text.lower()
    for level, pattern in EVIDENCE_PATTERNS:
        if re.search(pattern, low):
            return level
    return "sin_ensayo"


def stage1(records: pd.DataFrame) -> pd.DataFrame:
    """Etapa 1 del cribado sobre registros únicos (`paper_id`): fórmulas, término biomédico y pase.

    Agrega las búsquedas en las que aparece cada registro (`query_ids`) y conserva el primer rango.
    """
    rec = records.sort_values(["query_id", "rank"])
    qids = rec.groupby("paper_id")["query_id"].agg(lambda s: ";".join(sorted(set(s))))
    uniq = rec.drop_duplicates("paper_id").set_index("paper_id")
    uniq["query_ids"] = qids
    text = uniq["title"] + " " + uniq["abstract"].fillna("")
    uniq["formulas"] = text.map(lambda t: "; ".join(detect_formulas(t)))
    uniq["biomedical"] = text.map(is_biomedical)
    uniq["evidence"] = text.map(evidence_level)
    uniq["stage1_pass"] = uniq["formulas"].ne("") & uniq["biomedical"]
    return uniq.reset_index()


def merge_decisions(screen: pd.DataFrame, decisions: pd.DataFrame) -> pd.DataFrame:
    """Une la etapa 1 con las decisiones manuales y comprueba su coherencia.

    Raises:
        ValueError: si falta la decisión de algún registro que pasó la etapa 1, si hay decisiones
            de registros desconocidos o repetidas, si un código no es válido o si un incluido no
            tiene composiciones padre.
    """
    if decisions["paper_id"].duplicated().any():
        raise ValueError("Hay decisiones repetidas para un mismo registro.")
    unknown = set(decisions["paper_id"]) - set(screen["paper_id"])
    if unknown:
        raise ValueError(
            f"Decisiones de registros que no están en la búsqueda: {sorted(unknown)[:3]}"
        )
    missing = set(screen.loc[screen["stage1_pass"], "paper_id"]) - set(decisions["paper_id"])
    if missing:
        raise ValueError(f"{len(missing)} registros de la etapa 1 sin decisión manual.")
    bad = set(decisions["decision"]) - DECISIONS
    if bad:
        raise ValueError(f"Códigos de decisión no válidos: {sorted(bad)}")
    inc = decisions[decisions["decision"] == "incluido"]
    if inc["parents"].fillna("").str.strip().eq("").any():
        raise ValueError("Hay estudios incluidos sin composición padre.")
    # Las columnas que la tabla manual repite para leerla (p. ej. el título): mandan las de la
    # etapa 1.
    extra = [c for c in decisions.columns if c in screen.columns and c != "paper_id"]
    out = screen.merge(decisions.drop(columns=extra), on="paper_id", how="left")
    out["decision"] = out["decision"].fillna("excluido_etapa1")
    return out


def split_parents(parents: str) -> list[str]:
    """Lista de composiciones padre de una celda ("LaMnO3; SrMnO3")."""
    return [p.strip() for p in str(parents).split(";") if p.strip()]


def parent_table(screened: pd.DataFrame) -> pd.DataFrame:
    """Una fila por estudio incluido y composición padre (formato largo)."""
    inc = screened[screened["decision"] == "incluido"]
    rows = [{"paper_id": r.paper_id, "year": r.year, "application": r.application,
             "evidence": r.evidence, "parent": p}
            for r in inc.itertuples(index=False) for p in split_parents(r.parents)]  # fmt: skip
    return pd.DataFrame(rows)


def reduced_formula(formula: str) -> str:
    """Fórmula reducida de pymatgen, para comparar composiciones escritas en distinto orden."""
    from pymatgen.core import Composition

    return Composition(formula).reduced_formula


def literature_site_b(parent: str) -> str:
    """Elemento B de una composición padre escrita como A-B-O3 (convención de la tabla manual)."""
    match = re.fullmatch(r"([A-Z][a-z]?)([A-Z][a-z]?)O3", parent)
    if not match:
        raise ValueError(f"Composición padre no reconocida: {parent}")
    return match.group(2)


def pool_status(
    parents: Iterable[str], pool: pd.DataFrame, reserved_b: Iterable[str]
) -> pd.DataFrame:
    """Estado de cada composición padre frente a `train_pool`, sin consultar el conjunto reservado.

    Columnas: `parent`, `composition` (la de `train_pool`, si está), `status` (`P`, `U`,
    `B_reservado` o `ausente`) y `contains_reserved` (algún elemento de la lista reservada).
    `B_reservado`: no está en `train_pool` y su B (según la bibliografía) es un B reservado.
    `ausente`: no está en `train_pool` y su B no es reservado.
    """
    reserved = set(reserved_b)
    pairs = zip(pool["composition"], pool["label"], strict=True)
    by_formula = {reduced_formula(c): (c, int(lab)) for c, lab in pairs}
    rows = []
    for parent in sorted(set(parents)):
        hit = by_formula.get(reduced_formula(parent))
        elements = set(re.findall(r"[A-Z][a-z]?", parent)) - {"O"}
        if hit:
            status, comp = ("P" if hit[1] == 1 else "U"), hit[0]
        else:
            status = "B_reservado" if literature_site_b(parent) in reserved else "ausente"
            comp = None
        rows.append({"parent": parent, "composition": comp, "status": status,
                     "contains_reserved": bool(elements & reserved)})  # fmt: skip
    return pd.DataFrame(rows)


def outside_pool_labels(
    parents: Iterable[str], labels: pd.DataFrame, reserved_b: Iterable[str]
) -> pd.DataFrame:
    """Etiqueta de F1.5 de las composiciones padre que no están en `train_pool`.

    Antes de buscar se descartan TODAS las filas de `labels` con un elemento reservado en A o en
    B, así que nunca se consulta una composición del conjunto reservado; las padre con un
    elemento reservado quedan sin etiqueta. Columnas: `parent` y `label_f1_5`.
    """
    reserved = set(reserved_b)
    safe = labels[~labels["A"].isin(reserved) & ~labels["B"].isin(reserved)]
    by_formula = dict(zip(safe["reduced_formula"].map(reduced_formula), safe["label"], strict=True))
    rows = []
    for parent in sorted(set(parents)):
        elements = set(re.findall(r"[A-Z][a-z]?", parent)) - {"O"}
        known = None if elements & reserved else by_formula.get(reduced_formula(parent))
        rows.append({"parent": parent, "label_f1_5": known})
    return pd.DataFrame(rows)


def oof_summary(raw: pd.DataFrame, model: str, compositions: Iterable[str]) -> pd.DataFrame:
    """Puntuación fuera de fold (F3.3) de cada composición por esquema: media y fracción positiva.

    Columnas `<esquema>_score_mean` y `<esquema>_frac_pred` (fracción de semillas en que supera
    el umbral de su fold).
    """
    d = raw[(raw["baseline"] == model) & raw["composition"].isin(set(compositions))]
    g = d.groupby(["composition", "scheme"]).agg(score_mean=("score", "mean"),
                                                 frac_pred=("pred", "mean"))  # fmt: skip
    wide = g.unstack("scheme")
    wide.columns = [f"{s}_{m}" for m, s in wide.columns]
    return wide.reset_index()
