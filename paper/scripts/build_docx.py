"""Construye los documentos Word de la tesis y del artículo en formato APA 7 (F6.4).

Uso: ``uv run python paper/scripts/build_docx.py``. Salidas en ``build/`` (no versionado):
``tesis_apa7.docx`` y ``articulo_apa7.docx``.

Qué hace:
- Une los Markdown (capítulos de ``thesis/`` y secciones de ``paper/manuscript/``) y quita los
  comentarios HTML, que son notas internas.
- Numera tablas y figuras por orden de aparición (APA 7: "Tabla 1", "Figura 1"; en los anexos,
  "Tabla A1"), inserta las figuras y tablas generadas desde ``paper/figures`` y
  ``paper/tables`` después del primer párrafo que las cita y reescribe las citas del texto
  con los números nuevos.
- Convierte las citas narrativas ("Gu et al. [@clave]") a la forma narrativa de pandoc
  (``@clave``), para que APA no repita el autor.
- Genera un documento de referencia con los estilos APA 7: Times New Roman 12, doble
  espacio, sangría de 0,5 in, márgenes de 1 in, carta, número de página arriba a la derecha y
  niveles de título APA.
- Llama a pandoc con ``--citeproc``, ``paper/references.bib`` y ``paper/csl/apa.csl``.

Requiere pandoc en el sistema. No usa ninguna dependencia nueva de Python.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "build"
BIB = ROOT / "paper" / "references.bib"
CSL = ROOT / "paper" / "csl" / "apa.csl"
FIG = ROOT / "paper" / "figures"
TAB = ROOT / "paper" / "tables"
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"

# --- Contenido de la tesis ------------------------------------------------------------------

THESIS_FILES = [
    "cap1_planteamiento.md",
    "cap2_marcos.md",
    "cap3_metodologia.md",
    "cap4_resultados.md",
    "cap5_discusion.md",
    "cap6_estabilidad_acuosa.md",
    "cap7_biomedicas.md",
    "cap8_conclusiones.md",
]
THESIS_TITLE = (
    "Evaluación de la generalización de modelos de aprendizaje positivo–no etiquetado (PU "
    "learning) para predecir la sintetizabilidad de perovskitas óxido ABO₃ con control de "
    "fuga de información"
)
# Figuras y tablas generadas, por la etiqueta con que las cita el texto: (archivo, título).
THESIS_FIGS = {
    "4.1": ("fig_tpr_by_scheme_es.png", "TPR del modelo PU pre-DFT por esquema de partición"),
    "4.2": ("fig_h1_h2_confirmatory_es.png", "Pruebas confirmatorias de H1 (a) y H2 (b)"),
    "4.3": ("fig_sensitivity_h1_es.png", "Caída de la TPR de H1 en los análisis de sensibilidad"),
    "4.4": ("fig_tpr_at_fixed_ppr_es.png",
            "TPR a P(ŷ = 1) fija: modelo PU frente a τ en las mismas composiciones"),
    "4.5": ("fig_h3_graph_es.png",
            "Ventaja del modelo de grafos sobre el modelo composicional (H3)"),
    "4.6": ("fig_shap_groups_es.png", "Importancia SHAP por grupo de features del modelo PU"),
    "4.7": ("fig_holdout_es.png", "Validación externa en los elementos B reservados"),
    "6.1": ("fig_pareto_pourbaix_es.png",
            "Frente de Pareto entre sintetizabilidad predicha y estabilidad acuosa"),
}  # fmt: skip
THESIS_TABS = {
    "4.1": ("tab_nadeau_bengio_es.md", "Comparaciones secundarias con todas las líneas base"),
    "4.2": ("tab_formability_es.md", "Validación de formabilidad"),
    "4.3": ("tab_prior_es.md", "Prior de clase entre las no etiquetadas"),
    "4.4": ("tab_shap_features_es.md", "Features con más peso del modelo PU pre-DFT final"),
}
# Títulos de las tablas escritas en el propio texto, en orden de aparición en cada archivo.
THESIS_INLINE = {
    "cap2_marcos.md": [
        "Fuentes de datos, riesgos y respuesta metodológica",
        "Matriz comparativa de trabajos de sintetizabilidad",
    ],
    "cap3_metodologia.md": [
        "Fases de la investigación",
        "Etiquetas a nivel de composición",
        "Familias de variables predictoras",
        "Esquemas de partición",
        "Hipótesis, estadísticos y criterios de decisión",
    ],
    "cap4_resultados.md": [
        "TPR del modelo PU pre-DFT por esquema de partición",
        "Resultado confirmatorio de H1",
        "Resultado confirmatorio de H2: diferencia frente a τ a la P(ŷ = 1) de τ",
        "Resultado confirmatorio de H3 (criterio A)",
        "Control exploratorio S3: grafo con prototipos cúbicos ideales",
        "Validación externa en el punto de operación preregistrado",
    ],
    "cap6_estabilidad_acuosa.md": [
        "Peor caso de ΔG_pbx en la ventana fisiológica por pH y concentración de iones",
        "Frente de Pareto sintetizabilidad–estabilidad acuosa",
    ],
    "cap7_biomedicas.md": [
        "Patrones de lixiviación a pH 7,4 y 10⁻⁶ M",
        "Productos de descomposición de las candidatas del frente de Pareto",
    ],
    "anexos.md": [
        "Huellas SHA-256 del preregistro congelado y del conjunto reservado",
        "Resumen del registro de desviaciones",
        "Trabajos revisados",
        "Matriz comparativa",
        "Corridas finales por experimento",
    ],
}

# --- Contenido del artículo -----------------------------------------------------------------

ARTICLE_FILES = [
    "00_abstract.md",
    "01_introduction.md",
    "02_methods.md",
    "03_results.md",
    "04_discussion.md",
]
ARTICLE_FIGS = {
    "1": ("fig_tpr_by_scheme.png", "TPR of the PU pre-DFT model by partition scheme"),
    "2": ("fig_h1_h2_confirmatory.png", "Confirmatory tests of H1 (a) and H2 (b)"),
    "3": ("fig_sensitivity_h1.png", "H1 TPR drop across the sensitivity analyses"),
    "4": ("fig_tpr_at_fixed_ppr.png",
          "TPR at fixed P(ŷ = 1): PU model versus τ on the same compositions"),
    "5": ("fig_h3_graph.png", "Advantage of the graph model over the composition model (H3)"),
    "6": ("fig_shap_groups.png", "SHAP importance by feature group of the PU model"),
    "7": ("fig_holdout.png", "External validation on the reserved B elements"),
}  # fmt: skip
ARTICLE_TABS = {
    "1": ("tab_nadeau_bengio.md", "Secondary comparisons with all baselines"),
    "2": ("tab_formability.md", "Formability check"),
    "3": ("tab_prior.md", "Class prior among the unlabelled compositions"),
    "4": ("tab_shap_features.md", "Top features of the final PU pre-DFT model"),
}
ARTICLE_INLINE = {"02_methods.md": ["Partition schemes"]}

# --- Utilidades de texto --------------------------------------------------------------------

TABLE_RE = re.compile(r"\|\s*:?-{3}")


def strip_comments(text: str) -> str:
    """Quita los comentarios HTML (notas internas de los borradores)."""
    return re.sub(r"<!--.*?-->", "", text, flags=re.S)


def blocks_of(text: str) -> list[str]:
    """Divide un Markdown en bloques separados por líneas en blanco."""
    return [b.strip("\n") for b in re.split(r"\n\s*\n", text) if b.strip()]


def is_table(block: str) -> bool:
    """True si el bloque es una tabla Markdown con fila separadora."""
    return block.lstrip().startswith("|") and bool(TABLE_RE.search(block))


def narrative_citations(text: str) -> str:
    """'Gu et al. [@k]' y 'Elkan y Noto [@k]' → '@k' (cita narrativa de pandoc)."""
    name = r"[A-ZÀ-Þ][\wÀ-ÿı\-]+"
    # \s+ porque el nombre y la cita pueden quedar a ambos lados de un salto de línea.
    text = re.sub(rf"\b{name}\s+et\s+al\.\s+\[@([\w]+)\]", r"@\1", text)
    return re.sub(rf"\b{name}(?:,\s+{name})*\s+(?:y|and)\s+{name}\s+\[@([\w]+)\]", r"@\1", text)


def div(style: str, content: str) -> str:
    """Bloque con estilo personalizado de pandoc (custom-style)."""
    return f'::: {{custom-style="{style}"}}\n{content}\n:::'


def table_from_file(path: Path) -> tuple[str, str]:
    """Tabla generada: (tabla Markdown, nota). La primera línea del archivo es la leyenda."""
    caption, _, body = path.read_text("utf-8").partition("\n")
    return body.strip(), caption.strip()


def figure_note(png: Path) -> str:
    """Nota de la figura: la del `.json` de procedencia (sin el sufijo de idioma)."""
    import json

    stem = png.stem.removesuffix("_es")
    meta = json.loads((png.parent / f"{stem}.json").read_text("utf-8"))
    return meta.get("note", "")


# --- Ensamblado con numeración APA ----------------------------------------------------------


def assemble(
    sources: list[tuple[str, str]],
    figs: dict,
    tabs: dict,
    inline: dict,
    lang: str,
) -> str:
    """Une los bloques, inserta figuras y tablas y numera todo por orden de aparición.

    `sources` es una lista de (nombre de archivo, texto). Devuelve el Markdown final.
    """
    fig_word, tab_word, note_word = (
        ("Figura", "Tabla", "Nota") if lang == "es" else ("Figure", "Table", "Note")
    )
    # Patrones con que el texto cita las figuras y tablas generadas.
    fig_ref = re.compile(r"\b(?:Figura|Fig\.) (\d+(?:\.\d+)?)([ab]?)\b")
    tab_ref = re.compile(r"\b(?:Tabla|Table) (\d+(?:\.\d+)?)\b")
    out: list[str] = []
    fig_num: dict[str, str] = {}
    tab_num: dict[str, str] = {}
    counters = {"fig": 0, "tab": 0}
    appendix = None  # letra del anexo actual (tablas "A1", "A2"...)
    appendix_count = 0

    def next_table_label() -> str:
        nonlocal appendix_count
        if appendix:
            appendix_count += 1
            return f"{appendix}{appendix_count}"
        counters["tab"] += 1
        return str(counters["tab"])

    def table_block(label: str, title: str, table: str, note: str = "") -> str:
        parts = [div("Table Number", f"**{tab_word} {label}**"), div("Table Title", f"*{title}*"),
                 table]  # fmt: skip
        # Sin nota, un párrafo vacío con el estilo de nota separa la tabla del texto.
        parts.append(div("Table Note", f"*{note_word}.* {note}" if note else "\u00a0"))
        return "\n\n".join(parts)

    for name, text in sources:
        titles = list(inline.get(name, []))
        for block in blocks_of(strip_comments(text)):
            m = re.match(r"#+ Anexo ([A-Z])\b", block)
            if m:
                appendix, appendix_count = m.group(1), 0
            if is_table(block):
                title = titles.pop(0) if titles else ""
                out.append(table_block(next_table_label(), title, block))
                continue
            out.append(block)
            # Figuras y tablas generadas citadas por primera vez en este bloque.
            for key, _suffix in fig_ref.findall(block):
                if key in figs and key not in fig_num:
                    counters["fig"] += 1
                    fig_num[key] = str(counters["fig"])
                    png, title = figs[key]
                    note = figure_note(FIG / png)
                    image = f"![]({(FIG / png).as_posix()}){{width=6in}}"
                    parts = [
                        div("Figure Number", f"**{fig_word} {fig_num[key]}**"),
                        div("Figure Title", f"*{title}*"),
                        div("Figure Image", image),
                    ]
                    if note:
                        parts.append(div("Table Note", f"*{note_word}.* {note}"))
                    out.append("\n\n".join(parts))
            for key in tab_ref.findall(block):
                if key in tabs and key not in tab_num:
                    tab_num[key] = next_table_label()
                    md, title = tabs[key]
                    table, note = table_from_file(TAB / md)
                    out.append(table_block(tab_num[key], title, table, note))
        if titles:
            raise ValueError(f"{name}: sobran títulos de tablas: {titles}")

    missing = (set(figs) - set(fig_num)) | (set(tabs) - set(tab_num))
    if missing:
        raise ValueError(f"Figuras o tablas no citadas: {sorted(missing)}")
    doc = "\n\n".join(out)
    # Reescribe las citas del texto con la numeración nueva.
    doc = fig_ref.sub(
        lambda m: f"{fig_word} {fig_num.get(m.group(1), m.group(1))}{m.group(2)}", doc
    )
    doc = tab_ref.sub(lambda m: f"{tab_word} {tab_num.get(m.group(1), m.group(1))}", doc)
    return narrative_citations(doc)


# --- Documento de referencia (estilos APA 7) ------------------------------------------------

FONT = '<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:eastAsia="Times New Roman" w:cs="Times New Roman"/>'  # noqa: E501
DOUBLE = '<w:spacing w:before="0" w:after="0" w:line="480" w:lineRule="auto"/>'
SINGLE = '<w:spacing w:before="0" w:after="0" w:line="240" w:lineRule="auto"/>'


def pstyle(sid: str, name: str, ppr: str = "", rpr: str = "", based: str = "Normal") -> str:
    """Definición XML de un estilo de párrafo."""
    base = f'<w:basedOn w:val="{based}"/>' if based else ""
    return (f'<w:style w:type="paragraph" w:customStyle="1" w:styleId="{sid}">'
            f'<w:name w:val="{name}"/>{base}<w:qFormat/>'
            f"<w:pPr>{ppr}</w:pPr><w:rPr>{rpr}</w:rPr></w:style>")  # fmt: skip


def apa_styles(page_break_h1: bool) -> list[str]:
    """Estilos APA 7 que sustituyen a los de la plantilla de pandoc."""
    no_ind = '<w:ind w:firstLine="0"/>'
    center = '<w:jc w:val="center"/>'
    keep = "<w:keepNext/>"
    size = '<w:sz w:val="24"/><w:szCs w:val="24"/><w:color w:val="000000"/>'
    h1_break = "<w:pageBreakBefore/>" if page_break_h1 else ""
    return [
        pstyle("Normal", "Normal", DOUBLE, FONT + size, based=""),
        pstyle("BodyText", "Body Text", '<w:ind w:firstLine="720"/>'),
        pstyle("FirstParagraph", "First Paragraph", '<w:ind w:firstLine="720"/>', based="BodyText"),
        pstyle("Compact", "Compact", SINGLE + no_ind),
        pstyle("Title", "Title", '<w:spacing w:before="2880" w:after="480" w:line="480" '
               'w:lineRule="auto"/>' + center, "<w:b/>"),
        pstyle("Subtitle", "Subtitle", center),
        pstyle("Author", "Author", center),
        pstyle("Date", "Date", center),
        pstyle("AbstractTitle", "Abstract Title", keep + center + "<w:pageBreakBefore/>", "<w:b/>"),
        pstyle("Abstract", "Abstract", no_ind),
        pstyle("Bibliography", "Bibliography", '<w:ind w:left="720" w:hanging="720"/>'),
        pstyle("Heading1", "heading 1", keep + h1_break + center + '<w:outlineLvl w:val="0"/>',
               "<w:b/>"),
        pstyle("Heading2", "heading 2", keep + '<w:outlineLvl w:val="1"/>', "<w:b/>"),
        pstyle("Heading3", "heading 3", keep + '<w:outlineLvl w:val="2"/>', "<w:b/><w:i/>"),
        pstyle("Heading4", "heading 4",
               keep + '<w:ind w:firstLine="720"/><w:outlineLvl w:val="3"/>', "<w:b/>"),
        pstyle("TOCHeading", "TOC Heading", keep + center + "<w:pageBreakBefore/>", "<w:b/>",
               based="Heading1"),
        pstyle("TableNumber", "Table Number", keep + no_ind + '<w:spacing w:before="240"/>',
               "<w:b/>"),
        pstyle("TableTitle", "Table Title", keep + no_ind, "<w:i/>"),
        pstyle("TableNote", "Table Note", '<w:spacing w:before="120" w:after="360" w:line="240" '
               'w:lineRule="auto"/>' + no_ind, '<w:sz w:val="20"/>'),
        pstyle("FigureNumber", "Figure Number", keep + no_ind + '<w:spacing w:before="240"/>',
               "<w:b/>"),
        pstyle("FigureTitle", "Figure Title", keep + no_ind, "<w:i/>"),
        pstyle("FigureImage", "Figure Image", keep + no_ind + center),
        # Tabla APA: solo líneas horizontales (arriba, bajo el encabezado y abajo).
        '<w:style w:type="table" w:styleId="Table"><w:name w:val="Table"/><w:basedOn '
        'w:val="TableNormal"/><w:tblPr><w:tblBorders><w:top w:val="single" w:sz="8" '
        'w:space="0" w:color="000000"/><w:bottom w:val="single" w:sz="8" w:space="0" '
        'w:color="000000"/></w:tblBorders><w:tblCellMar><w:left w:w="80" w:type="dxa"/>'
        '<w:right w:w="80" w:type="dxa"/></w:tblCellMar></w:tblPr><w:rPr><w:sz w:val="20"/>'
        '</w:rPr><w:tblStylePr w:type="firstRow"><w:rPr><w:b/></w:rPr><w:tcPr><w:tcBorders>'
        '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="000000"/></w:tcBorders>'
        "</w:tcPr></w:tblStylePr></w:style>",
    ]  # fmt: skip


HEADER = (
    f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:hdr xmlns:w="{W}">'
    '<w:p><w:pPr><w:jc w:val="right"/></w:pPr><w:r><w:fldChar w:fldCharType="begin"/></w:r>'
    '<w:r><w:instrText xml:space="preserve"> PAGE </w:instrText></w:r>'
    '<w:r><w:fldChar w:fldCharType="separate"/></w:r><w:r><w:t>1</w:t></w:r>'
    '<w:r><w:fldChar w:fldCharType="end"/></w:r></w:p></w:hdr>'
)
SECTPR = (
    '<w:sectPr><w:headerReference w:type="default" r:id="rIdApaHeader"/>'
    '<w:pgSz w:w="12240" w:h="15840"/><w:pgMar w:top="1440" w:right="1440" w:bottom="1440" '
    'w:left="1440" w:header="720" w:footer="720" w:gutter="0"/></w:sectPr>'
)


def make_reference_docx(path: Path, page_break_h1: bool) -> None:
    """Plantilla de pandoc con los estilos APA, carta, márgenes de 1 in y paginación."""
    raw = subprocess.run(["pandoc", "--print-default-data-file", "reference.docx"],
                         capture_output=True, check=True).stdout  # fmt: skip
    src = Path(tempfile.mkdtemp()) / "default.docx"
    src.write_bytes(raw)
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename).decode("utf-8")
            if item.filename == "word/styles.xml":
                for st in apa_styles(page_break_h1):
                    sid = re.search(r'w:styleId="([^"]+)"', st).group(1)
                    # Quita la definición original del estilo, si existe, y añade la nueva.
                    data = re.sub(rf'<w:style [^>]*w:styleId="{sid}".*?</w:style>', "", data,
                                  flags=re.S)  # fmt: skip
                    data = data.replace("</w:styles>", st + "</w:styles>")
                # Valores por defecto del documento: Times New Roman 12, doble espacio.
                data = re.sub(r"<w:docDefaults>.*?</w:docDefaults>",
                              f"<w:docDefaults><w:rPrDefault><w:rPr>{FONT}<w:sz w:val=\"24\"/>"
                              f"</w:rPr></w:rPrDefault><w:pPrDefault><w:pPr>{DOUBLE}</w:pPr>"
                              "</w:pPrDefault></w:docDefaults>", data, flags=re.S)  # fmt: skip
            elif item.filename == "word/document.xml":
                if "xmlns:r=" not in data[:2000]:
                    data = data.replace(
                        "<w:document ",
                        '<w:document xmlns:r="http://schemas.openxmlformats.org/officeDocument/'
                        '2006/relationships" ',
                        1,
                    )
                data = re.sub(r"<w:sectPr\s*/>|<w:sectPr>.*?</w:sectPr>", SECTPR, data,
                              flags=re.S)  # fmt: skip
            elif item.filename == "word/_rels/document.xml.rels":
                data = data.replace(
                    "</Relationships>",
                    '<Relationship Id="rIdApaHeader" Type="http://schemas.openxmlformats.org/'
                    'officeDocument/2006/relationships/header" Target="header1.xml"/>'
                    "</Relationships>",
                )
            elif item.filename == "[Content_Types].xml":
                data = data.replace(
                    "</Types>",
                    '<Override PartName="/word/header1.xml" ContentType="application/'
                    'vnd.openxmlformats-officedocument.wordprocessingml.header+xml"/></Types>',
                )
            zout.writestr(item, data)
        zout.writestr("word/header1.xml", HEADER)


# --- Pandoc ---------------------------------------------------------------------------------


def run_pandoc(markdown: str, metadata: str, out: Path, reference: Path, toc: bool) -> None:
    """Convierte el Markdown a .docx con citeproc y la plantilla APA."""
    tmp = Path(tempfile.mkdtemp())
    (tmp / "doc.md").write_text(metadata + "\n\n" + markdown + "\n", "utf-8")
    cmd = ["pandoc", str(tmp / "doc.md"), "-o", str(out), "--citeproc",
           f"--bibliography={BIB}", f"--csl={CSL}", f"--reference-doc={reference}",
           "--resource-path", str(ROOT)]  # fmt: skip
    if toc:
        cmd += ["--toc", "--toc-depth=2"]
    subprocess.run(cmd, check=True)
    if toc:
        mark_update_fields(out)


def mark_update_fields(path: Path) -> None:
    """Pide a Word que actualice los campos (el índice) al abrir el documento."""
    tmp = path.with_suffix(".tmp")
    with zipfile.ZipFile(path) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "word/settings.xml":
                text = data.decode("utf-8")
                text = re.sub(r"(<w:settings[^>]*>)", r'\1<w:updateFields w:val="true"/>', text,
                              count=1)  # fmt: skip
                data = text.encode("utf-8")
            zout.writestr(item, data)
    tmp.replace(path)


def build_thesis(reference: Path) -> Path:
    """Tesis: portada, índice, capítulos 1–8, referencias y anexos."""
    sources = [(f, (ROOT / "thesis" / f).read_text("utf-8")) for f in THESIS_FILES]
    sources.append(("refs", "# Referencias\n\n::: {#refs}\n:::"))
    sources.append(("anexos.md", (ROOT / "thesis" / "anexos.md").read_text("utf-8")))
    body = assemble(sources, THESIS_FIGS, THESIS_TABS, THESIS_INLINE, "es")
    meta = f"""---
title: "{THESIS_TITLE}"
author:
  - Valentina Posada Robledo
  - María Paula Rodas Villada
  - "Director: Delany Ramírez del Río"
  - Universidad Tecnológica de Pereira
date: "Pereira, 2026"
lang: es-ES
toc-title: "Tabla de contenido"
link-citations: true
---"""
    out = OUT / "tesis_apa7.docx"
    run_pandoc(body, meta, out, reference, toc=True)
    return out


def build_article(reference: Path) -> Path:
    """Artículo en inglés: título, resumen, secciones 1–5 y referencias."""
    sources = []
    for f in ARTICLE_FILES:
        text = (ROOT / "paper" / "manuscript" / f).read_text("utf-8")
        if f == "00_abstract.md":
            # El título y los autores van en los metadatos; el resumen, con su estilo.
            abstract = strip_comments(text).split("## Abstract", 1)[1].strip()
            continue
        sources.append((f, text))
    sources.append(("refs", "# References\n\n::: {#refs}\n:::"))
    body = assemble(sources, ARTICLE_FIGS, ARTICLE_TABS, ARTICLE_INLINE, "en")
    title = (
        "How well do positive–unlabelled synthesisability models for ABO₃ oxide perovskites "
        "generalise to new chemistry? A preregistered evaluation"
    )
    meta = f"""---
title: "{title}"
author:
  - Valentina Posada Robledo
  - María Paula Rodas Villada
  - Delany Ramírez del Río
date: "Universidad Tecnológica de Pereira, 2026"
lang: en-US
abstract: |
{chr(10).join("  " + line for line in abstract.splitlines())}
link-citations: true
---"""
    out = OUT / "articulo_apa7.docx"
    run_pandoc(body, meta, out, reference, toc=False)
    return out


def main() -> int:
    OUT.mkdir(exist_ok=True)
    tmp = Path(tempfile.mkdtemp())
    ref_thesis, ref_article = tmp / "ref_thesis.docx", tmp / "ref_article.docx"
    make_reference_docx(ref_thesis, page_break_h1=True)
    make_reference_docx(ref_article, page_break_h1=False)
    for path in (build_thesis(ref_thesis), build_article(ref_article)):
        print(path.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
