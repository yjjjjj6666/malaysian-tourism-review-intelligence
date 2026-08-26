from __future__ import annotations

import argparse
import copy
import re
import shutil
import tempfile
import zipfile
from pathlib import Path

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.shared import Cm, Inches, Pt
from docx.text.paragraph import Paragraph


THESIS_TITLE = (
    "Multilingual Sentiment Analysis and Multi-label Complaint Topic "
    "Identification in Malaysian Tourism Reviews"
)
MALAY_THESIS_TITLE = (
    "Analisis Sentimen Pelbagai Bahasa dan Pengenalpastian Topik Aduan "
    "Pelbagai Label dalam Ulasan Pelancongan Malaysia"
)


def delete_paragraph(paragraph) -> None:
    element = paragraph._element
    element.getparent().remove(element)
    paragraph._p = paragraph._element = None


def set_run_font(run, size: float = 12, bold=None, italic=None) -> None:
    run.font.name = "Times New Roman"
    run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    r_pr = run._element.get_or_add_rPr()
    r_fonts = r_pr.rFonts
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.insert(0, r_fonts)
    for attr in ("ascii", "hAnsi", "eastAsia", "cs"):
        r_fonts.set(qn(f"w:{attr}"), "Times New Roman")


def set_paragraph_font(paragraph, size: float = 12, bold=None, italic=None) -> None:
    for run in paragraph.runs:
        set_run_font(run, size=size, bold=bold, italic=italic)


def set_paragraph_text(paragraph, text: str) -> None:
    for child in list(paragraph._p):
        if child.tag != qn("w:pPr"):
            paragraph._p.remove(child)
    paragraph.add_run(text)


def replace_text(paragraph, old: str, new: str) -> None:
    if old not in paragraph.text:
        return
    for run in paragraph.runs:
        if old in run.text:
            run.text = run.text.replace(old, new)
            return
    set_paragraph_text(paragraph, paragraph.text.replace(old, new))


def find_paragraph(document: Document, *, exact: str | None = None, prefix: str | None = None):
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if exact is not None and text == exact:
            return paragraph
        if prefix is not None and text.startswith(prefix):
            return paragraph
    target = exact if exact is not None else prefix
    raise ValueError(f"Paragraph not found: {target}")


def find_table_by_headers(document: Document, headers: tuple[str, ...]):
    for table in document.tables:
        if not table.rows:
            continue
        current = tuple(cell.text.strip() for cell in table.rows[0].cells)
        if current == headers:
            return table
    raise ValueError(f"Table not found for headers: {headers}")


def insert_paragraph_after(paragraph, text: str, style: str | None = None) -> Paragraph:
    new_p = OxmlElement("w:p")
    paragraph._p.addnext(new_p)
    new_paragraph = Paragraph(new_p, paragraph._parent)
    if style:
        new_paragraph.style = style
    new_paragraph.add_run(text)
    return new_paragraph


def insert_table_after(
    document: Document,
    table,
    headers: tuple[str, ...],
    rows: list[tuple[str, ...]],
):
    new_table = document.add_table(rows=1, cols=len(headers))
    if table.style is not None:
        new_table.style = table.style
    for cell, value in zip(new_table.rows[0].cells, headers):
        cell.text = value
    for values in rows:
        row = new_table.add_row()
        for cell, value in zip(row.cells, values):
            cell.text = value
    table._tbl.addnext(new_table._tbl)
    return new_table


def rewrite_prefix(document: Document, prefix: str, text: str) -> None:
    set_paragraph_text(find_paragraph(document, prefix=prefix), text)


def get_or_add_ppr(paragraph):
    return paragraph._p.get_or_add_pPr()


def set_section_break(paragraph, sect_pr) -> None:
    p_pr = get_or_add_ppr(paragraph)
    current = p_pr.find(qn("w:sectPr"))
    if current is not None:
        p_pr.remove(current)
    p_pr.append(copy.deepcopy(sect_pr))


def make_section_properties(
    base,
    *,
    left_cm: float,
    right_cm: float,
    top_cm: float,
    bottom_cm: float,
    footer_rid: str | None,
    page_format: str | None = None,
    page_start: int | None = None,
) -> object:
    sect_pr = copy.deepcopy(base)
    for tag in (
        "w:headerReference",
        "w:footerReference",
        "w:titlePg",
        "w:pgNumType",
        "w:type",
    ):
        for node in list(sect_pr.findall(qn(tag))):
            sect_pr.remove(node)

    section_type = OxmlElement("w:type")
    section_type.set(qn("w:val"), "nextPage")
    sect_pr.insert(0, section_type)

    if footer_rid:
        footer_ref = OxmlElement("w:footerReference")
        footer_ref.set(qn("w:type"), "default")
        footer_ref.set(qn("r:id"), footer_rid)
        sect_pr.insert(0, footer_ref)

    page_size = sect_pr.find(qn("w:pgSz"))
    if page_size is None:
        page_size = OxmlElement("w:pgSz")
        sect_pr.append(page_size)
    page_size.set(qn("w:w"), str(Cm(21).twips))
    page_size.set(qn("w:h"), str(Cm(29.7).twips))
    page_size.set(qn("w:orient"), "portrait")

    margins = sect_pr.find(qn("w:pgMar"))
    if margins is None:
        margins = OxmlElement("w:pgMar")
        sect_pr.append(margins)
    margins.set(qn("w:left"), str(Cm(left_cm).twips))
    margins.set(qn("w:right"), str(Cm(right_cm).twips))
    margins.set(qn("w:top"), str(Cm(top_cm).twips))
    margins.set(qn("w:bottom"), str(Cm(bottom_cm).twips))
    margins.set(qn("w:header"), str(Cm(1.27).twips))
    margins.set(qn("w:footer"), str(Cm(1.0).twips))
    margins.set(qn("w:gutter"), "0")

    if page_format:
        pg_num = OxmlElement("w:pgNumType")
        pg_num.set(qn("w:fmt"), page_format)
        if page_start is not None:
            pg_num.set(qn("w:start"), str(page_start))
        pg_sz_index = list(sect_pr).index(page_size)
        sect_pr.insert(pg_sz_index, pg_num)

    return sect_pr


def format_front_paragraph(
    paragraph,
    *,
    size: float = 12,
    bold: bool = False,
    before: float = 0,
    after: float = 0,
    uppercase: bool = False,
) -> None:
    if uppercase:
        set_paragraph_text(paragraph, paragraph.text.upper())
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fmt = paragraph.paragraph_format
    fmt.first_line_indent = Cm(0)
    fmt.left_indent = Cm(0)
    fmt.right_indent = Cm(0)
    fmt.line_spacing = 1.0
    fmt.space_before = Pt(before)
    fmt.space_after = Pt(after)
    fmt.keep_with_next = False
    fmt.page_break_before = False
    set_paragraph_font(paragraph, size=size, bold=bold)


def insert_front_matter(anchor, base_sect_pr, footer_rid: str) -> None:
    entries = [
        (THESIS_TITLE, 14, True, 36, 72, True),
        ("YANG JIONG", 12, True, 0, 96, True),
        ("FACULTY OF COMPUTER SCIENCE AND INFORMATION TECHNOLOGY", 12, False, 0, 0, True),
        ("UNIVERSITI MALAYA", 12, True, 0, 0, True),
        ("KUALA LUMPUR", 12, True, 0, 36, True),
        ("2026", 12, False, 0, 0, False),
    ]
    for text, size, bold, before, after, uppercase in entries:
        p = anchor.insert_paragraph_before(text)
        format_front_paragraph(
            p,
            size=size,
            bold=bold,
            before=before,
            after=after,
            uppercase=uppercase,
        )

    cover_break = anchor.insert_paragraph_before("")
    cover_break.paragraph_format.space_after = Pt(0)
    set_section_break(
        cover_break,
        make_section_properties(
            base_sect_pr,
            left_cm=4,
            right_cm=4,
            top_cm=5,
            bottom_cm=5,
            footer_rid=None,
        ),
    )

    entries = [
        (THESIS_TITLE, 14, True, 24, 60, True),
        ("YANG JIONG", 12, True, 0, 60, True),
        (
            "DISSERTATION SUBMITTED IN PARTIAL FULFILMENT OF THE REQUIREMENTS "
            "FOR THE DEGREE OF MASTER OF ARTIFICIAL INTELLIGENCE",
            12,
            True,
            0,
            54,
            True,
        ),
        ("FACULTY OF COMPUTER SCIENCE AND INFORMATION TECHNOLOGY", 12, False, 0, 0, True),
        ("UNIVERSITI MALAYA", 12, True, 0, 0, True),
        ("KUALA LUMPUR", 12, True, 0, 30, True),
        ("2026", 12, False, 0, 0, False),
    ]
    for text, size, bold, before, after, uppercase in entries:
        p = anchor.insert_paragraph_before(text)
        format_front_paragraph(
            p,
            size=size,
            bold=bold,
            before=before,
            after=after,
            uppercase=uppercase,
        )

    declaration_break = anchor.insert_paragraph_before("")
    declaration_break.paragraph_format.space_after = Pt(0)
    set_section_break(
        declaration_break,
        make_section_properties(
            base_sect_pr,
            left_cm=4,
            right_cm=4,
            top_cm=5,
            bottom_cm=5,
            footer_rid=None,
        ),
    )

    university = anchor.insert_paragraph_before("UNIVERSITI MALAYA")
    format_front_paragraph(university, size=12, bold=True, after=0)


def set_style_font(style, size: float = 12, bold=None, italic=None) -> None:
    style.font.name = "Times New Roman"
    style.font.size = Pt(size)
    if bold is not None:
        style.font.bold = bold
    if italic is not None:
        style.font.italic = italic
    r_pr = style._element.get_or_add_rPr()
    r_fonts = r_pr.rFonts
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.insert(0, r_fonts)
    for attr in ("ascii", "hAnsi", "eastAsia", "cs"):
        r_fonts.set(qn(f"w:{attr}"), "Times New Roman")


def normalise_styles(document: Document) -> None:
    normal = document.styles["Normal"]
    set_style_font(normal, 12)
    pf = normal.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf.line_spacing = 2.0
    pf.first_line_indent = Cm(0.5)
    pf.space_before = Pt(0)
    pf.space_after = Pt(5)

    h1 = document.styles["Heading 1"]
    set_style_font(h1, 12, bold=True, italic=False)
    pf = h1.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf.line_spacing = 2.0
    pf.first_line_indent = Cm(0)
    pf.left_indent = Cm(0)
    pf.space_before = Pt(5)
    pf.space_after = Pt(0)
    pf.keep_with_next = True
    pf.page_break_before = True

    for name in ("Heading 2", "Heading 3", "Heading 4"):
        style = document.styles[name]
        set_style_font(style, 12, bold=True, italic=False)
        pf = style.paragraph_format
        pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pf.line_spacing = 2.0
        pf.left_indent = Cm(1.4)
        pf.first_line_indent = Cm(-1.4)
        pf.space_before = Pt(0)
        pf.space_after = Pt(0)
        pf.keep_with_next = True
        pf.page_break_before = False

    if "Heading 5" in [s.name for s in document.styles]:
        h5 = document.styles["Heading 5"]
        set_style_font(h5, 12, bold=True, italic=True)
        h5.paragraph_format.line_spacing = 2.0
        h5.paragraph_format.keep_with_next = True

    caption = document.styles["Caption"]
    set_style_font(caption, 12, bold=True, italic=False)
    pf = caption.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf.line_spacing = 1.0
    pf.first_line_indent = Cm(0)
    pf.space_before = Pt(6)
    pf.space_after = Pt(6)

    for name in ("List Bullet", "List Number"):
        try:
            style = document.styles[name]
        except KeyError:
            continue
        set_style_font(style, 12)
        pf = style.paragraph_format
        pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        pf.line_spacing = 2.0
        pf.left_indent = Cm(1.0)
        pf.first_line_indent = Cm(-0.5)
        pf.space_before = Pt(0)
        pf.space_after = Pt(0)


def remove_front_page_breaks(document: Document, chapter_one) -> None:
    for paragraph in list(document.paragraphs):
        if paragraph._p is chapter_one._p:
            break
        for br in list(paragraph._p.xpath(".//w:br")):
            if br.get(qn("w:type")) in (None, "page"):
                parent = br.getparent()
                parent.remove(br)

    # Remove empty front-matter paragraphs that no longer carry a break or section.
    for child in list(document._element.body):
        if child is chapter_one._p:
            break
        if child.tag != qn("w:p"):
            continue
        has_sect = bool(child.xpath("./w:pPr/w:sectPr"))
        has_drawing = bool(child.xpath(".//w:drawing"))
        has_field = bool(child.xpath(".//w:fldChar|.//w:instrText"))
        text = "".join(child.xpath(".//w:t/text()")).strip()
        if not text and not has_sect and not has_drawing and not has_field:
            document._element.body.remove(child)


def format_front_matter(document: Document) -> None:
    def find(text: str):
        return next(p for p in document.paragraphs if p.text.strip() == text)

    declaration = find("ORIGINAL LITERARY WORK DECLARATION")
    declaration.alignment = WD_ALIGN_PARAGRAPH.CENTER
    declaration.paragraph_format.first_line_indent = Cm(0)
    declaration.paragraph_format.line_spacing = 1.0
    declaration.paragraph_format.space_after = Pt(12)
    set_paragraph_font(declaration, 12, bold=True)

    declaration_index = next(
        i for i, p in enumerate(document.paragraphs) if p._p is declaration._p
    )
    abstract = find("Abstract")
    abstract_index = next(
        i for i, p in enumerate(document.paragraphs) if p._p is abstract._p
    )
    for paragraph in document.paragraphs[declaration_index + 1 : abstract_index]:
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
        paragraph.paragraph_format.first_line_indent = Cm(0)
        paragraph.paragraph_format.line_spacing = 1.0
        paragraph.paragraph_format.space_after = Pt(4)
        set_paragraph_font(paragraph, 11)

    abstract_title = abstract.insert_paragraph_before(THESIS_TITLE.upper())
    format_front_paragraph(abstract_title, size=12, bold=True, after=0)
    abstract_title.paragraph_format.page_break_before = True
    abstract.alignment = WD_ALIGN_PARAGRAPH.CENTER
    abstract.paragraph_format.page_break_before = False
    abstract.paragraph_format.line_spacing = 1.0
    abstract.paragraph_format.space_before = Pt(0)
    abstract.paragraph_format.space_after = Pt(6)
    abstract.paragraph_format.first_line_indent = Cm(0)
    set_paragraph_font(abstract, 12, bold=True)

    abstrak = find("Abstrak")
    malay_title = abstrak.insert_paragraph_before(MALAY_THESIS_TITLE.upper())
    format_front_paragraph(malay_title, size=12, bold=True, after=0)
    malay_title.paragraph_format.page_break_before = True
    abstrak.alignment = WD_ALIGN_PARAGRAPH.CENTER
    abstrak.paragraph_format.page_break_before = False
    abstrak.paragraph_format.line_spacing = 1.0
    abstrak.paragraph_format.space_before = Pt(0)
    abstrak.paragraph_format.space_after = Pt(6)
    abstrak.paragraph_format.first_line_indent = Cm(0)
    set_paragraph_font(abstrak, 12, bold=True)

    for heading_text in ("Abstract", "Abstrak"):
        heading = find(heading_text)
        idx = next(i for i, p in enumerate(document.paragraphs) if p._p is heading._p)
        for paragraph in document.paragraphs[idx + 1 : idx + 3]:
            paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            paragraph.paragraph_format.first_line_indent = Cm(0)
            paragraph.paragraph_format.line_spacing = 1.0
            paragraph.paragraph_format.space_after = Pt(6)
            set_paragraph_font(paragraph, 12)

    acknowledgements = find("Acknowledgements")
    acknowledgements.paragraph_format.page_break_before = True
    acknowledgements.alignment = WD_ALIGN_PARAGRAPH.CENTER
    acknowledgements.paragraph_format.first_line_indent = Cm(0)
    set_paragraph_font(acknowledgements, 12, bold=True)

    # Each remaining preliminary list begins on a fresh page.
    for text in (
        "List of Figures",
        "List of Tables",
        "List of Symbols and Abbreviations",
        "List of Appendices",
    ):
        heading = find(text)
        heading.paragraph_format.page_break_before = True
        heading.alignment = WD_ALIGN_PARAGRAPH.CENTER
        heading.paragraph_format.first_line_indent = Cm(0)
        set_paragraph_font(heading, 12, bold=True)

    # Appendix tables belong in the List of Tables as well as in the appendix body.
    list_table_last = find_paragraph(document, prefix="Table 5.2: Future work.")
    list_table_appendix = insert_paragraph_after(
        list_table_last,
        "Table A.1: Complaint topic label definitions. 95",
    )
    if list_table_last._p.pPr is not None:
        list_table_appendix._p.insert(0, copy.deepcopy(list_table_last._p.pPr))
    set_paragraph_font(list_table_appendix, 12)

    # The TOC title is held inside a content control and is absent from doc.paragraphs.
    for p_node in document._element.xpath(".//w:sdt//w:p"):
        text = "".join(p_node.xpath(".//w:t/text()")).strip()
        if text.lower().startswith("table of contents"):
            p_pr = p_node.find(qn("w:pPr"))
            if p_pr is None:
                p_pr = OxmlElement("w:pPr")
                p_node.insert(0, p_pr)
            # The retained template already separates Acknowledgements and the TOC.
            # A second pageBreakBefore creates an empty preliminary page in Microsoft Word.
            page_break = p_pr.find(qn("w:pageBreakBefore"))
            if page_break is not None:
                p_pr.remove(page_break)
            for break_node in p_node.xpath('.//w:br[@w:type="page"]'):
                break_node.getparent().remove(break_node)
            jc = p_pr.find(qn("w:jc"))
            if jc is None:
                jc = OxmlElement("w:jc")
                p_pr.append(jc)
            jc.set(qn("w:val"), "center")
            for run in p_node.xpath(".//w:r"):
                r_pr = run.find(qn("w:rPr"))
                if r_pr is None:
                    r_pr = OxmlElement("w:rPr")
                    run.insert(0, r_pr)
                if r_pr.find(qn("w:b")) is None:
                    r_pr.append(OxmlElement("w:b"))
            break


def format_body(document: Document) -> None:
    paragraphs = document.paragraphs
    chapter_index = next(
        i for i, p in enumerate(paragraphs) if p.text.strip().startswith("CHAPTER 1:")
    )
    references_index = next(
        i for i, p in enumerate(paragraphs) if p.text.strip() == "References"
    )

    for paragraph in paragraphs[chapter_index:references_index]:
        name = paragraph.style.name
        if name == "Normal" and paragraph.text.strip():
            paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            paragraph.paragraph_format.line_spacing = 2.0
            paragraph.paragraph_format.space_before = Pt(0)
            paragraph.paragraph_format.space_after = Pt(5)
            paragraph.paragraph_format.first_line_indent = Cm(0.5)
            set_paragraph_font(paragraph, 12)
        elif name.startswith("Heading"):
            level = int(name.split()[-1]) if name.split()[-1].isdigit() else 1
            paragraph.alignment = (
                WD_ALIGN_PARAGRAPH.CENTER if level == 1 else WD_ALIGN_PARAGRAPH.LEFT
            )
            paragraph.paragraph_format.page_break_before = level == 1
            paragraph.paragraph_format.keep_with_next = True
            paragraph.paragraph_format.line_spacing = 2.0
            paragraph.paragraph_format.space_before = Pt(5 if level == 1 else 0)
            paragraph.paragraph_format.space_after = Pt(0)
            paragraph.paragraph_format.first_line_indent = (
                Cm(0) if level == 1 else Cm(-1.4)
            )
            paragraph.paragraph_format.left_indent = Cm(0 if level == 1 else 1.4)
            set_paragraph_font(paragraph, 12, bold=True)
        elif name == "Caption":
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.line_spacing = 1.0
            paragraph.paragraph_format.first_line_indent = Cm(0)
            paragraph.paragraph_format.space_before = Pt(6)
            paragraph.paragraph_format.space_after = Pt(6)
            paragraph.paragraph_format.keep_with_next = paragraph.text.startswith("Table ")
            set_paragraph_font(paragraph, 12, bold=True)
        elif name in ("List Bullet", "List Number"):
            paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            paragraph.paragraph_format.line_spacing = 2.0
            paragraph.paragraph_format.space_after = Pt(0)
            set_paragraph_font(paragraph, 12)

    # References follow the institutional template: single within, one blank line between.
    publications_index = next(
        i
        for i, p in enumerate(paragraphs)
        if p.text.strip() == "List of Publications and Papers Presented"
    )
    for paragraph in paragraphs[references_index + 1 : publications_index]:
        if not paragraph.text.strip():
            continue
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
        paragraph.paragraph_format.line_spacing = 1.0
        paragraph.paragraph_format.space_before = Pt(0)
        paragraph.paragraph_format.space_after = Pt(12)
        paragraph.paragraph_format.left_indent = Inches(0.5)
        paragraph.paragraph_format.first_line_indent = Inches(-0.5)
        set_paragraph_font(paragraph, 12)

    # Major back-matter components also start on new pages.
    for paragraph in paragraphs[references_index:]:
        if paragraph.style.name == "Heading 1":
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.page_break_before = True
            paragraph.paragraph_format.first_line_indent = Cm(0)
            paragraph.paragraph_format.line_spacing = 2.0
            set_paragraph_font(paragraph, 12, bold=True)


def format_tables(document: Document) -> None:
    for table in document.tables:
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        if table.rows:
            row_properties = table.rows[0]._tr.get_or_add_trPr()
            repeat_header = row_properties.find(qn("w:tblHeader"))
            if repeat_header is None:
                repeat_header = OxmlElement("w:tblHeader")
                row_properties.append(repeat_header)
            repeat_header.set(qn("w:val"), "true")
        for row_idx, row in enumerate(table.rows):
            for cell in row.cells:
                cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                for paragraph in cell.paragraphs:
                    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
                    paragraph.paragraph_format.line_spacing = 1.0
                    paragraph.paragraph_format.first_line_indent = Cm(0)
                    paragraph.paragraph_format.space_before = Pt(0)
                    paragraph.paragraph_format.space_after = Pt(0)
                    set_paragraph_font(paragraph, 9, bold=(row_idx == 0))

    # Table 2.1 carries the public-dataset comparison requested after the P1 presentation.
    # Give the task and limitation columns enough room to avoid mid-word wrapping.
    public_dataset_table = find_table_by_headers(
        document,
        (
            "Dataset / study (year)",
            "Source, platform, and domain",
            "Language(s)",
            "Task, labels, validation, and testing",
            "Limitation and relevance",
        ),
    )
    set_fixed_table_widths(public_dataset_table, [2.2, 3.15, 1.9, 4.1, 3.65])

    source_composition_table = find_table_by_headers(
        document,
        (
            "Benchmark / subset",
            "Path A core",
            "Round 11 legacy",
            "Native Malay",
            "Total / role",
        ),
    )
    set_fixed_table_widths(source_composition_table, [3.2, 2.1, 2.4, 2.3, 5.5])

    historical_table = find_table_by_headers(
        document,
        ("Experiment", "Scope and purpose", "Observed result", "Final interpretation"),
    )
    set_fixed_table_widths(historical_table, [3.0, 3.8, 4.8, 3.9])


def set_fixed_table_widths(table, widths_cm: list[float]) -> None:
    if len(table.columns) != len(widths_cm):
        raise ValueError("Column-width count does not match the table")
    widths_dxa = [round(value * 567) for value in widths_cm]
    table.autofit = False
    table_properties = table._tbl.tblPr
    table_width = table_properties.find(qn("w:tblW"))
    if table_width is None:
        table_width = OxmlElement("w:tblW")
        table_properties.insert(0, table_width)
    table_width.set(qn("w:type"), "dxa")
    table_width.set(qn("w:w"), str(sum(widths_dxa)))
    layout = table_properties.find(qn("w:tblLayout"))
    if layout is None:
        layout = OxmlElement("w:tblLayout")
        table_properties.append(layout)
    layout.set(qn("w:type"), "fixed")

    grid = table._tbl.tblGrid
    for child in list(grid):
        grid.remove(child)
    for width in widths_dxa:
        grid_column = OxmlElement("w:gridCol")
        grid_column.set(qn("w:w"), str(width))
        grid.append(grid_column)

    for row in table.rows:
        for cell, width in zip(row.cells, widths_dxa):
            cell_width = cell._tc.get_or_add_tcPr().get_or_add_tcW()
            cell_width.set(qn("w:type"), "dxa")
            cell_width.set(qn("w:w"), str(width))


def add_table_notes_and_appendix_caption(document: Document) -> None:
    note = document.add_paragraph(
        "Note. Entries marked with an asterisk are foundational works outside the "
        "preferred five-year literature window. No cross-dataset F1 ranking is made "
        "because the datasets differ in task, label space, language, and protocol."
    )
    note.alignment = WD_ALIGN_PARAGRAPH.LEFT
    note.paragraph_format.line_spacing = 1.0
    note.paragraph_format.first_line_indent = Cm(0)
    note.paragraph_format.space_before = Pt(3)
    note.paragraph_format.space_after = Pt(6)
    set_paragraph_font(note, 9, italic=True)
    document.tables[1]._tbl.addnext(note._p)

    sentiment_ensemble_table = find_table_by_headers(
        document,
        ("XLM-R ensemble", "mBERT ensemble", "Delta", "95% CI", "Seed wins"),
    )
    sentiment_note = document.add_paragraph(
        "Note. This paired bootstrap uses aligned predictions from the five-seed ensembles. "
        "The interval does not describe uncertainty around the per-seed means in Table 4.2."
    )
    sentiment_note.alignment = WD_ALIGN_PARAGRAPH.LEFT
    sentiment_note.paragraph_format.line_spacing = 1.0
    sentiment_note.paragraph_format.first_line_indent = Cm(0)
    sentiment_note.paragraph_format.space_before = Pt(3)
    sentiment_note.paragraph_format.space_after = Pt(6)
    set_paragraph_font(sentiment_note, 9, italic=True)
    sentiment_ensemble_table._tbl.addnext(sentiment_note._p)

    round_ten_table = find_table_by_headers(
        document, ("Metric", "Value", "Interpretation")
    )
    round_ten_note = document.add_paragraph(
        "Note. This is a seed-42 cross-generation operational comparison. Round 9 and v2 "
        "differ in model generation, training data, and benchmark construction. The interval "
        "describes the observed prediction difference on Round 10; it does not isolate a causal "
        "encoder effect."
    )
    round_ten_note.alignment = WD_ALIGN_PARAGRAPH.LEFT
    round_ten_note.paragraph_format.line_spacing = 1.0
    round_ten_note.paragraph_format.first_line_indent = Cm(0)
    round_ten_note.paragraph_format.space_before = Pt(3)
    round_ten_note.paragraph_format.space_after = Pt(6)
    set_paragraph_font(round_ten_note, 9, italic=True)
    round_ten_table._tbl.addnext(round_ten_note._p)

    caption = document.add_paragraph(
        "Table A.1: Complaint topic label definitions.", style="Caption"
    )
    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption.paragraph_format.line_spacing = 1.0
    caption.paragraph_format.first_line_indent = Cm(0)
    caption.paragraph_format.space_before = Pt(6)
    caption.paragraph_format.space_after = Pt(6)
    caption.paragraph_format.keep_with_next = True
    set_paragraph_font(caption, 12, bold=True)
    document.tables[-1]._tbl.addprevious(caption._p)


def apply_content_corrections(document: Document) -> None:
    replacements = {
        "weighted-cross-entropy": "weighted cross-entropy",
        "real time public data": "real-time public data",
        "UGC, device based, and transaction based sources": (
            "UGC, device-based, and transaction-based sources"
        ),
        "The present Malaysian focused study": "The present Malaysia-focused study",
        "domain adapted multilingual pretraining": "domain-adapted multilingual pretraining",
        "fixed prompt LLM comparison": "fixed-prompt LLM comparison",
        "pre trained multilingual encoders": "pretrained multilingual encoders",
        "Single language methods": "Single-language methods",
        "script based heuristics": "script-based heuristics",
        "per device batch size": "per-device batch size",
        "a 150,000 sentence Malaysian tourism corpus": (
            "a 150,000-sentence Malaysian tourism corpus"
        ),
        "Only the encoder weights are domain adapted.": (
            "Only the encoder weights are domain-adapted."
        ),
        "an unnecessary complex block": "an unnecessarily complex block",
        "The supervisor-approved final position uses": "The final study position uses",
        "Following supervisor guidance, the present public-data evaluation is sufficient "
        "for this final report;": (
            "For the scope of this study, the present public-data evaluation is sufficient;"
        ),
        "(Ng, n.d.)": "(Ng, 2022)",
        "Ng, C. K. (n.d.).": "Ng, C. K. (2022).",
        "A separate TAPT step ablation": "A separate continued-pretraining step ablation",
    }
    for paragraph in document.paragraphs:
        for old, new in replacements.items():
            replace_text(paragraph, old, new)
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    for old, new in replacements.items():
                        replace_text(paragraph, old, new)

    # Complete the newly added public-dataset references with verified proceedings metadata.
    replace_text(
        find_paragraph(document, prefix="Andreou, C., Tsapatsoulis, N."),
        "2023 18th International Workshop on Semantic and Social Media Adaptation and "
        "Personalization (SMAP).",
        "In 2023 18th International Workshop on Semantic and Social Media Adaptation and "
        "Personalization (SMAP) (pp. 1-9). IEEE.",
    )
    replace_text(
        find_paragraph(document, prefix="Bu, J., Ren, L."),
        "Proceedings of the 2021 Conference of the North American Chapter of the Association "
        "for Computational Linguistics: Human Language Technologies.",
        "Proceedings of the 2021 Conference of the North American Chapter of the Association "
        "for Computational Linguistics: Human Language Technologies (pp. 2069-2079). "
        "Association for Computational Linguistics.",
    )
    replace_text(
        find_paragraph(document, prefix="Hellwig, N. C., Fehle, J."),
        "Proceedings of the 20th Conference on Natural Language Processing (KONVENS 2024).",
        "Proceedings of the 20th Conference on Natural Language Processing (KONVENS 2024) "
        "(pp. 123-133). Association for Computational Linguistics.",
    )
    replace_text(
        find_paragraph(document, prefix="Wu, C., Ma, B."),
        "Proceedings of the 2025 Conference on Empirical Methods in Natural Language "
        "Processing (EMNLP).",
        "Proceedings of the 2025 Conference on Empirical Methods in Natural Language "
        "Processing (EMNLP) (pp. 2530-2557). Association for Computational Linguistics.",
    )

    for table in document.tables:
        for row in table.rows:
            if not row.cells:
                continue
            if row.cells[0].text.strip().startswith("Kaggle Malaysia Restaurant Reviews"):
                replace_text(
                    row.cells[-1].paragraphs[0],
                    "Supports locked Path B after independent annotation; restaurant-heavy",
                    "Supports locked Path B after independent annotation; restaurant-heavy; "
                    "the source page states 'Data files © Original Authors,' so raw-data "
                    "redistribution rights require separate review",
                )

    # Abstracts state the main finding without implying approval of the report.
    replace_text(
        find_paragraph(document, prefix="Online tourism reviews are an important source"),
        "This is the final main model claim.",
        "This result is the study's main controlled model finding.",
    )
    replace_text(
        find_paragraph(document, prefix="Ulasan pelancongan dalam talian ialah"),
        "Ini ialah dapatan model utama yang terakhir.",
        "Keputusan ini ialah dapatan model terkawal utama kajian.",
    )
    english_abstract = find_paragraph(
        document, prefix="Online tourism reviews are an important source"
    )
    replace_text(
        english_abstract,
        "The final v2 controlled comparison uses the same leakage-safe split, tokenizer, "
        "output head, training protocol, and validation-tuned thresholds for both models.",
        "The final v2 controlled comparison uses the same grouped supervised split, tokenizer, "
        "output head, training protocol, and validation-tuned thresholds for both models.",
    )
    replace_text(
        english_abstract,
        "This result is the study's main controlled model finding.",
        "A retrospective audit found that 62 of the 475 controlled test rows had appeared as "
        "unlabelled text in the historical continued-pretraining corpus. On the 413 test rows "
        "without such a text match, the gain remained +0.0167, 95% CI [0.0038, 0.0298], with "
        "five of five seed wins. Reselecting thresholds on the 420 unmatched validation rows "
        "also retained a +0.0153 gain, 95% CI [0.0020, 0.0286]. These nested post-hoc checks "
        "show that matching test rows alone do not explain the full-split gain, but they do not "
        "replace fully exposure-free retraining.",
    )
    replace_text(
        english_abstract,
        "The complete v2 gate and topic pipeline performs strongly on the locked Path B mixed "
        "stream and native Malay held-out data, while the Round 10 complaint-only set still "
        "shows domain shift and label-specific transfer limits.",
        "The encoder advantage does not reproduce on the zero-match Path B or native Malay "
        "topic sets, although the complete v2 gate and topic pipeline improves selected "
        "operational metrics relative to earlier system generations. Round 10 still shows "
        "domain shift and label-specific transfer limits.",
    )

    malay_abstract = find_paragraph(
        document, prefix="Ulasan pelancongan dalam talian ialah"
    )
    replace_text(
        malay_abstract,
        "Keputusan ini ialah dapatan model terkawal utama kajian.",
        "Audit retrospektif mendapati bahawa 62 daripada 475 baris ujian terkawal pernah muncul "
        "sebagai teks tanpa label dalam korpus pralatihan lanjutan yang lebih lama. Pada 413 baris "
        "ujian tanpa padanan teks tersebut, peningkatan kekal +0.0167, dengan selang keyakinan "
        "95% [0.0038, 0.0298] dan kemenangan lima daripada lima benih. Pemilihan semula ambang "
        "pada 420 baris pengesahan tanpa padanan juga mengekalkan peningkatan +0.0153, dengan "
        "selang keyakinan 95% [0.0020, 0.0286]. Semakan pascahoc yang bertindih ini menunjukkan "
        "bahawa baris padanan sahaja tidak menerangkan peningkatan pada set penuh, tetapi semakan "
        "ini tidak menggantikan latihan semula yang bebas sepenuhnya daripada pendedahan.",
    )
    replace_text(
        malay_abstract,
        "Pipeline gate dan topik v2 memberi hasil yang kuat pada aliran Path B dan set bahasa "
        "Melayu asli, tetapi set Round 10 masih menunjukkan peralihan domain.",
        "Kelebihan pengekod tidak berulang pada set topik Path B atau bahasa Melayu asli yang "
        "tiada padanan teks, walaupun pipeline gate dan topik v2 yang lengkap menambah baik "
        "beberapa metrik operasi berbanding generasi sistem terdahulu. Set Round 10 masih "
        "menunjukkan peralihan domain.",
    )

    # Research logic: three problems, three questions, and three objectives.
    rewrite_prefix(
        document,
        "Three main research problems plus",
        "Three linked research problems motivate this study. Each problem maps to one "
        "research question and one research objective. Statistical validation, annotation "
        "quality, external checks, and software testing are cross-cutting controls rather "
        "than a separate fourth problem.",
    )
    rewrite_prefix(
        document,
        "The first problem is multilingual and code-mixed input.",
        "The first problem is reliable sentiment modelling under multilingual, code-mixed, "
        "and duplicate-prone input. Reviews appear in English, Chinese, Malay, and mixed "
        "text. A row-level split can place repeated text in both training and evaluation "
        "sets, while small language groups can be hidden by an overall score. This problem "
        "motivates the grouped sentiment benchmark and matched model comparison in RQ1 and RO1.",
    )
    rewrite_prefix(
        document,
        "The second problem is that sentiment alone is not actionable enough",
        "The second problem is the lack of a reliable multi-label complaint benchmark for "
        "this setting. Sentiment alone does not identify which service area needs action, "
        "and a single-label scheme cannot represent several valid issues in one review. "
        "A useful benchmark therefore needs explicit label boundaries, independent annotation, "
        "adjudication, leakage controls, and held-out public-source and native Malay evidence. "
        "This problem motivates RQ2 and RO2.",
    )
    rewrite_prefix(
        document,
        "The third problem is that single-label complaint modelling is too narrow",
        "The third problem is whether tourism-domain encoder adaptation produces a reliable "
        "gain after the task and data controls are fixed. A higher score from a changed split, "
        "head, or threshold cannot isolate the encoder effect. The proposed encoder must be "
        "compared with direct XLM-R-ML under the same multi-label head, split, loss, thresholds, "
        "and random seeds, and its behaviour must also be checked outside the controlled test. "
        "This problem motivates RQ3 and RO3.",
    )
    rewrite_prefix(
        document,
        "A cross-cutting methodological requirement applies",
        "The same methodological controls apply across all three problems. The study uses "
        "grouped split checks, multi-seed evaluation, paired bootstrap 95% confidence intervals, "
        "inter-annotator agreement, label-level error analysis, locked held-out data, and a "
        "tested prototype. These controls prevent a single favourable run from becoming the claim.",
    )
    rewrite_prefix(
        document,
        "This study closes three concrete gaps",
        "This study addresses five literature-level limitations through three connected research "
        "gaps. The five limitations concern Malaysian multilingual coverage, weak statistical "
        "validation, sentiment-only outputs, forced single-label complaint modelling, and limited "
        "end-to-end reproducibility. They are consolidated into leakage-controlled multilingual "
        "sentiment evaluation, reliable multi-label complaint benchmarking, and a matched "
        "assessment of tourism-domain encoder adaptation with an inspectable prototype.",
    )

    rq_intro = find_paragraph(document, prefix="This study seeks to answer")
    set_paragraph_text(
        rq_intro,
        "The aim of this study is to develop and rigorously evaluate a leakage-audited multilingual "
        "AI workflow that converts Malaysian tourism reviews into sentiment and actionable "
        "multi-label complaint evidence.",
    )
    insert_paragraph_after(
        rq_intro,
        "To achieve this aim, the study answers the following three research questions:",
    )
    rewrite_prefix(
        document,
        "RQ1.",
        "RQ1. How do classical TF-IDF baselines and multilingual transformer models, mBERT "
        "and XLM-R, compare on a leakage-safe grouped three-class sentiment benchmark of "
        "Malaysian tourism reviews?",
    )
    rewrite_prefix(
        document,
        "RQ2.",
        "RQ2. How can a reliable seven-label multi-label complaint benchmark be constructed "
        "for English, Chinese, Malay, and mixed Malaysian tourism reviews, and what annotation "
        "and leakage-control evidence supports it?",
    )
    rewrite_prefix(
        document,
        "RQ3.",
        "RQ3. Under a matched multi-label setup, does MY-TourXLM-R-ML v2 outperform direct "
        "XLM-R-ML on the controlled test, and how does the selected pipeline behave on locked "
        "public-source, native Malay, and external evaluation sets?",
    )
    rewrite_prefix(
        document,
        "RO1.",
        "RO1. To build a leakage-safe grouped sentiment benchmark from Malaysian tourism "
        "reviews and compare TF-IDF baselines with mBERT and XLM-R under matched evaluation.",
    )
    rewrite_prefix(
        document,
        "RO2.",
        "RO2. To define and validate a seven-label complaint codebook, construct and adjudicate "
        "the Path A resource, lock Path B for public-source held-out evaluation, add native Malay "
        "evidence, quantify blind pilot agreement, and enforce zero normalised-text overlap.",
    )
    rewrite_prefix(
        document,
        "RO3.",
        "RO3. To continue masked-language-model pretraining of XLM-R on a language-balanced "
        "tourism corpus, train MY-TourXLM-R-ML v2 and direct XLM-R-ML with matched settings, "
        "evaluate five seeds with paired bootstrap confidence intervals, and validate the "
        "selected two-stage pipeline on held-out data and in the prototype.",
    )
    rewrite_prefix(
        document,
        "This chapter defined three linked problems:",
        "This chapter defined three linked problems: leakage-safe multilingual sentiment "
        "modelling, reliable multi-label benchmark construction, and controlled evaluation "
        "of tourism-domain encoder adaptation with qualified robustness evidence. The next "
        "chapters connect each problem to one research question, one objective, and one evidence set.",
    )

    # Scope and model-method accuracy.
    rewrite_prefix(
        document,
        "Sentiment runs four models head-to-head:",
        "The sentiment task compares TF-IDF with LinearSVC, TF-IDF with MultinomialNB, mBERT, "
        "and XLM-R. The final complaint experiment compares direct XLM-R-ML with "
        "MY-TourXLM-R-ML v2. Both complaint models use seven independent sigmoid outputs and "
        "BCEWithLogitsLoss with training-set per-label positive weights. They also use the same "
        "validation-only per-label threshold rule. The supervised comparison therefore isolates "
        "the encoder-checkpoint difference, subject to the historical unlabelled-text exposure "
        "audit reported later.",
    )
    rewrite_prefix(
        document,
        "This study is positioned as a statistically validated applied NLP study",
        "This study is positioned as a statistically validated applied NLP study rather than "
        "a new transformer architecture proposal. Its contribution lies in a tourism-adapted "
        "multilingual encoder, a verified benchmark workflow, controlled baselines, recorded "
        "ablation and negative findings, qualified external evidence, and a reproducible "
        "Streamlit prototype.",
    )
    rewrite_prefix(
        document,
        "Three contributions follow from this design.",
        "Three contributions follow from this design. The first is empirical: a Malaysian "
        "multilingual benchmark workflow that combines grouped sentiment data, adjudicated "
        "Path A evidence, locked public-source Path B evaluation, native Malay expansion, and "
        "explicit leakage checks. The second is methodological: MY-TourXLM-R, an XLM-R encoder "
        "updated through 30,000-step continued masked-language-model pretraining on a balanced "
        "tourism-centred corpus, followed by a matched sigmoid multi-label head. The third is "
        "applied: a complete v2 gate and topic pipeline served through Streamlit and SQLite, "
        "supported by held-out evaluation, user evidence, and 44 integration checks.",
    )
    rewrite_prefix(
        document,
        "A directly parallel Southeast Asian study by Nawawi et al. (2024)",
        "A directly parallel Southeast Asian study by Nawawi et al. (2024) applies aspect-based "
        "sentiment analysis with zero-shot learning to 21,390 Tripadvisor reviews of attractions, "
        "hotels, and restaurants in Central Java, Indonesia. Their work confirms that tourism "
        "review mining in this region benefits from modern NLP pipelines. The present "
        "Malaysia-focused study extends this line of work with domain-adapted multilingual "
        "pretraining, a verified trilingual complaint-topic benchmark, and paired-bootstrap "
        "statistical validation. The fixed-prompt LLM runs remain exploratory historical "
        "comparisons and are not treated as a final contribution.",
    )

    rewrite_prefix(
        document,
        "This chapter walks through the literature",
        "This chapter reviews the literature that supports the methodology. It covers tourism "
        "review analytics, multilingual and code-mixed sentiment, transformer encoders, continued "
        "pretraining, complaint identification, multi-label annotation, exploratory LLM baselines, "
        "and statistical validation. Each section identifies what earlier work contributes and what "
        "remains unresolved for Malaysian multilingual tourism reviews.",
    )
    rewrite_prefix(
        document,
        "BERT (Devlin et al., 2019) changed how most NLP tasks are approached.",
        "BERT (Devlin et al., 2019) changed how most NLP tasks are approached because contextual "
        "representations model a token through its surrounding text (Smith, 2019). Multilingual BERT "
        "extends this approach to 104 languages with shared parameters. XLM-RoBERTa (Conneau et al., "
        "2020) is trained on more than two terabytes of web text covering 100 languages and performs "
        "strongly across many public cross-language benchmarks.",
    )
    rewrite_prefix(
        document,
        "The benchmark strength of XLM-R motivates",
        "The public benchmark strength of XLM-R motivates its use as the main multilingual backbone, "
        "but downstream rankings remain task dependent (Miah et al., 2024; Khan et al., 2025). This "
        "study therefore compares XLM-R with mBERT and classical TF-IDF baselines on the same grouped "
        "Malaysian tourism sentiment split. The study's own scores are reported only in Chapter 4.",
    )

    # Literature framing for continued pretraining and exploratory gateway baselines.
    rewrite_prefix(
        document,
        "The present study applies TAPT to multilingual Malaysian tourism reviews.",
        "The present study uses continued masked-language-model pretraining on a balanced "
        "tourism-centred corpus. Tourism reviews provide domain text, while Chinese and Malay "
        "Wikipedia sentences supplement languages for which enough in-domain text was not "
        "available. The procedure is therefore described as hybrid domain and task adaptation, "
        "not as pure TAPT. The resulting MY-TourXLM-R encoder is evaluated on the seven-label task.",
    )
    rewrite_prefix(
        document,
        "Recent NLP work shows that large language models can perform classification tasks zero-shot",
        "Recent NLP work shows that large language models can perform classification tasks "
        "without task-specific labelled training examples (Brown et al., 2020; OpenAI, 2023). "
        "Such zero-shot results can provide an exploratory reference for a supervised study. "
        "Fine-tuned smaller multilingual encoders can still be more suitable when reproducible "
        "task control and lower inference cost are required (Bucher & Martini, 2024).",
    )
    rewrite_prefix(
        document,
        "The present study includes both gpt-5.4-mini",
        "The historical Round 4 study includes two gateway-labelled endpoints, gpt-5.4-mini "
        "and gpt-5.5, as fixed-prompt exploratory baselines. They were accessed through a "
        "third-party OpenAI-compatible gateway. The official upstream model identity cannot be "
        "independently verified from the local evidence. Parameter names follow the official API "
        "documentation (OpenAI, 2026), but API compatibility does not establish model provenance. "
        "Results are therefore limited to the recorded gateway labels, fixed prompt, label set, "
        "split, and settings; they are not part of the final v2 inferential comparison.",
    )
    rewrite_prefix(
        document,
        "Reimers and Gurevych (2018) and Dodge et al. (2019) show",
        "Reimers and Gurevych (2018) and Dodge et al. (2019) show that single-run NLP results "
        "can vary across random seeds. The main matched complaint comparisons in this study use "
        "five seeds and row-aligned paired bootstrap confidence intervals. Pilot, operational, "
        "and cross-generation analyses that use only seed 42 are marked separately. Experimental "
        "stage-gating rules were defined in code before the next stage and are reported as "
        "predefined decision rules, not as a public preregistration.",
    )
    rewrite_prefix(
        document,
        "The comparison shows that previous tourism and hospitality review studies",
        "The comparison shows that earlier tourism and hospitality work mainly addresses "
        "sentiment, aspect sentiment, rating prediction, or general complaint detection. Public "
        "datasets such as ASAP (Bu et al., 2021), M-ABSA (Wu et al., 2025), GERestaurant "
        "(Hellwig et al., 2024), and HRAST (Andreou et al., 2023) are useful benchmarks, but none "
        "uses the same Malaysian multilingual seven-label complaint task; M-ABSA includes "
        "Indonesian but not Malay. The Kaggle Malaysia Restaurant Review Datasets (Ng, 2022) are "
        "geographically relevant and support Path B, but their raw reviews have no verified "
        "complaint labels. The thesis therefore compares dataset attributes rather than F1 scores. "
        "A distributable derived benchmark remains separate future release work because source "
        "licence, privacy, and documentation checks are still required.",
    )
    rewrite_prefix(
        document,
        "A common gap in tourism sentiment research is the absence of an interpretation layer",
        "A common gap in tourism sentiment research is the absence of an interpretation layer "
        "between a sentiment label and a management action. The wider computational linguistics "
        "literature treats complaint identification as a task distinct from sentiment. "
        "Preotiuc-Pietro et al. (2019) introduce an English complaint dataset across nine domains. "
        "They reach F1 around 0.79 with neural classifiers. Jin and Aletras (2020) improve this "
        "baseline with transformer-based architectures. They reach macro-F1 around 0.87 on English "
        "social media data. Jin and Aletras (2021) further enrich the task with a four-level "
        "severity taxonomy. They achieve 0.557 macro-F1 for four-level complaint severity "
        "classification and up to 0.882 macro-F1 for binary complaint detection in a multi-task setting.",
    )
    rewrite_prefix(
        document,
        "Second, many tourism NLP studies report only one accuracy score",
        "Second, many tourism NLP studies reviewed here report only one accuracy score from one "
        "training run. Reimers and Gurevych (2018) and Dodge et al. (2019) show that single-run "
        "NLP scores can change across random seeds, so one run provides weak evidence for a small "
        "difference. Most studies in this review do not report seed variance, paired bootstrap "
        "confidence intervals, audit-set robustness, inter-annotator agreement, and error analysis "
        "together.",
    )
    rewrite_prefix(
        document,
        "The literature reviewed in this chapter shows progress",
        "The literature reviewed in this chapter shows progress in tourism review mining, "
        "multilingual sentiment analysis, transformer modelling, complaint identification, "
        "multi-label classification, and statistical validation. Five literature-level limitations "
        "remain. Sections 2.11 and 2.12 consolidate them into the three connected research gaps "
        "that define this study.",
    )
    rewrite_prefix(
        document,
        "Fourth, single-label complaint formulations fail on real Malaysian reviews",
        "Fourth, single-label complaint formulations are inadequate for reviews that contain more "
        "than one issue. The Round 4 error analysis shows that 46% of sampled model errors are true "
        "multi-label content forced into one slot. Multi-label classification is well established "
        "(Han et al., 2023), but the reviewed literature does not provide a directly matched, "
        "verified Malaysian tourism complaint benchmark.",
    )
    rewrite_prefix(
        document,
        "Fifth, most published tourism NLP studies fail to connect",
        "Fifth, the reviewed tourism NLP studies rarely connect data preparation, model prediction, "
        "statistical validation, database storage, software testing, and a user-facing prototype "
        "within one inspectable pipeline. This missing connection limits reproducibility and "
        "operational evaluation.",
    )
    rewrite_prefix(
        document,
        "Pulling the literature together:",
        "The five literature-level limitations consolidate into three connected research gaps. "
        "First, Malaysian multilingual and code-mixed reviews need a leakage-controlled benchmark "
        "with language-aware reporting. Second, actionable complaint analysis needs a verified "
        "multi-label task rather than sentiment alone or one forced topic. Third, encoder adaptation "
        "needs matched multi-seed statistical evaluation, qualified held-out evidence, and an "
        "inspectable deployment path. These three gaps map directly to the three research questions "
        "and objectives used in Chapter 3.",
    )

    # Methodological details verified against the training scripts and evidence files.
    rewrite_prefix(
        document,
        "This chapter describes the research methodology.",
        "This chapter describes the research design, data sources, preprocessing, models, annotation "
        "protocol, statistical validation, error analysis, prototype, and evaluation strategy. The "
        "method maps the five literature-level limitations in Chapter 2 into three connected research "
        "gaps, three research questions, and three research objectives.",
    )
    rewrite_prefix(
        document,
        "Every neural complaint-topic comparison runs five seeds",
        "The main matched complaint comparison runs five seeds (13, 42, 77, 123, and 3407) "
        "on the same train, validation, and test split, with the same tokenizer, loss, and "
        "validation-only threshold rule. Results are reported as mean ± SD. A row-aligned paired "
        "bootstrap with 1,000 resamples estimates the two-sided 95% confidence interval for the "
        "macro-F1 difference. A significant-improvement claim requires the entire interval to be "
        "above zero. Historical single-run, seed-42 operational, and exploratory LLM results are "
        "reported separately and are not treated as five-seed evidence.",
    )
    rewrite_prefix(
        document,
        "TF-IDF + LinearSVC is the primary classical baseline.",
        "TF-IDF with LinearSVC is the primary classical baseline. The vectorizer is fitted only "
        "on training text and uses word unigrams and bigrams, minimum document frequency 2, a "
        "100,000-feature limit, lowercase conversion, and sublinear term frequency. The same "
        "training features are used for the MultinomialNB reference.",
    )
    replace_text(
        find_paragraph(document, prefix="XLM-R (xlm-roberta-base) and mBERT"),
        "per device batch size",
        "per-device batch size",
    )
    rewrite_prefix(
        document,
        "After backbone selection, two enhancement variants are evaluated",
        "Two historical sentiment enhancement variants were evaluated on the superseded row-level "
        "split: LAMS-mBERT and an LAMS-XLM-R language-embedding variant previously described as "
        "LangGate. They were development experiments, not final grouped-benchmark models. Their "
        "single-run historical results are reported in Section 4.10 so that the method is not left "
        "without an outcome; they are not used to answer RQ1.",
    )
    rewrite_prefix(
        document,
        "The complaint topic task includes the earlier Round 4 single-label models",
        "The complaint topic task separates historical single-label development experiments from "
        "the final v2 multi-label comparison. The historical TF-IDF, transformer, domain-aware, "
        "focal-loss, hard-vote, and fixed-prompt runs use superseded Round 4 protocols and are "
        "summarised in Section 4.10. They provide development and negative evidence only. The final "
        "comparison uses direct v2 XLM-R-ML and MY-TourXLM-R-ML v2 with the same seven-label sigmoid "
        "head, v2 data, tokenizer, training protocol, validation thresholds, and five seeds.",
    )
    rewrite_prefix(
        document,
        "gpt-5.4-mini, accessed through",
        "gpt-5.4-mini, the endpoint label exposed by a third-party OpenAI-compatible gateway, "
        "with temperature 0, max_tokens 10, and the fixed prompt in Appendix B.",
    )
    rewrite_prefix(
        document,
        "gpt-5.5 with reasoning_effort=high",
        "gpt-5.5 with reasoning_effort=high, the endpoint label exposed by the same gateway, "
        "with the same prompt and max_tokens 200 to provide sufficient response budget. A "
        "deterministic regular expression extracts the final label.",
    )
    rewrite_prefix(
        document,
        "MY-TourXLM-R: XLM-R after task-adaptive pretraining",
        "MY-TourXLM-R: XLM-R after continued masked-language-model pretraining on a "
        "150,000-sentence balanced tourism-centred corpus. The architecture and tokenizer are "
        "unchanged; only the encoder weights are updated.",
    )
    rewrite_prefix(
        document,
        "Earlier single-label models use the settings reported",
        "Earlier single-label models use the settings reported for Round 4. The final v2 "
        "multi-label comparison uses AdamW, learning rate 2e-5, weight decay 0.01, maximum "
        "sequence length 256, up to 12 epochs, early-stopping patience 3, and seeds 13, 42, 77, "
        "123, and 3407. Each label uses BCEWithLogitsLoss with a positive weight equal to the "
        "training-set negative count divided by the positive count. Per-label thresholds are "
        "selected only on validation data from 0.15 to 0.85 in steps of 0.05, then frozen. "
        "XLM-R-ML and MY-TourXLM-R-ML v2 otherwise use identical supervised settings.",
    )
    rewrite_prefix(
        document,
        "The multi-label models use per-label thresholds selected",
        "The multi-label models use per-label thresholds selected on validation data only. Each "
        "label threshold is searched from 0.15 to 0.85 in steps of 0.05 by validation F1. If all "
        "seven scores fall below their thresholds, the highest-scoring topic is retained because "
        "the topic model receives complaint rows. The separate no-complaint gate handles mixed "
        "deployment streams. No test, Path B, native Malay held-out, audit, or Round 10 label is "
        "used to tune these rules.",
    )
    rewrite_prefix(
        document,
        "The important difference is the encoder.",
        "The important difference is the encoder. XLM-R-ML uses xlm-roberta-base. "
        "MY-TourXLM-R-ML v2 uses MY-TourXLM-R after 30,000-step continued masked-language-model "
        "pretraining on the balanced tourism-centred corpus. The supervised design keeps the "
        "architecture, head, split, and training settings matched. A retrospective unlabelled-text "
        "exposure audit, reported in Sections 3.6.1 and 4.4, qualifies the encoder comparison.",
    )
    rewrite_prefix(
        document,
        "Figure 3.1 summarises the final v2 controlled comparison.",
        "Figure 3.1 summarises the final v2 supervised comparison. It does not claim a new "
        "transformer block. XLM-R-ML and MY-TourXLM-R-ML v2 use the same task, grouped split, "
        "tokenizer, sigmoid head, validation-only decision rule, and five-seed evaluation. At the "
        "supervised stage, only the encoder checkpoint differs. The historical continued-pretraining "
        "exposure and sensitivity analysis are reported separately rather than hidden inside the figure.",
    )
    rewrite_prefix(
        document,
        "XLM-R + Focal Loss:",
        "XLM-R + Focal Loss: standard XLM-R trained with focal loss (gamma = 2; Lin et al., "
        "2017) instead of weighted cross-entropy.",
    )

    heading = find_paragraph(document, exact="3.6 MY-TourXLM-R: Task-Adaptive Pretraining")
    set_paragraph_text(heading, "3.6 MY-TourXLM-R: Continued Masked-Language-Model Pretraining")
    set_paragraph_text(
        find_paragraph(document, exact="3.6.1 TAPT Corpus"),
        "3.6.1 Balanced Continued-Pretraining Corpus",
    )
    set_paragraph_text(
        find_paragraph(document, exact="3.6.2 MLM Continual Pretraining"),
        "3.6.2 Continued Masked-Language-Model Pretraining",
    )
    rewrite_prefix(
        document,
        "TAPT is motivated by the distributional mismatch",
        "Continued masked-language-model pretraining addresses the distributional mismatch "
        "between xlm-roberta-base pretraining data and Malaysian tourism reviews. The balanced "
        "corpus combines tourism review text with Chinese and Malay Wikipedia supplementation. "
        "The procedure is therefore a hybrid domain and task adaptation stage. MY-TourXLM-R "
        "retains the original tokenizer and architecture while updating the encoder weights.",
    )
    rewrite_prefix(
        document,
        "The TAPT corpus is constructed from publicly available",
        "The continued-pretraining corpus is constructed from publicly accessible tourism review "
        "sources and language supplementation. It contains 50,000 sentences per language for "
        "English, Chinese, and Malay-related text, plus 2,000 validation sentences per language. "
        "Chinese and Malay tourism reviews were insufficient after deduplication and filtering, "
        "so the study supplements them with the 2023-11-01 Chinese and Malay Wikipedia dumps. "
        "All sources are used under their source terms for local academic analysis. The project "
        "does not redistribute the raw third-party text as part of this thesis.",
    )
    rewrite_prefix(
        document,
        "A strict eval leakage filter removes any TAPT corpus sentence",
        "The continued-pretraining corpus was frozen before the final v2 benchmark was built. "
        "Its build-stage filter removed normalised-text matches to evaluation rows that existed "
        "at that time, but it could not exclude later-created v2 rows. A retrospective exact and "
        "punctuation-insensitive normalised-text audit found matches for 62 of 475 topic test rows "
        "(13.05%), 56 of 476 topic validation rows (11.76%), and 72 of 536 gate test rows (13.43%) "
        "in the continued-pretraining train or validation corpus. Path B had 0 of 789 matches, and "
        "the native Malay topic and gate held-out sets had 0 of 131 and 0 of 150 matches. This is "
        "unlabelled masked-language-model exposure, not supervised label leakage, but it is "
        "asymmetric because only MY-TourXLM-R uses the continued-pretrained encoder.",
    )
    exposure_method = insert_paragraph_after(
        find_paragraph(document, prefix="The continued-pretraining corpus was frozen"),
        "The study therefore adds two post-hoc sensitivity checks without retraining or using "
        "test labels for tuning. The first keeps the original validation-selected thresholds and "
        "evaluates only the 413 controlled test rows with no corpus match. The second reselects "
        "per-label thresholds from the 420 validation rows with no corpus match and applies them "
        "to the same 413 test rows. The saved checkpoints and early-stopping decisions still come "
        "from the full original validation split, so these checks do not constitute fully "
        "exposure-free retraining.",
    )
    exposure_method.style = document.styles["Normal"]
    rewrite_prefix(
        document,
        "MY-TourXLM-R is initialised from xlm-roberta-base.",
        "MY-TourXLM-R is initialised from xlm-roberta-base and continues masked language modelling "
        "for 30,000 steps. The setup uses mlm_probability 0.15, maximum sequence length 256, "
        "per-device batch size 8, gradient accumulation 4, AdamW, and FP16 on a Colab GPU. The "
        "validation MLM loss decreases from 2.193 to 1.909. This 13% within-run reduction shows "
        "that the encoder fitted the continued-pretraining corpus; it is not compared numerically "
        "with MLM losses reported by other studies.",
    )
    rewrite_prefix(
        document,
        "For every neural complaint topic model, five fine-tuning seeds are run",
        "For the main matched complaint comparison, five fine-tuning seeds run on the same split. "
        "The study reports mean ± SD and uses a row-aligned paired bootstrap with 1,000 resamples "
        "to estimate the 95% confidence interval for macro-F1 difference (B - A) "
        "(Berg-Kirkpatrick et al., 2012; Koehn, 2004). Language and domain breakdowns are "
        "reported where support is sufficient. A significant-improvement claim is made only "
        "when the interval excludes zero.",
    )
    rewrite_prefix(
        document,
        "A preregistered decision rule is used",
        "Predefined and documented stage-gating rules determine whether an experiment is extended. "
        "For example, the sentiment-transfer experiment is triggered only when the complaint "
        "adaptation result meets the thresholds encoded in paired_bootstrap_ci.py. These rules "
        "were recorded in code before the next phase. They are not described as a public preregistration.",
    )
    rewrite_prefix(
        document,
        "The controlled element of the design is what is not changed.",
        "The controlled element is what remains fixed. XLM-R-ML and MY-TourXLM-R-ML v2 use the "
        "same XLM-R architecture, tokenizer, sigmoid head, BCE loss, grouped split, validation "
        "threshold rule, and five seeds. The changed factor is the encoder checkpoint produced "
        "by continued masked-language-model pretraining. The historical corpus exposure and its "
        "post-hoc sensitivity checks define a validity boundary, while held-out, external, "
        "annotation, user, and software evidence define the limits and deployment value of the result.",
    )

    rewrite_prefix(
        document,
        "The final benchmark grows from the earlier Round 5 multi-label work.",
        "The final v2 benchmark combines three supervised sources with different roles. Path A "
        "provides newly adjudicated records from the verified Round 4 pool. Round 11 legacy gold "
        "preserves earlier adjudicated multi-label records after hash-based deduplication. The native "
        "Malay expansion adds newly reviewed Google Play text. Path B remains a permanently held-out "
        "public-source stream and is not merged into the controlled train, validation, or test split.",
    )
    rewrite_prefix(
        document,
        "Path A contains 2,086 records",
        "Path A contains 2,086 adjudicated candidates. Language QA excludes one Dutch review, "
        "leaving a 2,085-row trilingual gate core and 1,824 complaint rows for topic modelling. "
        "The native Malay collection contains 697 candidates: 692 strict Malay and five mixed. "
        "The strict Malay records are allocated as 482 training candidates, 150 permanently held-out "
        "gate records, and 60 locked reserve records; the topic task uses the complaint subsets of "
        "363 training and 131 held-out rows. The final topic benchmark contains 3,534 rows split as "
        "2,583/476/475, and the final gate benchmark contains 4,060 rows split as 2,987/537/536. "
        "Normalised-text overlap across each supervised train, validation, and test split is zero.",
    )

    source_asset_table = find_table_by_headers(
        document, ("Data asset", "Rows", "Purpose / control")
    )
    source_composition_table = insert_table_after(
        document,
        source_asset_table,
        (
            "Benchmark / subset",
            "Path A core",
            "Round 11 legacy",
            "Native Malay",
            "Total / role",
        ),
        [
            (
                "Topic benchmark",
                "1,824",
                "1,347",
                "363",
                "3,534; train/validation/test = 2,583/476/475",
            ),
            (
                "Gate benchmark",
                "2,085",
                "1,493",
                "482",
                "4,060; train/validation/test = 2,987/537/536",
            ),
            (
                "Topic controlled test",
                "273",
                "202",
                "0",
                "475; 42.5% comes from Round 11 legacy gold",
            ),
            (
                "Gate controlled test",
                "313",
                "223",
                "0",
                "536; controlled gate evaluation",
            ),
            (
                "Native Malay topic held-out",
                "0",
                "0",
                "131",
                "Evaluation only; excluded from tuning",
            ),
            (
                "Native Malay gate held-out",
                "0",
                "0",
                "150",
                "Evaluation only; excluded from tuning",
            ),
        ],
    )
    source_caption = document.add_paragraph(
        "Table 3.3: Final v2 benchmark source composition.", style="Caption"
    )
    source_caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
    source_caption.paragraph_format.keep_with_next = True
    source_caption.paragraph_format.first_line_indent = Cm(0)
    source_composition_table._tbl.addprevious(source_caption._p)

    source_note = document.add_paragraph(
        "Note. Counts describe the final supervised benchmark after language QA and hash-based "
        "deduplication. Path B is a separate 789-row held-out stream and is therefore not included "
        "in these controlled benchmark totals."
    )
    source_note.alignment = WD_ALIGN_PARAGRAPH.LEFT
    source_note.paragraph_format.line_spacing = 1.0
    source_note.paragraph_format.first_line_indent = Cm(0)
    source_note.paragraph_format.space_before = Pt(3)
    source_note.paragraph_format.space_after = Pt(6)
    set_paragraph_font(source_note, 9, italic=True)
    source_composition_table._tbl.addnext(source_note._p)

    # Data provenance and public-source boundary, inserted before preprocessing.
    preprocessing_heading = find_paragraph(document, exact="3.3 Data Preprocessing")
    provenance_1 = preprocessing_heading.insert_paragraph_before(
        "Path A relabels previously verified Round 4 records under the revised multi-label codebook. "
        "Path B comes from the public Kaggle Malaysia Restaurant Review Datasets (Ng, 2022), whose "
        "local source files contain 222,020 Google Reviews records and 139,764 TripAdvisor records. "
        "After independent annotation, adjudication, scope exclusions, and leakage checks, 789 "
        "unique rows were frozen for evaluation only. Its language profile is 682 English, 102 "
        "Malay, four mixed, and one Chinese row. The Chinese row is a no-complaint case, so Path B "
        "does not support a Chinese topic-generalisation claim."
    )
    provenance_2 = preprocessing_heading.insert_paragraph_before(
        "The native Malay resource was collected from public Google Play reviews of Malaysian "
        "travel and transport applications on 6 August 2026. Human review retained 692 strict "
        "Malay and five mixed records. Training and held-out application groups are disjoint. "
        "No private company dataset is used. Raw source text remains local, and the thesis reports "
        "coded or aggregate evidence. Any later public release of a derived benchmark requires a "
        "separate platform-licence, privacy, and documentation review."
    )
    for paragraph in (provenance_1, provenance_2):
        paragraph.style = document.styles["Normal"]

    rewrite_prefix(
        document,
        "To characterise residual model errors, a stratified random sample of 50 errors is drawn.",
        "The historical Round 4 single-label diagnosis draws a stratified sample of 50 test errors "
        "from the MY-TourXLM-R five-seed majority-vote predictions. It stratifies by language and "
        "gold class and prioritises errors that remain stable across seeds. This analysis motivated "
        "the later multi-label reformulation; it is not presented as the error distribution of the "
        "final v2 model.",
    )

    # Current metric-based analysis complements the historical E1-E6 sample.
    e6 = find_paragraph(document, prefix="E6:")
    current_error = insert_paragraph_after(
        e6,
        "The historical 50-row coding and the final v2 analysis use different evidence. Section "
        "4.10 reports the E1-E6 counts for Round 4. For final v2, the report uses per-label precision, "
        "recall, F1, and support on controlled and external data rather than retroactively assigning "
        "the same six mutually exclusive categories. This exposes weak labels without implying that "
        "the historical error proportions still apply.",
    )
    current_error.style = document.styles["Normal"]

    # Prototype testing and user-study method are separated.
    prototype_heading = find_paragraph(document, exact="3.10 Software Prototype and Testing")
    set_paragraph_text(prototype_heading, "3.10 Software Prototype, User Study, and Testing")
    insert_paragraph_after(
        prototype_heading,
        "3.10.1 Prototype and Integration Testing",
        style="Heading 3",
    )
    rewrite_prefix(
        document,
        "A Streamlit prototype with a local SQLite database serves",
        "A Streamlit prototype with a local SQLite database serves the final workflow. The v2 "
        "gate uses BCEWithLogitsLoss with a training-set positive weight. Its decision threshold "
        "is selected on validation data from 0.10 to 0.90 in steps of 0.025 by complaint F1. "
        "Complaint-like reviews then pass to the v2 MY-TourXLM-R-ML topic model. The 44-check "
        "integration suite covers checkpoints, tokenizers, default paths, legal score ranges, "
        "UTF-8 English, Chinese, Malay and mixed input, positive-review routing, database and "
        "feedback operations, compilation, and Streamlit HTTP readiness.",
    )
    evaluation_heading = find_paragraph(document, exact="3.11 Evaluation Strategy")
    user_heading = evaluation_heading.insert_paragraph_before("3.10.2 Prototype User Study")
    user_heading.style = document.styles["Heading 3"]
    user_method_1 = evaluation_heading.insert_paragraph_before(
        "The prototype user study uses a convenience sample of 34 coded participants. The "
        "reported roles include tourism and hospitality students, tourism staff, hotel managers, "
        "restaurant and hostel operators, and one tourism lecturer or researcher. Participants "
        "first select complaint labels for review cases, inspect the model output, and then rate "
        "the reasonableness and usefulness of that output. A separate questionnaire contains six "
        "items on a 1-to-5 Likert scale covering label clarity, multi-label usefulness, management "
        "response usefulness, dashboard ease of use, response time, and willingness to use or recommend."
    )
    user_method_2 = evaluation_heading.insert_paragraph_before(
        "The consolidated evidence contains 34 questionnaire records and 160 task judgements; "
        "14 participants completed all ten review cases. Questionnaire and task results are "
        "therefore analysed separately. The study reports mean, sample SD, median, participant-model "
        "exact label-set agreement, and anonymised themes from open comments. This is an exploratory "
        "usability evaluation, not a representative survey of the tourism sector and not an "
        "independent estimate of model accuracy. The user study evaluated the earlier Round 11 "
        "prototype generation; the interface, workflow, and multi-label output format remain the "
        "same in the v2 deployment. Before participation, each participant received a privacy and "
        "consent statement that explained the study purpose, voluntary participation, the right to "
        "stop, participant coding, and non-collection of sensitive personal data. Continuing with "
        "the task and questionnaire indicated consent; names were not recorded in the analysis files."
    )
    for paragraph in (user_method_1, user_method_2):
        paragraph.style = document.styles["Normal"]

    # Results and discussion answer each research question explicitly.
    rewrite_prefix(
        document,
        "The final study position uses the v2 generation",
        "The final study position uses the v2 generation for both the main research model and "
        "the deployed pipeline. The controlled five-seed comparison supports the main model claim. "
        "The prototype uses the complete seed-42 v2 gate and v2 topic checkpoints after integration "
        "testing. Round 9 and Round 11 remain development history, not the final comparison.",
    )
    neutral_result = insert_paragraph_after(
        find_paragraph(document, prefix="XLM-R has the highest five-seed mean"),
        "The aggregate score hides a class-level weakness. Neutral F1 is 0.2404 for XLM-R, "
        "0.2018 for mBERT, 0.1062 for TF-IDF with LinearSVC, and 0.0000 for TF-IDF with "
        "MultinomialNB. Positive and negative performance therefore supports most of the "
        "three-class result, while neutral sentiment remains unresolved.",
    )
    neutral_result.style = document.styles["Normal"]
    rewrite_prefix(
        document,
        "The final controlled result compares MY-TourXLM-R-ML v2",
        "The final controlled result compares MY-TourXLM-R-ML v2 with XLM-R-ML on the same "
        "grouped supervised v2 split and five random seeds. Both models use the same tokenizer, "
        "sigmoid head, supervised settings, and validation-selected thresholds. The comparison "
        "therefore tests the two encoder checkpoints under matched supervised conditions, subject "
        "to the historical unlabelled-text exposure disclosed in Section 3.6.1.",
    )
    rewrite_prefix(
        document,
        "XLM-R has the highest five-seed mean",
        "Table 4.2 reports per-seed means and standard deviations. XLM-R has the highest five-seed "
        "mean and wins against mBERT in all five matched seeds. It also has the highest "
        "language-specific mean macro-F1 for English, Chinese, Malay, and mixed text. Table 4.3 "
        "uses aligned five-seed ensemble predictions instead of the per-seed means. Its paired "
        "bootstrap interval crosses zero, so the evidence supports a stable numerical advantage, "
        "not a statistically significant XLM-R improvement over mBERT.",
    )
    rewrite_prefix(
        document,
        "MY-TourXLM-R-ML v2 reaches macro-F1 0.7122",
        "MY-TourXLM-R-ML v2 reaches macro-F1 0.7122, compared with 0.6924 for XLM-R-ML. "
        "The difference is +0.0198 and the paired bootstrap 95% confidence interval is "
        "[0.0074, 0.0322]. The interval does not cross zero, and all five seeds favour v2. "
        "The full-test difference is statistically significant under the paired bootstrap and "
        "the original evaluation protocol.",
    )
    controlled_sensitivity = insert_paragraph_after(
        find_paragraph(document, prefix="MY-TourXLM-R-ML v2 reaches macro-F1 0.7122"),
        "The retrospective exposure audit qualifies this result but does not remove it. On the "
        "413 controlled test rows with no normalised-text match to either continued-pretraining "
        "corpus split, XLM-R-ML reaches 0.6854 and MY-TourXLM-R-ML reaches 0.7021. The difference "
        "is +0.0167, the 95% interval is [0.0038, 0.0298], and all five seeds favour MY-TourXLM-R. "
        "When per-label thresholds are reselected using only the 420 unmatched validation rows, "
        "the same 413 test rows give 0.6881 versus 0.7033, a +0.0153 difference with 95% interval "
        "[0.0020, 0.0286] and five of five wins. These are nested post-hoc sensitivity analyses of "
        "the same 413 test rows, not independent replications. They show that matching test rows "
        "alone do not explain the gain, but the historical checkpoint and early-stopping selection "
        "still use the full validation split.",
    )
    controlled_sensitivity.style = document.styles["Normal"]
    practical_effect = insert_paragraph_after(
        controlled_sensitivity,
        "The exposure-filtered effect is modest in practical size: +0.0167 macro-F1 after 30,000 "
        "continued-pretraining steps. Continued pretraining is a one-time training cost and does not "
        "add a new inference block, parameter head, or tokenizer, so the downstream inference path "
        "remains the same size as direct XLM-R-ML. The study did not benchmark GPU energy or total "
        "training cost, and the encoder advantage does not reproduce on Path B or native Malay. The "
        "result therefore supports a controlled domain-adaptation effect, not a claim that the extra "
        "pretraining is always operationally cost-effective.",
    )
    practical_effect.style = document.styles["Normal"]
    language_boundary = insert_paragraph_after(
        practical_effect,
        "The controlled topic test contains 367 English, 75 Chinese, 27 Malay-related, five mixed, "
        "and one strict Malay row, but it contains no row from the new native Malay expansion. It "
        "therefore cannot support a meaningful native-Malay-specific claim. The separate 131-row "
        "native Malay topic held-out set is the primary Malay evaluation and is reported in Section 4.5.",
    )
    language_boundary.style = document.styles["Normal"]
    rewrite_prefix(
        document,
        "The user study evaluates whether the prototype output is understandable",
        "The user study evaluates whether the prototype output is understandable and useful; it "
        "does not estimate predictive accuracy. The 34 questionnaire records show high ratings for "
        "label clarity, multi-label usefulness, and willingness to use or recommend. The 160 task "
        "judgements give a lower mean model-reasonableness score of 3.819 out of 5 and an exact "
        "participant-model label-set agreement of 0.500. These results show practical interest but "
        "also confirm that difficult cases still need confidence cues and human review. The study "
        "used the earlier Round 11 prototype generation; the interface, workflow, and output format "
        "are unchanged in v2.",
    )
    rewrite_prefix(
        document,
        "Robustness evidence is reported separately from the main controlled claim.",
        "Robustness evidence is reported separately from the main controlled claim. On the "
        "zero-match Path B complaint subset, the architecture comparison is 0.6510 for XLM-R-ML "
        "and 0.6318 for MY-TourXLM-R-ML, a -0.0192 difference with 95% interval "
        "[-0.0628, 0.0196] and two of five MY seed wins. The point estimate favours the baseline, "
        "although the interval crosses zero; micro-F1, subset accuracy, and hamming loss favour "
        "MY-TourXLM-R. On the zero-match native Malay complaint set, supported macro-F1 is "
        "0.5894 for XLM-R-ML and 0.5674 for MY-TourXLM-R-ML, a -0.0219 difference with 95% interval "
        "[-0.0482, 0.0406] and one of five MY seed wins. This is no architecture advantage on the "
        "small, highly imbalanced set. Separately, native Malay data augmentation improves "
        "micro-F1, exact matching, and hamming loss, and the complete two-stage v2 pipeline "
        "improves selected operational metrics. Architecture, data, gate, and pipeline effects "
        "are therefore reported as different comparisons.",
    )
    rewrite_prefix(
        document,
        "The deployment decision uses several evidence sets.",
        "The deployment decision uses several evidence sets. Complete v2 is stronger than the "
        "earlier Round 11 pipeline on Path B, native Malay, and controlled rows unseen by the old "
        "pipeline. Of 536 rebuilt controlled rows, 398 occur in the historical Round 11 topic or "
        "gate training and validation data. Cross-generation comparisons therefore use only 138 "
        "rows unseen by both components. This restriction does not affect the within-v2 supervised "
        "comparison because both v2 models use the same grouped split; historical "
        "continued-pretraining exposure is audited separately. A v2 gate and Round 11 topic hybrid "
        "was rejected because it removed much of the native Malay benefit. Round 10 remains an "
        "external weakness.",
    )

    ablation_caption = find_paragraph(
        document, exact="Table 4.12: Ablation and negative findings."
    )
    ablation_heading = ablation_caption.insert_paragraph_before(
        "4.10 Historical Baselines, Ablation, and Residual Error Analysis"
    )
    ablation_heading.style = document.styles["Heading 2"]
    set_paragraph_text(
        ablation_caption,
        "Table 4.12: Historical baselines, ablation, and negative findings.",
    )

    ablation_result_table = find_table_by_headers(
        document, ("Experiment", "Purpose", "Observed result", "Final decision")
    )
    historical_error = document.add_paragraph(
        "The historical Round 4 50-error analysis assigns 4 errors to E1 ambiguous boundary "
        "(8%), 23 to E2 true multi-label content (46%), one to E3 language-specific expression "
        "(2%), 21 to E4 likely annotation error (42%), none to E5 model bias, and one to E6 other "
        "(2%). This distribution explains the move away from forced single-label prediction. It is "
        "historical diagnostic evidence and is not claimed as the error distribution of final v2."
    )
    historical_error.style = document.styles["Normal"]
    ablation_result_table._tbl.addnext(historical_error._p)
    v2_error = document.add_paragraph(
        "On the final v2 controlled test, five-seed mean per-label F1 and support are: food 0.7730 "
        "(152), service 0.6959 (78), facility_condition 0.7898 (122), cleanliness 0.7689 (112), "
        "value 0.8287 (118), location_access 0.6995 (47), and other 0.4297 (34). The residual "
        "weakness is concentrated most clearly in other, while service and location_access also "
        "remain below the stronger operational labels. Round 10 adds a different failure pattern: "
        "recall falls for food, facility_condition, location_access, and value, including value with "
        "support 111. Final v2 error interpretation is therefore label- and distribution-specific."
    )
    v2_error.style = document.styles["Normal"]
    historical_error._p.addnext(v2_error._p)

    rewrite_prefix(
        document,
        "The ablation results explain why the final system does not add",
        "The ablation and negative findings explain why the final system keeps a simple matched "
        "encoder design. Threshold calibration and longer training helped selected metrics but did "
        "not solve external transfer. Symbolic cues, label-correlation modelling, domain-gated and "
        "focal-loss variants, and the cross-generation hybrid did not provide a statistically "
        "supported reason to "
        "replace complete v2. These experiments test specific alternatives; the exploratory fixed-prompt "
        "LLM baselines are reported separately and are not described as ablations.",
    )
    rewrite_prefix(
        document,
        "The cue feature model showed a positive pilot trend",
        "The cue feature model showed a positive pilot trend, but its five-seed difference was not "
        "statistically significant under the paired bootstrap. The label-correlation model "
        "underperformed direct MY-TourXLM-R-ML on the controlled split. The v2 gate plus Round 11 "
        "topic hybrid was also rejected because it was significantly weaker than complete v2 on "
        "native Malay data. These negative findings support the simpler complete v2 design.",
    )
    rewrite_prefix(
        document,
        "Round 9 and Round 11 are retained as development evidence.",
        "Round 9 and Round 11 are retained as development evidence. Round 9 showed the first "
        "statistically significant controlled gain (macro-F1 0.6877 versus 0.6728, 95% CI "
        "[0.0030, 0.0263]). Round 11 showed the value of a no-complaint gate. The expanded v2 "
        "benchmark then produced the final matched five-seed claim and the selected complete "
        "deployment candidate. Cross-generation scores are not treated as a clean statistical "
        "comparison because the data and splits differ.",
    )
    rewrite_prefix(
        document,
        "The value of this study is not a single score increase alone.",
        "RQ1 asks how classical TF-IDF baselines and multilingual transformers compare on the "
        "leakage-safe grouped sentiment benchmark. TF-IDF with MultinomialNB reaches macro-F1 "
        "0.5634, TF-IDF with LinearSVC reaches 0.6170, mBERT reaches a five-seed mean of 0.6841, "
        "and XLM-R reaches 0.7019. XLM-R wins all five matched seeds against mBERT. The aligned "
        "five-seed ensemble comparison is 0.7105 versus 0.6936, but its paired bootstrap interval "
        "crosses zero. RQ1 is therefore answered by a clear transformer advantage "
        "over the classical baselines and a stable numerical advantage for XLM-R over mBERT, not "
        "a statistically significant gain. Neutral F1 remains low at 0.2404 even for XLM-R.",
    )
    rewrite_prefix(
        document,
        "The final study forms a complete applied AI research loop.",
        "RQ2 asks whether a reliable multi-label benchmark can be built. The study provides 2,086 "
        "adjudicated Path A candidates, of which 2,085 remain after one Dutch row is excluded; a "
        "locked 789-row public-source Path B stream; and 697 Malay-expansion candidates, comprising "
        "692 strict Malay and five mixed records with separate training, held-out, and reserve roles. "
        "The final topic and gate benchmarks also retain 1,347 and 1,493 deduplicated Round 11 legacy "
        "records. Grouped supervised splitting gives zero normalised-text overlap. A separate 400-item, "
        "four-rater blind pilot reaches MASI alpha 0.7553, 95% CI [0.7246, 0.7856]. This supports "
        "the revised codebook at pilot scale, but it is not claimed as corpus-wide agreement.",
    )
    closure_anchor = find_paragraph(document, prefix="RQ2 asks whether a reliable")
    rq3_answer = insert_paragraph_after(
        closure_anchor,
        "RQ3 asks whether tourism-domain encoder adaptation improves a matched multi-label model. "
        "MY-TourXLM-R-ML v2 reaches controlled macro-F1 0.7122 versus 0.6924 for direct XLM-R-ML. "
        "The difference is +0.0198, the 95% paired bootstrap interval is [0.0074, 0.0322], and all "
        "five seeds favour v2. On the 413 controlled test rows without a continued-pretraining text "
        "match, the difference remains +0.0167 with 95% interval [0.0038, 0.0298] and five of five "
        "wins. The architecture advantage does not reproduce on zero-match Path B or native Malay "
        "topic sets: both point estimates favour XLM-R-ML and both intervals cross zero. Separate "
        "native Malay augmentation, gate, and complete-pipeline comparisons improve selected "
        "operational metrics, while Round 10 remains mixed. RQ3 therefore supports a controlled, "
        "exposure-qualified encoder gain, not universal external superiority.",
    )
    literature_link = insert_paragraph_after(
        rq3_answer,
        "Together, the answers support the three connected research gaps defined in Chapter 2. Continued pretraining "
        "is useful when it is evaluated under matched controls (Gururangan et al., 2020), but the "
        "public dataset comparison also shows that Malaysian Malay and code-mixed complaint data "
        "remain under-represented in existing ABSA resources. The results therefore support a data, "
        "evaluation, and deployment contribution rather than a claim of a new transformer block.",
    )
    rq3_answer.style = document.styles["Normal"]
    literature_link.style = document.styles["Normal"]

    rewrite_prefix(
        document,
        "The final claim and deployment now use the same v2 generation",
        "The final claim and deployment use the same v2 generation, but they rely on different "
        "evidence levels. The five-seed controlled comparison supports the statistical claim. The "
        "seed-42 gate and topic checkpoints support the runnable prototype after 44 integration "
        "checks. The exposure-filtered controlled gain is modest, and continued pretraining adds a "
        "one-time 30,000-step training cost without changing the inference architecture or parameter "
        "count. Path B, native Malay, and Round 10 show that this encoder gain is not universal. "
        "Deployment is therefore justified by the complete data, gate, topic, database, and UI "
        "pipeline rather than by the controlled encoder difference alone.",
    )

    rewrite_prefix(
        document,
        "The study still has limits.",
        "The study still has limits. The grouped sentiment benchmark has a small neutral class, "
        "and the best neutral F1 is only 0.2404. English remains the largest language group. The "
        "native Malay topic held-out set is dominated by other and has zero cleanliness positives. "
        "The 0.7553 MASI alpha is a four-annotator pilot result, not corpus-wide agreement; raw "
        "scale-up agreement was lower before adjudication. Path B is same-domain public-source data, "
        "not a universal cross-domain benchmark, and Round 10 shows mixed external transfer. The "
        "encoder architecture advantage also does not reproduce on the zero-match Path B or native "
        "Malay topic sets. In addition, 62 of 475 controlled topic test rows and 56 of 476 validation "
        "rows match unlabelled text in the historical continued-pretraining corpus. The 413-row "
        "unmatched-test sensitivity and the 420-row unmatched-validation threshold check both retain "
        "a positive interval, but the saved checkpoints and early stopping still come from the full "
        "original validation split. A fully exposure-free causal replication would require rebuilding "
        "the continued-pretraining corpus after all evaluation sets are frozen and repeating the "
        "30,000-step pretraining and five-seed fine-tuning. The controlled topic test also contains "
        "no row from the newly collected native Malay expansion, so it cannot support a meaningful "
        "native-Malay-specific claim; the separate 131-row held-out set provides that evidence. "
        "Finally, other remains broad and "
        "location_access can still be over-predicted.",
    )

    rewrite_prefix(
        document,
        "This study presents a complete applied AI workflow",
        "This study develops and evaluates an applied AI workflow for multilingual Malaysian "
        "tourism reviews. It contributes a leakage-safe grouped sentiment benchmark, a verified "
        "multi-label complaint workflow, continued pretraining for MY-TourXLM-R, a statistically "
        "significant but exposure-qualified controlled v2 result under the paired bootstrap, public "
        "and external robustness "
        "evidence, and a tested Streamlit and SQLite prototype. The unmatched-row sensitivity "
        "checks retain the controlled gain, while the zero-match Path B and native Malay topic "
        "comparisons do not reproduce the architecture advantage. Round 10, uneven language "
        "support, the broad other label, and historical unlabelled-text exposure define clear "
        "limits. The thesis therefore answers the stated research questions without claiming "
        "universal external superiority.",
    )

    rewrite_prefix(
        document,
        "The work schedule below summarises",
        "The work schedule below summarises the completed research phases from initial data "
        "collection through final v2 integration. The remaining activity is supervisor review, "
        "institutional checking, final formatting, and submission preparation.",
    )

    # Appendix B records the gateway boundary directly beside the prompt settings.
    api_parameters = find_paragraph(document, prefix="API parameters:")
    boundary = insert_paragraph_after(
        api_parameters,
        "Reproducibility boundary: the endpoint names were labels exposed by a third-party "
        "OpenAI-compatible gateway. The local evidence does not independently verify the official "
        "upstream model identity. These results are exploratory historical baselines only.",
    )
    boundary.style = document.styles["Normal"]

    # Reference-year correction for the 2023 GPT-4 technical report.
    replace_text(
        find_paragraph(document, prefix="OpenAI. (2024). GPT-4 technical report."),
        "OpenAI. (2024).",
        "OpenAI. (2023).",
    )

    # Tables: remove document-approval claims and make the methods/results complete.
    public_dataset_table = find_table_by_headers(
        document,
        (
            "Dataset / study (year)",
            "Source, platform, and domain",
            "Language(s)",
            "Task, labels, validation, and testing",
            "Limitation and relevance",
        ),
    )
    public_dataset_table.rows[1].cells[3].text = (
        "3-class sentiment; 7-label complaints; Path A 2,086 candidates / 2,085 trilingual core; "
        "Path B 789 locked; Malay expansion 692 strict + five mixed candidates; historical kappa "
        "0.4809; blind 400-item four-rater MASI alpha 0.7553 pilot only; adjudication; zero "
        "supervised split overlap; 5-seed paired bootstrap"
    )
    public_dataset_table.rows[1].cells[4].text = (
        "Reference point; exact benchmark source composition is reported in Table 3.3; broader "
        "public benchmark packaging is deferred."
    )

    schedule = find_table_by_headers(document, ("Phase", "Activity", "Period", "Status"))
    for row in schedule.rows[1:]:
        phase = row.cells[0].text.strip()
        if phase in {"Phase 9", "Phase 10"}:
            row.cells[2].text = "Special Semester, 2025/2026"
        if phase == "Phase 4":
            row.cells[1].text = (
                "Train MY-TourXLM-R with 30,000-step continued masked-language-model pretraining"
            )
        if phase == "Phase 10":
            row.cells[1].text = (
                "Supervisor review, institutional checking, final formatting, and submission; "
                "benchmark packaging deferred"
            )
            row.cells[3].text = "In progress"

    sentiment_table = find_table_by_headers(
        document, ("Model", "Runs", "Test accuracy", "Test macro-F1", "Neutral F1")
    )
    sentiment_table.rows[3].cells[2].text = "0.9043 ± 0.0023"
    sentiment_table.rows[3].cells[4].text = "0.2018 ± 0.0335"
    sentiment_table.rows[4].cells[2].text = "0.9103 ± 0.0058"
    sentiment_table.rows[4].cells[4].text = "0.2404 ± 0.0138"

    expanded_asset_table = find_table_by_headers(
        document, ("Data asset", "Rows", "Purpose / control")
    )
    expanded_asset_table.rows[1].cells[2].text = (
        "2,086 adjudicated candidates; one Dutch row excluded, leaving 2,085 gate rows and "
        "1,824 complaint-topic rows."
    )
    expanded_asset_table.rows[3].cells[2].text = (
        "697 candidates = 692 strict Malay + five mixed; strict Malay is allocated to training, "
        "permanent held-out evaluation, and a 60-row reserve."
    )
    expanded_asset_table.rows[4].cells[2].text = (
        "3,534 total; 2,583 / 476 / 475 train / validation / test; zero supervised text overlap."
    )
    expanded_asset_table.rows[5].cells[2].text = (
        "4,060 total; 2,987 / 537 / 536 train / validation / test; zero supervised text overlap."
    )

    controlled_table = find_table_by_headers(
        document,
        (
            "Model",
            "Test macro-F1",
            "Delta vs XLM-R-ML",
            "95% paired bootstrap CI",
            "Seed wins",
        ),
    )
    controlled_table.rows[0].cells[0].text = "Model / sensitivity subset"
    sensitivity_row = controlled_table.add_row()
    sensitivity_values = (
        "Post-hoc unmatched test rows (n=413)",
        "0.6854 -> 0.7021",
        "+0.0167",
        "[+0.0038, +0.0298]",
        "5/5",
    )
    for cell, value in zip(sensitivity_row.cells, sensitivity_values):
        cell.text = value

    threshold_row = controlled_table.add_row()
    threshold_values = (
        "Post-hoc unmatched test rows with thresholds reselected on unmatched validation (n=413)",
        "0.6881 -> 0.7033",
        "+0.0153",
        "[+0.0020, +0.0286]",
        "5/5",
    )
    for cell, value in zip(threshold_row.cells, threshold_values):
        cell.text = value

    robustness_table = find_table_by_headers(
        document,
        ("Evaluation", "Baseline / control", "Final v2", "Difference or CI", "Interpretation"),
    )
    robustness_table.rows[1].cells[4].text = (
        "Architecture point estimate favours XLM-R-ML; CI crosses zero and MY wins 2/5. "
        "Micro-F1, subset accuracy, and hamming loss favour MY."
    )
    robustness_table.rows[2].cells[4].text = (
        "Architecture point estimate favours XLM-R-ML; CI crosses zero and MY wins 1/5. "
        "Separate Malay augmentation effects improve overall decision metrics."
    )
    robustness_table.rows[2].cells[3].text = (
        "-0.0219; CI [-0.0482, 0.0406]"
    )

    development_table = find_table_by_headers(document, ("Stage", "Scientific purpose", "Final use"))
    for row in development_table.rows[1:]:
        if row.cells[0].text.strip() == "Round 9":
            row.cells[1].text = "First statistically significant controlled comparison"

    contribution_table = find_table_by_headers(document, ("Contribution", "Final evidence"))
    contribution_table.rows[1].cells[0].text = "Grouped multilingual benchmark workflow"
    contribution_table.rows[1].cells[1].text = (
        "Grouped sentiment split plus adjudicated Path A, locked public Path B, native Malay data, "
        "zero supervised cross-split text overlap, and a separate continued-pretraining exposure audit."
    )
    contribution_table.rows[2].cells[1].text = (
        "MY-TourXLM-R after 30,000-step continued MLM on the balanced tourism-centred corpus."
    )
    contribution_table.rows[3].cells[1].text = (
        "Full test 0.7122 vs 0.6924, delta +0.0198, CI excludes zero, 5/5 wins; "
        "413 unmatched test rows retain delta +0.0167 with original thresholds and +0.0153 "
        "with thresholds reselected on unmatched validation; both paired intervals exclude zero."
    )

    future_table = find_table_by_headers(document, ("Post-thesis extension", "Reason"))
    future_table.rows[1].cells[1].text = (
        "The thesis evaluates a locked public-source stream. A distributable benchmark package "
        "requires separate licence, privacy, and documentation review."
    )
    future_row = future_table.add_row()
    future_row.cells[0].text = (
        "Repeat the encoder comparison after all evaluation sets are frozen"
    )
    future_row.cells[1].text = (
        "Rebuild the continued-pretraining corpus with every final validation, test, Path B, "
        "native Malay, and external text removed, then repeat 30,000-step pretraining and "
        "five-seed fine-tuning to obtain a fully exposure-free replication."
    )

    ablation_table = find_table_by_headers(
        document, ("Experiment", "Purpose", "Observed result", "Final decision")
    )
    ablation_table.rows[0].cells[1].text = "Scope and purpose"
    ablation_table.rows[0].cells[3].text = "Final interpretation"
    ablation_rows = [
        (
            "Historical LAMS sentiment variants",
            "Five-seed follow-up of LAMS and LangGate on the superseded, leakage-affected row-level sentiment split.",
            "Five-seed LAMS-mBERT 0.7593 +/- 0.0094 versus plain mBERT 0.7668; paired bootstrap delta -0.0072, 95% CI [-0.0512, 0.0210], and 0 of 5 seeds favour LAMS. Five-seed XLM-R + LangGate 0.7260 +/- 0.0032 versus plain XLM-R 0.7248. Earlier single-run development had favoured LAMS-mBERT at 0.7744.",
            "The single-run advantage did not reproduce under five seeds. Negative finding; not carried into the grouped RQ1 benchmark. Both results use the superseded, leakage-affected row-level split.",
        ),
        (
            "Historical TF-IDF + Logistic Regression",
            "Classical Round 4 single-label complaint baseline.",
            "Test macro-F1 0.5853; accuracy 0.6042.",
            "Historical baseline; not comparable with final v2 multi-label scores.",
        ),
        (
            "Historical six-variant hard vote",
            "Combine six models x five seeds = 30 votes per row.",
            "0.6549 -> 0.6715; delta +0.0165 computed on unrounded predictions; 95% CI [-0.0009, 0.0361].",
            "Interval crosses zero; not selected.",
        ),
        (
            "Historical fixed-prompt gateway LLMs",
            "Exploratory zero-shot reference on the Round 4 label space.",
            "gpt-5.4-mini label 0.5285; gpt-5.5 label 0.4771; historical MY model 0.6701 macro-F1.",
            "Exploratory only; upstream endpoint identity was not independently verified.",
        ),
        (
            "Historical domain, DAG, and focal variants",
            "Test explicit domain signals and alternative loss on Round 4.",
            "Domain-Gated 0.6328; DAG 0.6513 vs 0.6549, CI [-0.0317, 0.0256]; focal 0.6362 vs 0.6430, delta -0.0069.",
            "No stable advantage; do not add complexity.",
        ),
        (
            "Per-label threshold calibration",
            "Improve multi-label decisions without changing the encoder.",
            "Helped selected metrics but did not remove external transfer limits.",
            "Keep validation-only thresholds; never tune held-out sets.",
        ),
        (
            "Cue feature model",
            "Add symbolic wording cues.",
            "Pilot trend positive; five-seed difference not significant under paired bootstrap.",
            "Not selected.",
        ),
        (
            "Label-correlation model",
            "Model dependencies between complaint labels.",
            "Underperformed direct MY-TourXLM-R-ML on the controlled split.",
            "Negative finding; not selected.",
        ),
        (
            "Round 11 deployment",
            "Test a no-complaint gate in the application.",
            "Established practical routing value.",
            "Development history.",
        ),
        (
            "v2 gate + Round 11 topic hybrid",
            "Retain the new gate while reusing the old topic head.",
            "Lost much of the native Malay benefit.",
            "Rejected.",
        ),
        (
            "Complete v2 gate + v2 topic",
            "Use one consistent final generation.",
            "Selected by the controlled, Path B, and native Malay decision matrix; Round 10 remains mixed.",
            "Final deployed pipeline.",
        ),
    ]
    while len(ablation_table.rows) - 1 < len(ablation_rows):
        ablation_table.add_row()
    for row_index, values in enumerate(ablation_rows, start=1):
        for cell_index, value in enumerate(values):
            ablation_table.rows[row_index].cells[cell_index].text = value

    user_table = find_table_by_headers(document, ("Measure", "Result", "Interpretation"))
    user_rows = [
        ("Questionnaire records", "34", "Small convenience sample; exploratory usability evidence."),
        ("Task judgements", "160", "Questionnaire and task records are analysed separately."),
        ("Participants completing all 10 cases", "14 of 34", "Completion patterns were uneven."),
        ("Topic labels clear", "4.412 ± 0.500; median 4", "Questionnaire, 1-to-5 scale."),
        ("Multi-label output useful", "4.706 ± 0.462; median 5", "Questionnaire, 1-to-5 scale."),
        ("Dashboard easy to use", "4.059 ± 0.489; median 4", "Questionnaire, 1-to-5 scale."),
        ("Response time acceptable", "4.235 ± 0.496; median 4", "Questionnaire, 1-to-5 scale."),
        ("Would use or recommend", "4.529 ± 0.507; median 5", "Questionnaire, 1-to-5 scale."),
        ("Model prediction reasonable", "3.819 ± 1.355; median 4", "160 task judgements."),
        ("Task-level multi-label usefulness", "3.825 ± 0.994; median 4", "160 task judgements."),
        ("Exact participant-model label-set agreement", "0.500", "Task evidence, not model accuracy."),
    ]
    while len(user_table.rows) - 1 < len(user_rows):
        user_table.add_row()
    for row_index, values in enumerate(user_rows, start=1):
        for cell_index, value in enumerate(values):
            user_table.rows[row_index].cells[cell_index].text = value

    # Keep the List of Tables wording identical to the actual Table 2.1 caption.
    chapter_one_index = next(
        index
        for index, paragraph in enumerate(document.paragraphs)
        if paragraph.text.strip().startswith("CHAPTER 1:")
    )
    list_table_32 = next(
        paragraph
        for paragraph in document.paragraphs[:chapter_one_index]
        if paragraph.text.startswith("Table 3.2: Expanded v2 benchmark")
    )
    insert_paragraph_after(
        list_table_32,
        "Table 3.3: Final v2 benchmark source composition. 0",
    )
    for paragraph in document.paragraphs:
        if paragraph.text.startswith("Table 2.1: Public dataset and study comparison."):
            replace_text(
                paragraph,
                "Table 2.1: Public dataset and study comparison.",
                "Table 2.1: Public dataset and previous study comparison.",
            )
        if paragraph.text.startswith("Table 3.2: Expanded v2 benchmark and leakage-safe splits."):
            replace_text(
                paragraph,
                "Table 3.2: Expanded v2 benchmark and leakage-safe splits.",
                "Table 3.2: Expanded v2 benchmark and grouped supervised splits.",
            )
        if paragraph.text.startswith("Table 4.12: Ablation and negative findings."):
            replace_text(
                paragraph,
                "Table 4.12: Ablation and negative findings.",
                "Table 4.12: Historical baselines, ablation, and negative findings.",
            )

    # Use the typographic plus/minus sign in reported means.
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                if "+/-" in cell.text:
                    cell.text = cell.text.replace("+/-", "\u00b1")

    # Punctuation consistency for the figure list.
    for paragraph in document.paragraphs:
        if paragraph.text == "Figure 3.1: Final v2 controlled multi-label comparison design":
            set_paragraph_text(paragraph, paragraph.text + ".")

    # Appendix evidence records decisions without implying approval of the full report.
    rewrite_prefix(
        document,
        "User-study evidence remains in results/round9_user_study.",
        "User-study evidence remains in results/round9_user_study. Model-selection and "
        "deployment decision records are stored in P2/status_and_notes and the "
        "thesis_v2_deployment_status SQLite table. The participant information and consent record "
        "is data/user_study_round9/CONSENT_AND_PRIVACY_ZH.md.",
    )
    appendix_d = find_paragraph(
        document, exact="Appendix D: Model, User Study, and Deployment Evidence"
    )
    exposure_path = insert_paragraph_after(
        appendix_d,
        "Continued-pretraining exposure and sensitivity audit: "
        "results/path_ab_native_malay_v2_20260807/"
        "tapt_exposure_sensitivity_20260808/TAPT_EXPOSURE_SENSITIVITY_AUDIT.md",
    )
    exposure_path.style = document.styles["Normal"]


REFERENCE_ITALIC_SPANS = {
    "Andreou, C.": [
        "2023 18th International Workshop on Semantic and Social Media Adaptation and Personalization (SMAP)"
    ],
    "Artstein, R.": ["Computational Linguistics, 34"],
    "Berg-Kirkpatrick, T.": [
        "Proceedings of the 2012 Joint Conference on Empirical Methods in Natural Language Processing and Computational Natural Language Learning (EMNLP-CoNLL)"
    ],
    "Bi, J. W.": ["Tourism Management, 70"],
    "Brown, T. B.": ["Advances in Neural Information Processing Systems, 33"],
    "Bu, J.": [
        "Proceedings of the 2021 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies"
    ],
    "Bucher, M. J. J.": [
        "Fine-tuned 'small' LLMs (still) significantly outperform zero-shot generative AI models in text classification"
    ],
    "Charfaoui, K.": ["Stats, 7"],
    "Cohen, J.": ["Educational and Psychological Measurement, 20"],
    "Conneau, A.": [
        "Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics"
    ],
    "Dashtipour, K.": ["Cognitive Computation, 8"],
    "Devlin, J.": [
        "Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies"
    ],
    "Dodge, J.": [
        "Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP)"
    ],
    "Egger, R.": ["Frontiers in Sociology, 7"],
    "Grootendorst, M.": ["BERTopic: Neural topic modeling with a class-based TF-IDF procedure"],
    "Guidotti, D.": ["Information Technology & Tourism, 27"],
    "Gururangan, S.": [
        "Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics"
    ],
    "Han, M.": ["International Journal of Machine Learning and Cybernetics, 14"],
    "Hashmi, E.": ["Social Network Analysis and Mining, 14"],
    "Hellwig, N. C.": ["Proceedings of the 20th Conference on Natural Language Processing (KONVENS 2024)"],
    "Hovy, E.": ["International Journal of Translation, 22"],
    "Hua, Y. C.": ["Artificial Intelligence Review, 57"],
    "Islam, M. S.": ["Artificial Intelligence Review, 57"],
    "Jin, M., & Aletras, N. (2020)": [
        "Proceedings of the 28th International Conference on Computational Linguistics (COLING)"
    ],
    "Jin, M., & Aletras, N. (2021)": [
        "Proceedings of the 2021 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (NAACL-HLT)"
    ],
    "Khan, L.": ["Complex & Intelligent Systems, 11"],
    "Koehn, P.": [
        "Proceedings of the 2004 Conference on Empirical Methods in Natural Language Processing (EMNLP)"
    ],
    "Landis, J. R.": ["Biometrics, 33"],
    "Li, J.": ["Tourism Management, 68"],
    "Lin, T.-Y.": ["Proceedings of the IEEE International Conference on Computer Vision (ICCV)"],
    "Miah, M. S. U.": ["Scientific Reports, 14"],
    "Nawawi, I.": ["Information, 15"],
    "Ng, C. K.": ["Malaysia restaurant review datasets"],
    "OpenAI. (2023)": ["GPT-4 technical report"],
    "OpenAI. (2026)": ["OpenAI API model documentation"],
    "Preotiuc-Pietro, D.": [
        "Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics (ACL)"
    ],
    "Reimers, N.": [
        "Why comparing single performance scores does not allow to draw conclusions about machine learning approaches"
    ],
    "Smith, N. A.": ["Contextual word representations: A contextual introduction"],
    "Thakkar, G.": ["Eng, 5"],
    "Tourism Malaysia.": ["Malaysia Tourism Statistics in Brief 2024"],
    "Wen, Y.": ["PLOS ONE, 18"],
    "Wu, C.": [
        "Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing (EMNLP)"
    ],
    "Zhang, H.": ["Journal of Travel Research, 63"],
}


def split_run_with_italics(paragraph, run, italic_spans: list[str]) -> None:
    text = run.text
    ranges: list[tuple[int, int]] = []
    for span in italic_spans:
        start = text.find(span)
        if start < 0:
            raise ValueError(f"APA italic span not found in reference: {span}")
        ranges.append((start, start + len(span)))
    ranges.sort()

    pieces: list[tuple[str, bool]] = []
    cursor = 0
    for start, end in ranges:
        if start > cursor:
            pieces.append((text[cursor:start], False))
        pieces.append((text[start:end], True))
        cursor = end
    if cursor < len(text):
        pieces.append((text[cursor:], False))

    for piece, italic in pieces:
        if not piece:
            continue
        new_run = paragraph.add_run(piece)
        set_run_font(new_run, size=12, italic=italic)
        run._r.addprevious(new_run._r)
    run._r.getparent().remove(run._r)


def format_reference_italics(document: Document) -> None:
    references = find_paragraph(document, exact="References")
    publications = find_paragraph(document, exact="List of Publications and Papers Presented")
    paragraphs = document.paragraphs
    start = next(i for i, p in enumerate(paragraphs) if p._p is references._p) + 1
    end = next(i for i, p in enumerate(paragraphs) if p._p is publications._p)

    matched: set[str] = set()
    for paragraph in paragraphs[start:end]:
        text = paragraph.text.strip()
        if not text:
            continue
        for prefix, spans in REFERENCE_ITALIC_SPANS.items():
            if text.startswith(prefix):
                matched.add(prefix)
                candidate = next(
                    (
                        run
                        for run in paragraph.runs
                        if run.text.strip() and all(span in run.text for span in spans)
                    ),
                    None,
                )
                if candidate is None:
                    # The Krippendorff book entry is already split and italicised in the source.
                    if prefix != "Krippendorff, K.":
                        raise ValueError(f"Reference source run not found: {prefix}")
                else:
                    split_run_with_italics(paragraph, candidate, spans)
                break

    missing = set(REFERENCE_ITALIC_SPANS) - matched
    if missing:
        raise ValueError(f"Reference entries missing for APA formatting: {sorted(missing)}")


def format_reference_page_ranges(document: Document) -> None:
    in_references = False
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if text == "References":
            in_references = True
            continue
        if in_references and text == "List of Publications and Papers Presented":
            break
        if not in_references:
            continue
        for run in paragraph.runs:
            if "http" not in run.text:
                run.text = re.sub(r"(?<=\d)-(?=\d)", "\u2013", run.text)


def make_reference_urls_clickable(document: Document) -> None:
    in_references = False
    converted = 0
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if text == "References":
            in_references = True
            continue
        if in_references and text == "List of Publications and Papers Presented":
            break
        if not in_references:
            continue
        for run in list(paragraph.runs):
            url = run.text.strip()
            if not re.fullmatch(r"https?://\S+", url):
                continue
            relationship_id = paragraph.part.relate_to(url, RT.HYPERLINK, is_external=True)
            hyperlink = OxmlElement("w:hyperlink")
            hyperlink.set(qn("r:id"), relationship_id)
            hyperlink_run = copy.deepcopy(run._r)
            run_properties = hyperlink_run.get_or_add_rPr()
            color = run_properties.find(qn("w:color"))
            if color is None:
                color = OxmlElement("w:color")
                run_properties.append(color)
            color.set(qn("w:val"), "0563C1")
            underline = run_properties.find(qn("w:u"))
            if underline is None:
                underline = OxmlElement("w:u")
                run_properties.append(underline)
            underline.set(qn("w:val"), "single")
            hyperlink.append(hyperlink_run)
            run._r.addprevious(hyperlink)
            run._r.getparent().remove(run._r)
            converted += 1
    if converted != 43:
        raise ValueError(f"Expected 43 reference hyperlinks, converted {converted}")


def set_update_fields(document: Document) -> None:
    settings = document.settings._element
    existing = settings.find(qn("w:updateFields"))
    if existing is None:
        existing = OxmlElement("w:updateFields")
        settings.append(existing)
    existing.set(qn("w:val"), "true")

    even_odd = settings.find(qn("w:evenAndOddHeaders"))
    if even_odd is not None:
        settings.remove(even_odd)


def resize_figures(document: Document) -> None:
    max_width = Inches(5.7)
    alt_texts = [
        "Diagram of the matched five-seed comparison between direct XLM-R-ML and "
        "MY-TourXLM-R-ML v2, with the encoder checkpoint as the controlled difference.",
        "Architecture of the final v2 research and deployment workflow from review input "
        "through the no-complaint gate, multi-label topic model, evidence, and action output.",
        "Screenshot of the final v2 Streamlit review intelligence lab showing multilingual "
        "review input, gate decision, complaint topics, scores, and governance guidance.",
    ]
    for index, shape in enumerate(document.inline_shapes):
        if shape.width > max_width:
            ratio = max_width / shape.width
            shape.width = int(shape.width * ratio)
            shape.height = int(shape.height * ratio)
        if index < len(alt_texts):
            shape._inline.docPr.set("descr", alt_texts[index])
            shape._inline.docPr.set("title", f"Thesis figure {index + 1}")


def format_appendix_evidence_paths(document: Document) -> None:
    appendix_c = find_paragraph(document, exact="Appendix C: Prototype, Database, and Demo Paths")
    appendix_d = find_paragraph(document, exact="Appendix D: Model, User Study, and Deployment Evidence")
    paragraphs = document.paragraphs
    start_c = next(i for i, paragraph in enumerate(paragraphs) if paragraph._p is appendix_c._p) + 1
    start_d = next(i for i, paragraph in enumerate(paragraphs) if paragraph._p is appendix_d._p)
    for paragraph in paragraphs[start_c:start_d]:
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
        paragraph.paragraph_format.first_line_indent = Cm(0)
    for paragraph in paragraphs[start_d + 1 :]:
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
        paragraph.paragraph_format.first_line_indent = Cm(0)


def simple_page_footer_xml() -> bytes:
    return b'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:ftr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:p>
    <w:pPr><w:jc w:val="center"/></w:pPr>
    <w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="24"/></w:rPr><w:fldChar w:fldCharType="begin"/></w:r>
    <w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="24"/></w:rPr><w:instrText xml:space="preserve"> PAGE </w:instrText></w:r>
    <w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="24"/></w:rPr><w:fldChar w:fldCharType="separate"/></w:r>
    <w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="24"/></w:rPr><w:t>1</w:t></w:r>
    <w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="24"/></w:rPr><w:fldChar w:fldCharType="end"/></w:r>
  </w:p>
</w:ftr>'''


def replace_footer_xml(docx_path: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="thesis_docx_") as temp_dir:
        temp_path = Path(temp_dir) / docx_path.name
        with zipfile.ZipFile(docx_path, "r") as source, zipfile.ZipFile(
            temp_path, "w", zipfile.ZIP_DEFLATED
        ) as target:
            for item in source.infolist():
                data = source.read(item.filename)
                if item.filename in {"word/footer1.xml", "word/footer3.xml"}:
                    data = simple_page_footer_xml()
                target.writestr(item, data)
        shutil.copy2(temp_path, docx_path)


def build(source: Path, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, output)
    document = Document(output)

    base_sect_pr = copy.deepcopy(document._element.body.sectPr)
    footer_rid = "rId5"

    # Remove the previous logo cover and all old cover paragraphs.
    original_paragraphs = list(document.paragraphs)
    declaration = next(
        p for p in original_paragraphs if p.text.strip() == "ORIGINAL LITERARY WORK DECLARATION"
    )
    declaration_pos = original_paragraphs.index(declaration)
    for paragraph in original_paragraphs[:declaration_pos]:
        delete_paragraph(paragraph)

    insert_front_matter(declaration, base_sect_pr, footer_rid)
    normalise_styles(document)

    chapter_one = next(
        p for p in document.paragraphs if p.text.strip().startswith("CHAPTER 1:")
    )
    remove_front_page_breaks(document, chapter_one)
    format_front_matter(document)
    apply_content_corrections(document)
    format_reference_page_ranges(document)
    format_reference_italics(document)
    make_reference_urls_clickable(document)
    format_body(document)
    add_table_notes_and_appendix_caption(document)
    format_tables(document)
    resize_figures(document)
    format_appendix_evidence_paths(document)

    # Preliminary pages end after the final List of Appendices entry.
    last_list_entry = next(
        p
        for p in document.paragraphs
        if p.text.strip().startswith("Appendix D: Model, User Study, and Deployment Evidence")
        and p.style.name != "Heading 1"
    )
    set_section_break(
        last_list_entry,
        make_section_properties(
            base_sect_pr,
            left_cm=4,
            right_cm=2,
            top_cm=2,
            bottom_cm=2,
            footer_rid=footer_rid,
            page_format="lowerRoman",
            page_start=1,
        ),
    )

    # The body and back matter use Arabic numbering beginning with Chapter 1.
    body_sect_pr = make_section_properties(
        base_sect_pr,
        left_cm=4,
        right_cm=2,
        top_cm=2,
        bottom_cm=2,
        footer_rid=footer_rid,
        page_format="decimal",
        page_start=1,
    )
    old_final = document._element.body.sectPr
    document._element.body.replace(old_final, body_sect_pr)

    set_update_fields(document)
    document.save(output)
    replace_footer_xml(output)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a UM-template-aligned complete P2 copy for supervisor review."
    )
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    build(args.source.resolve(), args.output.resolve())
    print(args.output.resolve())


if __name__ == "__main__":
    main()
