"""Apply final university-template and APA 7 formatting fixes to the P2 thesis.

The edits are deliberately narrow: heading/caption colour, split-table continuation
labels, reference pagination, APA conference/preprint punctuation, and citation order.
No research claims, results, or model evidence are changed.
"""

from __future__ import annotations

import argparse
import copy
import re
import tempfile
import zipfile
from pathlib import Path

from lxml import etree
from docx import Document
from docx.document import Document as _Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


BLACK = RGBColor(0, 0, 0)
W14_TEXT_FILL = "{http://schemas.microsoft.com/office/word/2010/wordml}textFill"


def find_paragraph(document: _Document, *, exact: str | None = None, prefix: str | None = None):
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if exact is not None and text == exact:
            return paragraph
        if prefix is not None and text.startswith(prefix):
            return paragraph
    label = exact if exact is not None else prefix
    raise ValueError(f"Paragraph not found: {label}")


def remove_theme_text_fill(rpr) -> None:
    if rpr is None:
        return
    for child in list(rpr):
        if child.tag == W14_TEXT_FILL:
            rpr.remove(child)


def set_font_family(rpr, name: str = "Times New Roman") -> None:
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    for attribute in ("ascii", "hAnsi", "eastAsia", "cs"):
        rfonts.set(qn(f"w:{attribute}"), name)


def set_run_black_12(run, *, bold: bool | None = None, italic: bool | None = None) -> None:
    run.font.name = "Times New Roman"
    run.font.size = Pt(12)
    run.font.color.rgb = BLACK
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    rpr = run._r.get_or_add_rPr()
    set_font_family(rpr)
    remove_theme_text_fill(rpr)


def normalise_heading_and_caption_styles(document: _Document) -> None:
    for style_name in ("Heading 1", "Heading 2", "Heading 3", "Caption"):
        style = document.styles[style_name]
        style.font.name = "Times New Roman"
        style.font.size = Pt(12)
        style.font.color.rgb = BLACK
        rpr = style._element.get_or_add_rPr()
        set_font_family(rpr)
        remove_theme_text_fill(rpr)

    for paragraph in document.paragraphs:
        if not paragraph.style or paragraph.style.name not in {
            "Heading 1",
            "Heading 2",
            "Heading 3",
            "Caption",
        }:
            continue
        for run in paragraph.runs:
            set_run_black_12(run)


def set_repeat_header(row) -> None:
    tr_pr = row.find(qn("w:trPr"))
    if tr_pr is None:
        tr_pr = OxmlElement("w:trPr")
        row.insert(0, tr_pr)
    if tr_pr.find(qn("w:tblHeader")) is None:
        header = OxmlElement("w:tblHeader")
        header.set(qn("w:val"), "1")
        tr_pr.append(header)


def prevent_row_split(row) -> None:
    tr_pr = row.find(qn("w:trPr"))
    if tr_pr is None:
        tr_pr = OxmlElement("w:trPr")
        row.insert(0, tr_pr)
    if tr_pr.find(qn("w:cantSplit")) is None:
        tr_pr.append(OxmlElement("w:cantSplit"))


def table_after_caption(document: _Document, caption_text: str):
    caption = find_paragraph(document, exact=caption_text)
    node = caption._p.getnext()
    while node is not None and node.tag != qn("w:tbl"):
        node = node.getnext()
    if node is None:
        raise ValueError(f"Table not found after caption: {caption_text}")
    return node


def split_table_with_continuation(
    document: _Document,
    *,
    caption_text: str,
    continuation_text: str,
    split_row_index: int,
) -> None:
    if any(p.text.strip() == continuation_text for p in document.paragraphs):
        return

    table = table_after_caption(document, caption_text)
    rows = table.findall(qn("w:tr"))
    if len(rows) <= split_row_index:
        raise ValueError(f"Unexpected row count for {caption_text}: {len(rows)}")

    continuation_table = copy.deepcopy(table)
    continuation_rows = continuation_table.findall(qn("w:tr"))

    for row in rows[split_row_index:]:
        table.remove(row)
    for row in continuation_rows[1:split_row_index]:
        continuation_table.remove(row)

    first_rows = table.findall(qn("w:tr"))
    second_rows = continuation_table.findall(qn("w:tr"))
    set_repeat_header(first_rows[0])
    set_repeat_header(second_rows[0])
    for row in first_rows + second_rows:
        prevent_row_split(row)

    paragraph = document.add_paragraph()
    paragraph.style = document.styles["Normal"]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.first_line_indent = Inches(0)
    paragraph.paragraph_format.line_spacing = 1.0
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.space_after = Pt(6)
    paragraph.paragraph_format.keep_with_next = True
    paragraph.paragraph_format.page_break_before = True
    run = paragraph.add_run(continuation_text)
    set_run_black_12(run, bold=True)

    table.addnext(paragraph._p)
    paragraph._p.addnext(continuation_table)


def replace_in_single_run(paragraph, old: str, new: str) -> None:
    matches = [run for run in paragraph.runs if old in run.text]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one run containing {old!r} in {paragraph.text[:80]!r}; "
            f"found {len(matches)}"
        )
    matches[0].text = matches[0].text.replace(old, new)


def fix_parenthetical_citation_order(document: _Document) -> None:
    replacements = {
        "(Devlin et al., 2019; Conneau et al., 2020)": (
            "(Conneau et al., 2020; Devlin et al., 2019)"
        ),
        "(Miah et al., 2024; Khan et al., 2025)": (
            "(Khan et al., 2025; Miah et al., 2024)"
        ),
        "(Krippendorff, 2004; Hovy & Lavid, 2010; Artstein & Poesio, 2008)": (
            "(Artstein & Poesio, 2008; Hovy & Lavid, 2010; Krippendorff, 2004)"
        ),
    }
    for old, new in replacements.items():
        paragraph = next((p for p in document.paragraphs if old in p.text), None)
        if paragraph is None:
            if any(new in p.text for p in document.paragraphs):
                continue
            raise ValueError(f"Citation text not found: {old}")
        replace_in_single_run(paragraph, old, new)


def add_in_before_italic_source(paragraph) -> None:
    source_index = next(
        (i for i, run in enumerate(paragraph.runs) if run.italic and run.text.strip()),
        None,
    )
    if source_index is None or source_index == 0:
        raise ValueError(f"Italic proceedings source not found: {paragraph.text[:80]}")
    preceding = paragraph.runs[source_index - 1]
    if preceding.text.endswith("In "):
        return
    if not preceding.text.endswith(". "):
        raise ValueError(f"Unexpected conference title boundary: {paragraph.text[:80]}")
    preceding.text += "In "


def fix_conference_reference(
    document: _Document,
    *,
    prefix: str,
    pages: str,
    publisher: str,
) -> None:
    paragraph = find_paragraph(document, prefix=prefix)
    add_in_before_italic_source(paragraph)
    old = f", {pages}. "
    new = f" (pp. {pages}). {publisher}. "
    if new not in paragraph.text:
        replace_in_single_run(paragraph, old, new)


def fix_reference_apa_details(document: _Document) -> None:
    acl = "Association for Computational Linguistics"
    conference_items = [
        ("Berg-Kirkpatrick, T.", "995\u20131005", acl),
        ("Conneau, A.", "8440\u20138451", acl),
        ("Devlin, J.", "4171\u20134186", acl),
        ("Dodge, J.", "2185\u20132194", acl),
        ("Gururangan, S.", "8342\u20138360", acl),
        ("Jin, M., & Aletras, N. (2020)", "1765\u20131771", acl),
        ("Jin, M., & Aletras, N. (2021)", "2264\u20132274", acl),
        ("Koehn, P.", "388\u2013395", acl),
        ("Lin, T.-Y.", "2980\u20132988", "IEEE"),
        ("Preotiuc-Pietro, D.", "5008\u20135019", acl),
    ]
    for prefix, pages, publisher in conference_items:
        fix_conference_reference(
            document,
            prefix=prefix,
            pages=pages,
            publisher=publisher,
        )

    for prefix in (
        "Bucher, M. J. J.",
        "Grootendorst, M.",
        "OpenAI. (2023)",
        "Reimers, N.",
        "Smith, N. A.",
    ):
        paragraph = find_paragraph(document, prefix=prefix)
        if "[Preprint]. arXiv." not in paragraph.text:
            replace_in_single_run(
                paragraph,
                ". arXiv preprint. ",
                " [Preprint]. arXiv. ",
            )

    han = find_paragraph(document, prefix="Han, M., Wu, H.")
    if "semi-supervised" not in han.text:
        replace_in_single_run(han, "semi supervised", "semi-supervised")

    tourism = find_paragraph(document, prefix="Tourism Malaysia. (2024)")
    replace_in_single_run(
        tourism,
        "Malaysia Tourism Statistics in Brief 2024",
        "Malaysia tourism statistics in brief 2024",
    )
    if "Strategic Planning Division" in tourism.text:
        replace_in_single_run(
            tourism,
            ". Strategic Planning Division, Tourism Malaysia. ",
            ". ",
        )


def format_references(document: _Document) -> None:
    paragraphs = document.paragraphs
    start = next(i for i, p in enumerate(paragraphs) if p.text.strip() == "References") + 1
    end = next(
        i
        for i, p in enumerate(paragraphs)
        if p.text.strip() == "List of Publications and Papers Presented"
    )
    references = [p for p in paragraphs[start:end] if p.text.strip()]
    if len(references) != 44:
        raise ValueError(f"Expected 44 references, found {len(references)}")

    for paragraph in references:
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
        paragraph.paragraph_format.left_indent = Inches(0.5)
        paragraph.paragraph_format.first_line_indent = Inches(-0.5)
        paragraph.paragraph_format.line_spacing = 1.0
        paragraph.paragraph_format.space_before = Pt(0)
        paragraph.paragraph_format.space_after = Pt(12)
        paragraph.paragraph_format.keep_together = True
        paragraph.paragraph_format.widow_control = True
        for run in paragraph.runs:
            if run.text.startswith(("http://", "https://")):
                continue
            run.font.name = "Times New Roman"
            run.font.size = Pt(12)
            rpr = run._r.get_or_add_rPr()
            set_font_family(rpr)


def set_update_fields(document: _Document) -> None:
    settings = document.settings._element
    update = settings.find(qn("w:updateFields"))
    if update is None:
        update = OxmlElement("w:updateFields")
        settings.append(update)
    update.set(qn("w:val"), "true")


def update_front_matter_page_results(path: Path) -> None:
    """Update cached field results after the APA additions add one reference page.

    Word will recalculate these fields when opened, but LibreOffice preserves the cached
    values during headless PDF export. Updating only the cached results keeps the DOCX and
    generated PDF consistent without altering any field instruction.
    """

    page_results = {
        "List of Publications and Papers Presented62": "63",
        "Appendix A: Annotation Codebook (7-label complaint topics + 3-class sentiment)63": "64",
        "Appendix B: LLM Zero-Shot Prompt Template64": "65",
        "Appendix C: Prototype, Database, and Demo Paths65": "66",
        "Appendix D: Model, User Study, and Deployment Evidence66": "67",
        "Table A.1: Complaint topic label definitions. 63": "64",
        "Appendix A: Annotation Codebook (7-label complaint topics + 3-class sentiment) 63": "64",
        "Appendix B: LLM Zero-Shot Prompt Template 64": "65",
        "Appendix C: Prototype, Database, and Demo Paths 65": "66",
        "Appendix D: Model, User Study, and Deployment Evidence 66": "67",
    }

    temporary_path: Path | None = None
    with zipfile.ZipFile(path, "r") as source:
        document_xml = source.read("word/document.xml")
        xml_root = etree.fromstring(document_xml)
        namespace = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        updated = set()
        for paragraph in xml_root.xpath(".//w:p", namespaces=namespace):
            text_nodes = paragraph.xpath(".//w:t", namespaces=namespace)
            combined = "".join(node.text or "" for node in text_nodes).strip()
            if combined not in page_results:
                continue
            new_page = page_results[combined]
            last = text_nodes[-1]
            current = last.text or ""
            match = re.search(r"(\d+)\s*$", current)
            if match:
                last.text = current[: match.start(1)] + new_page + current[match.end(1) :]
            elif current.strip().isdigit():
                last.text = new_page
            else:
                raise ValueError(f"Cannot update cached page result: {combined}")
            updated.add(combined)

        missing = set(page_results) - updated
        if missing:
            raise ValueError(f"Cached page result entries not found: {sorted(missing)}")

        new_document_xml = etree.tostring(
            xml_root,
            xml_declaration=True,
            encoding="UTF-8",
            standalone="yes",
        )
        with tempfile.NamedTemporaryFile(delete=False, suffix=".docx") as handle:
            temporary_path = Path(handle.name)
        with zipfile.ZipFile(temporary_path, "w", zipfile.ZIP_DEFLATED) as target:
            for item in source.infolist():
                data = new_document_xml if item.filename == "word/document.xml" else source.read(item.filename)
                target.writestr(item, data)

    if temporary_path is None:
        raise ValueError("Temporary DOCX was not created")
    try:
        temporary_path.replace(path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def audit_package(path: Path) -> None:
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        xml = "\n".join(
            archive.read(name).decode("utf-8", errors="ignore")
            for name in names
            if name.startswith("word/") and name.endswith(".xml")
        )

    forbidden = {
        tag: len(re.findall(fr"<w:{tag}\b", xml))
        for tag in (
            "ins",
            "del",
            "moveFrom",
            "moveTo",
            "commentRangeStart",
            "commentRangeEnd",
            "commentReference",
        )
    }
    if any(forbidden.values()) or "word/comments.xml" in names:
        raise ValueError(f"Tracked changes or comments remain: {forbidden}")

    hyperlink_fields = len(
        re.findall(r'HYPERLINK\s+(?:&quot;|\")https?://', xml)
    )
    if hyperlink_fields != 43:
        raise ValueError(f"Expected 43 reference hyperlink fields, found {hyperlink_fields}")


def finalise(input_path: Path, output_path: Path) -> None:
    document = Document(input_path)
    normalise_heading_and_caption_styles(document)
    fix_parenthetical_citation_order(document)
    fix_reference_apa_details(document)
    format_references(document)
    split_table_with_continuation(
        document,
        caption_text="Table 1.1: Work schedule and study phases.",
        continuation_text="Table 1.1 continued",
        split_row_index=3,
    )
    split_table_with_continuation(
        document,
        caption_text="Table 2.1: Public dataset and previous study comparison.",
        continuation_text="Table 2.1 continued",
        split_row_index=3,
    )
    set_update_fields(document)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    document.save(output_path)
    update_front_matter_page_results(output_path)
    audit_package(output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    finalise(args.input, args.output)
