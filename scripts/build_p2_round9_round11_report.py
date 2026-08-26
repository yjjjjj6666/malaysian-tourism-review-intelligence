from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
SOURCE_MD = ROOT / "docs" / "P2_CHAPTERS_4_TO_6_ROUND9_ROUND11_DRAFT_2026-05-17.md"
OUTPUT_DOCX = ROOT / "thesis_drafts" / "YANG_JIONG_P2_chapters_4_to_6_round9_round11_draft_2026-05-17.docx"
OUTPUT_TEMPLATE_DOCX = (
    ROOT
    / "thesis_drafts"
    / "YANG_JIONG_P2_chapters_4_to_6_round9_round11_UM_template_format_2026-05-17.docx"
)


def set_normal_style(document: Document) -> None:
    style = document.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(12)
    style.paragraph_format.line_spacing = 1.5
    style.paragraph_format.space_after = Pt(6)


def set_um_template_page_style(document: Document) -> None:
    set_normal_style(document)
    for section in document.sections:
        section.top_margin = Inches(1.97)
        section.bottom_margin = Inches(1.97)
        section.left_margin = Inches(1.57)
        section.right_margin = Inches(1.57)
    for style_name, size in [("Heading 1", 14), ("Heading 2", 13), ("Heading 3", 12)]:
        if style_name in document.styles:
            style = document.styles[style_name]
            style.font.name = "Times New Roman"
            style.font.size = Pt(size)
            style.paragraph_format.space_before = Pt(12)
            style.paragraph_format.space_after = Pt(6)


def add_table(document: Document, rows: list[list[str]], caption: str | None = None) -> None:
    if not rows:
        return
    if caption:
        paragraph = document.add_paragraph()
        paragraph.style = document.styles["Normal"]
        run = paragraph.add_run(caption)
        run.bold = True
    table = document.add_table(rows=1, cols=len(rows[0]))
    table.style = "Table Grid"
    header_cells = table.rows[0].cells
    for idx, value in enumerate(rows[0]):
        header_cells[idx].text = value.strip()
        for paragraph in header_cells[idx].paragraphs:
            for run in paragraph.runs:
                run.bold = True
    for row in rows[1:]:
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            cells[idx].text = value.strip()
    document.add_paragraph()


def parse_table(lines: list[str], start: int) -> tuple[list[list[str]], int]:
    rows: list[list[str]] = []
    idx = start
    while idx < len(lines) and lines[idx].strip().startswith("|"):
        raw = lines[idx].strip().strip("|")
        cells = [cell.strip() for cell in raw.split("|")]
        if not all(set(cell.replace(":", "").replace("-", "").strip()) == set() for cell in cells):
            rows.append(cells)
        idx += 1
    return rows, idx


def add_markdown(document: Document, text: str, captions: bool = False) -> None:
    lines = text.splitlines()
    idx = 0
    table_counter: dict[int, int] = {}
    current_chapter = 4
    while idx < len(lines):
        line = lines[idx].rstrip()
        stripped = line.strip()
        if not stripped:
            idx += 1
            continue

        if stripped.startswith("|"):
            rows, idx = parse_table(lines, idx)
            caption = None
            if captions:
                table_counter[current_chapter] = table_counter.get(current_chapter, 0) + 1
                caption = f"Table {current_chapter}.{table_counter[current_chapter]}: {rows[0][0] if rows and rows[0] else 'Summary table'}"
            add_table(document, rows, caption=caption)
            continue

        if stripped.startswith("# "):
            paragraph = document.add_heading(stripped[2:].strip(), level=1)
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif stripped.startswith("## "):
            heading_text = stripped[3:].strip()
            document.add_heading(heading_text, level=1)
            if heading_text.startswith("Chapter 4"):
                current_chapter = 4
            elif heading_text.startswith("Chapter 5"):
                current_chapter = 5
            elif heading_text.startswith("Chapter 6"):
                current_chapter = 6
        elif stripped.startswith("### "):
            document.add_heading(stripped[4:].strip(), level=2)
        elif stripped.startswith("- "):
            paragraph = document.add_paragraph(style="List Bullet")
            paragraph.add_run(stripped[2:].strip())
        elif stripped.startswith("> "):
            paragraph = document.add_paragraph()
            paragraph.paragraph_format.left_indent = Inches(0.3)
            run = paragraph.add_run(stripped[2:].strip())
            run.italic = True
        else:
            document.add_paragraph(stripped)
        idx += 1


def main() -> None:
    document = Document()
    set_normal_style(document)
    section = document.sections[0]
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)

    document.add_heading("P2 Draft Report: Round 9 Main Result and Round 11 Deployment Upgrade", level=0)
    title_para = document.paragraphs[-1]
    title_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    document.add_paragraph("Prepared for supervisor review and later thesis integration.")
    document.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    document.add_paragraph("Date: 17 May 2026")
    document.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    document.add_section(WD_SECTION.NEW_PAGE)

    add_markdown(document, SOURCE_MD.read_text(encoding="utf-8"))

    OUTPUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    document.save(OUTPUT_DOCX)

    template_document = Document()
    set_um_template_page_style(template_document)
    title = template_document.add_heading(
        "P2 Draft Report: Round 9 Main Result and Round 11 Deployment Upgrade",
        level=0,
    )
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    template_document.add_paragraph(
        "This document uses the same page margin direction as the UM thesis template. "
        "It is still a P2 chapter draft, not a full thesis document with front matter."
    )
    template_document.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    template_document.add_section(WD_SECTION.NEW_PAGE)
    add_markdown(template_document, SOURCE_MD.read_text(encoding="utf-8"), captions=True)
    template_document.save(OUTPUT_TEMPLATE_DOCX)

    print(OUTPUT_DOCX)
    print(OUTPUT_TEMPLATE_DOCX)


if __name__ == "__main__":
    main()
