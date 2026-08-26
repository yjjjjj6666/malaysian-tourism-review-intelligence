from __future__ import annotations

import shutil
import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches
from docx.text.paragraph import Paragraph
from docx.oxml import OxmlElement
from docx.oxml.ns import qn


TEMP_DIR = Path(r"C:\temp_docx_merge")
REVISED_PATH = TEMP_DIR / "revised.docx"
DRAFT_PATH = TEMP_DIR / "draft_1_5.docx"
FIGURE_PATH = TEMP_DIR / "system_architecture_final.png"
OUTPUT_PATH = TEMP_DIR / "revised_merged.docx"
BACKUP_PATH = TEMP_DIR / "revised_backup_before_merge.docx"


BIO_REF = (
    "Bi, J. W., Liu, Y., Fan, Z. P., & Zhang, J. (2019). Wisdom of crowds: "
    "Conducting importance-performance analysis through online reviews. "
    "Tourism Management, 70, 460-478. https://doi.org/10.1016/j.tourman.2018.09.010"
)


def find_para(doc: Document, exact_text: str) -> Paragraph:
    for para in doc.paragraphs:
        if para.text.strip() == exact_text:
            return para
    raise ValueError(f"Paragraph not found: {exact_text}")


def find_para_contains(doc: Document, needle: str) -> Paragraph:
    for para in doc.paragraphs:
        if needle in para.text:
            return para
    raise ValueError(f"Paragraph containing text not found: {needle}")


def find_para_index(doc: Document, exact_text: str) -> int:
    for i, para in enumerate(doc.paragraphs):
        if para.text.strip() == exact_text:
            return i
    raise ValueError(f"Paragraph index not found: {exact_text}")


def delete_paragraph(paragraph: Paragraph) -> None:
    element = paragraph._element
    parent = element.getparent()
    if parent is not None:
        parent.remove(element)


def insert_paragraph_after(paragraph: Paragraph, text: str | None = None, style: str | None = None) -> Paragraph:
    new_p = OxmlElement("w:p")
    paragraph._p.addnext(new_p)
    new_para = Paragraph(new_p, paragraph._parent)
    if style:
        try:
            new_para.style = style
        except Exception:
            pass
    if text:
        new_para.add_run(text)
    return new_para


def paragraph_texts(doc: Document) -> str:
    return "\n".join(p.text for p in doc.paragraphs)


def sanitize_text(text: str) -> str:
    text = text.replace("**", "")
    text = text.replace("`", "")
    text = re.sub(r"^\s*-\s+", "", text)
    return text


def set_paragraph_text(paragraph: Paragraph, text: str) -> None:
    for run in list(paragraph.runs):
        paragraph._p.remove(run._r)
    paragraph.add_run(text)


def copy_runs(src: Paragraph, dst: Paragraph) -> None:
    text = sanitize_text("".join(run.text for run in src.runs) or src.text)
    if text:
        dst.add_run(text)


def normalize_paragraph_content(doc: Document) -> None:
    for para in doc.paragraphs:
        raw = para.text
        if not raw:
            continue

        cleaned = sanitize_text(raw)
        if cleaned != raw:
            set_paragraph_text(para, cleaned)

        if raw.lstrip().startswith("- ") or raw.lstrip().startswith("• "):
            try:
                para.style = "List Bullet"
            except Exception:
                pass


def add_update_field(paragraph: Paragraph, field: str) -> None:
    run = paragraph.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = field
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.extend([fld_begin, instr, fld_sep, fld_end])


def main() -> None:
    if not REVISED_PATH.exists():
        raise FileNotFoundError(REVISED_PATH)
    if not DRAFT_PATH.exists():
        raise FileNotFoundError(DRAFT_PATH)
    if not FIGURE_PATH.exists():
        raise FileNotFoundError(FIGURE_PATH)

    if not BACKUP_PATH.exists():
        shutil.copy2(REVISED_PATH, BACKUP_PATH)

    revised = Document(str(BACKUP_PATH))
    draft = Document(str(DRAFT_PATH))

    start_idx = find_para_index(revised, "1. INTRODUCTION")
    refs_idx = find_para_index(revised, "References")
    old_body = list(revised.paragraphs[start_idx:refs_idx])
    for para in old_body:
        delete_paragraph(para)

    refs_heading = find_para(revised, "References")

    draft_start = find_para_index(draft, "CHAPTER 1: INTRODUCTION")
    draft_skip_start = find_para_index(draft, "Selected References Used in Chapter 1")
    draft_ch2 = find_para_index(draft, "CHAPTER 2: LITERATURE REVIEW")

    keep_indices = list(range(draft_start, draft_skip_start)) + list(range(draft_ch2, len(draft.paragraphs)))
    for idx in keep_indices:
        src = draft.paragraphs[idx]
        style_name = src.style.name if src.style else None
        dst = refs_heading.insert_paragraph_before("", style=style_name)
        dst.alignment = src.alignment
        copy_runs(src, dst)

    # Add architecture figure into methodology after the overall design paragraph.
    figure_marker = "Figure 3.1."
    if figure_marker not in paragraph_texts(revised):
        anchor = find_para_contains(revised, "This design fits the goal of the project.")
        lead = insert_paragraph_after(
            anchor,
            (
                "Figure 3.1 shows the full methodological architecture of the proposed system. "
                "The design is organized into five phases, from public review sources and data "
                "engineering to analytical intelligence, decision support, and final delivery "
                "and validation."
            ),
            style="Normal",
        )
        lead.alignment = WD_ALIGN_PARAGRAPH.LEFT

        image_para = insert_paragraph_after(lead)
        image_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        image_run = image_para.add_run()
        image_run.add_picture(str(FIGURE_PATH), width=Inches(7.2))

        caption = insert_paragraph_after(image_para, style="Normal")
        caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap_run = caption.add_run(
            "Figure 3.1. Proposed system architecture, mapping data flows from public review "
            "sources to multilingual NLP, governance support, and validated system outputs."
        )
        cap_run.italic = True

    refs_text = paragraph_texts(revised)
    if "Wisdom of crowds" not in refs_text and "Bi, J. W." not in refs_text:
        refs_heading = find_para(revised, "References")
        new_ref = insert_paragraph_after(refs_heading, BIO_REF, style="Normal")
        new_ref.alignment = WD_ALIGN_PARAGRAPH.LEFT

    # Normalize heading levels so TOC and thesis hierarchy stay stable.
    for para in revised.paragraphs:
        txt = para.text.strip()
        if not txt:
            continue
        if re.match(r"^CHAPTER\s+\d+:", txt):
            para.style = "Heading 1"
        elif re.match(r"^\d+\.\d+\.\d+\s", txt):
            para.style = "Heading 3"
        elif re.match(r"^\d+\.\d+\s", txt):
            para.style = "Heading 2"

    normalize_paragraph_content(revised)

    settings = revised.settings.element
    update_fields = settings.find(qn("w:updateFields"))
    if update_fields is None:
        update_fields = OxmlElement("w:updateFields")
        settings.append(update_fields)
    update_fields.set(qn("w:val"), "true")

    revised.save(str(OUTPUT_PATH))


if __name__ == "__main__":
    main()
