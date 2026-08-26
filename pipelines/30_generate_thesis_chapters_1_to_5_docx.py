from pathlib import Path
from docx import Document
from docx.shared import Pt


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_PATH = ROOT / "group_project_report_template.docx"
OUTPUT_PATH = ROOT / "results" / "thesis_chapters_1_to_5_draft.docx"
COMBINED_MARKDOWN_PATH = ROOT / "results" / "thesis_chapters_1_to_5_draft.md"
CHAPTER_PATHS = [
    ROOT / "results" / "p1_opening_defense_chapter1_rewrite.md",
    ROOT / "results" / "chapter2_literature_review_rewrite.md",
    ROOT / "results" / "chapter3_methodology_rewrite.md",
    ROOT / "results" / "chapter4_results_and_discussion_rewrite.md",
    ROOT / "results" / "chapter5_conclusion_and_future_work_rewrite.md",
]


def clear_document(doc: Document) -> None:
    body = doc._element.body
    for child in list(body):
        if child.tag.endswith("sectPr"):
            continue
        body.remove(child)


def add_markdown_to_doc(doc: Document, markdown_text: str) -> None:
    style_names = {s.name for s in doc.styles}
    in_refs = False

    for raw_line in markdown_text.splitlines():
        line = raw_line.rstrip()
        if not line.strip():
            doc.add_paragraph("")
            continue

        if line.startswith("---"):
            continue

        if line.startswith("# "):
            p = doc.add_paragraph(style="Heading 1")
            run = p.add_run(line[2:].strip())
            run.bold = True
            in_refs = False
            continue

        if line.startswith("## "):
            text = line[3:].strip()
            style = "Ref Title" if text.lower().startswith("selected references") else "Heading 2"
            if style not in style_names:
                style = "Heading 1" if "Heading 1" in style_names else "Normal"
            p = doc.add_paragraph(style=style)
            run = p.add_run(text)
            run.bold = True
            in_refs = text.lower().startswith("selected references")
            continue

        if line.startswith("### "):
            style = "Heading 3" if "Heading 3" in style_names else "Heading 2"
            p = doc.add_paragraph(style=style)
            run = p.add_run(line[4:].strip())
            run.bold = True
            continue

        if line[:3] in {"1. ", "2. ", "3. ", "4. ", "5. ", "6. ", "7. ", "8. ", "9. "}:
            style = "List Number" if "List Number" in style_names else "Normal"
            doc.add_paragraph(line.strip(), style=style)
            continue

        if line.startswith("- "):
            style = "List Bullet" if "List Bullet" in style_names else "Normal"
            text = line[2:].strip() if style != "Normal" else f"- {line[2:].strip()}"
            doc.add_paragraph(text, style=style)
            continue

        if line.startswith("**") and line.endswith("**") and len(line) > 4:
            p = doc.add_paragraph(style="Normal")
            run = p.add_run(line.strip("*"))
            run.bold = True
            continue

        style = "Reference" if in_refs and "Reference" in style_names else "Normal"
        doc.add_paragraph(line, style=style)


def build_combined_markdown() -> str:
    parts = []
    for path in CHAPTER_PATHS:
        text = path.read_text(encoding="utf-8").strip()
        if path.name == "p1_opening_defense_chapter1_rewrite.md":
            marker = "## Study Title"
            if marker in text:
                text = text[text.index(marker):].strip()
        parts.append(text)
    combined = "\n\n---\n\n".join(parts) + "\n"
    COMBINED_MARKDOWN_PATH.write_text(combined, encoding="utf-8")
    return combined


def main() -> None:
    markdown_text = build_combined_markdown()
    doc = Document(str(TEMPLATE_PATH))
    clear_document(doc)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Times New Roman"
    normal_style.font.size = Pt(12)

    add_markdown_to_doc(doc, markdown_text)
    doc.save(str(OUTPUT_PATH))
    print(f"written: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
