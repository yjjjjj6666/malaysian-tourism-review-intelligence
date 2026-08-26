from pathlib import Path
from docx import Document
from docx.shared import Pt


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_PATH = ROOT / "temp_group_project_report_template.docx"
MARKDOWN_PATH = ROOT / "results" / "p1_opening_defense_chapter1_rewrite.md"
OUTPUT_PATH = ROOT / "results" / "p1_opening_defense_chapter1_rewrite.docx"


def clear_document(doc: Document) -> None:
    body = doc._element.body
    for child in list(body):
        if child.tag.endswith("sectPr"):
            continue
        body.remove(child)


def add_markdown_to_doc(doc: Document, markdown_text: str) -> None:
    in_refs = False
    style_names = {s.name for s in doc.styles}
    for raw_line in markdown_text.splitlines():
        line = raw_line.rstrip()
        if not line.strip():
            doc.add_paragraph("")
            continue

        if line.startswith("# "):
            p = doc.add_paragraph(style="Heading 1")
            run = p.add_run(line[2:].strip())
            run.bold = True
            continue

        if line.startswith("## "):
            text = line[3:].strip()
            style = "Ref Title" if text.lower().startswith("selected references") else "Heading 1"
            p = doc.add_paragraph(style=style)
            run = p.add_run(text)
            run.bold = True
            if text.lower().startswith("selected references"):
                in_refs = True
            continue

        if line.startswith("### "):
            p = doc.add_paragraph(style="Heading 2")
            run = p.add_run(line[4:].strip())
            run.bold = True
            continue

        if line.startswith("1. ") or line.startswith("2. ") or line.startswith("3. ") or line.startswith("4. ") or line.startswith("5. ") or line.startswith("6. ") or line.startswith("7. ") or line.startswith("8. "):
            list_style = "List Number" if "List Number" in style_names else "Normal"
            doc.add_paragraph(line.strip(), style=list_style)
            continue

        if line.startswith("- "):
            bullet_style = "List Bullet" if "List Bullet" in style_names else "Normal"
            text = line[2:].strip() if bullet_style != "Normal" else f"- {line[2:].strip()}"
            doc.add_paragraph(text, style=bullet_style)
            continue

        if line.startswith("**") and line.endswith("**") and len(line) > 4:
            p = doc.add_paragraph(style="Normal")
            run = p.add_run(line.strip("*"))
            run.bold = True
            continue

        style = "Reference" if in_refs else "Normal"
        doc.add_paragraph(line, style=style if style in style_names else "Normal")


def main() -> None:
    doc = Document(str(TEMPLATE_PATH))
    clear_document(doc)

    # Basic font cleanup for new content.
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Times New Roman"
    normal_style.font.size = Pt(12)

    markdown_text = MARKDOWN_PATH.read_text(encoding="utf-8")
    add_markdown_to_doc(doc, markdown_text)
    doc.save(str(OUTPUT_PATH))
    print(f"written: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
