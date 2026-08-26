"""Convert thesis_drafts markdown into a styled .docx file.

Usage:
    python scripts/md_to_docx.py thesis_drafts/P2_chapters_1_to_4_revised_2026-04-27.md
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

try:
    from docx import Document
    from docx.shared import Pt
    from docx.enum.style import WD_STYLE_TYPE
except ImportError:
    print("python-docx is required. Install with: pip install python-docx")
    sys.exit(1)


def add_paragraph(doc: Document, text: str, style: str | None = None) -> None:
    p = doc.add_paragraph(text, style=style)
    return p


def parse_md_table(lines: list[str]) -> list[list[str]] | None:
    """Parse a contiguous Markdown table block. Returns rows of cells."""
    if len(lines) < 2 or "|" not in lines[0] or set(lines[1].replace("|", "").strip()) - set("-: ") != set():
        return None
    rows = []
    for line in lines:
        if "|" not in line:
            break
        if set(line.replace("|", "").strip()) - set("-: ") == set():
            continue  # separator
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        rows.append(cells)
    return rows if rows else None


def main(md_path: Path) -> None:
    text = md_path.read_text(encoding="utf-8")
    lines = text.split("\n")

    doc = Document()
    # Default body font
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(12)

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped = line.rstrip()

        # Blank
        if not stripped:
            i += 1
            continue

        # Heading: # / ## / ### / ####
        m = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if m:
            level = len(m.group(1))
            heading_text = m.group(2).strip()
            doc.add_heading(heading_text, level=min(level, 4))
            i += 1
            continue

        # Horizontal rule
        if stripped.strip() in ("---", "***"):
            i += 1
            continue

        # Table block (look ahead)
        if "|" in stripped and i + 1 < n and "|" in lines[i + 1] and set(lines[i + 1].replace("|", "").strip()) - set("-: ") == set():
            block = []
            j = i
            while j < n and lines[j].strip() and "|" in lines[j]:
                block.append(lines[j])
                j += 1
            rows = parse_md_table(block)
            if rows:
                t = doc.add_table(rows=len(rows), cols=len(rows[0]))
                t.style = "Light Grid Accent 1"
                for ri, row in enumerate(rows):
                    for ci, cell in enumerate(row):
                        # strip markdown formatting in cell
                        cell_clean = re.sub(r"\*\*(.*?)\*\*", r"\1", cell)
                        t.cell(ri, ci).text = cell_clean
                i = j
                continue

        # Bullet list
        if stripped.lstrip().startswith(("- ", "* ")):
            bullet_text = stripped.lstrip()[2:]
            bullet_text = re.sub(r"\*\*(.*?)\*\*", r"\1", bullet_text)
            doc.add_paragraph(bullet_text, style="List Bullet")
            i += 1
            continue

        # Plain paragraph (collect contiguous non-empty lines)
        para_lines = []
        while i < n and lines[i].strip() and not re.match(r"^#{1,6}\s", lines[i]) \
                and not lines[i].strip() in ("---", "***") \
                and not lines[i].lstrip().startswith(("- ", "* ")) \
                and not ("|" in lines[i] and i + 1 < n and "|" in lines[i + 1] and set(lines[i + 1].replace("|", "").strip()) - set("-: ") == set()):
            para_lines.append(lines[i].rstrip())
            i += 1
        para = " ".join(para_lines).strip()
        # Strip markdown bold/italic tokens but keep content
        para = re.sub(r"\*\*(.*?)\*\*", r"\1", para)
        para = re.sub(r"`([^`]+)`", r"\1", para)
        if para:
            doc.add_paragraph(para)

    out_path = md_path.with_suffix(".docx")
    doc.save(out_path)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python scripts/md_to_docx.py <md_file>")
        sys.exit(1)
    main(Path(sys.argv[1]))
