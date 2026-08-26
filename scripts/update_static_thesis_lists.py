from __future__ import annotations

import argparse
import re
from pathlib import Path

from docx import Document


def load_page_map(path: Path) -> dict[str, int]:
    page_map: dict[str, int] = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if "\t" not in line:
            continue
        title, page = line.rsplit("\t", 1)
        title = title.strip()
        if not re.match(r"^(Table|Figure|Appendix) [A-Z0-9]", title):
            continue
        if re.search(r"\s+\d+$", title):
            continue
        page_map[title] = int(page)
    return page_map


def update_lists(document_path: Path, page_map_path: Path) -> int:
    document = Document(document_path)
    page_map = load_page_map(page_map_path)
    list_start = next(
        i for i, paragraph in enumerate(document.paragraphs) if paragraph.text.strip() == "List of Figures"
    )
    body_start = next(
        i for i, paragraph in enumerate(document.paragraphs) if paragraph.text.strip().startswith("CHAPTER 1:")
    )
    required_titles = {
        paragraph.text.strip()
        for paragraph in document.paragraphs
        if paragraph.style.name == "Caption"
        and paragraph.text.strip().startswith(("Table ", "Figure "))
    }
    required_titles.update(
        paragraph.text.strip()
        for paragraph in document.paragraphs
        if paragraph.style.name == "Heading 1"
        and paragraph.text.strip().startswith("Appendix ")
    )
    updated = 0
    listed_titles: set[str] = set()
    for paragraph in document.paragraphs[list_start + 1 : body_start]:
        raw = paragraph.text.strip()
        if not re.match(r"^(Table|Figure|Appendix) ", raw):
            continue
        title = re.sub(r"(?:\s+\d+)+$", "", raw).strip()
        if title not in page_map:
            raise ValueError(f"No Word page number found for list entry: {title}")
        paragraph.text = f"{title} {page_map[title]}"
        listed_titles.add(title)
        updated += 1
    if listed_titles != required_titles:
        missing = sorted(required_titles - listed_titles)
        extra = sorted(listed_titles - required_titles)
        raise ValueError(f"Static list mismatch; missing={missing}, extra={extra}")
    document.save(document_path)
    return updated


def main() -> None:
    parser = argparse.ArgumentParser(description="Refresh static thesis lists from a Word page map.")
    parser.add_argument("document", type=Path)
    parser.add_argument("page_map", type=Path)
    args = parser.parse_args()
    count = update_lists(args.document.resolve(), args.page_map.resolve())
    print(f"Updated {count} static list entries")


if __name__ == "__main__":
    main()
