from __future__ import annotations

import argparse
from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn


PAGE_MAP = {
    "Table 4.1: Leakage-safe grouped sentiment data audit.": 64,
    "Table 4.2: Leakage-safe grouped sentiment model results.": 64,
    "Table 4.3: Paired bootstrap comparison between XLM-R and mBERT.": 65,
    "Table 4.4: Model and data development stages from Round 5 to Round 11.": 66,
    "Table 4.5: Research model and deployment model roles.": 67,
    "Table 4.6: Round 9 controlled test result.": 68,
    "Table 4.7: Round 9 natural audit result.": 69,
    "Table 4.8: Round 10 external audit-like stress test.": 70,
    "Table 4.9: Round 11 deployment model result.": 71,
    "Table 4.10: User study summary.": 73,
    "Table 4.11: Round 11 software test summary.": 74,
    "Table 4.12: Ablation and negative findings.": 74,
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("document", type=Path)
    args = parser.parse_args()
    document = Document(args.document)
    changed = 0
    in_list_of_tables = False
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if text == "List of Tables":
            in_list_of_tables = True
            continue
        if text == "List of Symbols and Abbreviations":
            in_list_of_tables = False
        if not in_list_of_tables:
            continue
        for caption, page in PAGE_MAP.items():
            if text.startswith(caption):
                paragraph.text = f"{caption} {page}"
                changed += 1
                break
    if changed != len(PAGE_MAP):
        raise ValueError(f"Expected {len(PAGE_MAP)} List of Tables replacements, changed {changed}")
    for table in document.tables:
        for row_index, row in enumerate(table.rows):
            row_properties = row._tr.get_or_add_trPr()
            if row_properties.find(qn("w:cantSplit")) is None:
                row_properties.append(OxmlElement("w:cantSplit"))
            if row_index == 0 and row_properties.find(qn("w:tblHeader")) is None:
                header = OxmlElement("w:tblHeader")
                header.set(qn("w:val"), "true")
                row_properties.append(header)
    document.save(args.document)
    print(f"Updated {changed} List of Tables page numbers in {args.document}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
