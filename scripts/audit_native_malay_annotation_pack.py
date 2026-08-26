#!/usr/bin/env python3
"""Audit the native Malay candidate pack before human annotation."""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
PACK_DIR = ROOT / "data/malay_expansion_2026/native_annotation_pack_20260806"
OUTPUT_DIR = ROOT / "outputs/malay_native_collection_20260806"
REPORT_JSON = ROOT / "analysis/MALAY_NATIVE_COLLECTION_QA_2026-08-06.json"
REPORT_MD = ROOT / "analysis/MALAY_NATIVE_COLLECTION_QA_2026-08-06.md"

INTERNAL_CSV = PACK_DIR / "native_malay_internal_key.csv"
ANNOTATOR_A_CSV = PACK_DIR / "native_malay_blind_annotator_A.csv"
ANNOTATOR_B_CSV = PACK_DIR / "native_malay_blind_annotator_B.csv"
TRANSLATION_CSV = PACK_DIR / "malay_translation_420_human_review.csv"

ANNOTATION_COLUMNS = {
    "language_verified",
    "is_complaint",
    "ml_food",
    "ml_service",
    "ml_facility_condition",
    "ml_cleanliness",
    "ml_value",
    "ml_location_access",
    "ml_other",
    "needs_discussion",
    "annotation_complete",
    "annotator_notes",
}
BLINDED_COLUMNS = {
    "candidate_role",
    "heldout_lock",
    "source_group",
    "normalized_text_sha256",
    "alnum_text_sha256",
    "auto_language",
    "auto_language_probability",
    "language_risk",
    "indonesian_risk_score",
}


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        return list(reader.fieldnames or []), rows


def workbook_audit(path: Path, expected_sheets: list[str], expected_data_rows: int) -> dict:
    namespace = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with ZipFile(path) as archive:
        bad_member = archive.testzip()
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        sheet_names = [
            node.attrib["name"] for node in workbook.findall(".//m:sheet", namespace)
        ]
        sheet_xml = [
            archive.read(name)
            for name in archive.namelist()
            if name.startswith("xl/worksheets/sheet") and name.endswith(".xml")
        ]
        ref_errors = sum(content.count(b"#REF!") for content in sheet_xml)
        dimensions = []
        maximum_rows = []
        for content in sheet_xml:
            root = ET.fromstring(content)
            dimension = root.find("m:dimension", namespace)
            dimensions.append(None if dimension is None else dimension.attrib.get("ref"))
            row_numbers = []
            for cell in root.findall(".//m:c", namespace):
                match = re.search(r"(\d+)$", cell.attrib.get("r", ""))
                if match:
                    row_numbers.append(int(match.group(1)))
            maximum_rows.append(max(row_numbers, default=0))

    last_dimension = dimensions[-1] or "not_written_by_exporter"
    last_row = maximum_rows[-1]
    return {
        "file": str(path.relative_to(ROOT)),
        "valid_zip": bad_member is None,
        "sheet_names": sheet_names,
        "expected_sheet_names": expected_sheets,
        "sheet_names_match": sheet_names == expected_sheets,
        "data_sheet_dimension": last_dimension,
        "data_row_count": max(last_row - 1, 0),
        "expected_data_rows": expected_data_rows,
        "data_row_count_match": max(last_row - 1, 0) == expected_data_rows,
        "ref_errors": ref_errors,
    }


def main() -> None:
    internal_columns, internal = read_csv(INTERNAL_CSV)
    a_columns, annotator_a = read_csv(ANNOTATOR_A_CSV)
    b_columns, annotator_b = read_csv(ANNOTATOR_B_CSV)
    translation_columns, translations = read_csv(TRANSLATION_CSV)

    roles = Counter(row["candidate_role"] for row in internal)
    train = [row for row in internal if row["candidate_role"] == "training_candidate"]
    heldout = [
        row for row in internal if row["candidate_role"] == "permanent_heldout_candidate"
    ]
    train_groups = {row["source_group"] for row in train}
    heldout_groups = {row["source_group"] for row in heldout}
    train_hashes = {row["normalized_text_sha256"] for row in train}
    heldout_hashes = {row["normalized_text_sha256"] for row in heldout}

    a_ids = [row["candidate_id"] for row in annotator_a]
    b_ids = [row["candidate_id"] for row in annotator_b]
    internal_ids = [row["candidate_id"] for row in internal]
    annotation_cells_blank = all(
        not row.get(column, "").strip()
        for row in annotator_a + annotator_b
        for column in ANNOTATION_COLUMNS
    )

    language_risk = Counter(row.get("language_risk", "") for row in internal)
    high_confidence_by_role = Counter(
        row["candidate_role"] for row in internal if not row.get("language_risk", "").strip()
    )

    workbook_checks = [
        workbook_audit(
            OUTPUT_DIR / "MALAY_NATIVE_ANNOTATOR_A.xlsx",
            ["Instructions", "Codebook v2", "Annotations"],
            len(internal),
        ),
        workbook_audit(
            OUTPUT_DIR / "MALAY_NATIVE_ANNOTATOR_B.xlsx",
            ["Instructions", "Codebook v2", "Annotations"],
            len(internal),
        ),
        workbook_audit(
            OUTPUT_DIR / "MALAY_NATIVE_INTERNAL_KEY.xlsx",
            ["Summary", "Internal Key"],
            len(internal),
        ),
        workbook_audit(
            OUTPUT_DIR / "MALAY_TRANSLATION_420_HUMAN_REVIEW.xlsx",
            ["Instructions", "Translation Review"],
            len(translations),
        ),
    ]

    checks = {
        "internal_rows": len(internal),
        "unique_candidate_ids": len(set(internal_ids)),
        "unique_normalized_hashes": len({row["normalized_text_sha256"] for row in internal}),
        "roles": dict(roles),
        "training_source_groups": len(train_groups),
        "heldout_source_groups": len(heldout_groups),
        "source_group_overlap": len(train_groups & heldout_groups),
        "normalized_text_hash_overlap": len(train_hashes & heldout_hashes),
        "heldout_lock_consistent": all(
            (row["candidate_role"] == "permanent_heldout_candidate")
            == (row["heldout_lock"] == "yes")
            for row in internal
        ),
        "annotator_a_rows": len(annotator_a),
        "annotator_b_rows": len(annotator_b),
        "annotator_ids_match_internal": set(a_ids) == set(b_ids) == set(internal_ids),
        "annotator_order_is_independent": a_ids != b_ids,
        "blind_columns_absent": not (BLINDED_COLUMNS & set(a_columns))
        and not (BLINDED_COLUMNS & set(b_columns)),
        "annotation_cells_initially_blank": annotation_cells_blank,
        "language_risk_counts": dict(language_risk),
        "high_confidence_by_role": dict(high_confidence_by_role),
        "translation_rows": len(translations),
        "translation_ids_unique": len({row["translation_id"] for row in translations})
        == len(translations),
        "translation_training_only": all(row.get("training_only") == "yes" for row in translations),
        "translation_likely_truncated": sum(
            row.get("translation_qa_flag") == "likely_truncated_or_incomplete"
            for row in translations
        ),
        "translation_review_completeness": sum(
            row.get("translation_qa_flag") == "review_completeness_carefully"
            for row in translations
        ),
        "workbooks": workbook_checks,
        "column_counts": {
            "internal": len(internal_columns),
            "annotator_a": len(a_columns),
            "annotator_b": len(b_columns),
            "translation": len(translation_columns),
        },
    }

    hard_pass = all(
        [
            checks["internal_rows"] == 697,
            checks["unique_candidate_ids"] == 697,
            checks["unique_normalized_hashes"] == 697,
            checks["roles"].get("training_candidate") == 485,
            checks["roles"].get("permanent_heldout_candidate") == 212,
            checks["source_group_overlap"] == 0,
            checks["normalized_text_hash_overlap"] == 0,
            checks["heldout_lock_consistent"],
            checks["annotator_ids_match_internal"],
            checks["annotator_order_is_independent"],
            checks["blind_columns_absent"],
            checks["annotation_cells_initially_blank"],
            checks["translation_rows"] == 420,
            checks["translation_ids_unique"],
            checks["translation_training_only"],
            all(
                item["valid_zip"]
                and item["sheet_names_match"]
                and item["data_row_count_match"]
                and item["ref_errors"] == 0
                for item in workbook_checks
            ),
        ]
    )
    checks["hard_qa_pass"] = hard_pass

    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(checks, indent=2, ensure_ascii=False), encoding="utf-8")

    report = f"""# Native Malay Candidate Pack QA

## Result

**Hard QA: {'PASS' if hard_pass else 'FAIL'}**

- Native candidates: **{len(internal)}**
- Training candidates: **{roles.get('training_candidate', 0)}**
- Permanent held-out candidates: **{roles.get('permanent_heldout_candidate', 0)}**
- Training / held-out source-group overlap: **{len(train_groups & heldout_groups)}**
- Training / held-out normalized-text overlap: **{len(train_hashes & heldout_hashes)}**
- High-confidence candidates before human review: **{high_confidence_by_role.get('training_candidate', 0)} training** and **{high_confidence_by_role.get('permanent_heldout_candidate', 0)} held-out**
- Translation drafts: **{len(translations)} training-only rows**, including **{checks['translation_likely_truncated']} likely incomplete** and **{checks['translation_review_completeness']} requiring careful completeness review**

## Method Safeguards

- Annotator A and B receive the same candidate IDs in different random orders.
- Candidate role, held-out lock, source group, automatic language, and hash fields are absent from both blind workbooks.
- Whole source groups were assigned before annotation; held-out labels are never used for training, threshold tuning, or model selection.
- All candidate labels are blank at handoff. Candidates become gold only after independent annotation and conflict adjudication.
- Translated rows can augment training only. They never count as native Malay and never enter held-out evaluation.

## Acceptance Rule

The target of at least 300 native Malay training complaints and 100-150 permanent held-out Malay reviews is not claimed yet. It is accepted only after humans verify `language_verified=ms`, `is_complaint=yes`, all seven topic columns, and `annotation_complete=yes`. If the retained counts fall below target, collect a second source-disjoint batch.
"""
    REPORT_MD.write_text(report, encoding="utf-8")
    print(json.dumps({"hard_qa_pass": hard_pass, "report": str(REPORT_MD)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
