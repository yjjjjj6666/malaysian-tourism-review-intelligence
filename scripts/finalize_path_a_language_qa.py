#!/usr/bin/env python3
"""Apply the completed Path A language-only QA without changing topic gold."""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/path_a_final_20260806/path_a_multilabel_gold_full_2086.csv"
WORKBOOK = ROOT / "PATH_A_126_LANGUAGE_ONLY_QA.xlsx"
QA_DIR = ROOT / "data/path_a_final_20260806/language_qa_20260806/completed_20260806"
DECISIONS = QA_DIR / "path_a_language_qa_completed_decisions.json"
VALIDATION = QA_DIR / "path_a_language_qa_completed_validation.json"
OUTPUT_DIR = ROOT / "data/path_a_final_20260806/language_verified_20260806"
FINAL_GOLD = OUTPUT_DIR / "path_a_multilabel_gold_language_verified_2085.csv"
EXCLUSIONS = OUTPUT_DIR / "path_a_language_qa_exclusions_1.csv"
MANIFEST = OUTPUT_DIR / "path_a_language_verified_manifest.json"
REPORT = OUTPUT_DIR / "PATH_A_LANGUAGE_QA_FREEZE_REPORT.md"
ARCHIVE = OUTPUT_DIR / "returned_language_qa"

LABEL_COLUMNS = [
    "final_ml_food",
    "final_ml_service",
    "final_ml_facility_condition",
    "final_ml_cleanliness",
    "final_ml_value",
    "final_ml_location_access",
    "final_ml_other",
]
TARGET_LANGUAGES = {"en", "ms", "zh", "mixed"}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    validation = json.loads(VALIDATION.read_text(encoding="utf-8"))
    if validation["validation_error_count"] or validation["immutable_change_count"]:
        raise ValueError("Completed language QA did not pass validation")

    source = pd.read_csv(SOURCE, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    decisions = pd.DataFrame(json.loads(DECISIONS.read_text(encoding="utf-8")))
    if len(source) != 2086 or source["path_a_item_id"].nunique() != 2086:
        raise ValueError("Expected frozen 2,086-row Path A source")
    if len(decisions) != 126 or decisions["path_a_item_id"].nunique() != 126:
        raise ValueError("Expected 126 unique completed language decisions")

    decision_by_id = decisions.set_index("path_a_item_id").to_dict(orient="index")
    topic_before = source[["path_a_item_id", "final_is_complaint", *LABEL_COLUMNS]].copy()
    source["language_pre_qa"] = source["language"]
    source["language_qa_reviewed"] = "no"
    source["language_qa_exclusion_reason"] = ""
    source["language_qa_notes"] = ""
    source["final_language_verified"] = source["language"]
    include_mask = pd.Series(True, index=source.index)

    for index, row in source.iterrows():
        item_id = row["path_a_item_id"]
        decision = decision_by_id.get(item_id)
        if decision is None:
            if row["language"] not in TARGET_LANGUAGES:
                raise ValueError(f"Unreviewed nonstandard language for {item_id}: {row['language']}")
            continue
        source.at[index, "language_qa_reviewed"] = "yes"
        source.at[index, "language_qa_exclusion_reason"] = decision["exclusion_reason"]
        source.at[index, "language_qa_notes"] = decision["qa_notes"]
        if decision["include_in_trilingual_core"] == "no":
            include_mask.at[index] = False
            source.at[index, "final_language_verified"] = ""
            continue
        language = decision["final_language_verified"]
        if language not in TARGET_LANGUAGES:
            raise ValueError(f"Invalid final language for {item_id}: {language}")
        source.at[index, "language"] = language
        source.at[index, "final_language_verified"] = language

    included = source.loc[include_mask].copy().reset_index(drop=True)
    excluded = source.loc[~include_mask].copy().reset_index(drop=True)
    if len(included) != 2085 or len(excluded) != 1:
        raise ValueError(f"Unexpected Path A QA result: included={len(included)}, excluded={len(excluded)}")
    if included["path_a_item_id"].nunique() != len(included):
        raise ValueError("Duplicate Path A IDs after language QA")
    if included["review_text_hash"].nunique() != len(included):
        raise ValueError("Duplicate normalized texts after language QA")
    if not set(included["language"]).issubset(TARGET_LANGUAGES):
        raise ValueError("Non-target language remains in Path A core")

    topic_after = source[["path_a_item_id", "final_is_complaint", *LABEL_COLUMNS]].copy()
    if not topic_before.equals(topic_after):
        raise ValueError("Complaint or topic gold changed during language-only QA")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    included.to_csv(FINAL_GOLD, index=False, encoding="utf-8-sig")
    excluded.to_csv(EXCLUSIONS, index=False, encoding="utf-8-sig")
    shutil.copy2(WORKBOOK, ARCHIVE / WORKBOOK.name)
    shutil.copy2(VALIDATION, ARCHIVE / VALIDATION.name)
    shutil.copy2(DECISIONS, ARCHIVE / DECISIONS.name)

    language_counts = included["language"].value_counts().sort_index().to_dict()
    reviewed_language_counts = (
        included.loc[included["language_qa_reviewed"].eq("yes"), "language"]
        .value_counts()
        .sort_index()
        .to_dict()
    )
    label_counts = {column.removeprefix("final_ml_"): int(pd.to_numeric(included[column]).sum()) for column in LABEL_COLUMNS}
    manifest = {
        "freeze_date": datetime.now().isoformat(timespec="seconds"),
        "source_rows": int(len(source)),
        "final_core_rows": int(len(included)),
        "excluded_rows": int(len(excluded)),
        "reviewed_rows": int(len(decisions)),
        "changed_language_rows": int(validation["changed_language_rows"]),
        "language_counts": language_counts,
        "reviewed_language_counts": reviewed_language_counts,
        "complaint_counts": included["final_is_complaint"].value_counts().sort_index().to_dict(),
        "label_counts": label_counts,
        "topic_gold_unchanged": True,
        "completed_workbook_sha256": file_sha256(WORKBOOK),
        "final_gold_sha256": file_sha256(FINAL_GOLD),
        "exclusions_sha256": file_sha256(EXCLUSIONS),
    }
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    REPORT.write_text(
        "\n".join(
            [
                "# Path A Language QA Freeze Report",
                "",
                f"Date: {datetime.now().date().isoformat()}",
                "",
                "## Decision",
                "",
                "The 126-row language-only QA passed all structural and logic checks. It did not change complaint status or any topic label.",
                "",
                "## Final Path A core",
                "",
                f"- Source rows: {len(source):,}",
                f"- Included rows: {len(included):,}",
                f"- Excluded rows: {len(excluded):,}",
                f"- Reviewed rows: {len(decisions):,}",
                f"- Language values changed: {validation['changed_language_rows']:,}",
                f"- Final language counts: {json.dumps(language_counts, ensure_ascii=False)}",
                "",
                "## Exclusion",
                "",
                f"- {excluded.iloc[0]['path_a_item_id']}: {excluded.iloc[0]['language_qa_exclusion_reason']}",
                "",
                "## Scientific rule",
                "",
                "This pass verifies language metadata only. The original blind-annotation and adjudicated topic gold remain unchanged.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
