#!/usr/bin/env python3
"""Validate and compare the two native Malay annotation workbooks.

The script reads Annotator A even when a spreadsheet program exported it as
headerless CSV with an .xlsx suffix. It never changes the submitted files.
"""

from __future__ import annotations

import csv
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from openpyxl import load_workbook

from compute_multilabel_iaa import (
    LABELS,
    ML,
    bootstrap_alpha_ci,
    krippendorff_alpha,
    masi_distance,
)


ROOT = Path(__file__).resolve().parents[1]
ANNOTATOR_A = ROOT / "MALAY_NATIVE_ANNOTATOR_A.xlsx"
ANNOTATOR_B = ROOT / "MALAY_NATIVE_ANNOTATOR_B.xlsx"
INTERNAL_KEY = (
    ROOT
    / "data/malay_expansion_2026/native_annotation_pack_20260806/native_malay_internal_key.csv"
)
RESULT_DIR = ROOT / "data/malay_expansion_2026/native_annotation_results_20260807"
ANALYSIS_JSON = ROOT / "analysis/MALAY_NATIVE_DUAL_ANNOTATION_RESULTS_2026-08-07.json"
ANALYSIS_MD = ROOT / "analysis/MALAY_NATIVE_DUAL_ANNOTATION_RESULTS_2026-08-07.md"

EXPECTED_COLUMNS = [
    "candidate_id",
    "platform",
    "source_kind",
    "source_name",
    "domain",
    "city",
    "review_date",
    "rating",
    "review_text",
    "language_verified",
    "is_complaint",
    *ML,
    "needs_discussion",
    "annotation_complete",
    "annotator_notes",
]

ALLOWED_LANGUAGE = {"ms", "mixed", "en", "zh", "id", "other", "unusable"}
ALLOWED_COMPLAINT = {"yes", "no", "uncertain"}
ALLOWED_YES_NO = {"yes", "no"}


def text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def canonical_binary(value: Any) -> str:
    value = text(value).casefold()
    if value in {"1", "1.0", "yes", "y", "true", "x"}:
        return "1"
    if value in {"0", "0.0", "no", "n", "false"}:
        return "0"
    return value


def read_internal_key() -> list[dict[str, str]]:
    with INTERNAL_KEY.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def is_zip_workbook(path: Path) -> bool:
    with path.open("rb") as handle:
        return handle.read(4) == b"PK\x03\x04"


def read_submission(path: Path) -> tuple[list[dict[str, str]], str]:
    if is_zip_workbook(path):
        workbook = load_workbook(path, read_only=True, data_only=True)
        if "Annotations" not in workbook.sheetnames:
            raise ValueError(f"{path.name}: missing Annotations sheet")
        rows = workbook["Annotations"].iter_rows(values_only=True)
        header = [text(value) for value in next(rows)]
        if header != EXPECTED_COLUMNS:
            raise ValueError(f"{path.name}: unexpected columns")
        output = [dict(zip(header, [text(value) for value in row])) for row in rows]
        return output, "xlsx"

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        raw = list(csv.reader(handle))
    if not raw:
        raise ValueError(f"{path.name}: empty submission")
    if raw[0] == EXPECTED_COLUMNS:
        raw = raw[1:]
        source_format = "csv_with_xlsx_suffix"
    else:
        source_format = "headerless_csv_with_xlsx_suffix"
    if any(len(row) != len(EXPECTED_COLUMNS) for row in raw):
        bad = [index + 1 for index, row in enumerate(raw) if len(row) != len(EXPECTED_COLUMNS)]
        raise ValueError(f"{path.name}: malformed CSV rows {bad[:10]}")
    return [dict(zip(EXPECTED_COLUMNS, row)) for row in raw], source_format


def normalize_submission(
    rows: list[dict[str, str]],
    internal: list[dict[str, str]],
    annotator: str,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    internal_by_id = {row["candidate_id"]: row for row in internal}
    internal_by_text = {row["review_text"].strip(): row for row in internal}
    corrections: list[dict[str, str]] = []

    for row in rows:
        submitted_id = row["candidate_id"].strip()
        review_text = row["review_text"].strip()
        expected = internal_by_text.get(review_text)
        if expected is None:
            raise ValueError(f"Annotator {annotator}: review text not found in internal key")
        if submitted_id != expected["candidate_id"]:
            corrections.append(
                {
                    "annotator": annotator,
                    "submitted_id": submitted_id,
                    "recovered_id": expected["candidate_id"],
                    "reason": "Recovered from exact review_text match",
                }
            )
            row["candidate_id"] = expected["candidate_id"]

        row["language_verified"] = row["language_verified"].casefold()
        row["is_complaint"] = row["is_complaint"].casefold()
        row["needs_discussion"] = row["needs_discussion"].casefold()
        row["annotation_complete"] = row["annotation_complete"].casefold()
        for column in ML:
            row[column] = canonical_binary(row[column])

    ids = [row["candidate_id"] for row in rows]
    if len(ids) != len(set(ids)):
        duplicates = [key for key, count in Counter(ids).items() if count > 1]
        raise ValueError(f"Annotator {annotator}: duplicate candidate IDs after recovery: {duplicates}")
    if set(ids) != set(internal_by_id):
        raise ValueError(f"Annotator {annotator}: candidate ID set does not match internal key")
    return rows, corrections


def validate_row(row: dict[str, str], annotator: str) -> list[str]:
    errors: list[str] = []
    candidate_id = row["candidate_id"]
    if row["language_verified"] not in ALLOWED_LANGUAGE:
        errors.append(f"{annotator}:{candidate_id}: invalid language_verified")
    if row["is_complaint"] not in ALLOWED_COMPLAINT:
        errors.append(f"{annotator}:{candidate_id}: invalid is_complaint")
    if row["needs_discussion"] not in ALLOWED_YES_NO:
        errors.append(f"{annotator}:{candidate_id}: invalid needs_discussion")
    if row["annotation_complete"] != "yes":
        errors.append(f"{annotator}:{candidate_id}: annotation_complete is not yes")
    if any(row[column] not in {"0", "1"} for column in ML):
        errors.append(f"{annotator}:{candidate_id}: invalid or missing topic label")
    label_count = sum(row[column] == "1" for column in ML)
    if row["is_complaint"] == "no" and label_count:
        errors.append(f"{annotator}:{candidate_id}: no complaint but topic labels present")
    if row["is_complaint"] == "yes" and not label_count:
        errors.append(f"{annotator}:{candidate_id}: complaint yes but no topic label")
    if row["is_complaint"] == "uncertain" and row["needs_discussion"] != "yes":
        errors.append(f"{annotator}:{candidate_id}: uncertain complaint without discussion flag")
    return errors


def categorical_kappa(values_a: list[str], values_b: list[str]) -> float | None:
    if len(values_a) != len(values_b) or not values_a:
        return None
    total = len(values_a)
    observed = sum(a == b for a, b in zip(values_a, values_b)) / total
    count_a = Counter(values_a)
    count_b = Counter(values_b)
    expected = sum(
        count_a[value] / total * count_b[value] / total
        for value in set(count_a) | set(count_b)
    )
    if expected == 1:
        return None
    return (observed - expected) / (1 - expected)


def label_set(row: dict[str, str]) -> frozenset[str]:
    return frozenset(label for label, column in zip(LABELS, ML) if row[column] == "1")


def percent_agreement(values_a: list[str], values_b: list[str]) -> float:
    return sum(a == b for a, b in zip(values_a, values_b)) / len(values_a)


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    internal = read_internal_key()
    internal_by_id = {row["candidate_id"]: row for row in internal}
    raw_a, format_a = read_submission(ANNOTATOR_A)
    raw_b, format_b = read_submission(ANNOTATOR_B)
    rows_a, corrections_a = normalize_submission(raw_a, internal, "A")
    rows_b, corrections_b = normalize_submission(raw_b, internal, "B")

    errors = [
        error
        for annotator, rows in (("A", rows_a), ("B", rows_b))
        for row in rows
        for error in validate_row(row, annotator)
    ]
    if errors:
        raise ValueError("\n".join(errors[:30]))

    by_a = {row["candidate_id"]: row for row in rows_a}
    by_b = {row["candidate_id"]: row for row in rows_b}
    ordered_ids = [row["candidate_id"] for row in internal]

    consensus: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    agreement_pool: list[dict[str, Any]] = []
    label_units: list[list[frozenset[str]]] = []

    for candidate_id in ordered_ids:
        a = by_a[candidate_id]
        b = by_b[candidate_id]
        key = internal_by_id[candidate_id]
        reasons = []
        if a["language_verified"] != b["language_verified"]:
            reasons.append("language")
        if a["is_complaint"] != b["is_complaint"]:
            reasons.append("complaint_state")
        for column in ML:
            if a[column] != b[column]:
                reasons.append(column)
        if a["needs_discussion"] == "yes" or b["needs_discussion"] == "yes":
            reasons.append("discussion_flag")

        label_units.append([label_set(a), label_set(b)])
        base = {
            "candidate_id": candidate_id,
            "platform": key["platform"],
            "source_name": key["source_name"],
            "domain": key["domain"],
            "rating": key["rating"],
            "review_text": key["review_text"],
            "review_scope": "mandatory_conflict" if reasons else "exact_agreement_quality_audit",
            "conflict_fields": ";".join(reasons),
            "A_language_verified": a["language_verified"],
            "B_language_verified": b["language_verified"],
            "A_is_complaint": a["is_complaint"],
            "B_is_complaint": b["is_complaint"],
            **{f"A_{column}": a[column] for column in ML},
            **{f"B_{column}": b[column] for column in ML},
            "A_notes": a["annotator_notes"],
            "B_notes": b["annotator_notes"],
            "final_language_verified": "",
            "final_is_complaint": "",
            **{f"final_{column}": "" for column in ML},
            "final_needs_discussion": "",
            "adjudication_complete": "",
            "adjudication_notes": "",
        }
        if reasons:
            conflicts.append(base)
        else:
            consensus.append(
                {
                    "candidate_id": candidate_id,
                    "language_verified": a["language_verified"],
                    "is_complaint": a["is_complaint"],
                    **{column: a[column] for column in ML},
                    "candidate_role": key["candidate_role"],
                    "heldout_lock": key["heldout_lock"],
                    "normalized_text_sha256": key["normalized_text_sha256"],
                    "review_text": key["review_text"],
                }
            )
            agreement_pool.append(base)

    # Audit 80 exact agreements to detect shared mistakes without exposing split roles.
    randomizer = random.Random(20260807)
    train_agreements = [
        row
        for row in agreement_pool
        if internal_by_id[row["candidate_id"]]["candidate_role"] == "training_candidate"
    ]
    heldout_agreements = [
        row
        for row in agreement_pool
        if internal_by_id[row["candidate_id"]]["candidate_role"]
        == "permanent_heldout_candidate"
    ]
    agreement_audit = randomizer.sample(train_agreements, min(40, len(train_agreements)))
    agreement_audit += randomizer.sample(heldout_agreements, min(40, len(heldout_agreements)))
    review_rows = conflicts + agreement_audit
    randomizer.shuffle(review_rows)

    values_a_language = [by_a[candidate_id]["language_verified"] for candidate_id in ordered_ids]
    values_b_language = [by_b[candidate_id]["language_verified"] for candidate_id in ordered_ids]
    values_a_complaint = [by_a[candidate_id]["is_complaint"] for candidate_id in ordered_ids]
    values_b_complaint = [by_b[candidate_id]["is_complaint"] for candidate_id in ordered_ids]

    per_label: dict[str, dict[str, Any]] = {}
    for label, column in zip(LABELS, ML):
        values_a = [by_a[candidate_id][column] for candidate_id in ordered_ids]
        values_b = [by_b[candidate_id][column] for candidate_id in ordered_ids]
        per_label[label] = {
            "agreement": round(percent_agreement(values_a, values_b), 4),
            "cohen_kappa": (
                None
                if categorical_kappa(values_a, values_b) is None
                else round(categorical_kappa(values_a, values_b), 4)
            ),
            "annotator_a_positive": sum(value == "1" for value in values_a),
            "annotator_b_positive": sum(value == "1" for value in values_b),
        }

    alpha = krippendorff_alpha(label_units, masi_distance)
    alpha_ci = bootstrap_alpha_ci(label_units, n_bootstrap=1000, seed=20260807)

    consensus_counts = Counter(
        row["candidate_role"]
        for row in consensus
        if row["language_verified"] == "ms" and row["is_complaint"] == "yes"
    )
    b_native_complaint_counts = Counter(
        internal_by_id[candidate_id]["candidate_role"]
        for candidate_id in ordered_ids
        if by_b[candidate_id]["language_verified"] == "ms"
        and by_b[candidate_id]["is_complaint"] == "yes"
    )

    result = {
        "input_formats": {"annotator_a": format_a, "annotator_b": format_b},
        "rows": len(ordered_ids),
        "automatic_id_corrections": corrections_a + corrections_b,
        "validation_errors": errors,
        "annotator_distributions": {
            "A_language": dict(Counter(values_a_language)),
            "B_language": dict(Counter(values_b_language)),
            "A_complaint": dict(Counter(values_a_complaint)),
            "B_complaint": dict(Counter(values_b_complaint)),
        },
        "agreement": {
            "language_percent": round(percent_agreement(values_a_language, values_b_language), 4),
            "language_cohen_kappa": categorical_kappa(values_a_language, values_b_language),
            "complaint_percent": round(percent_agreement(values_a_complaint, values_b_complaint), 4),
            "complaint_cohen_kappa": categorical_kappa(values_a_complaint, values_b_complaint),
            "multilabel_krippendorff_alpha_masi": None if alpha is None else round(alpha, 4),
            "multilabel_alpha_bootstrap_95ci": alpha_ci,
            "full_exact_records": len(consensus),
            "full_exact_rate": round(len(consensus) / len(ordered_ids), 4),
            "per_label": per_label,
        },
        "review_workbook": {
            "mandatory_conflicts": len(conflicts),
            "agreement_quality_audit": len(agreement_audit),
            "rows_total": len(review_rows),
        },
        "pre_adjudication_counts": {
            "exact_consensus_native_malay_complaints": dict(consensus_counts),
            "annotator_b_native_malay_complaints": dict(b_native_complaint_counts),
            "target": {
                "training": 300,
                "permanent_heldout_min": 100,
                "permanent_heldout_max": 150,
            },
        },
        "decision": "Do not create final gold until the third blind review and any residual adjudication are complete.",
    }

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(RESULT_DIR / "normalized_annotator_A.csv", rows_a, EXPECTED_COLUMNS)
    write_csv(RESULT_DIR / "normalized_annotator_B.csv", rows_b, EXPECTED_COLUMNS)
    consensus_columns = [
        "candidate_id",
        "language_verified",
        "is_complaint",
        *ML,
        "candidate_role",
        "heldout_lock",
        "normalized_text_sha256",
        "review_text",
    ]
    write_csv(RESULT_DIR / "exact_agreement_consensus.csv", consensus, consensus_columns)
    review_columns = list(review_rows[0])
    write_csv(RESULT_DIR / "native_malay_adjudication_rows.csv", review_rows, review_columns)
    third_blind_columns = [
        "review_id",
        "platform",
        "source_name",
        "domain",
        "rating",
        "review_text",
        "language_verified",
        "is_complaint",
        *ML,
        "needs_discussion",
        "annotation_complete",
        "annotator_notes",
    ]
    third_blind_rows = []
    third_blind_mapping = []
    for index, row in enumerate(review_rows, start=1):
        review_id = f"ms3_{index:04d}"
        third_blind_rows.append(
            {
            "review_id": review_id,
            "platform": row["platform"],
            "source_name": row["source_name"],
            "domain": row["domain"],
            "rating": row["rating"],
            "review_text": row["review_text"],
            "language_verified": "",
            "is_complaint": "",
            **{column: "" for column in ML},
            "needs_discussion": "",
            "annotation_complete": "",
            "annotator_notes": "",
            }
        )
        third_blind_mapping.append(
            {
                "review_id": review_id,
                "candidate_id": row["candidate_id"],
                "review_scope": row["review_scope"],
                "candidate_role": internal_by_id[row["candidate_id"]]["candidate_role"],
            }
        )
    (RESULT_DIR / "native_malay_third_blind_rows.json").write_text(
        json.dumps(
            {"columns": third_blind_columns, "rows": third_blind_rows},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    write_csv(
        RESULT_DIR / "third_blind_internal_mapping.csv",
        third_blind_mapping,
        ["review_id", "candidate_id", "review_scope", "candidate_role"],
    )
    (RESULT_DIR / "native_malay_dual_annotation_results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    ANALYSIS_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    per_label_lines = "\n".join(
        f"| {label} | {values['agreement']:.4f} | {values['cohen_kappa']} | "
        f"{values['annotator_a_positive']} | {values['annotator_b_positive']} |"
        for label, values in per_label.items()
    )
    report = f"""# Native Malay Dual Annotation Audit

## Status

The two submissions contain all {len(ordered_ids)} candidate texts and pass row-level label logic checks. One duplicated Annotator A ID was recovered from an exact review-text match without changing any annotation value.

The submissions must **not** be merged directly into final gold. Annotator A assigned `ms` and `is_complaint=yes` to every row, while Annotator B identified non-Malay/code-mixed rows and {Counter(values_b_complaint).get('no', 0)} non-complaints. This causes zero chance-corrected agreement for both gate decisions.

## Agreement

- Language exact agreement: {result['agreement']['language_percent']:.4f}; Cohen kappa: {result['agreement']['language_cohen_kappa']}
- Complaint-state exact agreement: {result['agreement']['complaint_percent']:.4f}; Cohen kappa: {result['agreement']['complaint_cohen_kappa']}
- Multi-label Krippendorff alpha with MASI distance: {result['agreement']['multilabel_krippendorff_alpha_masi']}; bootstrap 95% CI: [{alpha_ci['ci_low']}, {alpha_ci['ci_high']}]
- Fully exact records: {len(consensus)} / {len(ordered_ids)} ({len(consensus) / len(ordered_ids):.1%})

| Label | Agreement | Cohen kappa | A positives | B positives |
|---|---:|---:|---:|---:|
{per_label_lines}

## Required Review

- Mandatory conflict rows: {len(conflicts)}
- Random quality audit of exact agreements: {len(agreement_audit)}
- Total rows in the adjudication workbook: {len(review_rows)}

The third reviewer must use the original review and Codebook v2 without seeing A/B answers. Neutral `ms3_####` IDs replace the earlier role-bearing candidate IDs. Final target counts will be calculated only after three-rater majority resolution and residual adjudication.

The first two workbooks hid the explicit split column but retained `msgptrain` / `msgphold` ID prefixes. Their annotations remain usable, but strict split blinding must not be claimed for that stage. The third review removes this design weakness.

## Preliminary Count Check

- Exact-consensus native Malay complaints: {consensus_counts.get('training_candidate', 0)} training and {consensus_counts.get('permanent_heldout_candidate', 0)} held-out.
- Annotator B alone identifies: {b_native_complaint_counts.get('training_candidate', 0)} training and {b_native_complaint_counts.get('permanent_heldout_candidate', 0)} held-out.

These are diagnostic counts, not final gold counts.
"""
    ANALYSIS_MD.write_text(report, encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
