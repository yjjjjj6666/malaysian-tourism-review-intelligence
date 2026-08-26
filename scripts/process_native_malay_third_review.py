#!/usr/bin/env python3
"""Process the third blind Malay review and prepare the remaining blind QA."""

from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from openpyxl import load_workbook

from compute_multilabel_iaa import (
    LABELS,
    ML,
    bootstrap_alpha_ci,
    fleiss_kappa_binary,
    krippendorff_alpha,
    masi_distance,
)


ROOT = Path(__file__).resolve().parents[1]
THIRD_SUBMISSION = ROOT / "3.xlsx"
RESULT_DIR = ROOT / "data/malay_expansion_2026/native_annotation_results_20260807"
INTERNAL_KEY = (
    ROOT
    / "data/malay_expansion_2026/native_annotation_pack_20260806/native_malay_internal_key.csv"
)
ANALYSIS_JSON = ROOT / "analysis/MALAY_NATIVE_THIRD_REVIEW_RESULTS_2026-08-07.json"
ANALYSIS_MD = ROOT / "analysis/MALAY_NATIVE_THIRD_REVIEW_RESULTS_2026-08-07.md"

EXPECTED_COLUMNS = [
    "review_id",
    "language_verified",
    "is_complaint",
    *ML,
    "needs_discussion",
    "annotation_complete",
    "annotator_notes",
]
DECISION_FIELDS = ["language_verified", "is_complaint", *ML]
ALLOWED_LANGUAGE = {"ms", "mixed", "en", "zh", "id", "other", "unusable"}
ALLOWED_COMPLAINT = {"yes", "no", "uncertain"}


def value_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def canonical_binary(value: Any) -> str:
    value = value_text(value).casefold()
    if value in {"1", "1.0", "yes", "y", "true", "x"}:
        return "1"
    if value in {"0", "0.0", "no", "n", "false"}:
        return "0"
    return value


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def is_zip_workbook(path: Path) -> bool:
    with path.open("rb") as handle:
        return handle.read(4) == b"PK\x03\x04"


def read_third_submission() -> tuple[list[dict[str, str]], str]:
    if is_zip_workbook(THIRD_SUBMISSION):
        workbook = load_workbook(THIRD_SUBMISSION, read_only=True, data_only=True)
        sheet_name = "Third Blind Review" if "Third Blind Review" in workbook.sheetnames else workbook.sheetnames[0]
        iterator = workbook[sheet_name].iter_rows(values_only=True)
        header = [value_text(value) for value in next(iterator)]
        if header != EXPECTED_COLUMNS:
            raise ValueError("Third submission has unexpected workbook columns")
        rows = [dict(zip(header, [value_text(value) for value in row])) for row in iterator]
        return rows, "xlsx"

    with THIRD_SUBMISSION.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if list(reader.fieldnames or []) != EXPECTED_COLUMNS:
            raise ValueError("Third submission has unexpected CSV columns")
        return list(reader), "csv_with_xlsx_suffix"


def normalize_row(row: dict[str, str]) -> dict[str, str]:
    output = {column: value_text(row.get(column, "")) for column in EXPECTED_COLUMNS}
    output["language_verified"] = output["language_verified"].casefold()
    output["is_complaint"] = output["is_complaint"].casefold()
    output["needs_discussion"] = output["needs_discussion"].casefold()
    output["annotation_complete"] = output["annotation_complete"].casefold()
    for column in ML:
        output[column] = canonical_binary(output[column])
    return output


def validate_row(row: dict[str, str]) -> list[str]:
    errors = []
    review_id = row["review_id"]
    if row["language_verified"] not in ALLOWED_LANGUAGE:
        errors.append(f"{review_id}: invalid language_verified")
    if row["is_complaint"] not in ALLOWED_COMPLAINT:
        errors.append(f"{review_id}: invalid is_complaint")
    if row["needs_discussion"] not in {"yes", "no"}:
        errors.append(f"{review_id}: invalid needs_discussion")
    if row["annotation_complete"] != "yes":
        errors.append(f"{review_id}: annotation_complete must be yes")
    if any(row[column] not in {"0", "1"} for column in ML):
        errors.append(f"{review_id}: invalid or missing topic label")
    label_count = sum(row[column] == "1" for column in ML)
    if row["is_complaint"] == "no" and label_count:
        errors.append(f"{review_id}: no complaint but topic labels are present")
    if row["is_complaint"] == "yes" and not label_count:
        errors.append(f"{review_id}: complaint yes but no topic label is present")
    if row["is_complaint"] == "uncertain" and row["needs_discussion"] != "yes":
        errors.append(f"{review_id}: uncertain complaint without discussion flag")
    return errors


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def label_set(row: dict[str, str]) -> frozenset[str]:
    return frozenset(label for label, column in zip(LABELS, ML) if row[column] == "1")


def fleiss_kappa_categorical(units: list[list[str]]) -> float | None:
    if not units:
        return None
    n_raters = len(units[0])
    if n_raters < 2 or any(len(unit) != n_raters for unit in units):
        return None
    categories = sorted({value for unit in units for value in unit})
    total_items = len(units)
    per_item_agreement = []
    category_totals = Counter()
    for unit in units:
        counts = Counter(unit)
        category_totals.update(counts)
        agreement = sum(count * (count - 1) for count in counts.values())
        per_item_agreement.append(agreement / (n_raters * (n_raters - 1)))
    observed = sum(per_item_agreement) / total_items
    expected = sum(
        (category_totals[category] / (total_items * n_raters)) ** 2
        for category in categories
    )
    if expected == 1:
        return None
    return (observed - expected) / (1 - expected)


def majority(values: list[str]) -> str | None:
    counts = Counter(values)
    value, count = counts.most_common(1)[0]
    return value if count >= 2 else None


def main() -> None:
    raw_rows, source_format = read_third_submission()
    normalized = [normalize_row(row) for row in raw_rows]
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in normalized:
        grouped[row["review_id"]].append(row)

    mapping_rows = read_csv(RESULT_DIR / "third_blind_internal_mapping.csv")
    mapping = {row["review_id"]: row for row in mapping_rows}
    if set(grouped) != set(mapping):
        missing = sorted(set(mapping) - set(grouped))
        extra = sorted(set(grouped) - set(mapping))
        raise ValueError(f"Third review ID mismatch. Missing={missing[:10]} Extra={extra[:10]}")

    # Duplicate rows are explicit corrections in this submission. The later row is
    # logically complete and supersedes the earlier row; preserve both counts in QA.
    duplicate_ids = sorted(review_id for review_id, rows in grouped.items() if len(rows) > 1)
    conflicting_duplicate_ids = sorted(
        review_id
        for review_id, rows in grouped.items()
        if len({tuple(row[field] for field in DECISION_FIELDS) for row in rows}) > 1
    )
    third_by_review_id = {review_id: rows[-1] for review_id, rows in grouped.items()}
    validation_errors = [
        error
        for row in third_by_review_id.values()
        for error in validate_row(row)
    ]
    if validation_errors:
        raise ValueError("\n".join(validation_errors[:30]))

    annotator_a = {row["candidate_id"]: row for row in read_csv(RESULT_DIR / "normalized_annotator_A.csv")}
    annotator_b = {row["candidate_id"]: row for row in read_csv(RESULT_DIR / "normalized_annotator_B.csv")}
    internal_rows = read_csv(INTERNAL_KEY)
    internal = {row["candidate_id"]: row for row in internal_rows}

    third_by_candidate_id = {
        mapping[review_id]["candidate_id"]: row
        for review_id, row in third_by_review_id.items()
    }
    reviewed_candidate_ids = [mapping[row["review_id"]]["candidate_id"] for row in mapping_rows]

    language_units = []
    complaint_units = []
    label_units = []
    per_label_positive_counts = {label: [] for label in LABELS}
    full_three_way_agreement = 0
    provisional_rows = []
    provisional_residual = []

    for candidate_id in reviewed_candidate_ids:
        a = annotator_a[candidate_id]
        b = annotator_b[candidate_id]
        c = third_by_candidate_id[candidate_id]
        language_units.append([a["language_verified"], b["language_verified"], c["language_verified"]])
        complaint_units.append([a["is_complaint"], b["is_complaint"], c["is_complaint"]])
        sets = [label_set(a), label_set(b), label_set(c)]
        label_units.append(sets)
        for label, column in zip(LABELS, ML):
            per_label_positive_counts[label].append(sum(row[column] == "1" for row in (a, b, c)))

        if all(a[field] == b[field] == c[field] for field in DECISION_FIELDS):
            full_three_way_agreement += 1

        final_language = majority([a["language_verified"], b["language_verified"], c["language_verified"]])
        final_complaint = majority([a["is_complaint"], b["is_complaint"], c["is_complaint"]])
        final_labels = {
            column: majority([a[column], b[column], c[column]]) for column in ML
        }
        reasons = []
        if final_language is None:
            reasons.append("no_language_majority")
        if final_complaint is None:
            reasons.append("no_complaint_majority")
        if any(value is None for value in final_labels.values()):
            reasons.append("no_label_majority")
        if final_complaint == "no" and any(value == "1" for value in final_labels.values()):
            reasons.append("majority_logic_no_with_labels")
        if final_complaint == "yes" and not any(value == "1" for value in final_labels.values()):
            reasons.append("majority_logic_yes_without_label")
        if c["needs_discussion"] == "yes":
            reasons.append("third_reviewer_discussion")

        role = internal[candidate_id]["candidate_role"]
        review_id = next(key for key, row in mapping.items() if row["candidate_id"] == candidate_id)
        review_scope = mapping[review_id]["review_scope"]
        if review_scope == "exact_agreement_quality_audit" and any(
            c[field] != a[field] for field in DECISION_FIELDS
        ):
            reasons.append("agreement_audit_disagreement")

        output = {
            "candidate_id": candidate_id,
            "candidate_role": role,
            "language_verified": final_language or "",
            "is_complaint": final_complaint or "",
            **{column: final_labels[column] or "" for column in ML},
            "review_scope": review_scope,
            "requires_residual_adjudication": "yes" if reasons else "no",
            "residual_reasons": ";".join(reasons),
            "review_text": internal[candidate_id]["review_text"],
        }
        provisional_rows.append(output)
        if reasons:
            provisional_residual.append(output)

    audit_candidate_ids = [
        row["candidate_id"]
        for row in mapping_rows
        if row["review_scope"] == "exact_agreement_quality_audit"
    ]
    audit_exact = sum(
        all(
            third_by_candidate_id[candidate_id][field] == annotator_a[candidate_id][field]
            for field in DECISION_FIELDS
        )
        for candidate_id in audit_candidate_ids
    )
    audit_rate = audit_exact / len(audit_candidate_ids)

    consensus_rows = read_csv(RESULT_DIR / "exact_agreement_consensus.csv")
    already_reviewed = set(third_by_candidate_id)
    remaining_consensus = [
        row for row in consensus_rows if row["candidate_id"] not in already_reviewed
    ]
    if len(remaining_consensus) != 242:
        raise ValueError(f"Expected 242 remaining agreement rows, found {len(remaining_consensus)}")

    randomizer = random.Random(20260807 + 1)
    randomizer.shuffle(remaining_consensus)
    remaining_rows = []
    remaining_mapping = []
    for index, row in enumerate(remaining_consensus, start=1):
        review_id = f"ms3r_{index:04d}"
        internal_row = internal[row["candidate_id"]]
        remaining_rows.append(
            {
                "review_id": review_id,
                "platform": internal_row["platform"],
                "source_name": internal_row["source_name"],
                "domain": internal_row["domain"],
                "rating": internal_row["rating"],
                "review_text": internal_row["review_text"],
                "language_verified": "",
                "is_complaint": "",
                **{column: "" for column in ML},
                "needs_discussion": "",
                "annotation_complete": "",
                "annotator_notes": "",
            }
        )
        remaining_mapping.append(
            {
                "review_id": review_id,
                "candidate_id": row["candidate_id"],
                "candidate_role": internal_row["candidate_role"],
                "normalized_text_sha256": internal_row["normalized_text_sha256"],
            }
        )

    alpha = krippendorff_alpha(label_units, masi_distance)
    alpha_ci = bootstrap_alpha_ci(label_units, n_bootstrap=1000, seed=20260807)
    language_kappa = fleiss_kappa_categorical(language_units)
    complaint_kappa = fleiss_kappa_categorical(complaint_units)
    per_label = {}
    for label in LABELS:
        counts = per_label_positive_counts[label]
        per_label[label] = {
            "fleiss_kappa": (
                None
                if fleiss_kappa_binary(counts, 3) is None
                else round(fleiss_kappa_binary(counts, 3), 4)
            ),
            "unanimous_agreement": round(
                sum(count in {0, 3} for count in counts) / len(counts), 4
            ),
        }

    provisional_eligible = Counter(
        row["candidate_role"]
        for row in provisional_rows
        if row["requires_residual_adjudication"] == "no"
        and row["language_verified"] == "ms"
        and row["is_complaint"] == "yes"
    )
    result = {
        "source_format": source_format,
        "raw_rows": len(raw_rows),
        "unique_review_ids": len(third_by_review_id),
        "duplicate_correction_ids": duplicate_ids,
        "n_duplicate_correction_ids": len(duplicate_ids),
        "n_conflicting_duplicate_corrections": len(conflicting_duplicate_ids),
        "duplicate_policy": "Later row supersedes earlier row after row-level logic validation.",
        "validation_errors": validation_errors,
        "reviewed_scope": {
            "mandatory_conflicts": sum(
                row["review_scope"] == "mandatory_conflict" for row in mapping_rows
            ),
            "agreement_quality_audit": len(audit_candidate_ids),
        },
        "agreement_quality_audit": {
            "exact_matches": audit_exact,
            "rows": len(audit_candidate_ids),
            "exact_rate": round(audit_rate, 4),
            "mismatch_rate": round(1 - audit_rate, 4),
            "acceptance_threshold": 0.95,
            "passed": audit_rate >= 0.95,
        },
        "three_rater_agreement_on_455": {
            "language_fleiss_kappa": None if language_kappa is None else round(language_kappa, 4),
            "complaint_fleiss_kappa": None if complaint_kappa is None else round(complaint_kappa, 4),
            "multilabel_krippendorff_alpha_masi": None if alpha is None else round(alpha, 4),
            "multilabel_alpha_bootstrap_95ci": alpha_ci,
            "full_three_way_exact": full_three_way_agreement,
            "full_three_way_exact_rate": round(full_three_way_agreement / len(reviewed_candidate_ids), 4),
            "per_label": per_label,
        },
        "provisional_majority": {
            "resolved_without_residual": len(provisional_rows) - len(provisional_residual),
            "requires_residual_adjudication": len(provisional_residual),
            "eligible_native_malay_complaints_without_residual": dict(provisional_eligible),
        },
        "remaining_third_blind_review": {
            "rows": len(remaining_rows),
            "reason": "Agreement audit exact rate is below 95%; review all untested A/B agreements before final gold.",
        },
        "decision": "Do not lock final gold until the remaining 242-row third blind review is complete.",
    }

    write_csv(RESULT_DIR / "normalized_third_review_455.csv", list(third_by_review_id.values()), EXPECTED_COLUMNS)
    provisional_columns = [
        "candidate_id",
        "candidate_role",
        "language_verified",
        "is_complaint",
        *ML,
        "review_scope",
        "requires_residual_adjudication",
        "residual_reasons",
        "review_text",
    ]
    write_csv(RESULT_DIR / "provisional_three_rater_majority_455.csv", provisional_rows, provisional_columns)
    write_csv(RESULT_DIR / "provisional_residual_455.csv", provisional_residual, provisional_columns)
    write_csv(
        RESULT_DIR / "remaining_third_blind_internal_mapping.csv",
        remaining_mapping,
        ["review_id", "candidate_id", "candidate_role", "normalized_text_sha256"],
    )
    (RESULT_DIR / "native_malay_remaining_third_blind_rows.json").write_text(
        json.dumps(
            {
                "columns": [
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
                ],
                "rows": remaining_rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (RESULT_DIR / "native_malay_third_review_results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    ANALYSIS_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    report = f"""# Native Malay Third Blind Review Audit

## Input Validation

- Raw submitted rows: {len(raw_rows)}
- Unique review IDs: {len(third_by_review_id)} / 455
- Duplicate correction IDs: {len(duplicate_ids)}; the later, logically complete row superseded the earlier row.
- Validation errors after correction collapse: 0

## Agreement Quality Audit

- A/B exact-agreement sample checked by the third reviewer: {len(audit_candidate_ids)}
- Full exact matches: {audit_exact} / {len(audit_candidate_ids)} ({audit_rate:.2%})
- Mismatch rate: {1 - audit_rate:.2%}
- Prespecified acceptance threshold: 95% exact agreement

The audit failed the 95% threshold. Therefore, the remaining 242 untested A/B agreement rows must receive a third blind review. Accepting them without review would retain an estimated shared-error risk of about {1 - audit_rate:.1%}.

## Three-rater Agreement on the Reviewed 455 Rows

- Language Fleiss kappa: {result['three_rater_agreement_on_455']['language_fleiss_kappa']}
- Complaint-state Fleiss kappa: {result['three_rater_agreement_on_455']['complaint_fleiss_kappa']}
- Multi-label Krippendorff alpha with MASI distance: {result['three_rater_agreement_on_455']['multilabel_krippendorff_alpha_masi']}
- Bootstrap 95% CI: [{alpha_ci['ci_low']}, {alpha_ci['ci_high']}]
- Full three-way exact records: {full_three_way_agreement} / {len(reviewed_candidate_ids)}

## Decision

Final gold remains unlocked. Complete the new 242-row neutral-ID third blind workbook, then run three-rater majority resolution and produce a small residual expert-adjudication sheet.
"""
    ANALYSIS_MD.write_text(report, encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
