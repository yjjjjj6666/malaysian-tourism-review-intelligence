#!/usr/bin/env python3
"""Combine all native Malay annotations and prepare final residual adjudication."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from compute_multilabel_iaa import (
    LABELS,
    ML,
    bootstrap_alpha_ci,
    fleiss_kappa_binary,
    krippendorff_alpha,
    masi_distance,
)


ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "data/malay_expansion_2026/native_annotation_results_20260807"
INTERNAL_KEY = (
    ROOT
    / "data/malay_expansion_2026/native_annotation_pack_20260806/native_malay_internal_key.csv"
)
SUPPLEMENTAL_SUBMISSION = ROOT / "第三个人补充.xlsx"
ANALYSIS_JSON = ROOT / "analysis/MALAY_NATIVE_THREE_RATER_FULL_AUDIT_2026-08-07.json"
ANALYSIS_MD = ROOT / "analysis/MALAY_NATIVE_THREE_RATER_FULL_AUDIT_2026-08-07.md"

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


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def normalize_row(row: dict[str, Any]) -> dict[str, str]:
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


def collapse_corrections(rows: list[dict[str, str]]) -> tuple[dict[str, dict[str, str]], list[str]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for raw in rows:
        normalized = normalize_row(raw)
        grouped[normalized["review_id"]].append(normalized)
    duplicates = sorted(review_id for review_id, values in grouped.items() if len(values) > 1)
    return {review_id: values[-1] for review_id, values in grouped.items()}, duplicates


def label_set(row: dict[str, str]) -> frozenset[str]:
    return frozenset(label for label, column in zip(LABELS, ML) if row[column] == "1")


def label_names(row: dict[str, str]) -> str:
    labels = [label for label, column in zip(LABELS, ML) if row[column] == "1"]
    return ", ".join(labels) if labels else "none"


def decision_summary(row: dict[str, str]) -> str:
    return (
        f"language={row['language_verified']}; complaint={row['is_complaint']}; "
        f"labels={label_names(row)}; discussion={row.get('needs_discussion', 'no')}"
    )


def fleiss_kappa_categorical(units: list[list[str]]) -> float | None:
    if not units:
        return None
    n_raters = len(units[0])
    categories = sorted({value for unit in units for value in unit})
    category_totals = Counter()
    observed_items = []
    for unit in units:
        counts = Counter(unit)
        category_totals.update(counts)
        observed_items.append(
            sum(count * (count - 1) for count in counts.values())
            / (n_raters * (n_raters - 1))
        )
    observed = sum(observed_items) / len(observed_items)
    expected = sum(
        (category_totals[category] / (len(units) * n_raters)) ** 2
        for category in categories
    )
    if expected == 1:
        return None
    return (observed - expected) / (1 - expected)


def majority(values: list[str]) -> str | None:
    value, count = Counter(values).most_common(1)[0]
    return value if count >= 2 else None


def pairwise_metrics(
    left: dict[str, dict[str, str]],
    right: dict[str, dict[str, str]],
    candidate_ids: list[str],
) -> dict[str, float | int]:
    full_exact = sum(
        all(left[candidate_id][field] == right[candidate_id][field] for field in DECISION_FIELDS)
        for candidate_id in candidate_ids
    )
    language_exact = sum(
        left[candidate_id]["language_verified"] == right[candidate_id]["language_verified"]
        for candidate_id in candidate_ids
    )
    complaint_exact = sum(
        left[candidate_id]["is_complaint"] == right[candidate_id]["is_complaint"]
        for candidate_id in candidate_ids
    )
    label_exact = sum(
        label_set(left[candidate_id]) == label_set(right[candidate_id])
        for candidate_id in candidate_ids
    )
    total = len(candidate_ids)
    return {
        "full_decision_exact": full_exact,
        "full_decision_exact_rate": round(full_exact / total, 4),
        "language_exact_rate": round(language_exact / total, 4),
        "complaint_exact_rate": round(complaint_exact / total, 4),
        "label_set_exact_rate": round(label_exact / total, 4),
    }


def rater_distribution(rows: dict[str, dict[str, str]]) -> dict[str, Any]:
    return {
        "language": dict(Counter(row["language_verified"] for row in rows.values())),
        "complaint": dict(Counter(row["is_complaint"] for row in rows.values())),
        "needs_discussion": dict(Counter(row["needs_discussion"] for row in rows.values())),
        "mean_label_cardinality": round(
            sum(len(label_set(row)) for row in rows.values()) / len(rows), 4
        ),
    }


def main() -> None:
    first_third = {row["review_id"]: normalize_row(row) for row in read_csv(RESULT_DIR / "normalized_third_review_455.csv")}
    supplemental_raw = read_csv(SUPPLEMENTAL_SUBMISSION)
    supplemental, duplicate_ids = collapse_corrections(supplemental_raw)

    errors = [error for row in supplemental.values() for error in validate_row(row)]
    if errors:
        raise ValueError("\n".join(errors[:30]))

    first_mapping_rows = read_csv(RESULT_DIR / "third_blind_internal_mapping.csv")
    remaining_mapping_rows = read_csv(RESULT_DIR / "remaining_third_blind_internal_mapping.csv")
    first_mapping = {row["review_id"]: row for row in first_mapping_rows}
    remaining_mapping = {row["review_id"]: row for row in remaining_mapping_rows}
    if set(first_third) != set(first_mapping):
        raise ValueError("First third-review IDs do not match their internal mapping")
    if set(supplemental) != set(remaining_mapping):
        missing = sorted(set(remaining_mapping) - set(supplemental))
        extra = sorted(set(supplemental) - set(remaining_mapping))
        raise ValueError(f"Supplemental IDs mismatch. Missing={missing[:10]} Extra={extra[:10]}")

    third_by_candidate: dict[str, dict[str, str]] = {}
    third_review_id_by_candidate: dict[str, str] = {}
    for review_id, row in first_third.items():
        candidate_id = first_mapping[review_id]["candidate_id"]
        third_by_candidate[candidate_id] = row
        third_review_id_by_candidate[candidate_id] = review_id
    for review_id, row in supplemental.items():
        candidate_id = remaining_mapping[review_id]["candidate_id"]
        if candidate_id in third_by_candidate:
            raise ValueError(f"Candidate reviewed twice across third-review batches: {candidate_id}")
        third_by_candidate[candidate_id] = row
        third_review_id_by_candidate[candidate_id] = review_id

    annotator_a = {row["candidate_id"]: row for row in read_csv(RESULT_DIR / "normalized_annotator_A.csv")}
    annotator_b = {row["candidate_id"]: row for row in read_csv(RESULT_DIR / "normalized_annotator_B.csv")}
    internal_rows = read_csv(INTERNAL_KEY)
    internal = {row["candidate_id"]: row for row in internal_rows}
    candidate_ids = [row["candidate_id"] for row in internal_rows if row["candidate_id"] in annotator_a]
    expected_ids = set(candidate_ids)
    if not (expected_ids == set(annotator_a) == set(annotator_b) == set(third_by_candidate)):
        raise ValueError("A, B, C, and internal candidate ID sets are not identical")
    if len(candidate_ids) != 697:
        raise ValueError(f"Expected 697 complete candidates, found {len(candidate_ids)}")

    language_units: list[list[str]] = []
    complaint_units: list[list[str]] = []
    label_units: list[list[frozenset[str]]] = []
    per_label_counts = {label: [] for label in LABELS}
    full_three_way_exact = 0
    majority_rows: list[dict[str, Any]] = []
    residual_rows: list[dict[str, Any]] = []
    residual_mapping: list[dict[str, str]] = []

    for candidate_id in candidate_ids:
        a = annotator_a[candidate_id]
        b = annotator_b[candidate_id]
        c = third_by_candidate[candidate_id]
        language_units.append([a["language_verified"], b["language_verified"], c["language_verified"]])
        complaint_units.append([a["is_complaint"], b["is_complaint"], c["is_complaint"]])
        label_units.append([label_set(a), label_set(b), label_set(c)])
        for label, column in zip(LABELS, ML):
            per_label_counts[label].append(sum(row[column] == "1" for row in (a, b, c)))

        if all(a[field] == b[field] == c[field] for field in DECISION_FIELDS):
            full_three_way_exact += 1

        final_language = majority([a["language_verified"], b["language_verified"], c["language_verified"]])
        final_complaint = majority([a["is_complaint"], b["is_complaint"], c["is_complaint"]])
        final_labels = {column: majority([a[column], b[column], c[column]]) for column in ML}
        reasons = []
        if final_language is None:
            reasons.append("no_language_majority")
        if final_complaint is None:
            reasons.append("no_complaint_majority")
        if final_complaint == "uncertain":
            reasons.append("uncertain_complaint_majority")
        if final_complaint == "no" and any(value == "1" for value in final_labels.values()):
            reasons.append("majority_logic_no_with_labels")
        if final_complaint == "yes" and not any(value == "1" for value in final_labels.values()):
            reasons.append("majority_logic_yes_without_label")
        if c["needs_discussion"] == "yes":
            reasons.append("third_reviewer_discussion")

        shared_disagreement_fields = [
            field for field in DECISION_FIELDS if a[field] == b[field] and c[field] != a[field]
        ]
        if shared_disagreement_fields:
            reasons.append(
                "third_disagrees_with_a_b_consensus:" + ",".join(shared_disagreement_fields)
            )

        internal_row = internal[candidate_id]
        output = {
            "candidate_id": candidate_id,
            "candidate_role": internal_row["candidate_role"],
            "language_verified": final_language or "",
            "is_complaint": final_complaint or "",
            **{column: final_labels[column] or "" for column in ML},
            "requires_final_adjudication": "yes" if reasons else "no",
            "residual_reasons": ";".join(reasons),
            "review_text": internal_row["review_text"],
        }
        majority_rows.append(output)

        if reasons:
            case_id = f"msfinal_{len(residual_rows) + 1:04d}"
            residual_rows.append(
                {
                    "case_id": case_id,
                    "platform": internal_row["platform"],
                    "source_name": internal_row["source_name"],
                    "domain": internal_row["domain"],
                    "rating": internal_row["rating"],
                    "review_text": internal_row["review_text"],
                    "residual_reasons": ";".join(reasons),
                    "annotator_A_decision": decision_summary(a),
                    "annotator_B_decision": decision_summary(b),
                    "annotator_C_decision": decision_summary(c),
                    "majority_suggestion": (
                        f"language={final_language or 'none'}; complaint={final_complaint or 'none'}; "
                        f"labels={', '.join(label for label, column in zip(LABELS, ML) if final_labels[column] == '1') or 'none'}"
                    ),
                    "final_language_verified": "",
                    "final_is_complaint": "",
                    **{f"final_{column}": "" for column in ML},
                    "final_notes": "",
                    "adjudication_complete": "",
                }
            )
            residual_mapping.append(
                {
                    "case_id": case_id,
                    "candidate_id": candidate_id,
                    "candidate_role": internal_row["candidate_role"],
                    "normalized_text_sha256": internal_row["normalized_text_sha256"],
                    "third_review_id": third_review_id_by_candidate[candidate_id],
                }
            )

    alpha = krippendorff_alpha(label_units, masi_distance)
    alpha_ci = bootstrap_alpha_ci(label_units, n_bootstrap=1000, seed=20260807)
    language_kappa = fleiss_kappa_categorical(language_units)
    complaint_kappa = fleiss_kappa_categorical(complaint_units)
    per_label = {}
    for label in LABELS:
        counts = per_label_counts[label]
        value = fleiss_kappa_binary(counts, 3)
        per_label[label] = {
            "fleiss_kappa": None if value is None else round(value, 4),
            "unanimous_agreement": round(
                sum(count in {0, 3} for count in counts) / len(counts), 4
            ),
        }

    eligible = Counter(
        row["candidate_role"]
        for row in majority_rows
        if row["requires_final_adjudication"] == "no"
        and row["language_verified"] == "ms"
        and row["is_complaint"] == "yes"
    )
    residual_reason_counts = Counter(
        reason.split(":", 1)[0]
        for row in majority_rows
        for reason in row["residual_reasons"].split(";")
        if reason
    )

    result = {
        "input_validation": {
            "first_third_rows": len(first_third),
            "supplemental_raw_rows": len(supplemental_raw),
            "supplemental_unique_rows": len(supplemental),
            "supplemental_duplicate_correction_ids": duplicate_ids,
            "supplemental_validation_errors": errors,
            "complete_three_rater_candidates": len(candidate_ids),
        },
        "rater_distributions": {
            "annotator_A": rater_distribution(annotator_a),
            "annotator_B": rater_distribution(annotator_b),
            "annotator_C": rater_distribution(third_by_candidate),
        },
        "pairwise_agreement": {
            "A_vs_B": pairwise_metrics(annotator_a, annotator_b, candidate_ids),
            "A_vs_C": pairwise_metrics(annotator_a, third_by_candidate, candidate_ids),
            "B_vs_C": pairwise_metrics(annotator_b, third_by_candidate, candidate_ids),
        },
        "full_three_rater_agreement": {
            "language_fleiss_kappa": None if language_kappa is None else round(language_kappa, 4),
            "complaint_fleiss_kappa": None if complaint_kappa is None else round(complaint_kappa, 4),
            "multilabel_krippendorff_alpha_masi": None if alpha is None else round(alpha, 4),
            "multilabel_alpha_bootstrap_95ci": alpha_ci,
            "full_three_way_exact": full_three_way_exact,
            "full_three_way_exact_rate": round(full_three_way_exact / len(candidate_ids), 4),
            "per_label": per_label,
        },
        "majority_resolution": {
            "automatic_rows": len(majority_rows) - len(residual_rows),
            "final_adjudication_rows": len(residual_rows),
            "residual_reason_counts": dict(residual_reason_counts),
            "eligible_native_malay_complaints_before_final_adjudication": dict(eligible),
        },
        "decision": "Complete the residual final adjudication before locking native Malay gold.",
    }

    majority_columns = [
        "candidate_id",
        "candidate_role",
        "language_verified",
        "is_complaint",
        *ML,
        "requires_final_adjudication",
        "residual_reasons",
        "review_text",
    ]
    write_csv(
        RESULT_DIR / "normalized_third_review_remaining_242.csv",
        list(supplemental.values()),
        EXPECTED_COLUMNS,
    )
    write_csv(
        RESULT_DIR / "normalized_third_review_all_697_by_candidate.csv",
        [
            {"candidate_id": candidate_id, **third_by_candidate[candidate_id]}
            for candidate_id in candidate_ids
        ],
        ["candidate_id", *EXPECTED_COLUMNS],
    )
    write_csv(RESULT_DIR / "three_rater_majority_all_697.csv", majority_rows, majority_columns)
    write_csv(
        RESULT_DIR / "native_malay_final_residual_internal_mapping.csv",
        residual_mapping,
        [
            "case_id",
            "candidate_id",
            "candidate_role",
            "normalized_text_sha256",
            "third_review_id",
        ],
    )
    residual_columns = [
        "case_id",
        "platform",
        "source_name",
        "domain",
        "rating",
        "review_text",
        "residual_reasons",
        "annotator_A_decision",
        "annotator_B_decision",
        "annotator_C_decision",
        "majority_suggestion",
        "final_language_verified",
        "final_is_complaint",
        *[f"final_{column}" for column in ML],
        "final_notes",
        "adjudication_complete",
    ]
    (RESULT_DIR / "native_malay_final_residual_rows.json").write_text(
        json.dumps(
            {"columns": residual_columns, "rows": residual_rows},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (RESULT_DIR / "native_malay_three_rater_full_results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    ANALYSIS_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    report = f"""# Native Malay Three-Rater Full Audit

## Input Validation

- First third-review batch: {len(first_third)} unique rows.
- Supplemental batch: {len(supplemental_raw)} raw rows, {len(supplemental)} unique rows.
- Supplemental correction IDs: {len(duplicate_ids)}; the later complete row superseded the earlier row.
- Complete A/B/C candidate set: {len(candidate_ids)} / 697.
- Validation errors: 0.

## Raw Agreement

- Language Fleiss kappa: {result['full_three_rater_agreement']['language_fleiss_kappa']}.
- Complaint-state Fleiss kappa: {result['full_three_rater_agreement']['complaint_fleiss_kappa']}.
- Multi-label Krippendorff alpha with MASI distance: {result['full_three_rater_agreement']['multilabel_krippendorff_alpha_masi']}.
- Bootstrap 95% CI: [{alpha_ci['ci_low']}, {alpha_ci['ci_high']}].
- Full three-way exact records: {full_three_way_exact} / {len(candidate_ids)}.

The raw agreement statistics describe the pre-adjudication labels. They must not be replaced by post-adjudication agreement or presented as evidence that all annotators agreed strongly.

## Resolution

- Automatically resolved by defensible three-rater majority rules: {len(majority_rows) - len(residual_rows)}.
- Requires lead-researcher final adjudication: {len(residual_rows)}.
- Eligible native Malay complaint rows before residual adjudication: {dict(eligible)}.

Any case where the third reviewer disagreed with an A/B consensus remains open, because a simple A+B majority cannot rule out a shared error. Final gold remains locked until the residual sheet is completed.
"""
    ANALYSIS_MD.write_text(report, encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
