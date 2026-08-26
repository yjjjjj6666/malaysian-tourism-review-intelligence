"""Validate and reconcile the returned Path A scale-up annotations.

The scale-up package contains five batches, each independently labelled by
annotators A and B. Exact, unflagged agreements can be accepted automatically;
all other rows are exported for human adjudication.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import unicodedata
from collections import Counter
from itertools import combinations
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation


LABELS = [
    "food",
    "service",
    "facility_condition",
    "cleanliness",
    "value",
    "location_access",
    "other",
]
ML_COLUMNS = [f"ml_{label}" for label in LABELS]
BASE_COLUMNS = ["scaleup_id", "batch_id", "language", "domain", "review_text"]
ANNOTATION_COLUMNS = ["is_complaint", *ML_COLUMNS, "needs_discussion", "notes"]
EXPECTED_COLUMNS = [*BASE_COLUMNS, *ANNOTATION_COLUMNS]
TRUE_VALUES = {"1", "1.0", "yes", "y", "true", "x"}
FALSE_VALUES = {"", "0", "0.0", "no", "n", "false"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/path_a_scaleup_2026/returned_annotations_20260806"),
    )
    parser.add_argument(
        "--internal-key",
        type=Path,
        default=Path("data/path_a_scaleup_2026/path_a_scaleup_internal_key_DO_NOT_SHARE.csv"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/path_a_scaleup_2026/processed_20260806"),
    )
    return parser.parse_args()


def normalize_text(value: object) -> str:
    text = unicodedata.normalize("NFKC", str(value or ""))
    return re.sub(r"\s+", " ", text).strip()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_annotation_file(path: Path) -> tuple[pd.DataFrame, str]:
    magic = path.read_bytes()[:4]
    if magic[:2] == b"PK":
        frame = pd.read_excel(path, dtype=str, keep_default_na=False, engine="openpyxl")
        source_format = "xlsx_with_csv_extension"
    else:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        source_format = "csv"

    frame.columns = [str(column).replace("\ufeff", "").strip() for column in frame.columns]
    empty_extra = [
        column
        for column in frame.columns
        if column.startswith("Unnamed:") and frame[column].astype(str).str.strip().eq("").all()
    ]
    if empty_extra:
        frame = frame.drop(columns=empty_extra)
    return frame, source_format


def normalize_binary(value: object, *, allow_blank: bool, field: str, row_id: str) -> int | None:
    normalized = str(value or "").strip().lower()
    if normalized in TRUE_VALUES:
        return 1
    if normalized in FALSE_VALUES:
        if normalized == "" and not allow_blank:
            raise ValueError(f"{row_id}: missing {field}")
        return 0
    raise ValueError(f"{row_id}: invalid {field}={value!r}")


def validate_and_normalize(
    frame: pd.DataFrame,
    *,
    file_name: str,
    batch_id: str,
    annotator: str,
    key: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, object]]:
    missing_columns = [column for column in EXPECTED_COLUMNS if column not in frame.columns]
    if missing_columns:
        raise ValueError(f"{file_name}: missing columns {missing_columns}")

    frame = frame[EXPECTED_COLUMNS].copy()
    blank_mask = frame.apply(lambda column: column.astype(str).str.strip().eq("")).all(axis=1)
    dropped_blank_rows = int(blank_mask.sum())
    if dropped_blank_rows:
        frame = frame.loc[~blank_mask].copy()
    frame["scaleup_id"] = frame["scaleup_id"].astype(str).str.strip()
    if frame["scaleup_id"].eq("").any():
        raise ValueError(f"{file_name}: blank scaleup_id")
    duplicates = frame.loc[frame["scaleup_id"].duplicated(keep=False), "scaleup_id"].tolist()
    if duplicates:
        raise ValueError(f"{file_name}: duplicate scaleup_id values {duplicates[:10]}")

    expected = key.loc[key["batch_id"].eq(batch_id)].copy()
    actual_ids = set(frame["scaleup_id"])
    expected_ids = set(expected["scaleup_id"])
    if actual_ids != expected_ids:
        missing = sorted(expected_ids - actual_ids)
        extra = sorted(actual_ids - expected_ids)
        raise ValueError(f"{file_name}: ID mismatch; missing={missing[:10]}, extra={extra[:10]}")

    joined = frame.merge(
        expected[["scaleup_id", "batch_id", "language", "domain", "review_text"]],
        on="scaleup_id",
        suffixes=("", "_key"),
        validate="one_to_one",
    )
    immutable_mismatches: dict[str, int] = {}
    for column in ["batch_id", "language", "domain", "review_text"]:
        left = joined[column].map(normalize_text)
        right = joined[f"{column}_key"].map(normalize_text)
        mismatch_count = int(left.ne(right).sum())
        immutable_mismatches[column] = mismatch_count
        if mismatch_count:
            bad_ids = joined.loc[left.ne(right), "scaleup_id"].head(10).tolist()
            raise ValueError(f"{file_name}: modified {column} for {bad_ids}")

    normalized_rows: list[dict[str, object]] = []
    for row in frame.to_dict(orient="records"):
        row_id = str(row["scaleup_id"])
        annotation_errors: list[str] = []
        try:
            is_complaint = normalize_binary(
                row.get("is_complaint"), allow_blank=False, field="is_complaint", row_id=row_id
            )
        except ValueError as error:
            annotation_errors.append(str(error))
            is_complaint = None

        labels: dict[str, int] = {}
        for column in ML_COLUMNS:
            try:
                value = normalize_binary(row.get(column), allow_blank=True, field=column, row_id=row_id)
                labels[column] = int(value or 0)
            except ValueError as error:
                annotation_errors.append(str(error))
                labels[column] = 0

        try:
            needs_discussion = normalize_binary(
                row.get("needs_discussion"),
                allow_blank=True,
                field="needs_discussion",
                row_id=row_id,
            )
        except ValueError as error:
            annotation_errors.append(str(error))
            needs_discussion = 1
        positive_count = sum(int(labels[column]) for column in ML_COLUMNS)
        if is_complaint == 0 and positive_count:
            annotation_errors.append("is_complaint=no but topic labels are present")
        if is_complaint == 1 and positive_count == 0:
            annotation_errors.append("is_complaint=yes but no topic label is present")

        normalized_rows.append(
            {
                **{column: normalize_text(row[column]) for column in BASE_COLUMNS},
                "is_complaint": "yes" if is_complaint == 1 else "no" if is_complaint == 0 else "",
                **{column: int(labels[column]) for column in ML_COLUMNS},
                "needs_discussion": int(needs_discussion or 0),
                "notes": normalize_text(row.get("notes", "")),
                "annotation_valid": not annotation_errors,
                "annotation_errors": "; ".join(annotation_errors),
                "annotator": annotator,
            }
        )

    normalized = pd.DataFrame(normalized_rows)
    report = {
        "file": file_name,
        "batch_id": batch_id,
        "annotator": annotator,
        "rows": int(len(normalized)),
        "dropped_fully_blank_rows": dropped_blank_rows,
        "immutable_mismatches": immutable_mismatches,
        "complaint_yes": int(normalized["is_complaint"].eq("yes").sum()),
        "discussion_flags": int(normalized["needs_discussion"].eq(1).sum()),
        "invalid_rows": int((~normalized["annotation_valid"]).sum()),
        "invalid_scaleup_ids": normalized.loc[
            ~normalized["annotation_valid"], "scaleup_id"
        ].tolist(),
        "label_positive_counts": {
            label: int(normalized[f"ml_{label}"].sum()) for label in LABELS
        },
    }
    return normalized, report


def label_set(row: pd.Series, suffix: str) -> frozenset[str]:
    return frozenset(label for label in LABELS if int(row[f"ml_{label}_{suffix}"]) == 1)


def masi_distance(left: frozenset[str], right: frozenset[str]) -> float:
    if left == right:
        return 0.0
    union = left | right
    if not union:
        return 0.0
    intersection = left & right
    if not intersection:
        return 1.0
    multiplier = 2 / 3 if left <= right or right <= left else 1 / 3
    return 1.0 - (len(intersection) / len(union)) * multiplier


def krippendorff_alpha_masi(units: list[list[frozenset[str]]]) -> float | None:
    observed_pairs = [masi_distance(a, b) for unit in units for a, b in combinations(unit, 2)]
    if not observed_pairs:
        return None
    observed = sum(observed_pairs) / len(observed_pairs)
    pooled = [value for unit in units for value in unit]
    counts = Counter(pooled)
    values = list(counts)
    numerator = 0.0
    for index, left in enumerate(values):
        for right in values[index + 1 :]:
            numerator += counts[left] * counts[right] * masi_distance(left, right)
    denominator = len(pooled) * (len(pooled) - 1) / 2
    if denominator == 0 or numerator == 0:
        return None
    expected = numerator / denominator
    return 1.0 - observed / expected


def cohen_kappa(left: pd.Series, right: pd.Series) -> float | None:
    left_values = [int(value) for value in left]
    right_values = [int(value) for value in right]
    if not left_values:
        return None
    observed = sum(a == b for a, b in zip(left_values, right_values)) / len(left_values)
    p_left = sum(left_values) / len(left_values)
    p_right = sum(right_values) / len(right_values)
    expected = p_left * p_right + (1 - p_left) * (1 - p_right)
    if math.isclose(expected, 1.0):
        return None
    return (observed - expected) / (1 - expected)


def round_optional(value: float | None) -> float | None:
    return None if value is None else round(float(value), 4)


def build_agreement_report(paired: pd.DataFrame) -> dict[str, object]:
    total_items = len(paired)
    paired = paired.loc[paired["annotation_valid_a"] & paired["annotation_valid_b"]].copy()
    if paired.empty:
        raise ValueError("No valid A/B annotation pairs are available for agreement analysis")
    sets_a = [label_set(row, "a") for _, row in paired.iterrows()]
    sets_b = [label_set(row, "b") for _, row in paired.iterrows()]
    exact_set = [a == b for a, b in zip(sets_a, sets_b)]
    complaint_a = paired["is_complaint_a"].eq("yes").astype(int)
    complaint_b = paired["is_complaint_b"].eq("yes").astype(int)
    complaint_equal = complaint_a.eq(complaint_b)
    jaccard = [
        1.0 if not (a | b) else len(a & b) / len(a | b)
        for a, b in zip(sets_a, sets_b)
    ]
    per_label = {}
    for label in LABELS:
        left = paired[f"ml_{label}_a"].astype(int)
        right = paired[f"ml_{label}_b"].astype(int)
        per_label[label] = {
            "cohen_kappa": round_optional(cohen_kappa(left, right)),
            "percent_agreement": round(float(left.eq(right).mean()), 4),
            "positive_rate_a": round(float(left.mean()), 4),
            "positive_rate_b": round(float(right.mean()), 4),
            "disagreements": int(left.ne(right).sum()),
        }
    return {
        "n_items_total": int(total_items),
        "n_items_valid": int(len(paired)),
        "n_items_excluded_invalid": int(total_items - len(paired)),
        "is_complaint": {
            "cohen_kappa": round_optional(cohen_kappa(complaint_a, complaint_b)),
            "percent_agreement": round(float(complaint_equal.mean()), 4),
            "disagreements": int((~complaint_equal).sum()),
        },
        "multilabel": {
            "krippendorff_alpha_masi": round_optional(
                krippendorff_alpha_masi([[a, b] for a, b in zip(sets_a, sets_b)])
            ),
            "exact_label_set_agreement": round(sum(exact_set) / len(exact_set), 4),
            "mean_jaccard": round(sum(jaccard) / len(jaccard), 4),
            "label_set_disagreements": int(sum(not value for value in exact_set)),
        },
        "per_label": per_label,
    }


def style_conflict_workbook(path: Path) -> None:
    workbook = load_workbook(path)
    sheet = workbook["conflicts"]
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    header_fill = PatternFill("solid", fgColor="1F4E78")
    final_fill = PatternFill("solid", fgColor="FFF2CC")
    conflict_fill = PatternFill("solid", fgColor="FCE4D6")
    for cell in sheet[1]:
        cell.fill = final_fill if str(cell.value).startswith("final_") else header_fill
        cell.font = Font(color="000000" if str(cell.value).startswith("final_") else "FFFFFF", bold=True)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    header_index = {cell.value: cell.column for cell in sheet[1]}
    final_binary = ["final_is_complaint", *[f"final_ml_{label}" for label in LABELS]]
    yes_no = DataValidation(type="list", formula1='"yes,no"', allow_blank=False)
    zero_one = DataValidation(type="list", formula1='"0,1"', allow_blank=False)
    sheet.add_data_validation(yes_no)
    sheet.add_data_validation(zero_one)
    if sheet.max_row >= 2:
        yes_no.add(f"{sheet.cell(2, header_index['final_is_complaint']).coordinate}:{sheet.cell(sheet.max_row, header_index['final_is_complaint']).coordinate}")
        for column in final_binary[1:]:
            zero_one.add(f"{sheet.cell(2, header_index[column]).coordinate}:{sheet.cell(sheet.max_row, header_index[column]).coordinate}")

    for row in sheet.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=True)
        row[header_index["disagreement_type"] - 1].fill = conflict_fill

    widths = {
        "scaleup_id": 16,
        "batch_id": 16,
        "language": 10,
        "domain": 14,
        "review_text": 65,
        "labels_a": 28,
        "labels_b": 28,
        "notes_a": 28,
        "notes_b": 28,
        "adjudication_notes": 32,
    }
    for name, width in widths.items():
        if name in header_index:
            sheet.column_dimensions[sheet.cell(1, header_index[name]).column_letter].width = width
    for column in final_binary:
        sheet.column_dimensions[sheet.cell(1, header_index[column]).column_letter].width = 18

    final_complaint_letter = sheet.cell(1, header_index["final_is_complaint"]).column_letter
    last_final_letter = sheet.cell(1, header_index[f"final_ml_{LABELS[-1]}"]).column_letter
    if sheet.max_row >= 2:
        sheet.conditional_formatting.add(
            f"{final_complaint_letter}2:{last_final_letter}{sheet.max_row}",
            FormulaRule(formula=[f'LEN({final_complaint_letter}2)=0'], fill=PatternFill("solid", fgColor="FFC7CE")),
        )

    instructions = workbook.create_sheet("instructions", 0)
    instructions["A1"] = "Path A conflict adjudication"
    instructions["A1"].font = Font(size=16, bold=True)
    instructions["A3"] = (
        "Review only the rows in the conflicts sheet. Fill final_is_complaint and all seven "
        "final_ml_* columns. If final_is_complaint=no, every final_ml_* value must be 0. "
        "If final_is_complaint=yes, at least one final_ml_* value must be 1. Use codebook_v2; "
        "the hidden Round 4 reference is context for adjudication, not an automatic third vote."
    )
    instructions["A3"].alignment = Alignment(wrap_text=True, vertical="top")
    instructions.column_dimensions["A"].width = 120
    instructions.row_dimensions[3].height = 100
    workbook.save(path)


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    normalized_dir = args.out_dir / "normalized"
    normalized_dir.mkdir(parents=True, exist_ok=True)

    key = pd.read_csv(args.internal_key, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    key["scaleup_id"] = key["scaleup_id"].astype(str).str.strip()
    if key["scaleup_id"].duplicated().any():
        raise ValueError("Internal key contains duplicate scaleup_id values")

    all_frames: dict[str, list[pd.DataFrame]] = {"a": [], "b": []}
    file_reports: list[dict[str, object]] = []
    file_manifest: list[dict[str, object]] = []
    for batch_number in range(1, 6):
        batch_id = f"pathA_batch{batch_number:02d}"
        for annotator in ["a", "b"]:
            path = args.input_dir / f"{batch_id}_annotator{annotator.upper()}.csv"
            if not path.exists():
                raise FileNotFoundError(path)
            frame, source_format = load_annotation_file(path)
            normalized, report = validate_and_normalize(
                frame,
                file_name=path.name,
                batch_id=batch_id,
                annotator=annotator,
                key=key,
            )
            normalized.to_csv(normalized_dir / path.name, index=False, encoding="utf-8-sig")
            all_frames[annotator].append(normalized)
            file_reports.append({**report, "source_format": source_format})
            file_manifest.append(
                {
                    "file": path.name,
                    "bytes": path.stat().st_size,
                    "sha256": file_sha256(path),
                    "detected_format": source_format,
                }
            )

    combined: dict[str, pd.DataFrame] = {}
    for annotator, frames in all_frames.items():
        frame = pd.concat(frames, ignore_index=True)
        if frame["scaleup_id"].duplicated().any():
            raise ValueError(f"Annotator {annotator} has IDs repeated across batches")
        combined[annotator] = frame.sort_values("scaleup_id").reset_index(drop=True)
        combined[annotator].to_csv(
            args.out_dir / f"path_a_scaleup_annotator_{annotator}.csv",
            index=False,
            encoding="utf-8-sig",
        )

    if set(combined["a"]["scaleup_id"]) != set(combined["b"]["scaleup_id"]):
        raise ValueError("Annotators A and B do not cover the same scaleup_id set")

    paired = combined["a"].merge(
        combined["b"],
        on=BASE_COLUMNS,
        suffixes=("_a", "_b"),
        validate="one_to_one",
    )
    if len(paired) != len(combined["a"]):
        raise ValueError("A/B merge lost rows; immutable fields may differ")

    paired["labels_a"] = paired.apply(lambda row: ";".join(sorted(label_set(row, "a"))), axis=1)
    paired["labels_b"] = paired.apply(lambda row: ";".join(sorted(label_set(row, "b"))), axis=1)
    paired["exact_decision_agreement"] = (
        paired["is_complaint_a"].eq(paired["is_complaint_b"])
        & paired["labels_a"].eq(paired["labels_b"])
    )
    paired["discussion_flag"] = paired["needs_discussion_a"].eq(1) | paired["needs_discussion_b"].eq(1)
    paired["invalid_annotation"] = ~paired["annotation_valid_a"] | ~paired["annotation_valid_b"]
    paired["manual_review_required"] = (
        ~paired["exact_decision_agreement"] | paired["discussion_flag"] | paired["invalid_annotation"]
    )

    def disagreement_type(row: pd.Series) -> str:
        reasons = []
        if row["is_complaint_a"] != row["is_complaint_b"]:
            reasons.append("is_complaint")
        if row["labels_a"] != row["labels_b"]:
            reasons.append("topic_labels")
        if row["discussion_flag"]:
            reasons.append("annotator_flagged_discussion")
        if not row["annotation_valid_a"]:
            reasons.append("invalid_annotation_a")
        if not row["annotation_valid_b"]:
            reasons.append("invalid_annotation_b")
        return ";".join(reasons) or "none"

    paired["disagreement_type"] = paired.apply(disagreement_type, axis=1)
    key_context = key[
        ["scaleup_id", "source_r4mx_id", "ref_primary", "ref_secondary", "ref_sentiment", "review_text_hash"]
    ]
    paired = paired.merge(key_context, on="scaleup_id", validate="one_to_one")

    auto = paired.loc[~paired["manual_review_required"]].copy()
    auto_final = auto[BASE_COLUMNS + ["source_r4mx_id", "review_text_hash"]].copy()
    auto_final["final_is_complaint"] = auto["is_complaint_a"]
    for label in LABELS:
        auto_final[f"final_ml_{label}"] = auto[f"ml_{label}_a"].astype(int)
    auto_final["resolution_method"] = "independent_a_b_exact_agreement"
    auto_final["adjudication_notes"] = ""
    auto_final.to_csv(args.out_dir / "path_a_scaleup_auto_agreed.csv", index=False, encoding="utf-8-sig")

    conflicts = paired.loc[paired["manual_review_required"]].copy()
    conflict_columns = [
        "scaleup_id",
        "batch_id",
        "language",
        "domain",
        "review_text",
        "source_r4mx_id",
        "review_text_hash",
        "ref_primary",
        "ref_secondary",
        "is_complaint_a",
        "labels_a",
        "needs_discussion_a",
        "notes_a",
        "annotation_errors_a",
        "is_complaint_b",
        "labels_b",
        "needs_discussion_b",
        "notes_b",
        "annotation_errors_b",
        "disagreement_type",
    ]
    conflict_review = conflicts[conflict_columns].copy()
    conflict_review.insert(0, "adjudication_id", [f"pathA_adj_{index:04d}" for index in range(1, len(conflict_review) + 1)])
    conflict_review["final_is_complaint"] = ""
    for label in LABELS:
        conflict_review[f"final_ml_{label}"] = ""
    conflict_review["adjudication_notes"] = ""
    workbook_path = args.out_dir / "path_a_scaleup_conflict_review_for_user.xlsx"
    with pd.ExcelWriter(workbook_path, engine="openpyxl") as writer:
        conflict_review.to_excel(writer, sheet_name="conflicts", index=False)
    style_conflict_workbook(workbook_path)
    conflict_review.to_csv(
        args.out_dir / "path_a_scaleup_conflict_review_for_user.csv",
        index=False,
        encoding="utf-8-sig",
    )

    paired.to_csv(args.out_dir / "path_a_scaleup_paired_audit.csv", index=False, encoding="utf-8-sig")
    agreement = build_agreement_report(paired)
    annotator_distribution = {}
    for annotator, frame in combined.items():
        total_labels = int(frame[ML_COLUMNS].astype(int).to_numpy().sum())
        annotator_distribution[annotator] = {
            "complaint_yes": int(frame["is_complaint"].eq("yes").sum()),
            "complaint_rate": round(float(frame["is_complaint"].eq("yes").mean()), 4),
            "total_positive_labels": total_labels,
            "mean_labels_per_row": round(float(total_labels / len(frame)), 4),
            "invalid_rows": int((~frame["annotation_valid"]).sum()),
        }
    alpha = agreement["multilabel"]["krippendorff_alpha_masi"]
    report = {
        "status": (
            "agreement_below_scaleup_target_needs_blind_third_annotation"
            if alpha is not None and alpha < 0.60
            else "needs_human_adjudication"
            if len(conflicts)
            else "ready_to_finalize"
        ),
        "input_rows_per_annotator": int(len(paired)),
        "expected_scaleup_rows": 1726,
        "auto_agreed_rows": int(len(auto)),
        "manual_review_rows": int(len(conflicts)),
        "manual_review_rate": round(float(len(conflicts) / len(paired)), 4),
        "file_validation": file_reports,
        "input_file_manifest": file_manifest,
        "annotator_distribution": annotator_distribution,
        "agreement": agreement,
    }
    (args.out_dir / "path_a_scaleup_validation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# Path A Scale-up Annotation Validation\n",
        f"- Status: **{report['status']}**\n",
        f"- Independently annotated rows per annotator: {len(paired):,}\n",
        f"- Automatically accepted exact, unflagged agreements: {len(auto):,}\n",
        f"- Rows requiring human adjudication: {len(conflicts):,} ({report['manual_review_rate']:.1%})\n",
        f"- is_complaint Cohen's kappa: {agreement['is_complaint']['cohen_kappa']}\n",
        f"- Multi-label Krippendorff alpha (MASI): {agreement['multilabel']['krippendorff_alpha_masi']}\n",
        f"- Exact topic-set agreement: {agreement['multilabel']['exact_label_set_agreement']:.1%}\n",
        f"- Mean topic-set Jaccard: {agreement['multilabel']['mean_jaccard']}\n",
        f"- Annotator A complaint rate / mean labels per row: "
        f"{annotator_distribution['a']['complaint_rate']:.1%} / "
        f"{annotator_distribution['a']['mean_labels_per_row']}\n",
        f"- Annotator B complaint rate / mean labels per row: "
        f"{annotator_distribution['b']['complaint_rate']:.1%} / "
        f"{annotator_distribution['b']['mean_labels_per_row']}\n",
        "\n## Per-label agreement\n",
        "| Label | Cohen's kappa | Agreement | A positive rate | B positive rate | Disagreements |\n",
        "|---|---:|---:|---:|---:|---:|\n",
    ]
    for label in LABELS:
        item = agreement["per_label"][label]
        lines.append(
            f"| {label} | {item['cohen_kappa']} | {item['percent_agreement']:.1%} | "
            f"{item['positive_rate_a']:.1%} | {item['positive_rate_b']:.1%} | {item['disagreements']} |\n"
        )
    lines.extend(
        [
            "\n## Required next action\n",
            "Because agreement is below 0.60, use the blind third-annotator package rather than "
            "directly choosing between A and B. The side-by-side conflict workbook is retained only "
            "as a fallback adjudication aid after the independent third labels are returned.\n",
            "\n## Scope clarification\n",
            "These files are Path A batches labelled by annotators A and B. They do not contain the separate "
            "Path B public-source held-out dataset.\n",
        ]
    )
    (args.out_dir / "PATH_A_SCALEUP_VALIDATION_REPORT.md").write_text("".join(lines), encoding="utf-8")

    print(json.dumps({
        "rows": len(paired),
        "auto_agreed": len(auto),
        "manual_review": len(conflicts),
        "alpha_masi": agreement["multilabel"]["krippendorff_alpha_masi"],
        "is_complaint_kappa": agreement["is_complaint"]["cohen_kappa"],
        "workbook": str(workbook_path),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
