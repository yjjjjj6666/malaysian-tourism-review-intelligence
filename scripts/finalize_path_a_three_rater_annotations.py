"""Resolve Path A scale-up annotations with an independent third rater."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from process_path_a_scaleup_annotations import LABELS, ML_COLUMNS, normalize_text


THIRD_COLUMNS = [
    "third_annotation_id",
    "scaleup_id",
    "batch_id",
    "language",
    "domain",
    "review_text",
    "is_complaint",
    *ML_COLUMNS,
    "needs_discussion",
    "notes",
]
TRUE_VALUES = {"1", "1.0", "yes", "y", "true", "x"}
FALSE_VALUES = {"0", "0.0", "no", "n", "false", ""}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--third-files-dir",
        type=Path,
        default=Path("."),
        help="Directory containing pathA_conflicts_third_batch01.xlsx ... batch05.xlsx",
    )
    parser.add_argument(
        "--paired-audit",
        type=Path,
        default=Path(
            "data/path_a_scaleup_2026/processed_20260806/path_a_scaleup_paired_audit.csv"
        ),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/path_a_scaleup_2026/three_rater_resolution_20260806"),
    )
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def binary(value: object, *, allow_blank: bool, field: str, row_id: str) -> int:
    normalized = str(value or "").strip().lower()
    if normalized in TRUE_VALUES:
        return 1
    if normalized in FALSE_VALUES:
        if normalized == "" and not allow_blank:
            raise ValueError(f"{row_id}: missing {field}")
        return 0
    raise ValueError(f"{row_id}: invalid {field}={value!r}")


def read_third_files(directory: Path) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    frames = []
    manifest = []
    for batch_number in range(1, 6):
        path = directory / f"pathA_conflicts_third_batch{batch_number:02d}.xlsx"
        if not path.exists():
            raise FileNotFoundError(path)
        frame = pd.read_excel(path, sheet_name="annotations", dtype=str, keep_default_na=False)
        missing = [column for column in THIRD_COLUMNS if column not in frame.columns]
        if missing:
            raise ValueError(f"{path.name}: missing columns {missing}")
        frame = frame[THIRD_COLUMNS].copy()
        frame["source_file"] = path.name
        frames.append(frame)
        manifest.append(
            {
                "file": path.name,
                "bytes": path.stat().st_size,
                "sha256": file_sha256(path),
                "rows": int(len(frame)),
            }
        )
    third = pd.concat(frames, ignore_index=True)
    if third["scaleup_id"].eq("").any():
        raise ValueError("Third annotations contain blank scaleup_id values")
    if third["scaleup_id"].duplicated().any():
        duplicate_ids = third.loc[third["scaleup_id"].duplicated(keep=False), "scaleup_id"].tolist()
        raise ValueError(f"Third annotations contain duplicate IDs: {duplicate_ids[:10]}")
    return third, manifest


def normalize_third(third: pd.DataFrame) -> pd.DataFrame:
    rows = []
    errors = []
    for row in third.to_dict(orient="records"):
        row_id = str(row["scaleup_id"]).strip()
        try:
            complaint = binary(row["is_complaint"], allow_blank=False, field="is_complaint", row_id=row_id)
            labels = {
                column: binary(row[column], allow_blank=False, field=column, row_id=row_id)
                for column in ML_COLUMNS
            }
            discussion = binary(
                row["needs_discussion"],
                allow_blank=False,
                field="needs_discussion",
                row_id=row_id,
            )
            positive_count = sum(labels.values())
            if complaint == 0 and positive_count:
                raise ValueError("is_complaint=no but topic labels are present")
            if complaint == 1 and positive_count == 0:
                raise ValueError("is_complaint=yes but no topic label is present")
        except ValueError as error:
            errors.append({"scaleup_id": row_id, "source_file": row["source_file"], "error": str(error)})
            continue
        rows.append(
            {
                "third_annotation_id": str(row["third_annotation_id"]).strip(),
                "scaleup_id": row_id,
                "batch_id": normalize_text(row["batch_id"]),
                "language": normalize_text(row["language"]),
                "domain": normalize_text(row["domain"]),
                "review_text": normalize_text(row["review_text"]),
                "is_complaint_c": "yes" if complaint else "no",
                **{f"{column}_c": labels[column] for column in ML_COLUMNS},
                "needs_discussion_c": discussion,
                "notes_c": normalize_text(row["notes"]),
                "source_file_c": row["source_file"],
            }
        )
    if errors:
        preview = json.dumps(errors[:10], ensure_ascii=False, indent=2)
        raise ValueError(f"Third annotations contain {len(errors)} invalid rows:\n{preview}")
    return pd.DataFrame(rows)


def label_set(row: pd.Series, suffix: str) -> tuple[str, ...]:
    return tuple(sorted(label for label in LABELS if int(row[f"ml_{label}_{suffix}"]) == 1))


def style_residual_workbook(path: Path) -> None:
    workbook = load_workbook(path)
    sheet = workbook["residual_review"]
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    header_index = {cell.value: cell.column for cell in sheet[1]}
    blue = PatternFill("solid", fgColor="1F4E78")
    yellow = PatternFill("solid", fgColor="FFF2CC")
    for cell in sheet[1]:
        editable = str(cell.value).startswith("final_") or cell.value in {
            "review_complete",
            "adjudication_notes",
        }
        cell.fill = yellow if editable else blue
        cell.font = Font(color="000000" if editable else "FFFFFF", bold=True)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    yes_no = DataValidation(type="list", formula1='"yes,no"', allow_blank=False)
    zero_one = DataValidation(type="list", formula1='"0,1"', allow_blank=False)
    sheet.add_data_validation(yes_no)
    sheet.add_data_validation(zero_one)
    if sheet.max_row >= 2:
        for column in ["final_is_complaint", "review_complete"]:
            letter = sheet.cell(1, header_index[column]).column_letter
            yes_no.add(f"{letter}2:{letter}{sheet.max_row}")
        for label in LABELS:
            column = f"final_ml_{label}"
            letter = sheet.cell(1, header_index[column]).column_letter
            zero_one.add(f"{letter}2:{letter}{sheet.max_row}")

    for row in sheet.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=True)
    widths = {
        "scaleup_id": 16,
        "language": 10,
        "domain": 14,
        "review_text": 68,
        "labels_a": 28,
        "labels_b": 28,
        "labels_c": 28,
        "majority_labels": 28,
        "residual_reasons": 38,
        "notes_a": 26,
        "notes_b": 26,
        "notes_c": 26,
        "adjudication_notes": 34,
    }
    for label in LABELS:
        widths[f"final_ml_{label}"] = 18
    for name, width in widths.items():
        if name in header_index:
            letter = sheet.cell(1, header_index[name]).column_letter
            sheet.column_dimensions[letter].width = width

    info = workbook.create_sheet("instructions", 0)
    info["A1"] = "Path A residual adjudication"
    info["A1"].font = Font(size=16, bold=True)
    info["A3"] = (
        "Review every row. The yellow final fields are prefilled with the three-rater binary majority. "
        "Confirm or edit them using codebook_v2, then set review_complete=yes. If final_is_complaint=no, "
        "all final_ml_* values must be 0. If final_is_complaint=yes, at least one final_ml_* value must be 1."
    )
    info["A3"].alignment = Alignment(vertical="top", wrap_text=True)
    info.column_dimensions["A"].width = 120
    info.row_dimensions[3].height = 100
    workbook.save(path)


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    returned_dir = args.out_dir / "returned_third_annotations"
    returned_dir.mkdir(parents=True, exist_ok=True)

    raw_third, third_manifest = read_third_files(args.third_files_dir)
    third = normalize_third(raw_third)
    for item in third_manifest:
        shutil.copy2(args.third_files_dir / item["file"], returned_dir / item["file"])

    paired = pd.read_csv(args.paired_audit, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    bool_columns = [
        "annotation_valid_a",
        "annotation_valid_b",
        "exact_decision_agreement",
        "discussion_flag",
        "invalid_annotation",
        "manual_review_required",
    ]
    for column in bool_columns:
        paired[column] = paired[column].astype(str).str.lower().eq("true")
    conflict_ids = set(paired.loc[paired["manual_review_required"], "scaleup_id"])
    third_ids = set(third["scaleup_id"])
    if third_ids != conflict_ids:
        missing = sorted(conflict_ids - third_ids)
        extra = sorted(third_ids - conflict_ids)
        raise ValueError(f"Third ID set mismatch; missing={missing[:10]}, extra={extra[:10]}")

    conflict = paired.loc[paired["manual_review_required"]].merge(
        third,
        on=["scaleup_id", "batch_id", "language", "domain", "review_text"],
        validate="one_to_one",
    )
    if len(conflict) != len(third):
        raise ValueError("Third merge lost rows; immutable fields may have changed")

    conflict["labels_c"] = conflict.apply(lambda row: ";".join(label_set(row, "c")), axis=1)
    conflict["complaint_votes"] = conflict.apply(
        lambda row: sum(
            str(row[f"is_complaint_{suffix}"]).lower() == "yes" for suffix in ["a", "b", "c"]
        ),
        axis=1,
    )
    conflict["majority_is_complaint"] = conflict["complaint_votes"].map(
        lambda votes: "yes" if votes >= 2 else "no"
    )
    for label in LABELS:
        column = f"ml_{label}"
        conflict[f"votes_{label}"] = (
            conflict[f"{column}_a"].astype(int)
            + conflict[f"{column}_b"].astype(int)
            + conflict[f"{column}_c"].astype(int)
        )
        conflict[f"majority_ml_{label}"] = conflict[f"votes_{label}"].ge(2).astype(int)
    conflict["majority_labels"] = conflict.apply(
        lambda row: ";".join(
            sorted(label for label in LABELS if int(row[f"majority_ml_{label}"]) == 1)
        ),
        axis=1,
    )
    conflict["majority_set_observed"] = conflict.apply(
        lambda row: row["majority_labels"] in {row["labels_a"], row["labels_b"], row["labels_c"]},
        axis=1,
    )

    def residual_reasons(row: pd.Series) -> str:
        reasons = []
        positive_topics = sum(int(row[f"majority_ml_{label}"]) for label in LABELS)
        if row["majority_is_complaint"] == "no" and positive_topics:
            reasons.append("majority_no_complaint_but_topics_present")
        if row["majority_is_complaint"] == "yes" and positive_topics == 0:
            reasons.append("majority_complaint_but_no_topic")
        if int(row["needs_discussion_c"]) == 1:
            reasons.append("third_annotator_requested_discussion")
        if not bool(row["majority_set_observed"]):
            reasons.append("majority_topic_set_not_directly_observed")
        return ";".join(reasons)

    conflict["residual_reasons"] = conflict.apply(residual_reasons, axis=1)
    conflict["residual_review_required"] = conflict["residual_reasons"].ne("")

    automatic = paired.loc[~paired["manual_review_required"]].copy()
    final_rows = []
    for row in automatic.to_dict(orient="records"):
        final_rows.append(
            {
                "scaleup_id": row["scaleup_id"],
                "batch_id": row["batch_id"],
                "language": row["language"],
                "domain": row["domain"],
                "source_r4mx_id": row["source_r4mx_id"],
                "review_text_hash": row["review_text_hash"],
                "review_text": row["review_text"],
                "final_is_complaint": row["is_complaint_a"],
                **{f"final_ml_{label}": int(row[f"ml_{label}_a"]) for label in LABELS},
                "resolution_method": "a_b_exact_unflagged_agreement",
                "residual_review_required": False,
            }
        )
    for row in conflict.to_dict(orient="records"):
        final_rows.append(
            {
                "scaleup_id": row["scaleup_id"],
                "batch_id": row["batch_id"],
                "language": row["language"],
                "domain": row["domain"],
                "source_r4mx_id": row["source_r4mx_id"],
                "review_text_hash": row["review_text_hash"],
                "review_text": row["review_text"],
                "final_is_complaint": row["majority_is_complaint"],
                **{f"final_ml_{label}": int(row[f"majority_ml_{label}"]) for label in LABELS},
                "resolution_method": "a_b_c_binary_majority",
                "residual_review_required": bool(row["residual_review_required"]),
            }
        )
    provisional = pd.DataFrame(final_rows).sort_values("scaleup_id").reset_index(drop=True)
    if len(provisional) != 1726 or provisional["scaleup_id"].nunique() != 1726:
        raise ValueError("Provisional final set does not contain exactly 1,726 unique rows")
    provisional.to_csv(
        args.out_dir / "path_a_scaleup_three_rater_majority_PROVISIONAL.csv",
        index=False,
        encoding="utf-8-sig",
    )

    residual = conflict.loc[conflict["residual_review_required"]].copy()
    residual_columns = [
        "scaleup_id",
        "language",
        "domain",
        "review_text",
        "ref_primary",
        "ref_secondary",
        "is_complaint_a",
        "labels_a",
        "notes_a",
        "is_complaint_b",
        "labels_b",
        "notes_b",
        "is_complaint_c",
        "labels_c",
        "notes_c",
        "complaint_votes",
        "majority_is_complaint",
        "majority_labels",
        "residual_reasons",
    ]
    review = residual[residual_columns].copy()
    review["final_is_complaint"] = residual["majority_is_complaint"]
    for label in LABELS:
        review[f"final_ml_{label}"] = residual[f"majority_ml_{label}"].astype(int)
    review["review_complete"] = ""
    review["adjudication_notes"] = ""
    residual_path = args.out_dir / "path_a_three_rater_residual_review_for_user.xlsx"
    with pd.ExcelWriter(residual_path, engine="openpyxl") as writer:
        review.to_excel(writer, sheet_name="residual_review", index=False)
    style_residual_workbook(residual_path)
    review.to_csv(
        args.out_dir / "path_a_three_rater_residual_review_for_user.csv",
        index=False,
        encoding="utf-8-sig",
    )
    conflict.to_csv(
        args.out_dir / "path_a_three_rater_vote_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )

    c_exact_a = conflict["labels_c"].eq(conflict["labels_a"])
    c_exact_b = conflict["labels_c"].eq(conflict["labels_b"])
    summary = {
        "third_files": third_manifest,
        "n_third_rows": int(len(third)),
        "n_auto_a_b_exact": int(len(automatic)),
        "n_three_rater_majority": int(len(conflict)),
        "n_residual_review": int(len(residual)),
        "n_final_without_residual": int(len(provisional) - len(residual)),
        "third_discussion_flags": int(third["needs_discussion_c"].sum()),
        "third_exact_topic_set_vs_a": round(float(c_exact_a.mean()), 4),
        "third_exact_topic_set_vs_b": round(float(c_exact_b.mean()), 4),
        "residual_reason_counts": {
            reason: int(
                residual["residual_reasons"].str.contains(reason, regex=False).sum()
            )
            for reason in [
                "majority_no_complaint_but_topics_present",
                "majority_complaint_but_no_topic",
                "third_annotator_requested_discussion",
                "majority_topic_set_not_directly_observed",
            ]
        },
        "status": "needs_residual_human_review" if len(residual) else "ready_to_freeze",
        "residual_workbook": str(residual_path),
    }
    (args.out_dir / "path_a_three_rater_resolution_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report = [
        "# Path A Three-Rater Resolution\n",
        f"- Third annotations validated: {len(third):,}\n",
        f"- A/B exact unflagged rows: {len(automatic):,}\n",
        f"- A/B/C majority-vote rows: {len(conflict):,}\n",
        f"- Residual rows requiring final review: {len(residual):,}\n",
        f"- Third exact topic-set agreement with A: {summary['third_exact_topic_set_vs_a']:.1%}\n",
        f"- Third exact topic-set agreement with B: {summary['third_exact_topic_set_vs_b']:.1%}\n",
        "\nThe provisional file must not be called final gold until every residual row is reviewed.\n",
    ]
    (args.out_dir / "PATH_A_THREE_RATER_RESOLUTION_REPORT.md").write_text(
        "".join(report), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
