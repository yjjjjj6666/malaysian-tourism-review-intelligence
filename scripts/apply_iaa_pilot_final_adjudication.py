#!/usr/bin/env python3
"""Validate 56-row pilot adjudication, freeze pilot gold, and assemble full Path A."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd

from process_path_a_scaleup_annotations import LABELS, ML_COLUMNS, normalize_text


ROOT = Path(__file__).resolve().parents[1]
PILOT_DIR = ROOT / "data" / "iaa_pilot_2026"
CONSENSUS_DIR = PILOT_DIR / "consensus_resolution_20260806"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--completed-workbook",
        type=Path,
        default=ROOT / "iaa_pilot_56_residual_final_adjudication_filled.xlsx",
    )
    parser.add_argument(
        "--vote-audit",
        type=Path,
        default=CONSENSUS_DIR / "iaa_pilot_four_rater_vote_audit.csv",
    )
    parser.add_argument(
        "--residual-reference",
        type=Path,
        default=CONSENSUS_DIR / "iaa_pilot_residual_adjudication_for_user.csv",
    )
    parser.add_argument(
        "--round4-relabel",
        type=Path,
        default=ROOT / "data/gold_relabel_2026/round4_multilabel_relabel_worksheet.csv",
    )
    parser.add_argument(
        "--scaleup-final",
        type=Path,
        default=ROOT
        / "data/path_a_scaleup_2026/final_after_residual_adjudication/path_a_scaleup_gold_final.csv",
    )
    parser.add_argument(
        "--pilot-out-dir",
        type=Path,
        default=PILOT_DIR / "final_gold_20260806",
    )
    parser.add_argument(
        "--path-a-out-dir",
        type=Path,
        default=ROOT / "data/path_a_final_20260806",
    )
    return parser.parse_args()


def norm(value: object) -> str:
    return normalize_text(value)


def norm_lower(value: object) -> str:
    return norm(value).lower()


def text_hash(value: object) -> str:
    return hashlib.sha1(norm_lower(value).encode("utf-8", errors="ignore")).hexdigest()


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bool_series(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def validate_completed(
    completed: pd.DataFrame, residual_reference: pd.DataFrame
) -> list[dict[str, str]]:
    errors: list[dict[str, str]] = []
    completed.columns = [norm(column).lstrip("\ufeff") for column in completed.columns]
    residual_reference.columns = [norm(column).lstrip("\ufeff") for column in residual_reference.columns]
    required = {
        "pilot_id",
        "review_text",
        "majority_is_complaint",
        *[f"majority_{column}" for column in ML_COLUMNS],
        "final_is_complaint",
        *[f"final_{column}" for column in ML_COLUMNS],
        "review_complete",
        "adjudication_notes",
    }
    missing = sorted(required - set(completed.columns))
    if missing:
        raise ValueError(f"Completed workbook is missing columns: {missing}")

    completed["pilot_id"] = completed["pilot_id"].map(norm)
    residual_reference["pilot_id"] = residual_reference["pilot_id"].map(norm)
    if completed["pilot_id"].duplicated().any():
        raise ValueError("Completed workbook has duplicate pilot_id values")
    expected_ids = set(residual_reference["pilot_id"])
    observed_ids = set(completed["pilot_id"])
    if len(expected_ids) != 56 or expected_ids != observed_ids:
        raise ValueError(
            "Completed workbook must contain exactly the original 56 residual IDs: "
            f"missing={sorted(expected_ids - observed_ids)[:10]}, "
            f"extra={sorted(observed_ids - expected_ids)[:10]}"
        )

    reference = residual_reference.set_index("pilot_id")
    editable = {
        "final_is_complaint",
        *[f"final_{column}" for column in ML_COLUMNS],
        "review_complete",
        "adjudication_notes",
        "logic_check",
    }
    immutable_common = [
        column
        for column in residual_reference.columns
        if column != "pilot_id" and column in completed.columns and column not in editable
    ]
    for _, row in completed.iterrows():
        row_id = row["pilot_id"]
        expected = reference.loc[row_id]
        for column in immutable_common:
            if norm(row[column]) != norm(expected[column]):
                errors.append({"pilot_id": row_id, "error": f"immutable_{column}_changed"})

        if norm(row["review_complete"]).lower() != "yes":
            errors.append({"pilot_id": row_id, "error": "review_complete_not_yes"})
        complaint = norm(row["final_is_complaint"]).lower()
        if complaint not in {"yes", "no"}:
            errors.append({"pilot_id": row_id, "error": "invalid_final_is_complaint"})
            continue

        labels: dict[str, int] = {}
        invalid = False
        for column in ML_COLUMNS:
            value = norm(row[f"final_{column}"])
            if value not in {"0", "1"}:
                errors.append({"pilot_id": row_id, "error": f"invalid_final_{column}"})
                invalid = True
            else:
                labels[column] = int(value)
        if invalid:
            continue

        cardinality = sum(labels.values())
        if complaint == "no" and cardinality:
            errors.append({"pilot_id": row_id, "error": "no_complaint_with_positive_topic"})
        if complaint == "yes" and cardinality == 0:
            errors.append({"pilot_id": row_id, "error": "complaint_without_positive_topic"})

        changed_non_tied = False
        majority_complaint = norm(row["majority_is_complaint"]).lower()
        if majority_complaint and complaint != majority_complaint:
            changed_non_tied = True
        for column in ML_COLUMNS:
            majority = norm(row[f"majority_{column}"])
            if majority and str(labels[column]) != majority:
                changed_non_tied = True
        if changed_non_tied and not norm(row["adjudication_notes"]):
            errors.append({"pilot_id": row_id, "error": "changed_non_tied_value_without_note"})
    return errors


def label_counts(frame: pd.DataFrame) -> dict[str, int]:
    return {
        label: int((frame[f"final_ml_{label}"].astype(str) == "1").sum()) for label in LABELS
    }


def main() -> int:
    args = parse_args()
    completed = pd.read_excel(
        args.completed_workbook,
        sheet_name="residual_review",
        dtype=str,
        keep_default_na=False,
    )
    residual_reference = pd.read_csv(
        args.residual_reference, dtype=str, keep_default_na=False, encoding="utf-8-sig"
    )
    vote_audit = pd.read_csv(
        args.vote_audit, dtype=str, keep_default_na=False, encoding="utf-8-sig"
    )
    errors = validate_completed(completed, residual_reference)
    if errors:
        counts = pd.Series([item["error"] for item in errors]).value_counts().to_dict()
        raise ValueError(
            f"Pilot adjudication failed with {len(errors)} errors. Counts={counts}\n"
            + json.dumps(errors[:25], ensure_ascii=False, indent=2)
        )

    completed = completed.set_index("pilot_id")
    vote_audit = vote_audit.set_index("pilot_id", drop=False)
    residual_mask = bool_series(vote_audit["residual_review_required"])
    final_columns = ["final_is_complaint", *[f"final_{column}" for column in ML_COLUMNS]]
    for row_id, row in completed.iterrows():
        for column in final_columns:
            vote_audit.at[row_id, column] = norm(row[column])
        vote_audit.at[row_id, "review_complete"] = "yes"
        vote_audit.at[row_id, "adjudication_notes"] = norm(row["adjudication_notes"])
        vote_audit.at[row_id, "final_resolution_method"] = (
            "expert_adjudication_after_four_rater_tie"
        )
    vote_audit.loc[~residual_mask, "final_resolution_method"] = "four_rater_strict_majority"

    for _, row in vote_audit.iterrows():
        complaint = norm(row["final_is_complaint"]).lower()
        values = [norm(row[f"final_{column}"]) for column in ML_COLUMNS]
        if complaint not in {"yes", "no"} or any(value not in {"0", "1"} for value in values):
            raise ValueError(f"Unresolved final value remains for {row['pilot_id']}")
        cardinality = sum(int(value) for value in values)
        if (complaint == "no" and cardinality) or (complaint == "yes" and cardinality == 0):
            raise ValueError(f"Final complaint/topic inconsistency for {row['pilot_id']}")

    vote_audit = vote_audit.reset_index(drop=True)
    blank_control = vote_audit["is_blank_topic_seed"].map(norm).str.lower().eq("yes")
    pilot_path_a = vote_audit.loc[~blank_control].copy()
    controls = vote_audit.loc[blank_control].copy()
    if len(vote_audit) != 400 or len(pilot_path_a) != 360 or len(controls) != 40:
        raise ValueError("Pilot provenance counts must be 400 total, 360 Path A, and 40 controls")

    args.pilot_out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.completed_workbook, args.pilot_out_dir / "completed_56_adjudication.xlsx")
    vote_audit.to_csv(
        args.pilot_out_dir / "iaa_pilot_gold_all_400.csv", index=False, encoding="utf-8-sig"
    )
    pilot_path_a.to_csv(
        args.pilot_out_dir / "iaa_pilot_path_a_candidates_gold_360.csv",
        index=False,
        encoding="utf-8-sig",
    )
    controls.to_csv(
        args.pilot_out_dir / "iaa_pilot_blank_topic_controls_gold_40.csv",
        index=False,
        encoding="utf-8-sig",
    )

    scaleup = pd.read_csv(
        args.scaleup_final, dtype=str, keep_default_na=False, encoding="utf-8-sig"
    )
    round4 = pd.read_csv(
        args.round4_relabel, dtype=str, keep_default_na=False, encoding="utf-8-sig"
    )
    if len(scaleup) != 1726 or scaleup["source_r4mx_id"].nunique() != 1726:
        raise ValueError("Scale-up final must contain 1,726 unique source_r4mx_id values")
    if len(round4) != 2086 or round4["r4mx_id"].nunique() != 2086:
        raise ValueError("Round 4 relabel source must contain 2,086 unique r4mx_id values")

    remaining = round4.loc[~round4["r4mx_id"].isin(set(scaleup["source_r4mx_id"]))].copy()
    if len(remaining) != 360:
        raise ValueError(f"Expected 360 Round 4 rows outside scale-up, found {len(remaining)}")
    pilot_path_a["join_hash"] = pilot_path_a["review_text"].map(text_hash)
    remaining["join_hash"] = remaining["review_text"].map(text_hash)
    if pilot_path_a["join_hash"].duplicated().any() or remaining["join_hash"].duplicated().any():
        raise ValueError("Pilot-to-Round4 mapping is ambiguous because normalized text hashes repeat")
    mapped = pilot_path_a.merge(
        remaining[["r4mx_id", "join_hash", "lang", "domain", "review_text"]],
        on="join_hash",
        how="left",
        validate="one_to_one",
        suffixes=("", "_round4"),
    )
    if mapped["r4mx_id"].isna().any() or mapped["r4mx_id"].eq("").any():
        missing = mapped.loc[mapped["r4mx_id"].isna() | mapped["r4mx_id"].eq(""), "pilot_id"]
        raise ValueError(f"Could not map pilot rows to Round 4 IDs: {missing.tolist()[:10]}")

    scaleup_full = pd.DataFrame(
        {
            "path_a_item_id": scaleup["source_r4mx_id"],
            "annotation_item_id": scaleup["scaleup_id"],
            "source_component": "scaleup_remainder",
            "language": scaleup["language"],
            "domain": scaleup["domain"],
            "review_text_hash": scaleup["review_text_hash"],
            "review_text": scaleup["review_text"],
            "final_is_complaint": scaleup["final_is_complaint"],
            **{
                f"final_ml_{label}": scaleup[f"final_ml_{label}"] for label in LABELS
            },
            "resolution_method": scaleup["resolution_method"],
        }
    )
    pilot_full = pd.DataFrame(
        {
            "path_a_item_id": mapped["r4mx_id"],
            "annotation_item_id": mapped["pilot_id"],
            "source_component": "iaa_pilot_path_a_candidate",
            "language": mapped["language"],
            "domain": mapped["domain"],
            "review_text_hash": mapped["join_hash"],
            "review_text": mapped["review_text"],
            "final_is_complaint": mapped["final_is_complaint"],
            **{
                f"final_ml_{label}": mapped[f"final_ml_{label}"] for label in LABELS
            },
            "resolution_method": mapped["final_resolution_method"],
        }
    )
    full_path_a = pd.concat([scaleup_full, pilot_full], ignore_index=True)
    full_path_a = full_path_a.sort_values("path_a_item_id", kind="stable").reset_index(drop=True)
    if len(full_path_a) != 2086 or full_path_a["path_a_item_id"].nunique() != 2086:
        raise ValueError("Full Path A must contain exactly 2,086 unique source items")
    if full_path_a["review_text_hash"].duplicated().any():
        duplicates = full_path_a.loc[
            full_path_a["review_text_hash"].duplicated(False),
            ["path_a_item_id", "review_text_hash"],
        ]
        raise ValueError(f"Full Path A has duplicate normalized texts:\n{duplicates.head(10)}")

    args.path_a_out_dir.mkdir(parents=True, exist_ok=True)
    full_path_a.to_csv(
        args.path_a_out_dir / "path_a_multilabel_gold_full_2086.csv",
        index=False,
        encoding="utf-8-sig",
    )
    summary = {
        "completed_workbook_sha256": file_hash(args.completed_workbook),
        "pilot": {
            "rows": 400,
            "strict_majority_rows": 344,
            "expert_adjudicated_rows": 56,
            "path_a_candidates": 360,
            "blank_topic_controls": 40,
            "complaint_yes": int((vote_audit["final_is_complaint"] == "yes").sum()),
            "complaint_no": int((vote_audit["final_is_complaint"] == "no").sum()),
            "label_counts": label_counts(vote_audit),
        },
        "full_path_a": {
            "rows": 2086,
            "unique_source_items": int(full_path_a["path_a_item_id"].nunique()),
            "unique_normalized_texts": int(full_path_a["review_text_hash"].nunique()),
            "scaleup_rows": 1726,
            "pilot_path_a_rows": 360,
            "complaint_yes": int((full_path_a["final_is_complaint"] == "yes").sum()),
            "complaint_no": int((full_path_a["final_is_complaint"] == "no").sum()),
            "label_counts": label_counts(full_path_a),
            "language_counts": {
                str(key): int(value)
                for key, value in full_path_a["language"].value_counts().to_dict().items()
            },
        },
        "status": "path_a_full_gold_frozen",
    }
    (args.path_a_out_dir / "path_a_full_gold_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
