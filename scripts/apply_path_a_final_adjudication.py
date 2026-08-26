#!/usr/bin/env python3
"""Validate completed Path A residual adjudication and freeze scale-up gold."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd

from process_path_a_scaleup_annotations import LABELS, ML_COLUMNS, normalize_text


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESOLUTION_DIR = (
    ROOT / "data" / "path_a_scaleup_2026" / "three_rater_resolution_20260806"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--completed-workbook",
        type=Path,
        default=DEFAULT_RESOLUTION_DIR / "path_a_three_rater_residual_review_for_user.xlsx",
    )
    parser.add_argument(
        "--residual-reference",
        type=Path,
        default=DEFAULT_RESOLUTION_DIR / "path_a_three_rater_residual_review_for_user.csv",
    )
    parser.add_argument(
        "--provisional",
        type=Path,
        default=DEFAULT_RESOLUTION_DIR / "path_a_scaleup_three_rater_majority_PROVISIONAL.csv",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "data" / "path_a_scaleup_2026" / "final_after_residual_adjudication",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_completed(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_excel(path, sheet_name="residual_review", dtype=str, keep_default_na=False)
    frame.columns = [normalize_text(column) for column in frame.columns]
    return frame


def validate_completed(completed: pd.DataFrame, reference: pd.DataFrame) -> list[dict[str, str]]:
    errors: list[dict[str, str]] = []
    required = {
        "scaleup_id",
        "language",
        "domain",
        "review_text",
        "majority_is_complaint",
        "majority_labels",
        "final_is_complaint",
        "review_complete",
        "adjudication_notes",
        *[f"final_{column}" for column in ML_COLUMNS],
    }
    missing_columns = sorted(required - set(completed.columns))
    if missing_columns:
        raise ValueError(f"Completed workbook is missing columns: {missing_columns}")

    completed["scaleup_id"] = completed["scaleup_id"].map(normalize_text)
    if completed["scaleup_id"].duplicated().any():
        duplicate_ids = completed.loc[completed["scaleup_id"].duplicated(False), "scaleup_id"].tolist()
        raise ValueError(f"Duplicate scaleup_id values: {duplicate_ids[:10]}")

    expected_ids = set(reference["scaleup_id"].map(normalize_text))
    observed_ids = set(completed["scaleup_id"])
    if expected_ids != observed_ids:
        raise ValueError(
            "Completed workbook ID set differs from the residual reference: "
            f"missing={sorted(expected_ids - observed_ids)[:10]}, "
            f"extra={sorted(observed_ids - expected_ids)[:10]}"
        )

    immutable = ["language", "domain", "review_text"]
    reference_map = reference.set_index("scaleup_id")
    for _, row in completed.iterrows():
        row_id = row["scaleup_id"]
        expected = reference_map.loc[row_id]
        for column in immutable:
            if normalize_text(row[column]) != normalize_text(expected[column]):
                errors.append({"scaleup_id": row_id, "error": f"immutable_{column}_changed"})

        complete = normalize_text(row["review_complete"]).lower()
        complaint = normalize_text(row["final_is_complaint"]).lower()
        if complete != "yes":
            errors.append({"scaleup_id": row_id, "error": "review_complete_not_yes"})
        if complaint not in {"yes", "no"}:
            errors.append({"scaleup_id": row_id, "error": "invalid_final_is_complaint"})
            continue

        labels: dict[str, int] = {}
        invalid_label = False
        for column in ML_COLUMNS:
            value = normalize_text(row[f"final_{column}"])
            if value not in {"0", "1"}:
                errors.append({"scaleup_id": row_id, "error": f"invalid_final_{column}"})
                invalid_label = True
            else:
                labels[column] = int(value)
        if invalid_label:
            continue

        cardinality = sum(labels.values())
        if complaint == "no" and cardinality != 0:
            errors.append({"scaleup_id": row_id, "error": "no_complaint_with_positive_topic"})
        if complaint == "yes" and cardinality == 0:
            errors.append({"scaleup_id": row_id, "error": "complaint_without_positive_topic"})

        majority_complaint = normalize_text(row["majority_is_complaint"]).lower()
        majority_labels = {
            item for item in normalize_text(row["majority_labels"]).split(";") if item
        }
        final_labels = {label for label in LABELS if labels[f"ml_{label}"] == 1}
        changed = complaint != majority_complaint or final_labels != majority_labels
        if changed and not normalize_text(row["adjudication_notes"]):
            errors.append({"scaleup_id": row_id, "error": "changed_decision_without_note"})
    return errors


def main() -> int:
    args = parse_args()
    completed = read_completed(args.completed_workbook)
    reference = pd.read_csv(
        args.residual_reference, dtype=str, keep_default_na=False, encoding="utf-8-sig"
    )
    provisional = pd.read_csv(
        args.provisional, dtype=str, keep_default_na=False, encoding="utf-8-sig"
    )

    errors = validate_completed(completed, reference)
    if errors:
        counts = pd.Series([item["error"] for item in errors]).value_counts().to_dict()
        preview = json.dumps(errors[:20], ensure_ascii=False, indent=2)
        raise ValueError(
            f"Completed adjudication failed with {len(errors)} validation errors. "
            f"Counts={counts}\nFirst errors:\n{preview}"
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    archived = args.out_dir / "completed_residual_adjudication.xlsx"
    shutil.copy2(args.completed_workbook, archived)

    final_columns = ["final_is_complaint", *[f"final_{column}" for column in ML_COLUMNS]]
    decisions = completed.set_index("scaleup_id")[final_columns + ["adjudication_notes"]]
    final = provisional.copy()
    final = final.set_index("scaleup_id", drop=False)
    for row_id, decision in decisions.iterrows():
        for column in final_columns:
            final.at[row_id, column] = normalize_text(decision[column])
        final.at[row_id, "resolution_method"] = "final_expert_adjudication_after_three_rater_vote"
        final.at[row_id, "residual_review_required"] = "False"
    final = final.reset_index(drop=True)

    if len(final) != 1726 or final["scaleup_id"].nunique() != 1726:
        raise ValueError("Final Path A scale-up must contain exactly 1,726 unique rows")
    if final["residual_review_required"].astype(str).str.lower().ne("false").any():
        raise ValueError("Some residual rows remain unresolved")

    final_path = args.out_dir / "path_a_scaleup_gold_final.csv"
    final.to_csv(final_path, index=False, encoding="utf-8-sig")
    audit = reference.merge(
        completed[["scaleup_id", *final_columns, "adjudication_notes"]],
        on="scaleup_id",
        how="left",
        validate="one_to_one",
        suffixes=("_provisional", "_adjudicated"),
    )
    audit.to_csv(
        args.out_dir / "path_a_final_adjudication_audit.csv", index=False, encoding="utf-8-sig"
    )

    summary = {
        "completed_workbook": str(args.completed_workbook),
        "completed_workbook_sha256": sha256(args.completed_workbook),
        "n_final_scaleup_rows": int(len(final)),
        "n_expert_adjudicated_rows": int(len(completed)),
        "n_auto_resolved_rows": int(len(final) - len(completed)),
        "n_unique_scaleup_ids": int(final["scaleup_id"].nunique()),
        "n_remaining_residuals": 0,
        "status": "path_a_scaleup_gold_frozen",
        "important_scope_note": (
            "This file contains the 1,726-row scale-up remainder only. The earlier 400-row "
            "IAA pilot includes 360 Path A complaint candidates and 40 no-complaint controls "
            "and must be integrated with separate provenance-aware logic."
        ),
    }
    (args.out_dir / "path_a_scaleup_final_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
