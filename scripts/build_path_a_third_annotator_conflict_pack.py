"""Build blind third-annotator packages for Path A A/B conflicts."""
from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--conflicts",
        type=Path,
        default=Path(
            "data/path_a_scaleup_2026/processed_20260806/"
            "path_a_scaleup_conflict_review_for_user.csv"
        ),
    )
    parser.add_argument("--codebook", type=Path, default=Path("data/codebook_v2.md"))
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/path_a_scaleup_2026/third_annotator_package_20260806"),
    )
    parser.add_argument("--n-batches", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260806)
    return parser.parse_args()


def instructions_text() -> str:
    return """# Path A Blind Third-Annotation Instructions

These rows were independently labelled by two earlier annotators, but their decisions differ or one annotator requested discussion. Their labels are hidden from you. Label every row independently using `codebook_v2.md`.

## Required rules

1. Do not use AI assistants and do not discuss rows with the earlier annotators.
2. First set `is_complaint` to `yes` or `no`.
3. If `is_complaint=no`, set all seven `ml_*` columns to `0`.
4. If `is_complaint=yes`, set at least one `ml_*` column to `1`.
5. A positive mention is not a complaint label. Example: “food was great” must not receive `ml_food=1`.
6. Mark every clearly negative topic, normally no more than three.
7. Use `other` only for the closed list in the codebook: booking/reservation systems, app/login, payment/refund/billing systems, photo mismatch, or non-staff policy/rule problems.
8. Use `needs_discussion=1` only when the codebook cannot resolve genuine ambiguity; otherwise use `0`.
9. Do not change IDs, language, domain, or review text.
10. Return the `.xlsx` file without renaming it to `.csv`.

Fill every yellow annotation column. Do not leave required values blank.
"""


def style_workbook(path: Path, instructions: str) -> None:
    workbook = load_workbook(path)
    sheet = workbook["annotations"]
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    header_fill = PatternFill("solid", fgColor="1F4E78")
    input_fill = PatternFill("solid", fgColor="FFF2CC")
    input_columns = {"is_complaint", *[f"ml_{label}" for label in LABELS], "needs_discussion", "notes"}
    header_index = {cell.value: cell.column for cell in sheet[1]}
    for cell in sheet[1]:
        is_input = cell.value in input_columns
        cell.fill = input_fill if is_input else header_fill
        cell.font = Font(color="000000" if is_input else "FFFFFF", bold=True)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    yes_no = DataValidation(type="list", formula1='"yes,no"', allow_blank=False)
    zero_one = DataValidation(type="list", formula1='"0,1"', allow_blank=False)
    sheet.add_data_validation(yes_no)
    sheet.add_data_validation(zero_one)
    if sheet.max_row >= 2:
        complaint_col = sheet.cell(1, header_index["is_complaint"]).column_letter
        yes_no.add(f"{complaint_col}2:{complaint_col}{sheet.max_row}")
        for column in [*[f"ml_{label}" for label in LABELS], "needs_discussion"]:
            letter = sheet.cell(1, header_index[column]).column_letter
            zero_one.add(f"{letter}2:{letter}{sheet.max_row}")

    for row in sheet.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=True)
    widths = {
        "third_annotation_id": 20,
        "scaleup_id": 16,
        "batch_id": 16,
        "language": 10,
        "domain": 14,
        "review_text": 75,
        "is_complaint": 16,
        "needs_discussion": 18,
        "notes": 36,
    }
    for column in [f"ml_{label}" for label in LABELS]:
        widths[column] = 19
    for name, width in widths.items():
        column = sheet.cell(1, header_index[name]).column_letter
        sheet.column_dimensions[column].width = width

    info = workbook.create_sheet("instructions", 0)
    info["A1"] = "Path A blind third annotation"
    info["A1"].font = Font(size=16, bold=True)
    info["A3"] = instructions
    info["A3"].alignment = Alignment(vertical="top", wrap_text=True)
    info.column_dimensions["A"].width = 120
    info.row_dimensions[3].height = 360
    workbook.save(path)


def write_zip(zip_path: Path, files: list[Path], root: Path) -> None:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for file in files:
            archive.write(file, file.relative_to(root))


def main() -> int:
    args = parse_args()
    if args.n_batches < 1:
        raise ValueError("n_batches must be positive")
    conflicts = pd.read_csv(args.conflicts, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if conflicts.empty:
        raise ValueError("No conflict rows were found")
    if conflicts["scaleup_id"].duplicated().any():
        raise ValueError("Conflict file contains duplicate scaleup_id values")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    batches_dir = args.out_dir / "blind_batches"
    batches_dir.mkdir(parents=True, exist_ok=True)
    instructions_path = args.out_dir / "PATH_A_BLIND_THIRD_ANNOTATOR_INSTRUCTIONS.md"
    instructions = instructions_text()
    instructions_path.write_text(instructions, encoding="utf-8")
    codebook_copy = args.out_dir / "codebook_v2.md"
    shutil.copy2(args.codebook, codebook_copy)

    rng = np.random.default_rng(args.seed)
    shuffled = conflicts.iloc[rng.permutation(len(conflicts))].reset_index(drop=True)
    batch_indices = np.array_split(np.arange(len(shuffled)), args.n_batches)
    manifest_rows: list[dict[str, object]] = []
    workbook_paths: list[Path] = []
    individual_zip_paths: list[Path] = []
    for batch_number, indices in enumerate(batch_indices, start=1):
        source = shuffled.iloc[indices].copy()
        batch_name = f"pathA_conflicts_third_batch{batch_number:02d}"
        annotation = source[["scaleup_id", "batch_id", "language", "domain", "review_text"]].copy()
        annotation.insert(
            0,
            "third_annotation_id",
            [f"pathA_third_{batch_number:02d}_{index:04d}" for index in range(1, len(annotation) + 1)],
        )
        annotation["is_complaint"] = ""
        for label in LABELS:
            annotation[f"ml_{label}"] = ""
        annotation["needs_discussion"] = ""
        annotation["notes"] = ""

        workbook_path = batches_dir / f"{batch_name}.xlsx"
        with pd.ExcelWriter(workbook_path, engine="openpyxl") as writer:
            annotation.to_excel(writer, sheet_name="annotations", index=False)
        style_workbook(workbook_path, instructions)
        workbook_paths.append(workbook_path)

        for row_number, row in annotation.iterrows():
            manifest_rows.append(
                {
                    "third_batch": batch_name,
                    "third_row_number": int(row_number + 2),
                    "third_annotation_id": row["third_annotation_id"],
                    "scaleup_id": row["scaleup_id"],
                }
            )
        individual_zip = args.out_dir / f"{batch_name}_SEND.zip"
        write_zip(individual_zip, [workbook_path, instructions_path, codebook_copy], args.out_dir)
        individual_zip_paths.append(individual_zip)

    manifest = pd.DataFrame(manifest_rows)
    manifest_path = args.out_dir / "path_a_third_annotation_internal_manifest.csv"
    manifest.to_csv(manifest_path, index=False, encoding="utf-8-sig")
    summary = {
        "purpose": "Blind third annotation for Path A rows where A/B disagree or request discussion",
        "n_rows": int(len(conflicts)),
        "n_batches": args.n_batches,
        "batch_sizes": [int(len(indices)) for indices in batch_indices],
        "random_seed": args.seed,
        "contains_a_or_b_labels": False,
        "next_step": "Return all completed XLSX files; then run three-rater majority resolution and manual logic checks.",
    }
    summary_path = args.out_dir / "path_a_third_annotation_build_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    bundle_path = args.out_dir / "PATH_A_CONFLICT_THIRD_ANNOTATOR_SEND_PACKAGE_20260806.zip"
    write_zip(
        bundle_path,
        [*workbook_paths, instructions_path, codebook_copy, summary_path],
        args.out_dir,
    )
    print(json.dumps({**summary, "bundle": str(bundle_path)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
