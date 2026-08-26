"""Freeze and package a public-source Kaggle held-out annotation set.

This set is same-domain (Malaysian restaurant reviews), not a cross-domain test.
It remains isolated from training, validation, threshold selection, and TAPT.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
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
RATING_TARGETS = {"1.0": 86, "2.0": 78, "3.0": 200, "4.0": 200, "5.0": 236}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pool",
        type=Path,
        default=Path("data/gold_expansion_2026/gold_expansion_annotation_worksheet_v1.csv"),
    )
    parser.add_argument("--codebook", type=Path, default=Path("data/codebook_v2.md"))
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/path_b_public_heldout_20260806"),
    )
    parser.add_argument("--seed", type=int, default=20260806)
    parser.add_argument("--batch-size", type=int, default=200)
    return parser.parse_args()


def normalized_hash(text: object) -> str:
    normalized = str(text or "").lower().strip()
    normalized = re.sub(r"[^\w一-鿿]+", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return hashlib.md5(normalized.encode("utf-8")).hexdigest()


def allocate_by_platform(frame: pd.DataFrame, n: int) -> dict[str, int]:
    counts = frame["platform"].value_counts().sort_index()
    raw = counts / counts.sum() * n
    allocation = raw.map(math.floor).astype(int)
    remainder = n - int(allocation.sum())
    fractions = (raw - allocation).sort_values(ascending=False)
    for platform in fractions.index[:remainder]:
        allocation.loc[platform] += 1
    return allocation.to_dict()


def sample_english(frame: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if n < 0 or n > len(frame):
        raise ValueError(f"Cannot sample {n} rows from {len(frame)} English candidates")
    selected = []
    for offset, (platform, count) in enumerate(sorted(allocate_by_platform(frame, n).items())):
        group = frame.loc[frame["platform"].eq(platform)]
        selected.append(group.sample(n=count, random_state=seed + offset, replace=False))
    return pd.concat(selected, ignore_index=True) if selected else frame.iloc[0:0].copy()


def instructions_text() -> str:
    return """# Path B Public-Source Held-out Annotation Instructions

This is a locked public-source evaluation set sampled from the Kaggle Malaysia Restaurant Review datasets. It is not training data. Annotate independently using `codebook_v2.md`.

## Rules

1. Do not use AI assistants and do not discuss decisions with the other annotator.
2. Judge the review text only. Rating, venue, and the other annotator's labels are hidden.
3. Verify the language as `en`, `ms`, `zh`, `mixed`, or `other`.
4. Set `is_complaint=yes` only when the text contains dissatisfaction, a problem, warning, or negative service experience.
5. A positive mention is not a complaint topic. “Food was great” must not receive `ml_food=1`.
6. If `is_complaint=no`, set all seven `ml_*` columns to `0`.
7. If `is_complaint=yes`, set at least one `ml_*` column to `1`.
8. Mark every clear negative topic, normally no more than three.
9. Use `other` only for the closed list in the codebook.
10. Use `needs_discussion=1` only for genuine unresolved ambiguity.
11. Do not change `public_id`, `language_detected`, or `review_text`.
12. Return each file as XLSX; do not rename it to CSV.
"""


def style_workbook(path: Path, instructions: str) -> None:
    workbook = load_workbook(path)
    sheet = workbook["annotations"]
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    input_columns = {
        "language_verified",
        "is_complaint",
        *[f"ml_{label}" for label in LABELS],
        "needs_discussion",
        "notes",
    }
    header_fill = PatternFill("solid", fgColor="1F4E78")
    input_fill = PatternFill("solid", fgColor="FFF2CC")
    header_index = {cell.value: cell.column for cell in sheet[1]}
    for cell in sheet[1]:
        is_input = cell.value in input_columns
        cell.fill = input_fill if is_input else header_fill
        cell.font = Font(color="000000" if is_input else "FFFFFF", bold=True)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    language_validation = DataValidation(
        type="list", formula1='"en,ms,zh,mixed,other"', allow_blank=False
    )
    yes_no = DataValidation(type="list", formula1='"yes,no"', allow_blank=False)
    zero_one = DataValidation(type="list", formula1='"0,1"', allow_blank=False)
    sheet.add_data_validation(language_validation)
    sheet.add_data_validation(yes_no)
    sheet.add_data_validation(zero_one)
    if sheet.max_row >= 2:
        language_letter = sheet.cell(1, header_index["language_verified"]).column_letter
        complaint_letter = sheet.cell(1, header_index["is_complaint"]).column_letter
        language_validation.add(f"{language_letter}2:{language_letter}{sheet.max_row}")
        yes_no.add(f"{complaint_letter}2:{complaint_letter}{sheet.max_row}")
        for column in [*[f"ml_{label}" for label in LABELS], "needs_discussion"]:
            letter = sheet.cell(1, header_index[column]).column_letter
            zero_one.add(f"{letter}2:{letter}{sheet.max_row}")

    for row in sheet.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=True)
    widths = {
        "public_id": 16,
        "language_detected": 18,
        "review_text": 78,
        "language_verified": 18,
        "is_complaint": 16,
        "needs_discussion": 18,
        "notes": 36,
    }
    for label in LABELS:
        widths[f"ml_{label}"] = 19
    for name, width in widths.items():
        letter = sheet.cell(1, header_index[name]).column_letter
        sheet.column_dimensions[letter].width = width

    info = workbook.create_sheet("instructions", 0)
    info["A1"] = "Path B public-source held-out annotation"
    info["A1"].font = Font(size=16, bold=True)
    info["A3"] = instructions
    info["A3"].alignment = Alignment(vertical="top", wrap_text=True)
    info.column_dimensions["A"].width = 120
    info.row_dimensions[3].height = 360
    workbook.save(path)


def write_zip(path: Path, files: list[Path], root: Path) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for file in files:
            archive.write(file, file.relative_to(root))


def main() -> int:
    args = parse_args()
    pool = pd.read_csv(args.pool, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    required = {"gx_id", "platform", "source_item", "location", "rating", "lang_detected", "review_text"}
    missing = sorted(required - set(pool.columns))
    if missing:
        raise ValueError(f"Pool is missing columns: {missing}")
    if pool["gx_id"].duplicated().any():
        raise ValueError("Pool contains duplicate gx_id values")
    pool["review_text_hash"] = pool["review_text"].map(normalized_hash)
    if pool["review_text_hash"].duplicated().any():
        raise ValueError("Pool contains duplicate normalized review texts")

    selected_parts = []
    for offset, (rating, target) in enumerate(RATING_TARGETS.items()):
        stratum = pool.loc[pool["rating"].eq(rating)].copy()
        non_english = stratum.loc[~stratum["lang_detected"].eq("en")]
        if len(non_english) > target:
            raise ValueError(f"Rating {rating} has more non-English rows than its target")
        english = stratum.loc[stratum["lang_detected"].eq("en")]
        selected_parts.append(non_english)
        selected_parts.append(sample_english(english, target - len(non_english), args.seed + 100 * offset))
    selected = pd.concat(selected_parts, ignore_index=True)
    if len(selected) != sum(RATING_TARGETS.values()):
        raise ValueError("Unexpected selected row count")
    if selected["gx_id"].duplicated().any():
        raise ValueError("Selected set contains duplicate gx_id values")

    selected = selected.sort_values("gx_id").reset_index(drop=True)
    selected["public_id"] = [f"pathB_{index:04d}" for index in range(1, len(selected) + 1)]
    pool_counts = pool.groupby(["rating", "lang_detected", "platform"]).size()
    selected_counts = selected.groupby(["rating", "lang_detected", "platform"]).size()
    selected["sampling_weight"] = selected.apply(
        lambda row: round(
            float(pool_counts.loc[(row["rating"], row["lang_detected"], row["platform"])])
            / float(selected_counts.loc[(row["rating"], row["lang_detected"], row["platform"])]),
            6,
        ),
        axis=1,
    )
    selected["split_role"] = "locked_public_source_same_domain_test"
    selected["selection_seed"] = args.seed

    args.out_dir.mkdir(parents=True, exist_ok=True)
    internal_key = selected[
        [
            "public_id",
            "gx_id",
            "platform",
            "source_item",
            "location",
            "rating",
            "lang_detected",
            "review_text_hash",
            "sampling_weight",
            "split_role",
            "selection_seed",
            "review_text",
        ]
    ].copy()
    internal_key_path = args.out_dir / "path_b_public_heldout_internal_key_DO_NOT_SHARE.csv"
    internal_key.to_csv(internal_key_path, index=False, encoding="utf-8-sig")

    instructions = instructions_text()
    instructions_path = args.out_dir / "PATH_B_PUBLIC_HELDOUT_ANNOTATOR_INSTRUCTIONS.md"
    instructions_path.write_text(instructions, encoding="utf-8")
    codebook_copy = args.out_dir / "codebook_v2.md"
    shutil.copy2(args.codebook, codebook_copy)

    all_workbooks: list[Path] = []
    annotator_zips: list[Path] = []
    manifest_rows = []
    base = selected[["public_id", "lang_detected", "review_text"]].rename(
        columns={"lang_detected": "language_detected"}
    )
    n_batches = math.ceil(len(base) / args.batch_size)
    for annotator_index, annotator in enumerate(["A", "B"]):
        shuffled = base.sample(frac=1.0, random_state=args.seed + annotator_index + 1).reset_index(drop=True)
        annotator_files: list[Path] = []
        for batch_number in range(1, n_batches + 1):
            start = (batch_number - 1) * args.batch_size
            batch = shuffled.iloc[start : start + args.batch_size].copy()
            batch["language_verified"] = ""
            batch["is_complaint"] = ""
            for label in LABELS:
                batch[f"ml_{label}"] = ""
            batch["needs_discussion"] = ""
            batch["notes"] = ""
            path = args.out_dir / f"pathB_public_annotator{annotator}_batch{batch_number:02d}.xlsx"
            with pd.ExcelWriter(path, engine="openpyxl") as writer:
                batch.to_excel(writer, sheet_name="annotations", index=False)
            style_workbook(path, instructions)
            annotator_files.append(path)
            all_workbooks.append(path)
            for row_number, row in batch.iterrows():
                manifest_rows.append(
                    {
                        "annotator": annotator,
                        "batch": batch_number,
                        "worksheet_row": int(row_number - start + 2),
                        "public_id": row["public_id"],
                    }
                )
        zip_path = args.out_dir / f"PATH_B_PUBLIC_HELDOUT_ANNOTATOR_{annotator}_SEND.zip"
        write_zip(zip_path, [*annotator_files, instructions_path, codebook_copy], args.out_dir)
        annotator_zips.append(zip_path)

    pd.DataFrame(manifest_rows).to_csv(
        args.out_dir / "path_b_annotation_internal_manifest.csv",
        index=False,
        encoding="utf-8-sig",
    )
    summary = {
        "dataset_role": "locked public-source same-domain held-out test",
        "source": "Kaggle Malaysia Restaurant Review Datasets",
        "n_pool": int(len(pool)),
        "n_selected": int(len(selected)),
        "rating_targets": RATING_TARGETS,
        "selected_platforms": selected["platform"].value_counts().to_dict(),
        "selected_languages_detected": selected["lang_detected"].value_counts().to_dict(),
        "contains_all_non_english_candidates": bool(
            set(pool.loc[~pool["lang_detected"].eq("en"), "gx_id"])
            <= set(selected["gx_id"])
        ),
        "selection_seed": args.seed,
        "n_annotators": 2,
        "n_batches_per_annotator": n_batches,
        "leakage_status_from_source_builder": "excluded TAPT, warehouse, sentiment, Round 4/5 gold, and Round 10 by normalized hash",
        "usage_rule": "Never use for training, validation, threshold selection, or error-driven label repair.",
        "scientific_scope": "Same-domain public-source evaluation; not a cross-domain test.",
    }
    summary_path = args.out_dir / "path_b_public_heldout_build_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    bundle_path = args.out_dir / "PATH_B_PUBLIC_HELDOUT_DOUBLE_ANNOTATION_SEND_PACKAGE_20260806.zip"
    write_zip(
        bundle_path,
        [*all_workbooks, instructions_path, codebook_copy, summary_path],
        args.out_dir,
    )
    print(json.dumps({**summary, "bundle": str(bundle_path)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
