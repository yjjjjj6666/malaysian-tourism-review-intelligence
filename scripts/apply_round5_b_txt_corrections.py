from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from process_round5_dual_annotations import (
    ANNOTATION_COLS,
    ANNOTATOR_A_CSV,
    ANNOTATOR_A_FILE,
    ANNOTATOR_B_FILE,
    ROOT,
    build_review_outputs,
    validate_row,
)


TXT_FIX = ROOT / "2的修正.txt"
OUT_DIR = ROOT / "data" / "round5_multilabel_annotation" / "review_2026-05-12_after_b_txt_fix"
CORRECTED_B_XLSX = OUT_DIR / "round5_annotator_b_corrected_from_txt.xlsx"
CORRECTED_B_CSV = OUT_DIR / "round5_annotator_b_corrected_from_txt.csv"
CORRECTED_ROWS_CSV = OUT_DIR / "round5_annotator_b_txt_correction_rows.csv"


B_TO_STANDARD_COLS = {
    "b_round5_sentiment": "round5_sentiment",
    "b_round5_primary_topic": "round5_primary_topic",
    "b_round5_secondary_topic_optional": "round5_secondary_topic_optional",
    "b_round5_third_topic_optional": "round5_third_topic_optional",
    "b_is_multi_label": "is_multi_label",
    "b_annotation_confidence": "annotation_confidence",
    "b_needs_adjudication": "needs_adjudication",
    "b_annotator_notes": "annotator_notes",
}


def read_txt_fix(path: Path) -> pd.DataFrame:
    # The text column in the txt file is mojibake and some commas are not CSV-escaped.
    # We only trust round5_id plus annotation fields, so parse by locating lang/domain anchors.
    lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    header = lines[0].split(",")
    rows: list[dict[str, str]] = []
    valid_langs = {"en", "zh", "ms_related"}
    valid_domains = {"restaurant", "hotel", "attraction"}
    for line_no, line in enumerate(lines[1:], start=2):
        if not line.strip():
            continue
        parts = line.split(",")
        anchor = None
        for idx in range(2, len(parts) - 1):
            if parts[idx] in valid_langs and parts[idx + 1] in valid_domains:
                anchor = idx
                break
        if anchor is None:
            raise ValueError(f"Could not parse correction line {line_no}: missing lang/domain anchor")
        row: dict[str, str] = {
            "round5_id": parts[0].strip(),
            "text": ",".join(parts[1:anchor]).strip().strip('"'),
            "lang_group_final": parts[anchor].strip(),
            "domain": parts[anchor + 1].strip(),
        }
        rest = [p.strip().strip('"') for p in parts[anchor + 2 :]]
        fixed = rest[:7]
        while len(fixed) < 7:
            fixed.append("")
        notes = ",".join(rest[7:-2]).strip() if len(rest) > 9 else (rest[7].strip() if len(rest) > 7 else "")
        issues = rest[-2].strip() if len(rest) >= 2 else ""
        instruction = rest[-1].strip() if len(rest) >= 1 else ""
        for col, value in zip(
            [
                "b_round5_sentiment",
                "b_round5_primary_topic",
                "b_round5_secondary_topic_optional",
                "b_round5_third_topic_optional",
                "b_is_multi_label",
                "b_annotation_confidence",
                "b_needs_adjudication",
            ],
            fixed,
        ):
            row[col] = value
        row["b_annotator_notes"] = notes
        row["b_issues_str"] = issues
        row["fix_instruction"] = instruction
        rows.append(row)
    return pd.DataFrame(rows, columns=header).fillna("")


def write_xlsx(path: Path, df: pd.DataFrame) -> None:
    with pd.ExcelWriter(path, engine="xlsxwriter") as writer:
        df.to_excel(writer, sheet_name="Worksheet", index=False)
        workbook = writer.book
        ws = writer.sheets["Worksheet"]
        header = workbook.add_format({"bold": True, "bg_color": "#D9EAF7", "border": 1})
        text_fmt = workbook.add_format({"text_wrap": True, "valign": "top"})
        annot_fmt = workbook.add_format({"bg_color": "#FFF2CC", "border": 1})
        for col_idx, col_name in enumerate(df.columns):
            ws.write(0, col_idx, col_name, header)
            if col_name == "text":
                ws.set_column(col_idx, col_idx, 65, text_fmt)
            elif col_name in ANNOTATION_COLS:
                ws.set_column(col_idx, col_idx, 24, annot_fmt)
            else:
                ws.set_column(col_idx, col_idx, 18)
        ws.freeze_panes(1, 0)
        ws.autofilter(0, 0, len(df), max(0, len(df.columns) - 1))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    original_b = pd.read_excel(ANNOTATOR_B_FILE, sheet_name="Worksheet", dtype=str).fillna("")
    fixes = read_txt_fix(TXT_FIX)

    missing_cols = [col for col in B_TO_STANDARD_COLS if col not in fixes.columns]
    if missing_cols:
        raise ValueError(f"Missing expected correction columns: {missing_cols}")

    corrected = original_b.copy()
    corrected = corrected.drop_duplicates("round5_id").set_index("round5_id", drop=False)
    fixes = fixes.drop_duplicates("round5_id").set_index("round5_id", drop=False)

    unknown_ids = sorted(set(fixes.index) - set(corrected.index))
    if unknown_ids:
        raise ValueError(f"Correction txt contains unknown round5_id values: {unknown_ids[:10]}")

    for fix_col, standard_col in B_TO_STANDARD_COLS.items():
        corrected.loc[fixes.index, standard_col] = fixes[fix_col].fillna("").astype(str)

    corrected = corrected.reset_index(drop=True)
    corrected["post_txt_fix_issues"] = corrected.apply(validate_row, axis=1)
    corrected["post_txt_fix_issues_str"] = corrected["post_txt_fix_issues"].map(lambda x: ";".join(x))

    corrected_rows = corrected[corrected["round5_id"].isin(fixes.index)].copy()
    corrected_export = corrected.drop(columns=["post_txt_fix_issues"], errors="ignore")
    corrected_rows_export = corrected_rows.drop(columns=["post_txt_fix_issues"], errors="ignore")

    corrected_export.to_csv(CORRECTED_B_CSV, index=False, encoding="utf-8-sig")
    corrected_rows_export.to_csv(CORRECTED_ROWS_CSV, index=False, encoding="utf-8-sig")
    write_xlsx(CORRECTED_B_XLSX, corrected_export)

    review_outputs = build_review_outputs(
        annotator_a_file=ANNOTATOR_A_FILE,
        annotator_b_file=CORRECTED_B_XLSX,
        annotator_a_csv=ANNOTATOR_A_CSV,
        out_dir=OUT_DIR,
    )

    summary = {
        "txt_fix_file": str(TXT_FIX.relative_to(ROOT)),
        "n_correction_rows_in_txt": int(len(fixes)),
        "corrected_b_xlsx": str(CORRECTED_B_XLSX.relative_to(ROOT)),
        "corrected_b_remaining_issue_rows": int((corrected["post_txt_fix_issues_str"] != "").sum()),
        "corrected_b_remaining_issue_counts": count_issues(corrected["post_txt_fix_issues_str"]),
        "review_summary": review_outputs["summary"],
    }

    summary_path = OUT_DIR / "round5_b_txt_fix_application_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def count_issues(series: pd.Series) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in series:
        for issue in [x for x in str(value).split(";") if x]:
            counts[issue] = counts.get(issue, 0) + 1
    return counts


if __name__ == "__main__":
    main()
