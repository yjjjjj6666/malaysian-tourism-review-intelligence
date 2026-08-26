from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


OUT_DIR = PROJECT_ROOT / "data" / "new_audit_like_2026"
CANDIDATE_DIR = OUT_DIR / "candidates"
ANNOTATION_DIR = OUT_DIR / "annotation"

TOPICS = [
    "food",
    "service",
    "facility_condition",
    "cleanliness",
    "value",
    "location_access",
    "other",
    "no_secondary",
]


def _load_existing_texts() -> set[str]:
    existing_paths = [
        PROJECT_ROOT / "data" / "processed" / "dashboard_dataset.csv",
        PROJECT_ROOT / "data" / "complaint_multilabel_round9_targeted_eval" / "train.csv",
        PROJECT_ROOT / "data" / "complaint_multilabel_round9_targeted_eval" / "val.csv",
        PROJECT_ROOT / "data" / "complaint_multilabel_round9_targeted_eval" / "test.csv",
        PROJECT_ROOT / "data" / "complaint_multilabel_round9_targeted_eval" / "natural_audit.csv",
    ]
    texts: set[str] = set()
    for path in existing_paths:
        if not path.exists():
            continue
        try:
            df = pd.read_csv(path, low_memory=False)
        except Exception:
            continue
        text_col = "text" if "text" in df.columns else "review_text" if "review_text" in df.columns else None
        if text_col:
            texts.update(df[text_col].dropna().astype(str).str.strip().str.lower().tolist())
    return texts


def _read_candidates() -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for path in sorted(CANDIDATE_DIR.glob("*_candidates.csv")):
        try:
            frame = pd.read_csv(path).fillna("")
        except Exception:
            continue
        if frame.empty:
            continue
        frame["candidate_file"] = path.name
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    text_col = "review_text" if "review_text" in df.columns else "text"
    if text_col not in df.columns:
        raise ValueError("Candidate files must contain `review_text` or `text`.")
    df["review_text"] = df[text_col].astype(str)
    df = df[df["review_text"].str.strip() != ""].copy()
    df = df.drop_duplicates(subset=["platform", "review_text"]).reset_index(drop=True)
    existing_texts = _load_existing_texts()
    if existing_texts:
        df = df[~df["review_text"].astype(str).str.strip().str.lower().isin(existing_texts)].copy()
        df = df.reset_index(drop=True)
    if "final_lang" not in df.columns:
        df["final_lang"] = df.get("lang_hint", "")
    if "domain" not in df.columns:
        df["domain"] = ""
    if "source_item" not in df.columns:
        df["source_item"] = df.get("item_name", "")
    if "new_audit_candidate_id" not in df.columns:
        df["new_audit_candidate_id"] = [f"newaud_{idx:05d}" for idx in range(1, len(df) + 1)]
    return df


def _select_sample(df: pd.DataFrame, sample_size: int) -> pd.DataFrame:
    if df.empty:
        return df
    work = df.copy()
    work["rating_numeric"] = pd.to_numeric(work.get("rating", ""), errors="coerce")
    work["priority_bucket"] = 3
    work.loc[work["rating_numeric"].between(1, 3, inclusive="both"), "priority_bucket"] = 1
    work.loc[work["final_lang"].astype(str).isin(["zh", "ms", "mixed", "ms_related"]), "priority_bucket"] = 0
    work.loc[work["platform"].astype(str).isin(["google_reviews", "tripadvisor"]), "priority_bucket"] -= 1
    work["priority_bucket"] = work["priority_bucket"].clip(lower=0)
    work = work.sort_values(["priority_bucket", "platform", "final_lang", "rating_numeric"], ascending=[True, True, True, True])
    return work.head(sample_size).reset_index(drop=True)


def _build_workbook(df: pd.DataFrame, output_path: Path) -> None:
    ANNOTATION_DIR.mkdir(parents=True, exist_ok=True)
    columns = [
        "new_audit_id",
        "platform",
        "domain",
        "source_item",
        "city_or_location",
        "date",
        "rating",
        "language",
        "review_text",
        "round10_primary_topic",
        "round10_secondary_topic_optional",
        "round10_third_topic_optional",
        "is_multi_label",
        "annotator_confidence",
        "needs_discussion",
        "annotation_notes",
    ]
    out = pd.DataFrame()
    out["new_audit_id"] = [f"newaud_{idx:04d}" for idx in range(1, len(df) + 1)]
    out["platform"] = df.get("platform", "")
    out["domain"] = df.get("domain", "")
    out["source_item"] = df.get("source_item", df.get("item_name", ""))
    out["city_or_location"] = df.get("location", df.get("city", ""))
    out["date"] = df.get("date", "")
    out["rating"] = df.get("rating", "")
    out["language"] = df.get("final_lang", df.get("lang_hint", ""))
    out["review_text"] = df.get("review_text", "")
    out["round10_primary_topic"] = ""
    out["round10_secondary_topic_optional"] = "no_secondary"
    out["round10_third_topic_optional"] = "no_secondary"
    out["is_multi_label"] = "no"
    out["annotator_confidence"] = ""
    out["needs_discussion"] = "no"
    out["annotation_notes"] = ""
    out = out[columns]
    out.to_excel(output_path, index=False)

    wb = load_workbook(output_path)
    ws = wb.active
    ws.title = "new_audit_like_annotation"
    header_fill = PatternFill("solid", fgColor="D9EAF7")
    editable_fill = PatternFill("solid", fgColor="FFF2CC")
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = header_fill

    editable_headers = {
        "round10_primary_topic",
        "round10_secondary_topic_optional",
        "round10_third_topic_optional",
        "is_multi_label",
        "annotator_confidence",
        "needs_discussion",
        "annotation_notes",
    }
    topic_validation = DataValidation(type="list", formula1=f'"{",".join(TOPICS)}"', allow_blank=True)
    yes_no_validation = DataValidation(type="list", formula1='"yes,no"', allow_blank=False)
    confidence_validation = DataValidation(type="list", formula1='"high,medium,low"', allow_blank=True)
    ws.add_data_validation(topic_validation)
    ws.add_data_validation(yes_no_validation)
    ws.add_data_validation(confidence_validation)

    header_to_col = {cell.value: cell.column_letter for cell in ws[1]}
    for header in ["round10_primary_topic", "round10_secondary_topic_optional", "round10_third_topic_optional"]:
        topic_validation.add(f"{header_to_col[header]}2:{header_to_col[header]}{ws.max_row}")
    for header in ["is_multi_label", "needs_discussion"]:
        yes_no_validation.add(f"{header_to_col[header]}2:{header_to_col[header]}{ws.max_row}")
    confidence_validation.add(f"{header_to_col['annotator_confidence']}2:{header_to_col['annotator_confidence']}{ws.max_row}")

    for col_idx, cell in enumerate(ws[1], start=1):
        if cell.value in editable_headers:
            for row_idx in range(2, ws.max_row + 1):
                ws.cell(row=row_idx, column=col_idx).fill = editable_fill
    widths = {
        "A": 12,
        "B": 16,
        "C": 16,
        "D": 28,
        "E": 26,
        "F": 18,
        "G": 10,
        "H": 12,
        "I": 80,
        "J": 24,
        "K": 28,
        "L": 26,
        "M": 16,
        "N": 18,
        "O": 18,
        "P": 44,
    }
    for col, width in widths.items():
        ws.column_dimensions[col].width = width
    ws.freeze_panes = "A2"

    guide = wb.create_sheet("annotation_guide")
    guide_rows = [
        ["Field", "Instruction"],
        ["Primary topic", "Choose the main complaint topic. Use other only when no specific class fits."],
        ["Secondary and third topics", "Add extra valid complaint topics when the review clearly contains more than one issue. Otherwise keep no_secondary."],
        ["is_multi_label", "Use yes only when at least two complaint topics are marked."],
        ["confidence", "Use high when clear, medium when debatable, low when the review needs adjudication."],
        ["needs_discussion", "Use yes when the label is uncertain, the text is unclear, or the review may not be a complaint."],
        ["Allowed classes", ", ".join(TOPICS[:-1])],
    ]
    for row in guide_rows:
        guide.append(row)
    for cell in guide[1]:
        cell.font = Font(bold=True)
        cell.fill = header_fill
    guide.column_dimensions["A"].width = 26
    guide.column_dimensions["B"].width = 110
    wb.save(output_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build an annotation workbook from new audit-like candidate CSV files.")
    parser.add_argument("--sample-size", type=int, default=300)
    parser.add_argument(
        "--output",
        type=Path,
        default=ANNOTATION_DIR / "new_audit_like_round10_annotation_worksheet.xlsx",
    )
    args = parser.parse_args(argv)

    candidates = _read_candidates()
    if candidates.empty:
        print(f"No candidate files found in {CANDIDATE_DIR}. Collect data first.")
        return 1
    sample = _select_sample(candidates, args.sample_size)
    _build_workbook(sample, args.output)
    worksheet_df = pd.read_excel(args.output, sheet_name="new_audit_like_annotation")
    worksheet_df.to_csv(args.output.with_suffix(".csv"), index=False, encoding="utf-8-sig")
    print(f"Candidate rows available: {len(candidates)}")
    print(f"Annotation sample rows: {len(sample)}")
    print(f"Annotation workbook: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
