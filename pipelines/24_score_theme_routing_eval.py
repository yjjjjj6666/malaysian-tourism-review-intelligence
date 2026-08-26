from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import RESULTS_DIR, ensure_phase1_dirs
from pipelines.common import PipelineSpec, build_parser, print_spec


EVAL_DIR = RESULTS_DIR / "eval"
TEMPLATE_CSV = EVAL_DIR / "theme_routing_eval_manual_review_template.csv"
REVIEWED_CSV = EVAL_DIR / "theme_routing_eval_reviewed.csv"
METRICS_JSON = EVAL_DIR / "theme_routing_eval_metrics.json"
REPORT_MD = EVAL_DIR / "theme_routing_eval_report.md"
CONFUSION_CSV = EVAL_DIR / "theme_routing_eval_confusion_matrix.csv"
DISAGREEMENTS_CSV = EVAL_DIR / "theme_routing_eval_disagreements.csv"
SAMPLE_CSV = EVAL_DIR / "theme_routing_eval_sample.csv"


SPEC = PipelineSpec(
    name="24_score_theme_routing_eval",
    description="Score the manually reviewed theme-routing spot-check and export thesis-ready summary files.",
    notebook_sections=(
        "Post-review evaluation: convert the annotated broad-theme spot-check into a compact score report",
    ),
    inputs=(
        TEMPLATE_CSV,
    ),
    outputs=(
        REVIEWED_CSV,
        METRICS_JSON,
        REPORT_MD,
        CONFUSION_CSV,
        DISAGREEMENTS_CSV,
    ),
)


def _normalize_text(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def _normalize_acceptability(value: object) -> str:
    raw = _normalize_text(value).lower()
    if raw in {"yes", "y", "true", "1", "acceptable"}:
        return "yes"
    if raw in {"no", "n", "false", "0", "reject", "rejected"}:
        return "no"
    return ""


def main(argv: list[str] | None = None) -> int:
    ensure_phase1_dirs()
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    parser = build_parser(SPEC)
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=TEMPLATE_CSV,
        help="Annotated manual review template to score.",
    )
    args = parser.parse_args(argv)

    print_spec(SPEC)

    df = pd.read_csv(args.input_csv, encoding="utf-8-sig")
    required_columns = {
        "eval_row_id",
        "text",
        "broad_theme",
        "reviewed_broad_theme",
        "is_prediction_acceptable",
        "reviewer_notes",
    }
    missing = sorted(required_columns - set(df.columns))
    if missing:
        raise ValueError(f"Manual review file is missing required columns: {missing}")

    reviewed = df.copy()
    for column in [
        "eval_row_id",
        "broad_theme",
        "reviewed_broad_theme",
        "is_prediction_acceptable",
        "reviewer_notes",
    ]:
        reviewed[column] = reviewed[column].map(_normalize_text)

    reviewed["normalized_acceptability"] = reviewed["is_prediction_acceptable"].map(_normalize_acceptability)
    reviewed["predicted_broad_theme"] = reviewed["broad_theme"].map(_normalize_text)
    reviewed["final_reviewed_broad_theme"] = ""
    reviewed["review_completion_status"] = ""
    reviewed["review_warning"] = ""

    for idx, row in reviewed.iterrows():
        predicted = row["predicted_broad_theme"]
        acceptability = row["normalized_acceptability"]
        reviewed_theme = row["reviewed_broad_theme"]

        if acceptability == "yes":
            reviewed.at[idx, "final_reviewed_broad_theme"] = predicted
            reviewed.at[idx, "review_completion_status"] = "complete"
            if reviewed_theme and reviewed_theme != predicted:
                reviewed.at[idx, "review_warning"] = "acceptable_yes_but_reviewed_theme_differs"
        elif acceptability == "no":
            if reviewed_theme:
                reviewed.at[idx, "final_reviewed_broad_theme"] = reviewed_theme
                reviewed.at[idx, "review_completion_status"] = "complete"
                if reviewed_theme == predicted:
                    reviewed.at[idx, "review_warning"] = "acceptable_no_but_reviewed_theme_matches_prediction"
            else:
                reviewed.at[idx, "review_completion_status"] = "incomplete_missing_reviewed_theme"
        else:
            reviewed.at[idx, "review_completion_status"] = "incomplete_missing_acceptability"

    completed = reviewed[reviewed["review_completion_status"].eq("complete")].copy()
    incomplete = reviewed[~reviewed["review_completion_status"].eq("complete")].copy()

    acceptable_count = int(completed["normalized_acceptability"].eq("yes").sum())
    rejected_count = int(completed["normalized_acceptability"].eq("no").sum())
    warning_count = int(completed["review_warning"].ne("").sum())

    strict_accuracy = 0.0
    macro_f1 = 0.0
    weighted_f1 = 0.0
    if not completed.empty:
        gold = completed["final_reviewed_broad_theme"].astype(str)
        pred = completed["predicted_broad_theme"].astype(str)
        strict_accuracy = float(accuracy_score(gold, pred))
        macro_f1 = float(f1_score(gold, pred, average="macro"))
        weighted_f1 = float(f1_score(gold, pred, average="weighted"))

    confusion = (
        pd.crosstab(
            completed["final_reviewed_broad_theme"],
            completed["predicted_broad_theme"],
            rownames=["reviewed_theme"],
            colnames=["predicted_theme"],
            dropna=False,
        )
        if not completed.empty
        else pd.DataFrame()
    )
    confusion.to_csv(CONFUSION_CSV, encoding="utf-8-sig")

    disagreements = completed[
        completed["predicted_broad_theme"].astype(str) != completed["final_reviewed_broad_theme"].astype(str)
    ].copy()
    disagreements.to_csv(DISAGREEMENTS_CSV, index=False, encoding="utf-8-sig")

    reviewed.to_csv(REVIEWED_CSV, index=False, encoding="utf-8-sig")
    sample_columns = [
        "eval_row_id",
        "review_id",
        "platform",
        "location",
        "item_name",
        "final_lang",
        "rating",
        "date",
        "text",
        "broad_theme",
        "topic",
        "topic_confidence",
        "theme_match_score",
        "keyword_evidence_terms",
        "evaluation_split",
    ]
    sample_export = reviewed.copy()
    for column in sample_columns:
        if column not in sample_export.columns:
            sample_export[column] = None
    sample_export = sample_export[sample_columns]
    sample_export.to_csv(SAMPLE_CSV, index=False, encoding="utf-8-sig")

    metrics = {
        "input_file": str(args.input_csv),
        "total_rows": int(len(reviewed)),
        "completed_rows": int(len(completed)),
        "incomplete_rows": int(len(incomplete)),
        "acceptable_rows": acceptable_count,
        "rejected_rows": rejected_count,
        "acceptable_rate": float(acceptable_count / len(completed)) if len(completed) else 0.0,
        "strict_theme_accuracy": strict_accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "warning_rows": warning_count,
        "disagreement_rows": int(len(disagreements)),
    }
    METRICS_JSON.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    report = f"""# Theme-Routing Manual Review Report

## Scope

- Input file: `{args.input_csv.name}`
- Total rows: `{len(reviewed)}`
- Completed rows: `{len(completed)}`
- Incomplete rows: `{len(incomplete)}`

## Main Results

- Acceptable predictions: `{acceptable_count}`
- Rejected predictions: `{rejected_count}`
- Acceptable rate: `{metrics['acceptable_rate']:.4f}`
- Strict theme accuracy: `{strict_accuracy:.4f}`
- Macro-F1: `{macro_f1:.4f}`
- Weighted F1: `{weighted_f1:.4f}`
- Warning rows: `{warning_count}`
- Disagreement rows: `{len(disagreements)}`

## Generated Files

- Reviewed export: `{REVIEWED_CSV.name}`
- Metrics JSON: `{METRICS_JSON.name}`
- Confusion matrix: `{CONFUSION_CSV.name}`
- Disagreements table: `{DISAGREEMENTS_CSV.name}`

## Interpretation Note

- This is a manual spot-check for thesis support.
- It strengthens evidence for the theme-routing layer, but it should not be described as a full gold-standard supervised benchmark.
- If incomplete rows are not zero, finish those rows before quoting the final score in the thesis or slides.
"""
    REPORT_MD.write_text(report, encoding="utf-8")

    print(f"Reviewed export: {REVIEWED_CSV}")
    print(f"Metrics JSON: {METRICS_JSON}")
    print(f"Report: {REPORT_MD}")
    print(f"Confusion matrix: {CONFUSION_CSV}")
    print(f"Disagreements: {DISAGREEMENTS_CSV}")
    print(f"Completed rows: {len(completed)}")
    print(f"Acceptable rate: {metrics['acceptable_rate']:.4f}")
    print(f"Strict theme accuracy: {strict_accuracy:.4f}")
    print(f"Macro-F1: {macro_f1:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
