from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    NEGATIVE_REVIEWS_WITH_BROAD_THEMES_FIXED_CSV,
    NEGATIVE_REVIEWS_WITH_BROAD_THEMES_FIXED_PARQUET,
    NON_ACTIONABLE_THEMES,
    RESULTS_DIR,
    ensure_phase1_dirs,
)
from pipelines.common import PipelineSpec, build_parser, print_spec
from pipelines.review_data import read_table


EVAL_DIR = RESULTS_DIR / "eval"
THEME_SAMPLE_CSV = EVAL_DIR / "theme_routing_eval_sample.csv"
THEME_TEMPLATE_CSV = EVAL_DIR / "theme_routing_eval_manual_review_template.csv"
THEME_GUIDE_MD = EVAL_DIR / "theme_routing_eval_review_guide.md"
THEME_SUMMARY_MD = EVAL_DIR / "theme_routing_eval_summary.md"


SPEC = PipelineSpec(
    name="22_prepare_theme_routing_eval",
    description="Prepare a thesis-ready manual spot-check pack for theme-routing evaluation.",
    notebook_sections=(
        "Post-model evaluation: create a small manual review pack for broad-theme routing quality checks",
    ),
    inputs=(
        NEGATIVE_REVIEWS_WITH_BROAD_THEMES_FIXED_CSV,
    ),
    outputs=(
        THEME_SAMPLE_CSV,
        THEME_TEMPLATE_CSV,
        THEME_GUIDE_MD,
        THEME_SUMMARY_MD,
    ),
)


def _dataset_path(csv_path: Path, parquet_path: Path) -> Path:
    return parquet_path if parquet_path.exists() else csv_path


def main(argv: list[str] | None = None) -> int:
    ensure_phase1_dirs()
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    parser = build_parser(SPEC)
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic sampling.")
    parser.add_argument("--per-theme", type=int, default=6, help="Maximum rows to sample per actionable theme.")
    args = parser.parse_args(argv)

    print_spec(SPEC)

    source_path = _dataset_path(NEGATIVE_REVIEWS_WITH_BROAD_THEMES_FIXED_CSV, NEGATIVE_REVIEWS_WITH_BROAD_THEMES_FIXED_PARQUET)
    df = read_table(source_path)
    if df.empty:
        raise ValueError(f"Theme-routing source is empty: {source_path}")

    non_actionable = {str(item).strip().lower() for item in NON_ACTIONABLE_THEMES}
    df = df.copy()
    df["broad_theme"] = df["broad_theme"].fillna("").astype(str).str.strip()
    df["text"] = df["text"].fillna("").astype(str).str.strip()
    df = df[
        df["text"].ne("")
        & df["broad_theme"].ne("")
        & (~df["broad_theme"].str.lower().isin(non_actionable))
    ].copy()
    if df.empty:
        raise ValueError("No actionable theme rows remain after filtering.")

    sampled_groups = []
    for _, group in df.sort_values(["broad_theme", "date"], na_position="last").groupby("broad_theme", group_keys=False):
        sampled_groups.append(group.sample(n=min(len(group), args.per_theme), random_state=args.seed))
    sampled = pd.concat(sampled_groups, ignore_index=True)
    sampled = sampled.sort_values(["broad_theme", "date"], na_position="last").reset_index(drop=True)
    sampled.insert(0, "eval_row_id", [f"TR-{idx:03d}" for idx in range(1, len(sampled) + 1)])
    sampled["predicted_broad_theme"] = sampled["broad_theme"]
    sampled["evaluation_split"] = "theme_routing_manual_spot_check"

    keep_columns = [
        "eval_row_id",
        "review_id",
        "platform",
        "location",
        "item_name",
        "final_lang",
        "rating",
        "date",
        "text",
        "predicted_broad_theme",
        "topic",
        "topic_confidence",
        "theme_match_score",
        "keyword_evidence_terms",
        "evaluation_split",
    ]
    for column in keep_columns:
        if column not in sampled.columns:
            sampled[column] = None
    sample_df = sampled[keep_columns].copy()
    sample_df = sample_df.rename(columns={"predicted_broad_theme": "broad_theme"})
    sample_df.to_csv(THEME_SAMPLE_CSV, index=False, encoding="utf-8-sig")

    review_template = sample_df.copy()
    review_template["reviewed_broad_theme"] = ""
    review_template["is_prediction_acceptable"] = ""
    review_template["reviewer_notes"] = ""
    review_template.to_csv(THEME_TEMPLATE_CSV, index=False, encoding="utf-8-sig")

    theme_counts = sample_df["broad_theme"].astype(str).value_counts().to_dict()
    lang_counts = sample_df["final_lang"].astype(str).value_counts().to_dict()

    guide = f"""# Theme-Routing Manual Review Guide

## Purpose

This pack is a small thesis-ready manual spot-check for broad-theme routing quality.

It is meant to strengthen evidence for the theme-routing layer without claiming a full supervised gold-standard benchmark.

## How To Review

For each row in `theme_routing_eval_manual_review_template.csv`:

1. Read the review text.
2. Judge whether the predicted `broad_theme` is acceptable as the main actionable theme.
3. If it is acceptable, set `is_prediction_acceptable` to `yes`.
4. If it is not acceptable, set `is_prediction_acceptable` to `no` and enter your preferred `reviewed_broad_theme`.
5. Use `reviewer_notes` to explain ambiguous, mixed, or borderline cases.

Accepted values for `is_prediction_acceptable`:

- `yes`
- `no`

## Recommended Workflow

1. Open `theme_routing_eval_manual_review_template.csv` in Excel.
2. Fill only these three columns:
   - `is_prediction_acceptable`
   - `reviewed_broad_theme`
   - `reviewer_notes`
3. If `is_prediction_acceptable = yes`, you can leave `reviewed_broad_theme` blank.
4. If `is_prediction_acceptable = no`, you should enter the better broad theme in `reviewed_broad_theme`.
5. Save the CSV.
6. Run:

   `python pipelines/24_score_theme_routing_eval.py`

7. Read the generated files:
   - `theme_routing_eval_report.md`
   - `theme_routing_eval_metrics.json`
   - `theme_routing_eval_confusion_matrix.csv`
   - `theme_routing_eval_disagreements.csv`

## Current Sample Summary

- Total sampled rows: `{len(sample_df)}`
- Per-theme cap: `{args.per_theme}`
- Theme counts: `{theme_counts}`
- Language counts: `{lang_counts}`

## Scope Boundary

- This pack is a formal manual spot-check, not a full-scale supervised benchmark.
- It is intended to show whether the broad-theme layer is directionally reliable for supervisor review and thesis discussion.
- Mixed or multi-issue reviews can reasonably receive reviewer notes even when the predicted theme is still acceptable.
"""
    THEME_GUIDE_MD.write_text(guide, encoding="utf-8")

    summary = f"""# Theme-Routing Evaluation Pack Summary

- Sample file: `{THEME_SAMPLE_CSV.name}`
- Manual review template: `{THEME_TEMPLATE_CSV.name}`
- Review guide: `{THEME_GUIDE_MD.name}`
- Total sampled rows: `{len(sample_df)}`
- Theme coverage: `{sample_df['broad_theme'].astype(str).nunique()}`
- Language coverage: `{lang_counts}`

Use this pack to run a supervisor-facing spot-check or a final thesis appendix review.

After manual annotation, run `python pipelines/24_score_theme_routing_eval.py` to generate a compact report and score table.
"""
    THEME_SUMMARY_MD.write_text(summary, encoding="utf-8")

    print(f"Theme-routing eval sample: {THEME_SAMPLE_CSV}")
    print(f"Theme-routing manual template: {THEME_TEMPLATE_CSV}")
    print(f"Theme-routing guide: {THEME_GUIDE_MD}")
    print(f"Theme-routing summary: {THEME_SUMMARY_MD}")
    print(f"Sampled rows: {len(sample_df)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
