from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from complaint_state import analyze_reviews, complaint_input_signature, stable_review_uid
from config import (
    PROCESSED_COMPLAINT_STATE_CSV,
    PROCESSED_COMPLAINT_STATE_PARQUET,
    PROCESSED_DASHBOARD_DATASET_CSV,
    PROCESSED_DASHBOARD_DATASET_PARQUET,
    RESULTS_DIR,
    UPGRADE_REVIEWS_ENRICHED_CSV,
    UPGRADE_REVIEWS_ENRICHED_PARQUET,
    ensure_phase1_dirs,
)
from pipelines.common import PipelineSpec, build_parser, print_spec
from pipelines.review_data import read_table, save_table


def _merge_theme_columns(reviews_df, theme_df):
    output = reviews_df.copy()
    if theme_df is None or theme_df.empty or "review_id" not in output.columns or "review_id" not in theme_df.columns:
        return output
    theme_columns = [column for column in theme_df.columns if column in {"review_id", "broad_theme", "topic", "topic_confidence"}]
    if not theme_columns:
        return output
    output = output.merge(theme_df[theme_columns].drop_duplicates(subset=["review_id"]), on="review_id", how="left")
    for base_name in ["broad_theme", "topic", "topic_confidence"]:
        left_name = f"{base_name}_x"
        right_name = f"{base_name}_y"
        if left_name in output.columns or right_name in output.columns:
            left_series = output[left_name] if left_name in output.columns else pd.Series([None] * len(output))
            right_series = output[right_name] if right_name in output.columns else pd.Series([None] * len(output))
            output[base_name] = left_series.combine_first(right_series)
            output.drop(columns=[name for name in [left_name, right_name] if name in output.columns], inplace=True)
    return output


def _prepare_review_keys(reviews_df):
    output = reviews_df.copy()
    if "review_uid" not in output.columns:
        output["review_uid"] = output.apply(stable_review_uid, axis=1)
    output["input_signature"] = output.apply(complaint_input_signature, axis=1)
    return output


def _combine_incremental_predictions(
    reviews_df,
    theme_df,
    existing_predictions,
):
    prepared_reviews = _prepare_review_keys(_merge_theme_columns(reviews_df, theme_df))
    if existing_predictions is None or existing_predictions.empty:
        fresh = analyze_reviews(prepared_reviews, theme_df=theme_df)
        return prepared_reviews, fresh, len(fresh), 0

    if "input_signature" not in existing_predictions.columns:
        existing_predictions = existing_predictions.copy()
        existing_predictions["input_signature"] = None

    existing_keep = existing_predictions.drop_duplicates(subset=["review_uid"]).copy()
    signature_lookup = dict(zip(existing_keep["review_uid"].astype(str), existing_keep["input_signature"].astype(str)))
    prepared_reviews["_cached_signature"] = prepared_reviews["review_uid"].astype(str).map(signature_lookup)
    unchanged_mask = prepared_reviews["_cached_signature"].astype(str) == prepared_reviews["input_signature"].astype(str)

    unchanged_reviews = prepared_reviews.loc[unchanged_mask, ["review_uid"]].copy()
    reused = unchanged_reviews.merge(existing_keep, on="review_uid", how="left") if not unchanged_reviews.empty else existing_keep.iloc[0:0].copy()
    pending_reviews = prepared_reviews.loc[~unchanged_mask].drop(columns=["_cached_signature"]).copy()
    fresh = analyze_reviews(pending_reviews, theme_df=theme_df) if not pending_reviews.empty else existing_keep.iloc[0:0].copy()

    complaint_df = pd.concat([reused, fresh], ignore_index=True)
    complaint_df = complaint_df.drop_duplicates(subset=["review_uid"], keep="last")
    complaint_df = prepared_reviews[["review_uid"]].merge(complaint_df, on="review_uid", how="left")
    return prepared_reviews.drop(columns=["_cached_signature"], errors="ignore"), complaint_df, len(fresh), len(reused)


def _coalesce_duplicate_columns(df):
    output = df.copy()
    for base_name in ["broad_theme", "input_signature", "topic", "topic_confidence"]:
        left_name = f"{base_name}_x"
        right_name = f"{base_name}_y"
        if left_name in output.columns or right_name in output.columns:
            left_series = output[left_name] if left_name in output.columns else pd.Series([None] * len(output))
            right_series = output[right_name] if right_name in output.columns else pd.Series([None] * len(output))
            output[base_name] = left_series.combine_first(right_series)
            output.drop(columns=[name for name in [left_name, right_name] if name in output.columns], inplace=True)
    return output


SPEC = PipelineSpec(
    name="07_complaint_state",
    description="Add the complaint-state layer on top of sentiment and broad-theme outputs.",
    notebook_sections=(
        "Playbook Phase 5: complaint-state reasoning on top of the thesis sentiment core",
    ),
    inputs=(
        PROCESSED_DASHBOARD_DATASET_CSV,
        RESULTS_DIR / "negative_reviews_with_broad_themes_fixed.csv",
    ),
    outputs=(
        PROCESSED_COMPLAINT_STATE_CSV,
        UPGRADE_REVIEWS_ENRICHED_CSV,
    ),
)


def main(argv: list[str] | None = None) -> int:
    ensure_phase1_dirs()
    parser = build_parser(SPEC)
    parser.add_argument(
        "--reviews-path",
        type=Path,
        default=PROCESSED_DASHBOARD_DATASET_PARQUET if PROCESSED_DASHBOARD_DATASET_PARQUET.exists() else PROCESSED_DASHBOARD_DATASET_CSV,
        help="Path to dashboard dataset csv/parquet.",
    )
    parser.add_argument(
        "--theme-path",
        type=Path,
        default=RESULTS_DIR / "negative_reviews_with_broad_themes_fixed.csv",
        help="Path to negative review theme predictions csv/parquet.",
    )
    args = parser.parse_args(argv)

    print_spec(SPEC)

    reviews_df = read_table(args.reviews_path)
    theme_df = read_table(args.theme_path) if args.theme_path.exists() else None
    existing_predictions = read_table(PROCESSED_COMPLAINT_STATE_PARQUET if PROCESSED_COMPLAINT_STATE_PARQUET.exists() else PROCESSED_COMPLAINT_STATE_CSV) if (PROCESSED_COMPLAINT_STATE_PARQUET.exists() or PROCESSED_COMPLAINT_STATE_CSV.exists()) else None
    reviews_df, complaint_df, fresh_count, reused_count = _combine_incremental_predictions(
        reviews_df,
        theme_df,
        existing_predictions,
    )
    enriched_reviews = reviews_df.merge(
        complaint_df[
            [
                "review_uid",
                "complaint_state",
                "complaint_score",
                "unresolved_score",
                "escalation_score",
                "state_reason",
                "owner_reply_present",
                "primary_emotion",
                "secondary_emotion",
                "emotion_confidence",
                "emotion_evidence_terms",
            ]
        ],
        on="review_uid",
        how="left",
    )
    enriched_reviews = _coalesce_duplicate_columns(enriched_reviews)

    save_table(complaint_df, PROCESSED_COMPLAINT_STATE_CSV, PROCESSED_COMPLAINT_STATE_PARQUET)
    save_table(enriched_reviews, UPGRADE_REVIEWS_ENRICHED_CSV, UPGRADE_REVIEWS_ENRICHED_PARQUET)

    print(f"Complaint-state rows: {len(complaint_df)}")
    print(f"Freshly recomputed rows: {fresh_count}")
    print(f"Reused cached rows: {reused_count}")
    print(complaint_df["complaint_state"].value_counts(dropna=False).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
