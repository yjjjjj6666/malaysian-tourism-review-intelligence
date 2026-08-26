from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    DEFAULT_EXPERIMENT_END_DATE,
    DEFAULT_EXPERIMENT_START_DATE,
    EXTERNAL_KAGGLE_GOOGLE_CLEAN_CSV,
    EXTERNAL_KAGGLE_RESTAURANTS_ORI_CSV,
    EXTERNAL_KAGGLE_TRIPADVISOR_CLEAN_CSV,
    KAGGLE_SOURCE_AUDIT_REPORT_MD,
    KAGGLE_SOURCE_AUDIT_SUMMARY_JSON,
    KAGGLE_GOOGLE_LANGUAGE_AUDIT_CSV,
    KAGGLE_SOURCE_OVERLAP_AUDIT_CSV,
    KAGGLE_SOURCE_SCHEMA_AUDIT_CSV,
    NOTEBOOK_RELATIVE_BASE_DATE,
    PROCESSED_KAGGLE_GOOGLE_TRAINING_POOL_CSV,
    PROCESSED_KAGGLE_GOOGLE_TRAINING_POOL_PARQUET,
    RAW_MASTER_ALL_CSV,
    ensure_phase1_dirs,
)
from pipelines.common import PipelineSpec, build_parser, print_spec
from pipelines.review_data import (
    assign_lang_group,
    detect_lang,
    normalize_text,
    parse_tripadvisor_date,
    rating_to_label,
    read_table,
    save_table,
    simplify_lang_group,
)


SPEC = PipelineSpec(
    name="14_audit_kaggle_sources",
    description="Audit the organized Kaggle Malaysia review files against the current warehouse and export a merge recommendation.",
    notebook_sections=(
        "Supplemental source governance",
        "Historical Kaggle backbone audit before any new merge",
    ),
    inputs=(
        EXTERNAL_KAGGLE_GOOGLE_CLEAN_CSV,
        EXTERNAL_KAGGLE_TRIPADVISOR_CLEAN_CSV,
        EXTERNAL_KAGGLE_RESTAURANTS_ORI_CSV,
        RAW_MASTER_ALL_CSV,
    ),
    outputs=(
        KAGGLE_SOURCE_SCHEMA_AUDIT_CSV,
        KAGGLE_SOURCE_OVERLAP_AUDIT_CSV,
        KAGGLE_SOURCE_AUDIT_SUMMARY_JSON,
        KAGGLE_SOURCE_AUDIT_REPORT_MD,
        PROCESSED_KAGGLE_GOOGLE_TRAINING_POOL_CSV,
    ),
)


def _normalize_key(text: object, item_name: object, location: object, rating: object) -> str:
    text_value = normalize_text(text).lower()
    item_value = normalize_text(item_name).lower()
    location_value = normalize_text(location).lower()
    try:
        rating_value = f"{float(rating):.1f}"
    except Exception:
        rating_value = ""
    return " | ".join((text_value, item_value, location_value, rating_value))


def _standardize_kaggle_google(df: pd.DataFrame) -> pd.DataFrame:
    output = df.rename(
        columns={
            "Review": "text",
            "Rating": "rating",
            "Restaurant": "item_name",
            "Location": "location",
            "Author": "author_name",
        }
    ).copy()
    output["text"] = output["text"].map(normalize_text)
    output["item_name"] = output["item_name"].map(normalize_text)
    output["location"] = output["location"].map(normalize_text)
    output["rating"] = pd.to_numeric(output["rating"], errors="coerce")
    output = output.dropna(subset=["text", "rating"]).copy()
    output = output[(output["rating"] >= 1) & (output["rating"] <= 5)].copy()
    output["label"] = output["rating"].map(rating_to_label)
    output["platform"] = "google_reviews_kaggle"
    output["source_file"] = EXTERNAL_KAGGLE_GOOGLE_CLEAN_CSV.name
    output["country"] = "Malaysia"
    output["source_review_id"] = [f"kaggle_google_{index+1}" for index in range(len(output))]
    detected = output["text"].map(lambda value: detect_lang(value, None))
    output["lang_raw"] = detected.map(lambda item: item[0])
    output["lang_prob"] = detected.map(lambda item: item[1])
    assigned = output.apply(lambda row: assign_lang_group(row["text"], row["lang_raw"]), axis=1)
    output["lang_group"] = assigned.map(lambda item: item[0])
    output["is_mixed"] = assigned.map(lambda item: item[1])
    output["lang_group_simple"] = output["lang_group"].map(simplify_lang_group)
    output["final_lang"] = output["lang_group_simple"]
    output["review_key"] = output.apply(
        lambda row: _normalize_key(row["text"], row["item_name"], row["location"], row["rating"]),
        axis=1,
    )
    output["eligible_for_dashboard"] = 0
    output["eligible_for_experiment"] = 1
    output["has_timestamp_metadata"] = 0
    return output.reset_index(drop=True)


def _standardize_kaggle_tripadvisor(df: pd.DataFrame) -> pd.DataFrame:
    output = df.rename(
        columns={
            "Review": "text",
            "Rating": "rating",
            "Restaurant": "item_name",
            "Location": "location",
            "Title": "review_title",
            "Dates": "date_raw",
            "Author": "author_name",
        }
    ).copy()
    output["text"] = output["text"].map(normalize_text)
    output["item_name"] = output["item_name"].map(normalize_text)
    output["location"] = output["location"].map(normalize_text)
    output["rating"] = pd.to_numeric(output["rating"], errors="coerce")
    output["date"] = output["date_raw"].map(lambda value: parse_tripadvisor_date(value, NOTEBOOK_RELATIVE_BASE_DATE))
    output = output.dropna(subset=["text", "rating", "date"]).copy()
    output = output[(output["rating"] >= 1) & (output["rating"] <= 5)].copy()
    output = output[
        (output["date"] >= pd.Timestamp(DEFAULT_EXPERIMENT_START_DATE))
        & (output["date"] < pd.Timestamp(DEFAULT_EXPERIMENT_END_DATE))
    ].copy()
    output["label"] = output["rating"].map(rating_to_label)
    output["platform"] = "tripadvisor"
    output["source_file"] = EXTERNAL_KAGGLE_TRIPADVISOR_CLEAN_CSV.name
    output["country"] = "Malaysia"
    output["source_review_id"] = [f"kaggle_tripadvisor_{index+1}" for index in range(len(output))]
    output["review_key"] = output.apply(
        lambda row: _normalize_key(row["text"], row["item_name"], row["location"], row["rating"]),
        axis=1,
    )
    return output.reset_index(drop=True)


def _schema_rows() -> list[dict[str, object]]:
    return [
        {
            "source_name": "Kaggle GoogleReview_data_cleaned",
            "review_file": str(EXTERNAL_KAGGLE_GOOGLE_CLEAN_CSV),
            "row_count": int(len(read_table(EXTERNAL_KAGGLE_GOOGLE_CLEAN_CSV))),
            "usable_text_column": "Review",
            "usable_rating_column": "Rating",
            "usable_item_column": "Restaurant",
            "usable_location_column": "Location",
            "usable_date_column": "",
            "direct_dashboard_merge_possible": False,
            "recommended_role": "supplemental_training_only",
            "reason": "No timestamp column is available, so it is not compatible with the dashboard time-intelligence layer.",
        },
        {
            "source_name": "Kaggle TripAdvisor_data_cleaned",
            "review_file": str(EXTERNAL_KAGGLE_TRIPADVISOR_CLEAN_CSV),
            "row_count": int(len(read_table(EXTERNAL_KAGGLE_TRIPADVISOR_CLEAN_CSV))),
            "usable_text_column": "Review",
            "usable_rating_column": "Rating",
            "usable_item_column": "Restaurant",
            "usable_location_column": "Location",
            "usable_date_column": "Dates (relative text)",
            "direct_dashboard_merge_possible": True,
            "recommended_role": "historical_backbone_reference_only",
            "reason": "This file can be standardized into the warehouse schema, but it is expected to heavily overlap with the existing Tripadvisor backbone already used by the project.",
        },
        {
            "source_name": "Kaggle restaurants_ori metadata",
            "review_file": str(EXTERNAL_KAGGLE_RESTAURANTS_ORI_CSV),
            "row_count": int(len(read_table(EXTERNAL_KAGGLE_RESTAURANTS_ORI_CSV))),
            "usable_text_column": "",
            "usable_rating_column": "",
            "usable_item_column": "Restaurant",
            "usable_location_column": "url-derived only",
            "usable_date_column": "",
            "direct_dashboard_merge_possible": False,
            "recommended_role": "place_metadata_reference_only",
            "reason": "This file is useful as place metadata, but it does not contain review-level observations.",
        },
    ]


def _overlap_row(
    source_name: str,
    candidate_count: int,
    overlap_count: int,
    current_reference_count: int,
    recommended_action: str,
    notes: str,
) -> dict[str, object]:
    new_unique = candidate_count - overlap_count
    overlap_share = round(overlap_count / candidate_count, 4) if candidate_count else 0.0
    return {
        "source_name": source_name,
        "candidate_rows": int(candidate_count),
        "overlap_rows": int(overlap_count),
        "new_unique_rows": int(new_unique),
        "overlap_share": overlap_share,
        "current_reference_rows": int(current_reference_count),
        "recommended_action": recommended_action,
        "notes": notes,
    }


def _build_markdown_report(summary: dict[str, object]) -> str:
    schema_rows = summary["schema_rows"]
    overlap_rows = summary["overlap_rows"]
    lines = [
        "# Kaggle Source Audit Report",
        "",
        "## Current Verdict",
        "",
        "- `TripAdvisor_data_cleaned.csv` should **not** be re-merged into the warehouse because it substantially overlaps with the existing Tripadvisor backbone already used by the project.",
        "- `GoogleReview_data_cleaned.csv` is useful as a **supplemental training pool**, but not as a direct dashboard merge source because it does not provide timestamp metadata.",
        "- `restaurants_ori.csv` should be treated as place metadata only.",
        "",
        "## Schema Assessment",
        "",
    ]
    for row in schema_rows:
        lines.extend(
            [
                f"### {row['source_name']}",
                "",
                f"- rows: `{row['row_count']}`",
                f"- direct dashboard merge possible: `{row['direct_dashboard_merge_possible']}`",
                f"- recommended role: `{row['recommended_role']}`",
                f"- reason: {row['reason']}",
                "",
            ]
        )
    lines.extend(
        [
            "## Overlap Assessment",
            "",
        ]
    )
    for row in overlap_rows:
        lines.extend(
            [
                f"### {row['source_name']}",
                "",
                f"- candidate rows: `{row['candidate_rows']}`",
                f"- overlap rows: `{row['overlap_rows']}`",
                f"- new unique rows: `{row['new_unique_rows']}`",
                f"- overlap share: `{row['overlap_share']}`",
                f"- recommended action: `{row['recommended_action']}`",
                f"- notes: {row['notes']}",
                "",
            ]
        )
    lines.extend(
        [
            "## Output Produced",
            "",
            f"- schema audit: `{KAGGLE_SOURCE_SCHEMA_AUDIT_CSV}`",
            f"- overlap audit: `{KAGGLE_SOURCE_OVERLAP_AUDIT_CSV}`",
            f"- supplemental Google training pool: `{PROCESSED_KAGGLE_GOOGLE_TRAINING_POOL_CSV}`",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ensure_phase1_dirs()
    parser = build_parser(SPEC)
    args = parser.parse_args(argv)
    print_spec(SPEC)
    if args.describe:
        return 0

    kaggle_google = read_table(EXTERNAL_KAGGLE_GOOGLE_CLEAN_CSV)
    kaggle_tripadvisor = read_table(EXTERNAL_KAGGLE_TRIPADVISOR_CLEAN_CSV)
    master_df = read_table(RAW_MASTER_ALL_CSV)

    google_pool = _standardize_kaggle_google(kaggle_google)
    tripadvisor_standardized = _standardize_kaggle_tripadvisor(kaggle_tripadvisor)

    master_df["review_key"] = master_df.apply(
        lambda row: _normalize_key(row.get("text"), row.get("item_name"), row.get("location"), row.get("rating")),
        axis=1,
    )
    master_keys_all = set(master_df["review_key"])
    master_tripadvisor_keys = set(master_df.loc[master_df["platform"] == "tripadvisor", "review_key"])

    google_overlap = int(google_pool["review_key"].isin(master_keys_all).sum())
    tripadvisor_overlap = int(tripadvisor_standardized["review_key"].isin(master_tripadvisor_keys).sum())

    schema_rows = _schema_rows()
    overlap_rows = [
        _overlap_row(
            source_name="Kaggle GoogleReview_data_cleaned",
            candidate_count=len(google_pool),
            overlap_count=google_overlap,
            current_reference_count=len(master_df),
            recommended_action="keep_as_supplemental_training_only",
            notes="Even if some rows are unique, the file has no timestamp metadata and should not be merged into the live dashboard warehouse.",
        ),
        _overlap_row(
            source_name="Kaggle TripAdvisor_data_cleaned (5y-standardized)",
            candidate_count=len(tripadvisor_standardized),
            overlap_count=tripadvisor_overlap,
            current_reference_count=int((master_df["platform"] == "tripadvisor").sum()),
            recommended_action="do_not_remerge",
            notes="This file is the historical Tripadvisor backbone source already reflected in the project; any new merge would mostly duplicate the current warehouse.",
        ),
    ]

    schema_df = pd.DataFrame(schema_rows)
    overlap_df = pd.DataFrame(overlap_rows)
    schema_df.to_csv(KAGGLE_SOURCE_SCHEMA_AUDIT_CSV, index=False)
    overlap_df.to_csv(KAGGLE_SOURCE_OVERLAP_AUDIT_CSV, index=False)
    save_table(google_pool, PROCESSED_KAGGLE_GOOGLE_TRAINING_POOL_CSV, PROCESSED_KAGGLE_GOOGLE_TRAINING_POOL_PARQUET)
    google_pool["final_lang"].value_counts(dropna=False).rename_axis("final_lang").reset_index(name="row_count").to_csv(
        KAGGLE_GOOGLE_LANGUAGE_AUDIT_CSV,
        index=False,
    )

    summary = {
        "kaggle_google_rows": int(len(kaggle_google)),
        "kaggle_tripadvisor_rows": int(len(kaggle_tripadvisor)),
        "kaggle_google_training_pool_rows": int(len(google_pool)),
        "kaggle_tripadvisor_standardized_rows": int(len(tripadvisor_standardized)),
        "google_overlap_rows_against_master": google_overlap,
        "tripadvisor_overlap_rows_against_current_tripadvisor": tripadvisor_overlap,
        "schema_rows": schema_rows,
        "overlap_rows": overlap_rows,
        "final_recommendation": {
            "tripadvisor": "Already represented in the current warehouse backbone; do not merge again.",
            "google_review": "Use only as a supplemental training source until a timestamp-aware workflow is designed.",
            "restaurants_ori": "Keep only as place metadata reference.",
        },
    }
    KAGGLE_SOURCE_AUDIT_SUMMARY_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    KAGGLE_SOURCE_AUDIT_REPORT_MD.write_text(_build_markdown_report(summary), encoding="utf-8")

    print(f"Kaggle Google rows: {len(kaggle_google)}")
    print(f"Kaggle TripAdvisor rows: {len(kaggle_tripadvisor)}")
    print(f"Kaggle Google training pool rows: {len(google_pool)}")
    print(f"Kaggle TripAdvisor standardized rows: {len(tripadvisor_standardized)}")
    print(f"Google overlap against master: {google_overlap}")
    print(f"TripAdvisor overlap against current tripadvisor: {tripadvisor_overlap}")
    print(f"Kaggle Google language audit: {KAGGLE_GOOGLE_LANGUAGE_AUDIT_CSV}")
    print(f"Schema audit: {KAGGLE_SOURCE_SCHEMA_AUDIT_CSV}")
    print(f"Overlap audit: {KAGGLE_SOURCE_OVERLAP_AUDIT_CSV}")
    print(f"Report: {KAGGLE_SOURCE_AUDIT_REPORT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
