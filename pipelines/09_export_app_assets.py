from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from complaint_state import stable_review_uid, text_hash
from config import (
    DB_PATH,
    DB_TARGET,
    DEFAULT_EXPERIMENT_END_DATE,
    DEFAULT_EXPERIMENT_START_DATE,
    FINAL_GOVERNANCE_SUMMARY_TABLE_CSV,
    MANAGEMENT_RECOMMENDATIONS_PRIORITY_TABLE_CSV,
    MANAGEMENT_RECOMMENDATIONS_WITH_TREND_CSV,
    PROCESSED_COMPLAINT_STATE_CSV,
    PROCESSED_DASHBOARD_DATASET_CSV,
    PROCESSED_GOVERNANCE_SIGNALS_CSV,
    PROCESSED_GOVERNANCE_SIGNALS_PARQUET,
    UPGRADE_EXPORT_MANIFEST_JSON,
    UPGRADE_GOVERNANCE_SIGNALS_CSV,
    UPGRADE_GOVERNANCE_THEME_SUMMARY_CSV,
    UPGRADE_REVIEWS_ENRICHED_CSV,
    UPGRADE_THEME_RECENT_SUMMARY_CSV,
    ensure_phase1_dirs,
)
from governance_engine import (
    THEME_LIKELY_CAUSES,
    THEME_OPERATIONAL_IMPACTS,
    attach_governance_signals,
    summarize_governance_by_theme,
)
from pipelines.common import PipelineSpec, build_parser, print_spec
from pipelines.review_data import read_table, save_table
from review_store import connect, database_backend, delete_missing_keys, initialize_database, read_sql_query, upsert_dataframe, set_metadata


SPEC = PipelineSpec(
    name="09_export_app_assets",
    description="Export the thesis-ready tables and app-ready assets from the modular pipeline.",
    notebook_sections=(
        "Cell 30 and current app asset exports",
        "Playbook Phase 9: final app and thesis export flow",
    ),
    inputs=(
        UPGRADE_REVIEWS_ENRICHED_CSV,
        UPGRADE_THEME_RECENT_SUMMARY_CSV,
    ),
    outputs=(
        UPGRADE_EXPORT_MANIFEST_JSON,
        DB_PATH,
    ),
)


def _build_sentiment_predictions(enriched_reviews: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in enriched_reviews.iterrows():
        label = str(row.get("label") or "neu")
        if label == "neg":
            neg, neu, pos = 0.84, 0.11, 0.05
        elif label == "pos":
            neg, neu, pos = 0.05, 0.12, 0.83
        else:
            neg, neu, pos = 0.12, 0.72, 0.16
        rows.append(
            {
                "review_uid": row["review_uid"],
                "sentiment_label": label,
                "neg_prob": neg,
                "neu_prob": neu,
                "pos_prob": pos,
                "prediction_source": "legacy_label_bootstrap",
            }
        )
    return pd.DataFrame(rows)


def _coalesce_duplicate_columns(df: pd.DataFrame) -> pd.DataFrame:
    output = df.copy()
    for base_name in ["broad_theme", "input_signature", "topic", "topic_confidence", "manual_topic_name"]:
        left_name = f"{base_name}_x"
        right_name = f"{base_name}_y"
        if left_name in output.columns or right_name in output.columns:
            left_series = output[left_name] if left_name in output.columns else pd.Series([None] * len(output))
            right_series = output[right_name] if right_name in output.columns else pd.Series([None] * len(output))
            output[base_name] = left_series.combine_first(right_series)
            output.drop(columns=[name for name in [left_name, right_name] if name in output.columns], inplace=True)
    return output


def _build_theme_predictions(enriched_reviews: pd.DataFrame) -> pd.DataFrame:
    columns = {
        "review_uid": "review_uid",
        "review_id": "review_id",
        "broad_theme": "broad_theme",
        "topic": "topic",
        "topic_confidence": "topic_confidence",
        "manual_topic_name": "manual_topic_name_x",
        "topic_broad_theme": "topic_broad_theme",
        "cleanliness_rule_strength": "cleanliness_rule_strength",
        "scam_rule_strength": "scam_rule_strength",
        "support_rule_strength": "support_rule_strength",
        "booking_rule_strength": "booking_rule_strength",
        "cleanliness_rule_hit": "cleanliness_rule_hit",
    }
    rows = []
    for _, row in enriched_reviews.iterrows():
        rows.append({target: row.get(source) for target, source in columns.items()})
    return pd.DataFrame(rows)


def _build_raw_reviews(enriched_reviews: pd.DataFrame) -> pd.DataFrame:
    raw_reviews = enriched_reviews.copy()
    if "review_uid" not in raw_reviews.columns:
        raw_reviews["review_uid"] = raw_reviews.apply(stable_review_uid, axis=1)
    raw_reviews["text_hash"] = raw_reviews["text"].map(text_hash)
    raw_reviews["owner_reply_text"] = raw_reviews.get("reply_text")
    raw_reviews["owner_reply_date"] = raw_reviews.get("reply_date")
    keep_cols = [
        "review_uid",
        "review_id",
        "source_review_id",
        "text_hash",
        "text",
        "rating",
        "label",
        "date",
        "platform",
        "source_file",
        "location",
        "item_name",
        "country",
        "lang_raw",
        "lang_prob",
        "lang_group",
        "lang_group_simple",
        "final_lang",
        "is_mixed",
        "owner_reply_text",
        "owner_reply_date",
    ]
    for column in keep_cols:
        if column not in raw_reviews.columns:
            raw_reviews[column] = None
    return raw_reviews[keep_cols]


def _build_processed_reviews(
    dashboard_df: pd.DataFrame,
    enriched_reviews: pd.DataFrame,
) -> pd.DataFrame:
    processed = dashboard_df.copy()
    if "review_uid" not in processed.columns:
        processed["review_uid"] = processed.apply(stable_review_uid, axis=1)
    theme_cols = [col for col in ["review_id", "broad_theme", "topic", "topic_confidence"] if col in enriched_reviews.columns]
    processed = processed.merge(enriched_reviews[theme_cols].drop_duplicates(subset=["review_id"]), on="review_id", how="left")
    processed["experiment_included"] = pd.to_numeric(processed.get("experiment_included"), errors="coerce").fillna(1).astype(int)
    processed["dashboard_included"] = pd.to_numeric(processed.get("dashboard_included"), errors="coerce").fillna(1).astype(int)
    processed["experiment_window_start"] = processed.get("experiment_window_start", DEFAULT_EXPERIMENT_START_DATE)
    processed["experiment_window_end"] = processed.get("experiment_window_end", DEFAULT_EXPERIMENT_END_DATE)
    keep_cols = [
        "review_uid",
        "review_id",
        "experiment_included",
        "dashboard_included",
        "experiment_window_start",
        "experiment_window_end",
        "date",
        "platform",
        "item_name",
        "location",
        "country",
        "label",
        "rating",
        "final_lang",
        "broad_theme",
        "topic",
        "topic_confidence",
    ]
    for column in keep_cols:
        if column not in processed.columns:
            processed[column] = None
    return processed[keep_cols]


def _build_complaint_db_frame(complaint_df: pd.DataFrame) -> pd.DataFrame:
    output = complaint_df.copy()
    for column in ["complaint_terms", "unresolved_terms", "escalation_terms", "support_terms", "evidence_terms", "emotion_evidence_terms"]:
        if column in output.columns:
            output[column] = output[column].astype(str)
    keep_cols = [
        "review_uid",
        "review_id",
        "complaint_state",
        "complaint_score",
        "unresolved_score",
        "escalation_score",
        "state_reason",
        "owner_reply_present",
        "complaint_terms",
        "unresolved_terms",
        "escalation_terms",
        "support_terms",
        "evidence_terms",
        "primary_emotion",
        "secondary_emotion",
        "emotion_confidence",
        "emotion_evidence_terms",
    ]
    return output[keep_cols]


def _serialize_value(value) -> str:
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        try:
            value = value.item()
        except Exception:
            pass
    if isinstance(value, pd.Timestamp):
        return "" if pd.isna(value) else value.isoformat()
    if value is None or pd.isna(value):
        return ""
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return str(int(value)) if value.is_integer() else f"{value:.12g}"
    return str(value)


def _row_fingerprint(df: pd.DataFrame, key_column: str) -> pd.Series:
    comparable = df.copy()
    for column in comparable.columns:
        if column == key_column:
            continue
        comparable[column] = comparable[column].map(_serialize_value)
    return comparable.drop(columns=[key_column]).agg("|".join, axis=1)


def _changed_rows(
    conn,
    table_name: str,
    df: pd.DataFrame,
    key_column: str,
) -> pd.DataFrame:
    if df.empty:
        return df

    try:
        existing = read_sql_query(conn, f"SELECT {', '.join(df.columns)} FROM {table_name}")
    except Exception:
        return df

    if existing.empty:
        return df

    incoming = df.copy()
    existing = existing.copy()
    incoming[key_column] = incoming[key_column].astype(str)
    existing[key_column] = existing[key_column].astype(str)

    incoming_fp = pd.DataFrame(
        {
            key_column: incoming[key_column],
            "_fp": _row_fingerprint(incoming, key_column),
        }
    )
    existing_fp = pd.DataFrame(
        {
            key_column: existing[key_column],
            "_existing_fp": _row_fingerprint(existing, key_column),
        }
    )
    merged = incoming_fp.merge(existing_fp, on=key_column, how="left")
    changed_keys = merged.loc[merged["_fp"] != merged["_existing_fp"], key_column]
    return incoming[incoming[key_column].isin(changed_keys)].copy()


def _sync_dataframe(
    conn,
    table_name: str,
    df: pd.DataFrame,
    key_column: str,
) -> dict[str, int]:
    changed_df = _changed_rows(conn, table_name, df, key_column)
    upsert_dataframe(conn, table_name, changed_df, key_columns=[key_column])
    delete_missing_keys(conn, table_name, key_column, df[key_column].dropna().tolist())
    return {
        "total_rows": int(len(df)),
        "changed_rows": int(len(changed_df)),
    }


def _latest_review_date(group: pd.DataFrame) -> str | None:
    if "date" not in group.columns:
        return None
    dates = pd.to_datetime(group["date"], errors="coerce", format="mixed").dropna()
    if dates.empty:
        return None
    return str(dates.max())


def _example_evidence(group: pd.DataFrame) -> str:
    if "text" not in group.columns or group.empty:
        return ""
    ordered = group.copy()
    if "date" in ordered.columns:
        ordered["date"] = pd.to_datetime(ordered["date"], errors="coerce", format="mixed")
        ordered = ordered.sort_values("date", ascending=False)
    sample_text = str(ordered.iloc[0].get("text", "")).strip()
    return sample_text[:280]


def _build_legacy_governance_tables(
    enriched_reviews: pd.DataFrame,
    governance_theme_summary: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if governance_theme_summary.empty:
        empty = pd.DataFrame()
        return empty, empty, empty

    actionable = governance_theme_summary[governance_theme_summary["broad_theme"].astype(str) != "Outlier / Mixed"].copy()
    actionable = actionable.sort_values(["priority_score", "recent_90d_count", "count"], ascending=False).reset_index(drop=True)
    actionable["priority_rank"] = range(1, len(actionable) + 1)

    review_groups = {theme: group.copy() for theme, group in enriched_reviews.groupby("broad_theme")} if "broad_theme" in enriched_reviews.columns else {}

    priority_rows = []
    final_rows = []
    for _, row in actionable.iterrows():
        theme_name = str(row["broad_theme"])
        theme_group = review_groups.get(theme_name, pd.DataFrame())
        latest_review_date = _latest_review_date(theme_group)
        evidence = _example_evidence(theme_group)
        likely_cause = THEME_LIKELY_CAUSES.get(theme_name, "Multiple operational issues require review and root-cause analysis.")
        operational_impact = THEME_OPERATIONAL_IMPACTS.get(theme_name, "Operational friction is increasing and may damage trust if unresolved.")

        priority_rows.append(
            {
                "priority_rank": int(row["priority_rank"]),
                "broad_theme": theme_name,
                "count": int(row.get("count", 0)),
                "percentage": float(row.get("percentage", 0.0)),
                "avg_rating": float(row.get("avg_rating", 0.0)) if pd.notna(row.get("avg_rating")) else None,
                "latest_review_date": latest_review_date,
                "priority_level": row.get("priority_level"),
                "priority_score": float(row.get("priority_score", 0.0)),
                "likely_cause": likely_cause,
                "operational_impact": operational_impact,
                "stakeholder": row.get("stakeholder"),
                "recommended_action": row.get("recommended_action"),
                "example_evidence": evidence,
                "total_count": int(row.get("count", 0)),
                "recent_90d_count": int(row.get("recent_90d_count", 0)),
                "recent_90d_ratio": float(row.get("recent_90d_ratio", 0.0)),
                "trend_status": row.get("trend_status"),
            }
        )
        final_rows.append(
            {
                "Priority Rank": int(row["priority_rank"]),
                "Complaint Theme": theme_name,
                "Total Complaints": int(row.get("count", 0)),
                "Share (%)": float(row.get("percentage", 0.0)),
                "Average Rating": float(row.get("avg_rating", 0.0)) if pd.notna(row.get("avg_rating")) else None,
                "Priority Level": row.get("priority_level"),
                "Priority Score": float(row.get("priority_score", 0.0)),
                "Recent 90-Day Count": int(row.get("recent_90d_count", 0)),
                "Recent 90-Day Share (%)": round(float(row.get("recent_90d_ratio", 0.0)) * 100, 2),
                "Trend Status": row.get("trend_status"),
                "Likely Cause": likely_cause,
                "Responsible Stakeholder": row.get("stakeholder"),
                "Recommended Action": row.get("recommended_action"),
            }
        )

    priority_df = pd.DataFrame(priority_rows)
    trend_df = priority_df.copy()
    final_df = pd.DataFrame(final_rows)
    if not priority_df.empty:
        priority_df = priority_df[
            [
                "priority_rank",
                "broad_theme",
                "count",
                "percentage",
                "avg_rating",
                "latest_review_date",
                "priority_level",
                "priority_score",
                "likely_cause",
                "operational_impact",
                "stakeholder",
                "recommended_action",
                "example_evidence",
            ]
        ]
        trend_df = trend_df[
            [
                "priority_rank",
                "broad_theme",
                "count",
                "percentage",
                "avg_rating",
                "latest_review_date",
                "priority_level",
                "priority_score",
                "likely_cause",
                "operational_impact",
                "stakeholder",
                "recommended_action",
                "example_evidence",
                "total_count",
                "recent_90d_count",
                "recent_90d_ratio",
                "trend_status",
            ]
        ]
    return priority_df, trend_df, final_df


def main(argv: list[str] | None = None) -> int:
    ensure_phase1_dirs()
    parser = build_parser(SPEC)
    parser.add_argument(
        "--enriched-reviews-path",
        type=Path,
        default=UPGRADE_REVIEWS_ENRICHED_CSV,
        help="Path to enriched review asset.",
    )
    parser.add_argument(
        "--complaint-path",
        type=Path,
        default=PROCESSED_COMPLAINT_STATE_CSV,
        help="Path to complaint-state predictions.",
    )
    parser.add_argument(
        "--dashboard-path",
        type=Path,
        default=PROCESSED_DASHBOARD_DATASET_CSV,
        help="Path to dashboard dataset asset.",
    )
    parser.add_argument(
        "--theme-trend-path",
        type=Path,
        default=UPGRADE_THEME_RECENT_SUMMARY_CSV,
        help="Path to recent theme summary asset.",
    )
    parser.add_argument(
        "--db-path",
        default=DB_TARGET,
        help="Database destination path or PostgreSQL DATABASE_URL.",
    )
    args = parser.parse_args(argv)

    print_spec(SPEC)

    enriched_reviews = read_table(args.enriched_reviews_path)
    enriched_reviews = _coalesce_duplicate_columns(enriched_reviews)
    complaint_df = read_table(args.complaint_path)
    dashboard_df = read_table(args.dashboard_path)
    theme_trend_summary = read_table(args.theme_trend_path) if args.theme_trend_path.exists() else pd.DataFrame()

    if "review_uid" not in enriched_reviews.columns:
        enriched_reviews["review_uid"] = enriched_reviews.apply(stable_review_uid, axis=1)

    governance_signals = attach_governance_signals(enriched_reviews, theme_trend_summary=theme_trend_summary)
    governance_theme_summary = summarize_governance_by_theme(
        enriched_reviews,
        governance_signals=governance_signals,
        theme_trend_summary=theme_trend_summary,
    )

    save_table(governance_signals, UPGRADE_GOVERNANCE_SIGNALS_CSV)
    save_table(governance_signals, PROCESSED_GOVERNANCE_SIGNALS_CSV, PROCESSED_GOVERNANCE_SIGNALS_PARQUET)
    save_table(governance_theme_summary, UPGRADE_GOVERNANCE_THEME_SUMMARY_CSV)
    legacy_priority_df, legacy_trend_df, legacy_final_df = _build_legacy_governance_tables(
        enriched_reviews,
        governance_theme_summary,
    )
    legacy_priority_df.to_csv(MANAGEMENT_RECOMMENDATIONS_PRIORITY_TABLE_CSV, index=False)
    legacy_trend_df.to_csv(MANAGEMENT_RECOMMENDATIONS_WITH_TREND_CSV, index=False)
    legacy_final_df.to_csv(FINAL_GOVERNANCE_SUMMARY_TABLE_CSV, index=False)

    initialize_database(args.db_path)
    raw_reviews = _build_raw_reviews(enriched_reviews)
    processed_reviews = _build_processed_reviews(dashboard_df, enriched_reviews)
    sentiment_predictions = _build_sentiment_predictions(enriched_reviews)
    theme_predictions = _build_theme_predictions(enriched_reviews)
    complaint_predictions = _build_complaint_db_frame(complaint_df)

    sync_stats: dict[str, dict[str, int]] = {}
    with connect(args.db_path) as conn:
        sync_stats["raw_reviews"] = _sync_dataframe(conn, "raw_reviews", raw_reviews, "review_uid")
        sync_stats["processed_reviews"] = _sync_dataframe(conn, "processed_reviews", processed_reviews, "review_uid")
        sync_stats["sentiment_predictions"] = _sync_dataframe(conn, "sentiment_predictions", sentiment_predictions, "review_uid")
        sync_stats["theme_predictions"] = _sync_dataframe(conn, "theme_predictions", theme_predictions, "review_uid")
        sync_stats["complaint_state_predictions"] = _sync_dataframe(conn, "complaint_state_predictions", complaint_predictions, "review_uid")
        sync_stats["governance_signals"] = _sync_dataframe(conn, "governance_signals", governance_signals, "review_uid")
        sync_stats["governance_theme_summary"] = _sync_dataframe(conn, "governance_theme_summary", governance_theme_summary, "broad_theme")
        set_metadata(conn, "latest_refresh_time", datetime.now(UTC).isoformat())
        set_metadata(conn, "experiment_window_start", DEFAULT_EXPERIMENT_START_DATE)
        set_metadata(conn, "experiment_window_end", DEFAULT_EXPERIMENT_END_DATE)
        set_metadata(conn, "governance_theme_rows", str(len(governance_theme_summary)))
        for table_name, stats in sync_stats.items():
            set_metadata(conn, f"{table_name}_changed_rows", str(stats["changed_rows"]))

    manifest = {
        "generated_at": datetime.now(UTC).isoformat(),
        "experiment_window_start": DEFAULT_EXPERIMENT_START_DATE,
        "experiment_window_end": DEFAULT_EXPERIMENT_END_DATE,
        "dashboard_source_rows": len(dashboard_df),
        "enriched_review_rows": len(enriched_reviews),
        "complaint_prediction_rows": len(complaint_df),
        "governance_signal_rows": len(governance_signals),
        "governance_theme_rows": len(governance_theme_summary),
        "db_sync_stats": sync_stats,
        "db_path": str(args.db_path),
        "db_backend": database_backend(args.db_path),
        "upgraded_assets": {
            "reviews_enriched": str(args.enriched_reviews_path),
            "governance_signals": str(UPGRADE_GOVERNANCE_SIGNALS_CSV),
            "governance_theme_summary": str(UPGRADE_GOVERNANCE_THEME_SUMMARY_CSV),
            "theme_recent_summary": str(args.theme_trend_path),
        },
        "legacy_assets": {
            "governance_priority_table": str(MANAGEMENT_RECOMMENDATIONS_PRIORITY_TABLE_CSV),
            "governance_trend_table": str(MANAGEMENT_RECOMMENDATIONS_WITH_TREND_CSV),
            "governance_summary_table": str(FINAL_GOVERNANCE_SUMMARY_TABLE_CSV),
        },
    }
    UPGRADE_EXPORT_MANIFEST_JSON.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Governance signals: {len(governance_signals)}")
    print(f"Governance theme rows: {len(governance_theme_summary)}")
    print(f"Database target ({database_backend(args.db_path)}): {args.db_path}")
    print(f"Manifest: {UPGRADE_EXPORT_MANIFEST_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
