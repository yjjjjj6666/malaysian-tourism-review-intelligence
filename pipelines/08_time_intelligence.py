from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    THEME_MONTHLY_TREND_COUNTS_CSV,
    THEME_RECENT_90D_SUMMARY_CSV,
    UPGRADE_ESCALATION_WATCH_CSV,
    UPGRADE_PLACE_SUMMARY_CSV,
    UPGRADE_PLATFORM_RISK_CSV,
    UPGRADE_REVIEWS_ENRICHED_CSV,
    UPGRADE_REVIEWS_ENRICHED_PARQUET,
    UPGRADE_THEME_MONTHLY_COUNTS_CSV,
    UPGRADE_THEME_RECENT_SUMMARY_CSV,
    ensure_phase1_dirs,
)
from pipelines.common import PipelineSpec, build_parser, print_spec
from pipelines.review_data import read_table
from time_intelligence import (
    compute_monthly_theme_counts,
    compute_place_intelligence_summary,
    compute_platform_risk_watch,
    compute_recent_escalation_watch,
    compute_recent_theme_summary,
)


def _legacy_recent_summary(recent: pd.DataFrame) -> pd.DataFrame:
    if recent.empty:
        return recent
    output = recent[recent["broad_theme"].astype(str) != "Outlier / Mixed"].copy()
    keep_cols = ["broad_theme", "total_count", "recent_90d_count", "recent_90d_ratio", "trend_status"]
    return output[keep_cols].reset_index(drop=True)


def _legacy_monthly_counts(monthly: pd.DataFrame) -> pd.DataFrame:
    if monthly.empty:
        return monthly
    output = monthly.copy()
    if "Outlier / Mixed" in output.columns:
        output = output.drop(columns=["Outlier / Mixed"])
    return output


SPEC = PipelineSpec(
    name="08_time_intelligence",
    description="Build the time-aware trend summaries and dashboard-ready time slices.",
    notebook_sections=(
        "Current exports: recent 90-day summary and monthly trend counts",
        "Playbook Phase 6: time filters, rising themes, unresolved complaint trends",
    ),
    inputs=(
        UPGRADE_REVIEWS_ENRICHED_CSV,
    ),
    outputs=(
        UPGRADE_THEME_MONTHLY_COUNTS_CSV,
        UPGRADE_THEME_RECENT_SUMMARY_CSV,
        UPGRADE_PLACE_SUMMARY_CSV,
    ),
)


def main(argv: list[str] | None = None) -> int:
    ensure_phase1_dirs()
    parser = build_parser(SPEC)
    parser.add_argument(
        "--reviews-path",
        type=Path,
        default=UPGRADE_REVIEWS_ENRICHED_PARQUET if UPGRADE_REVIEWS_ENRICHED_PARQUET.exists() else UPGRADE_REVIEWS_ENRICHED_CSV,
        help="Path to enriched reviews csv/parquet.",
    )
    parser.add_argument(
        "--recent-days",
        type=int,
        default=90,
        help="Window size for recent trend calculations.",
    )
    args = parser.parse_args(argv)

    print_spec(SPEC)

    enriched_reviews = read_table(args.reviews_path)
    monthly = compute_monthly_theme_counts(enriched_reviews)
    recent = compute_recent_theme_summary(enriched_reviews, recent_days=args.recent_days)
    place_summary = compute_place_intelligence_summary(enriched_reviews, recent_days=args.recent_days)
    escalation_watch = compute_recent_escalation_watch(enriched_reviews, recent_days=args.recent_days)
    platform_watch = compute_platform_risk_watch(enriched_reviews)
    legacy_recent = _legacy_recent_summary(recent)
    legacy_monthly = _legacy_monthly_counts(monthly)

    monthly.to_csv(UPGRADE_THEME_MONTHLY_COUNTS_CSV, index=False)
    recent.to_csv(UPGRADE_THEME_RECENT_SUMMARY_CSV, index=False)
    place_summary.to_csv(UPGRADE_PLACE_SUMMARY_CSV, index=False)
    escalation_watch.to_csv(UPGRADE_ESCALATION_WATCH_CSV, index=False)
    platform_watch.to_csv(UPGRADE_PLATFORM_RISK_CSV, index=False)
    legacy_monthly.to_csv(THEME_MONTHLY_TREND_COUNTS_CSV, index=False)
    legacy_recent.to_csv(THEME_RECENT_90D_SUMMARY_CSV, index=False)

    print(f"Monthly trend rows: {len(monthly)}")
    print(f"Recent theme summary rows: {len(recent)}")
    print(f"Place intelligence rows: {len(place_summary)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
