from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import PROCESSED_DASHBOARD_DATASET_CSV, RAW_DATA_DIR, RESULTS_DIR, ensure_phase1_dirs
from pipelines.common import PipelineSpec, build_parser, print_spec
from pipelines.review_data import read_table, save_table


CURRENT_LANGUAGE_AUDIT_CSV = RESULTS_DIR / "language_balance_audit.csv"
PLATFORM_LANGUAGE_AUDIT_CSV = RESULTS_DIR / "platform_language_balance.csv"
SOURCE_INVENTORY_CSV = RESULTS_DIR / "multilingual_source_inventory.csv"
SOURCE_STRATEGY_MD = RESULTS_DIR / "multilingual_source_strategy.md"
MULTILINGUAL_WATCHLIST_CSV = RAW_DATA_DIR / "google_reviews_dataforseo_watchlist_multilingual_priority.csv"
TRIPADVISOR_MULTILINGUAL_WATCHLIST_CSV = RAW_DATA_DIR / "tripadvisor_dataforseo_watchlist_multilingual_priority.csv"
BOOKING_TEMPLATE_CSV = RAW_DATA_DIR / "booking_malaysia_subset_intake_template.csv"
CTRIP_TEMPLATE_CSV = RAW_DATA_DIR / "ctrip_malaysia_subset_intake_template.csv"
ASAP_TEMPLATE_CSV = RAW_DATA_DIR / "asap_auxiliary_training_template.csv"

DEFAULT_EXPANDED_WATCHLIST = RAW_DATA_DIR / "google_reviews_dataforseo_watchlist_expanded_60.csv"
DEFAULT_TEMPLATE_WATCHLIST = RAW_DATA_DIR / "google_reviews_dataforseo_watchlist_template.csv"


SPEC = PipelineSpec(
    name="12_prepare_multilingual_sources",
    description="Audit current multilingual balance and generate source-planning assets for English-majority Malaysian tourism data expansion.",
    notebook_sections=(
        "Data-source planning extension for multilingual expansion",
        "Operational planning for English-majority but Chinese/Malay-supported sourcing",
    ),
    inputs=(PROCESSED_DASHBOARD_DATASET_CSV,),
    outputs=(
        CURRENT_LANGUAGE_AUDIT_CSV,
        PLATFORM_LANGUAGE_AUDIT_CSV,
        SOURCE_INVENTORY_CSV,
        SOURCE_STRATEGY_MD,
        MULTILINGUAL_WATCHLIST_CSV,
        TRIPADVISOR_MULTILINGUAL_WATCHLIST_CSV,
    ),
)


LANGUAGE_TARGETS = {
    "en": {"target_floor": None, "role": "majority_backbone"},
    "ms": {"target_floor": 1500, "role": "priority_boost"},
    "zh": {"target_floor": 1200, "role": "priority_boost"},
    "mixed": {"target_floor": 500, "role": "code_mixed_boost"},
}


def _current_language_audit(df: pd.DataFrame) -> pd.DataFrame:
    counts = df["final_lang"].fillna("unk").astype(str).value_counts().rename_axis("final_lang").reset_index(name="row_count")
    total = max(len(df), 1)
    counts["share_ratio"] = (counts["row_count"] / total).round(4)
    english_count = int(counts.loc[counts["final_lang"] == "en", "row_count"].iloc[0]) if (counts["final_lang"] == "en").any() else 0

    target_rows = []
    for _, row in counts.iterrows():
        lang = str(row["final_lang"])
        target_meta = LANGUAGE_TARGETS.get(lang, {"target_floor": None, "role": "observed_only"})
        target_floor = target_meta["target_floor"]
        gap = max(int(target_floor - row["row_count"]), 0) if target_floor is not None else 0
        target_rows.append(
            {
                "final_lang": lang,
                "row_count": int(row["row_count"]),
                "share_ratio": float(row["share_ratio"]),
                "target_floor": target_floor,
                "gap_to_target": gap,
                "gap_vs_english": max(english_count - int(row["row_count"]), 0),
                "recommended_role": target_meta["role"],
            }
        )

    for lang, meta in LANGUAGE_TARGETS.items():
        if lang in {str(item["final_lang"]) for item in target_rows}:
            continue
        target_rows.append(
            {
                "final_lang": lang,
                "row_count": 0,
                "share_ratio": 0.0,
                "target_floor": meta["target_floor"],
                "gap_to_target": meta["target_floor"] or 0,
                "gap_vs_english": english_count,
                "recommended_role": meta["role"],
            }
        )

    audit = pd.DataFrame(target_rows).sort_values(["final_lang"]).reset_index(drop=True)
    audit["priority_order"] = audit["final_lang"].map({"ms": 1, "zh": 2, "mixed": 3, "en": 4}).fillna(9).astype(int)
    return audit.sort_values(["priority_order", "final_lang"]).reset_index(drop=True)


def _platform_language_audit(df: pd.DataFrame) -> pd.DataFrame:
    platform_col = df["platform"].fillna("unknown").astype(str)
    lang_col = df["final_lang"].fillna("unk").astype(str)
    table = (
        pd.crosstab(platform_col, lang_col)
        .stack()
        .reset_index(name="row_count")
        .rename(columns={"row_0": "platform", "row_1": "final_lang"})
    )
    table = table[table["row_count"] > 0].copy()
    table["source_role"] = table["platform"].map(
        {
            "google_play": "multilingual_support_source",
            "tripadvisor": "english_place_backbone",
            "google_reviews": "live_place_boost",
        }
    ).fillna("other")
    return table.sort_values(["platform", "final_lang"]).reset_index(drop=True)


def _source_inventory() -> pd.DataFrame:
    rows = [
        {
            "source_name": "Current Google Play app reviews",
            "status": "active",
            "source_type": "app_reviews",
            "malaysia_local_place_scope": "indirect_only",
            "english_strength": "high",
            "malay_strength": "high",
            "chinese_strength": "high",
            "code_mixed_potential": "high",
            "recommended_role": "multilingual support source, not primary place-review backbone",
            "priority": 1,
            "notes": "Already integrated. Best current source for Malay, Chinese, and code-mixed support.",
        },
        {
            "source_name": "Current Tripadvisor backbone",
            "status": "active",
            "source_type": "place_reviews",
            "malaysia_local_place_scope": "yes",
            "english_strength": "high",
            "malay_strength": "low",
            "chinese_strength": "low",
            "code_mixed_potential": "low",
            "recommended_role": "primary English-majority tourism place-review backbone",
            "priority": 1,
            "notes": "Already integrated. Good tourism relevance but language mix is narrow.",
        },
        {
            "source_name": "Current DataForSEO Google Reviews",
            "status": "active_pilot",
            "source_type": "live_place_reviews",
            "malaysia_local_place_scope": "yes",
            "english_strength": "medium",
            "malay_strength": "medium",
            "chinese_strength": "medium",
            "code_mixed_potential": "high",
            "recommended_role": "best immediate live place-review expansion source",
            "priority": 1,
            "notes": "Already connected. Should be expanded first for Malay, Chinese, and mixed reviews.",
        },
        {
            "source_name": "DataForSEO Tripadvisor live reviews",
            "status": "active_pilot",
            "source_type": "live_place_reviews",
            "malaysia_local_place_scope": "yes",
            "english_strength": "high",
            "malay_strength": "medium",
            "chinese_strength": "medium",
            "code_mixed_potential": "medium",
            "recommended_role": "secondary live tourism place-review expansion source",
            "priority": 2,
            "notes": "Now integrated as a live source. Useful for tourism-specific place reviews and historical owner-response context.",
        },
        {
            "source_name": "Booking.com Malaysia subset",
            "status": "candidate",
            "source_type": "hotel_reviews_dataset",
            "malaysia_local_place_scope": "yes_if_filtered",
            "english_strength": "high",
            "malay_strength": "low",
            "chinese_strength": "low",
            "code_mixed_potential": "low",
            "recommended_role": "English hotel-review backup only if more English lodging coverage is needed",
            "priority": 4,
            "notes": "Useful for hotels, but English-heavy. Not the first thing to add when English already dominates.",
        },
        {
            "source_name": "Ctrip Malaysia subset",
            "status": "candidate",
            "source_type": "tourism_reviews_dataset",
            "malaysia_local_place_scope": "yes_if_filtered",
            "english_strength": "low",
            "malay_strength": "low",
            "chinese_strength": "high",
            "code_mixed_potential": "low",
            "recommended_role": "best offline Chinese tourism review boost candidate",
            "priority": 2,
            "notes": "Only include records whose reviewed place is in Malaysia.",
        },
        {
            "source_name": "ASAP Chinese restaurant reviews",
            "status": "auxiliary_only",
            "source_type": "aspect_sentiment_dataset",
            "malaysia_local_place_scope": "no",
            "english_strength": "low",
            "malay_strength": "low",
            "chinese_strength": "high",
            "code_mixed_potential": "low",
            "recommended_role": "auxiliary Chinese training data only, not main thesis source",
            "priority": 5,
            "notes": "Do not merge into the core Malaysian tourism data warehouse.",
        },
    ]
    return pd.DataFrame(rows).sort_values(["priority", "source_name"]).reset_index(drop=True)


def _language_focus(location_name: str, source_location: str) -> str:
    text = f"{location_name} {source_location}".lower()
    if any(token in text for token in ["shah alam", "petaling jaya", "ipoh", "johor bahru", "miri"]):
        return "ms_boost"
    if any(token in text for token in ["penang", "melaka", "langkawi", "kuala lumpur", "semporna", "kota kinabalu"]):
        return "zh_boost"
    return "mixed_boost"


def _request_locale(language_focus: str) -> str:
    return {
        "ms_boost": "Malay",
        "zh_boost": "Chinese (Simplified)",
        "mixed_boost": "English",
    }.get(language_focus, "English")


def _city_cluster(location_name: str, source_location: str) -> str:
    text = f"{location_name} {source_location}".lower()
    for token, label in [
        ("kuala lumpur", "Kuala Lumpur"),
        ("penang", "Penang"),
        ("langkawi", "Langkawi"),
        ("johor bahru", "Johor Bahru"),
        ("melaka", "Melaka"),
        ("shah alam", "Shah Alam"),
        ("petaling jaya", "Petaling Jaya"),
        ("ipoh", "Ipoh"),
        ("miri", "Miri"),
        ("semporna", "Semporna"),
        ("kota kinabalu", "Kota Kinabalu"),
    ]:
        if token in text:
            return label
    return "Malaysia"


def _multilingual_watchlist(source_watchlist: pd.DataFrame) -> pd.DataFrame:
    watchlist = source_watchlist.copy()
    watchlist["review_count"] = pd.to_numeric(watchlist.get("review_count"), errors="coerce").fillna(0)
    watchlist["target_language_focus"] = watchlist.apply(
        lambda row: _language_focus(str(row.get("location_name", "")), str(row.get("source_location", ""))),
        axis=1,
    )
    watchlist["suggested_request_locale"] = watchlist["target_language_focus"].map(_request_locale)
    watchlist["city_cluster"] = watchlist.apply(
        lambda row: _city_cluster(str(row.get("location_name", "")), str(row.get("source_location", ""))),
        axis=1,
    )
    watchlist["priority_score"] = watchlist["review_count"]
    watchlist.loc[watchlist["target_language_focus"] == "ms_boost", "priority_score"] += 15
    watchlist.loc[watchlist["target_language_focus"] == "zh_boost", "priority_score"] += 12
    watchlist.loc[watchlist["target_language_focus"] == "mixed_boost", "priority_score"] += 8
    watchlist["recommended_reason"] = watchlist["target_language_focus"].map(
        {
            "ms_boost": "Use this place to grow Malay coverage while keeping tourism relevance.",
            "zh_boost": "Use this place to grow Chinese coverage while keeping tourism relevance.",
            "mixed_boost": "Use this place to grow code-mixed live reviews from real user traffic.",
        }
    )
    watchlist["notes"] = watchlist["notes"].fillna("") + " Request locale hint is advisory; review language is not guaranteed by API."
    watchlist["tag"] = "multilingual_priority"
    watchlist = watchlist.sort_values(["priority_score", "review_count"], ascending=False).reset_index(drop=True)
    watchlist["priority_rank"] = range(1, len(watchlist) + 1)
    keep_cols = [
        "priority_rank",
        "enabled",
        "keyword",
        "location_name",
        "language_name",
        "suggested_request_locale",
        "target_language_focus",
        "city_cluster",
        "depth",
        "sort_by",
        "tag",
        "place_id",
        "cid",
        "review_count",
        "source_platform",
        "source_location",
        "recommended_reason",
        "notes",
    ]
    for column in keep_cols:
        if column not in watchlist.columns:
            watchlist[column] = ""
    return watchlist[keep_cols]


def _write_booking_template() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "include": False,
                "source_file": "",
                "accommodation_country_filter": "Malaysia",
                "language_expected": "English",
                "primary_role": "english_backup_only",
                "notes": "Only use if additional English hotel coverage is needed after Malay and Chinese boosts.",
            }
        ]
    )


def _write_ctrip_template() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "include": False,
                "source_file": "",
                "malaysia_place_keyword": "Semporna / Kuala Lumpur / Penang / Langkawi / Melaka",
                "city_cluster": "",
                "language_expected": "Chinese",
                "primary_role": "chinese_boost",
                "notes": "Only retain rows where the reviewed tourism place is in Malaysia.",
            }
        ]
    )


def _write_asap_template() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "include": False,
                "source_file": "",
                "language_expected": "Chinese",
                "primary_role": "auxiliary_training_only",
                "notes": "Do not merge into the main Malaysian tourism warehouse; use only for auxiliary training experiments if needed.",
            }
        ]
    )


def _strategy_markdown(language_audit: pd.DataFrame, platform_audit: pd.DataFrame, source_inventory: pd.DataFrame) -> str:
    lang_lookup = {row["final_lang"]: int(row["row_count"]) for _, row in language_audit.iterrows()}
    lines = [
        "# Multilingual Source Strategy",
        "",
        "## Current Position",
        "",
        f"- Total dashboard reviews: `{sum(lang_lookup.values())}`",
        f"- English rows: `{lang_lookup.get('en', 0)}`",
        f"- Malay rows: `{lang_lookup.get('ms', 0)}`",
        f"- Chinese rows: `{lang_lookup.get('zh', 0)}`",
        f"- Mixed rows: `{lang_lookup.get('mixed', 0)}`",
        "",
        "## Working Principle",
        "",
        "- Keep English as the majority language backbone.",
        "- Prioritize Malay and Chinese expansion before collecting more English-only data.",
        "- Treat code-mixed reviews as a real-world supplement rather than a separate target language.",
        "",
        "## Recommended Expansion Order",
        "",
        "1. Expand DataForSEO Google Reviews for Malaysian local places.",
        "2. Add DataForSEO Tripadvisor live reviews for Malaysian tourism places.",
        "3. Add a filtered Ctrip Malaysia subset for Chinese tourism review support.",
        "4. Keep Google Play Malay reviews as a multilingual support source.",
        "5. Use Booking.com Malaysia subset only if additional English hotel coverage is still needed.",
        "6. Use ASAP only as auxiliary Chinese training data, not as a core thesis source.",
        "",
        "## Why This Order",
        "",
        "- Google Reviews and Tripadvisor are the best sources for real Malaysian place reviews.",
        "- Ctrip is the best candidate to strengthen Chinese tourism language coverage.",
        "- Google Play is already the strongest multilingual support source in the current system.",
        "- Booking.com is useful but mainly English, so it is not the first thing to add when English already dominates.",
        "",
        "## Current Platform-Language Coverage",
        "",
    ]
    for platform, group in platform_audit.groupby("platform"):
        coverage = ", ".join(f"{row['final_lang']}={int(row['row_count'])}" for _, row in group.iterrows())
        lines.append(f"- `{platform}`: {coverage}")
    lines.extend(
        [
            "",
            "## Source Roles",
            "",
        ]
    )
    for _, row in source_inventory.iterrows():
        lines.append(
            f"- `{row['source_name']}`: {row['recommended_role']} "
            f"(English `{row['english_strength']}`, Malay `{row['malay_strength']}`, Chinese `{row['chinese_strength']}`, mixed `{row['code_mixed_potential']}`)"
        )
    lines.extend(
        [
            "",
            "## Immediate Action",
            "",
            "- Use `data/raw/google_reviews_dataforseo_watchlist_multilingual_priority.csv` as the next live-review acquisition shortlist.",
            "- Keep the project English-majority, but actively close the Malay and Chinese gaps.",
            "- Do not merge auxiliary Chinese datasets into the main warehouse unless they are explicitly filtered to Malaysian tourism places.",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ensure_phase1_dirs()
    parser = build_parser(SPEC)
    parser.add_argument(
        "--dashboard-path",
        type=Path,
        default=PROCESSED_DASHBOARD_DATASET_CSV,
        help="Path to dashboard dataset CSV/Parquet.",
    )
    parser.add_argument(
        "--watchlist-path",
        type=Path,
        default=DEFAULT_EXPANDED_WATCHLIST if DEFAULT_EXPANDED_WATCHLIST.exists() else DEFAULT_TEMPLATE_WATCHLIST,
        help="Source Google Reviews watchlist used to seed the multilingual priority file.",
    )
    args = parser.parse_args(argv)

    print_spec(SPEC)

    dashboard_df = read_table(args.dashboard_path)
    watchlist_df = read_table(args.watchlist_path)

    language_audit = _current_language_audit(dashboard_df)
    platform_audit = _platform_language_audit(dashboard_df)
    source_inventory = _source_inventory()
    multilingual_watchlist = _multilingual_watchlist(watchlist_df)
    booking_template = _write_booking_template()
    ctrip_template = _write_ctrip_template()
    asap_template = _write_asap_template()

    save_table(language_audit, CURRENT_LANGUAGE_AUDIT_CSV)
    save_table(platform_audit, PLATFORM_LANGUAGE_AUDIT_CSV)
    save_table(source_inventory, SOURCE_INVENTORY_CSV)
    multilingual_watchlist.to_csv(MULTILINGUAL_WATCHLIST_CSV, index=False)
    multilingual_watchlist.to_csv(TRIPADVISOR_MULTILINGUAL_WATCHLIST_CSV, index=False)
    booking_template.to_csv(BOOKING_TEMPLATE_CSV, index=False)
    ctrip_template.to_csv(CTRIP_TEMPLATE_CSV, index=False)
    asap_template.to_csv(ASAP_TEMPLATE_CSV, index=False)
    SOURCE_STRATEGY_MD.write_text(_strategy_markdown(language_audit, platform_audit, source_inventory), encoding="utf-8")

    print(f"Language audit rows: {len(language_audit)}")
    print(f"Platform-language audit rows: {len(platform_audit)}")
    print(f"Source inventory rows: {len(source_inventory)}")
    print(f"Multilingual watchlist rows: {len(multilingual_watchlist)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
