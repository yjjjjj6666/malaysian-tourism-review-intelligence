from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "data" / "new_audit_like_2026"
WATCHLIST_DIR = OUT_DIR / "watchlists"
PAYLOAD_DIR = OUT_DIR / "payloads"


LANGUAGES = [
    ("English", "en"),
    ("Malay", "ms"),
    ("Chinese (Simplified)", "zh"),
]


PLACE_TARGETS = [
    {
        "domain": "attraction",
        "city": "Kuala Lumpur",
        "keyword": "Petronas Twin Towers",
        "location_name": "Kuala Lumpur, Malaysia",
        "priority": 1,
    },
    {
        "domain": "attraction",
        "city": "Selangor",
        "keyword": "Batu Caves",
        "location_name": "Selangor, Malaysia",
        "priority": 1,
    },
    {
        "domain": "attraction",
        "city": "Penang",
        "keyword": "Penang Hill",
        "location_name": "Penang, Malaysia",
        "priority": 1,
    },
    {
        "domain": "attraction",
        "city": "Langkawi",
        "keyword": "Langkawi Sky Bridge",
        "location_name": "Langkawi, Kedah, Malaysia",
        "priority": 1,
    },
    {
        "domain": "attraction",
        "city": "Melaka",
        "keyword": "Jonker Street Night Market",
        "location_name": "Melaka, Malaysia",
        "priority": 1,
    },
    {
        "domain": "attraction",
        "city": "Sabah",
        "keyword": "Kinabalu Park",
        "location_name": "Sabah, Malaysia",
        "priority": 2,
    },
    {
        "domain": "restaurant",
        "city": "Kuala Lumpur",
        "keyword": "Jalan Alor Food Street",
        "location_name": "Kuala Lumpur, Malaysia",
        "priority": 1,
    },
    {
        "domain": "restaurant",
        "city": "Penang",
        "keyword": "Gurney Drive Hawker Centre",
        "location_name": "Penang, Malaysia",
        "priority": 1,
    },
    {
        "domain": "restaurant",
        "city": "Kuala Lumpur",
        "keyword": "Madam Kwan's Suria KLCC",
        "location_name": "Kuala Lumpur, Malaysia",
        "priority": 2,
    },
    {
        "domain": "hotel",
        "city": "Kuala Lumpur",
        "keyword": "Traders Hotel Kuala Lumpur",
        "location_name": "Kuala Lumpur, Malaysia",
        "priority": 1,
    },
    {
        "domain": "hotel",
        "city": "Langkawi",
        "keyword": "Berjaya Langkawi Resort",
        "location_name": "Langkawi, Kedah, Malaysia",
        "priority": 1,
    },
    {
        "domain": "hotel",
        "city": "Penang",
        "keyword": "Hard Rock Hotel Penang",
        "location_name": "Penang, Malaysia",
        "priority": 2,
    },
]


GOOGLE_PLAY_TARGETS = [
    {
        "app_id": "com.agoda.mobile.consumer",
        "app_title": "Agoda",
        "priority": 1,
        "source_role": "booking_and_hotel_service",
    },
    {
        "app_id": "ctrip.english",
        "app_title": "Trip.com",
        "priority": 1,
        "source_role": "travel_booking_chinese_support",
    },
    {
        "app_id": "com.airasia.mobile",
        "app_title": "AirAsia MOVE",
        "priority": 1,
        "source_role": "malaysian_airline_and_booking_service",
    },
    {
        "app_id": "com.klook",
        "app_title": "Klook",
        "priority": 1,
        "source_role": "activity_booking_chinese_support",
    },
    {
        "app_id": "com.traveloka.android",
        "app_title": "Traveloka",
        "priority": 2,
        "source_role": "regional_travel_booking_service",
    },
    {
        "app_id": "com.booking",
        "app_title": "Booking.com",
        "priority": 3,
        "source_role": "hotel_booking_backup",
    },
]


def _ensure_dirs() -> None:
    for path in [OUT_DIR, WATCHLIST_DIR, PAYLOAD_DIR, OUT_DIR / "raw", OUT_DIR / "candidates", OUT_DIR / "annotation"]:
        path.mkdir(parents=True, exist_ok=True)


def _build_google_reviews_watchlist() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for target in PLACE_TARGETS:
        for language_name, language_code in LANGUAGES:
            rows.append(
                {
                    "enabled": True,
                    "platform": "google_reviews",
                    "domain": target["domain"],
                    "city": target["city"],
                    "keyword": target["keyword"],
                    "location_name": target["location_name"],
                    "language_name": language_name,
                    "language_code": language_code,
                    "depth": 30,
                    "sort_by": "newest",
                    "tag": f"new_audit_like_2026_google_{target['domain']}_{language_code}",
                    "place_id": "",
                    "cid": "",
                    "priority": target["priority"],
                    "notes": "Fill place_id or cid before a paid run when exact Google Maps targeting is required.",
                }
            )
    return pd.DataFrame(rows)


def _build_tripadvisor_watchlist() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for target in PLACE_TARGETS:
        rows.append(
            {
                "enabled": True,
                "platform": "tripadvisor",
                "domain": target["domain"],
                "city": target["city"],
                "keyword": target["keyword"],
                "location_name": target["location_name"],
                "depth": 30,
                "sort_by": "most_recent",
                "tag": f"new_audit_like_2026_tripadvisor_{target['domain']}",
                "priority": target["priority"],
                "notes": "DataForSEO first searches Tripadvisor, then fetches reviews from the selected result.",
            }
        )
    return pd.DataFrame(rows)


def _build_google_play_targets() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for target in GOOGLE_PLAY_TARGETS:
        for language_name, language_code in LANGUAGES:
            rows.append(
                {
                    "enabled": target["priority"] <= 2,
                    "platform": "google_play",
                    "app_id": target["app_id"],
                    "app_title": target["app_title"],
                    "request_lang": language_code,
                    "country": "my",
                    "count": 150,
                    "priority": target["priority"],
                    "source_role": target["source_role"],
                    "notes": "Use Google Play as a travel service support source. Place-based audit evidence should mainly come from Google Reviews and Tripadvisor.",
                }
            )
    return pd.DataFrame(rows)


def _write_payload_previews(google_reviews_df: pd.DataFrame, tripadvisor_df: pd.DataFrame) -> None:
    google_payloads = []
    for _, row in google_reviews_df[google_reviews_df["enabled"].astype(bool)].iterrows():
        google_payloads.append(
            {
                "keyword": row["keyword"],
                "location_name": row["location_name"],
                "language_name": row["language_name"],
                "depth": int(row["depth"]),
                "sort_by": row["sort_by"],
                "tag": row["tag"],
                "priority": 1,
            }
        )
    (PAYLOAD_DIR / "google_reviews_task_payload_preview.json").write_text(
        json.dumps(google_payloads, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    tripadvisor_payloads = []
    for _, row in tripadvisor_df[tripadvisor_df["enabled"].astype(bool)].iterrows():
        tripadvisor_payloads.append(
            {
                "keyword": row["keyword"],
                "location_name": row["location_name"],
                "depth": int(row["depth"]),
                "tag": row["tag"],
            }
        )
    (PAYLOAD_DIR / "tripadvisor_search_task_payload_preview.json").write_text(
        json.dumps(tripadvisor_payloads, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _write_readme(google_reviews_df: pd.DataFrame, tripadvisor_df: pd.DataFrame, google_play_df: pd.DataFrame) -> None:
    lines = [
        "# New Audit Like 2026 Collection Plan",
        "",
        "## Purpose",
        "",
        "This folder is for a new independent audit-like review set. It must stay separate from the Round 4 to Round 9 training, validation, test, and natural audit files.",
        "",
        "## Current status",
        "",
        "- Google Reviews and Tripadvisor collection requires DataForSEO credentials.",
        "- The current local environment does not have `DATAFORSEO_LOGIN` or `DATAFORSEO_PASSWORD` set.",
        "- Google Play collection can run locally after `google-play-scraper` is installed.",
        "",
        "## Target volume",
        "",
        "- Pilot: 100 to 200 candidate reviews.",
        "- Main new audit-like set: 500 to 1,000 candidate reviews before annotation.",
        "- Final gold set: at least 300 adjudicated multi-label rows if time is limited.",
        "",
        "## Source targets",
        "",
        f"- Google Reviews watchlist rows: {len(google_reviews_df)}",
        f"- Tripadvisor watchlist rows: {len(tripadvisor_df)}",
        f"- Google Play target rows: {len(google_play_df)}",
        "",
        "## Non leakage rule",
        "",
        "The new audit-like gold set should first be used only for final evaluation. Do not tune thresholds, prompts, or model weights on this set. If later training is needed, split a separate training part and keep a held-out audit part untouched.",
        "",
        "## Next commands",
        "",
        "Dry-run paid API payloads:",
        "",
        "```powershell",
        "python scripts/collect_new_audit_like_dataforseo.py --platform google_reviews --dry-run",
        "python scripts/collect_new_audit_like_dataforseo.py --platform tripadvisor --dry-run",
        "```",
        "",
        "Google Play collection after installing dependencies:",
        "",
        "```powershell",
        "python -m pip install -r requirements.txt",
        "python scripts/collect_new_audit_like_google_play.py --max-per-target 120",
        "```",
        "",
        "Build annotation worksheet after raw candidate CSV files exist:",
        "",
        "```powershell",
        "python scripts/build_new_audit_like_annotation_pack.py --sample-size 300",
        "```",
        "",
    ]
    (OUT_DIR / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    _ensure_dirs()
    google_reviews_df = _build_google_reviews_watchlist()
    tripadvisor_df = _build_tripadvisor_watchlist()
    google_play_df = _build_google_play_targets()

    google_reviews_df.to_csv(WATCHLIST_DIR / "google_reviews_watchlist.csv", index=False, encoding="utf-8-sig")
    tripadvisor_df.to_csv(WATCHLIST_DIR / "tripadvisor_watchlist.csv", index=False, encoding="utf-8-sig")
    google_play_df.to_csv(WATCHLIST_DIR / "google_play_targets.csv", index=False, encoding="utf-8-sig")
    _write_payload_previews(google_reviews_df, tripadvisor_df)
    _write_readme(google_reviews_df, tripadvisor_df, google_play_df)

    print(f"Prepared new audit-like source folder: {OUT_DIR}")
    print(f"Google Reviews targets: {len(google_reviews_df)}")
    print(f"Tripadvisor targets: {len(tripadvisor_df)}")
    print(f"Google Play targets: {len(google_play_df)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
