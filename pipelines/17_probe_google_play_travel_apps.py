from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    CHINESE_MALAY_SOURCE_CATALOG_MD,
    GOOGLE_PLAY_TRAVEL_APP_PROBE_CSV,
    GOOGLE_PLAY_TRAVEL_APP_PROBE_RANKED_CSV,
    PROCESSED_DASHBOARD_DATASET_CSV,
    RAW_GOOGLE_PLAY_TRAVEL_APP_TARGETS_CSV,
)
from pipelines.common import PipelineSpec, build_parser, print_spec
from pipelines.review_data import standardize_google_play, tag_languages

try:
    from google_play_scraper import Sort, reviews
except ImportError:  # pragma: no cover - graceful fallback for environments without scraper
    Sort = None
    reviews = None


CANDIDATE_APPS: list[dict[str, object]] = [
    {
        "app_id": "com.agoda.mobile.consumer",
        "app_title": "Agoda",
        "source_role": "existing_multilingual_support",
        "recommended_request_langs": "ms,zh",
        "priority": 1,
        "notes": "Already integrated. Keep as the benchmark multilingual travel-app source.",
    },
    {
        "app_id": "ctrip.english",
        "app_title": "Trip.com",
        "source_role": "chinese_priority_travel_app",
        "recommended_request_langs": "zh,ms",
        "priority": 1,
        "notes": "Strong Chinese yield on zh requests, with some mixed spillover.",
    },
    {
        "app_id": "ctrip.android.view",
        "app_title": "Ctrip",
        "source_role": "chinese_priority_travel_app",
        "recommended_request_langs": "zh",
        "priority": 1,
        "notes": "Strongest Chinese-oriented app-review source in the probe run.",
    },
    {
        "app_id": "com.airasia.mobile",
        "app_title": "AirAsia MOVE",
        "source_role": "malay_chinese_priority_travel_app",
        "recommended_request_langs": "ms,zh",
        "priority": 1,
        "notes": "Best current dual-use source for Malay plus Chinese travel reviews.",
    },
    {
        "app_id": "com.klook",
        "app_title": "Klook",
        "source_role": "chinese_priority_activity_app",
        "recommended_request_langs": "zh,ms",
        "priority": 1,
        "notes": "High Chinese and mixed-review density for tourism activities.",
    },
    {
        "app_id": "com.traveloka.android",
        "app_title": "Traveloka",
        "source_role": "malay_priority_travel_app",
        "recommended_request_langs": "ms,zh",
        "priority": 2,
        "notes": "Useful Southeast Asian travel-app source with some Malay and Chinese support.",
    },
    {
        "app_id": "easiphone.easibookbustickets",
        "app_title": "Easybook",
        "source_role": "malay_priority_ground_travel_app",
        "recommended_request_langs": "ms",
        "priority": 2,
        "notes": "One of the strongest additional Malay-support sources among regional bus and ferry apps.",
    },
    {
        "app_id": "aero.sita.lab.resmobileweb.android.mh",
        "app_title": "Malaysia Airlines",
        "source_role": "malay_priority_airline_app",
        "recommended_request_langs": "ms",
        "priority": 2,
        "notes": "Useful Malaysian airline source with stable Malay support plus some mixed spillover.",
    },
    {
        "app_id": "com.atnetwork.airpazdev",
        "app_title": "Airpaz",
        "source_role": "malay_priority_travel_app",
        "recommended_request_langs": "ms",
        "priority": 2,
        "notes": "Regional flight and hotel app with practical Malay-support value.",
    },
    {
        "app_id": "com.tiket.gits",
        "app_title": "tiket.com",
        "source_role": "malay_priority_travel_app",
        "recommended_request_langs": "en,ms,zh",
        "priority": 2,
        "notes": "Malay/Indonesian-adjacent lexical signal makes it a practical Malay-support source.",
    },
    {
        "app_id": "net.skyscanner.android.main",
        "app_title": "Skyscanner",
        "source_role": "chinese_support_travel_app",
        "recommended_request_langs": "zh,ms",
        "priority": 2,
        "notes": "Good Chinese support, weaker Malay support.",
    },
    {
        "app_id": "mpay.apps.kits.superapp",
        "app_title": "KITS Style",
        "source_role": "malay_support_local_transit_app",
        "recommended_request_langs": "ms",
        "priority": 3,
        "notes": "Smaller but genuine Malay-support source from a Malaysian rail-linked app.",
    },
    {
        "app_id": "com.goquo.ig.app",
        "app_title": "Batik Air",
        "source_role": "malay_support_airline_app",
        "recommended_request_langs": "ms",
        "priority": 3,
        "notes": "Small but valid additional Malay-support airline source.",
    },
    {
        "app_id": "in.redbus.android",
        "app_title": "redBus",
        "source_role": "malay_support_ground_travel_app",
        "recommended_request_langs": "ms",
        "priority": 3,
        "notes": "Secondary regional transport source with limited Malay support.",
    },
    {
        "app_id": "com.booking",
        "app_title": "Booking.com",
        "source_role": "english_heavy_backup",
        "recommended_request_langs": "zh,ms",
        "priority": 4,
        "notes": "Useful only as a secondary hotel-app source when extra English is acceptable.",
    },
]


SPEC = PipelineSpec(
    name="17_probe_google_play_travel_apps",
    description="Probe multilingual Google Play travel apps and build a Chinese/Malay source catalog.",
    notebook_sections=(
        "Post-thesis source expansion: Google Play multilingual travel-app probe and source prioritization.",
    ),
    inputs=(PROCESSED_DASHBOARD_DATASET_CSV,),
    outputs=(
        RAW_GOOGLE_PLAY_TRAVEL_APP_TARGETS_CSV,
        GOOGLE_PLAY_TRAVEL_APP_PROBE_CSV,
        GOOGLE_PLAY_TRAVEL_APP_PROBE_RANKED_CSV,
        CHINESE_MALAY_SOURCE_CATALOG_MD,
    ),
)


def _probe_app_reviews(app_id: str, request_lang: str, count: int, country: str) -> dict[str, object]:
    if reviews is None or Sort is None:
        raise RuntimeError("google_play_scraper is not installed.")
    result, _token = reviews(app_id, lang=request_lang, country=country, sort=Sort.NEWEST, count=count)
    frame = pd.DataFrame(result)
    if frame.empty:
        return {
            "app_id": app_id,
            "request_lang": request_lang,
            "rows": 0,
            "status": "empty",
            "en": 0,
            "ms": 0,
            "zh": 0,
            "mixed": 0,
            "unk": 0,
        }

    frame = frame.rename(
        columns={
            "reviewId": "review_id",
            "content": "text",
            "score": "rating",
            "at": "date",
            "reviewCreatedVersion": "review_created_version",
            "appVersion": "app_version",
            "replyContent": "reply_text",
            "repliedAt": "reply_date",
        }
    )
    frame["platform"] = "google_play"
    frame["item_name"] = app_id
    frame["country"] = country.upper()
    frame["lang_hint"] = request_lang
    frame["source_file"] = f"{app_id}_{request_lang}"
    frame = standardize_google_play(frame)
    frame = tag_languages(frame, prefer_existing=False)
    counts = Counter(frame["final_lang"].astype(str))
    row = {
        "app_id": app_id,
        "request_lang": request_lang,
        "rows": len(frame),
        "status": "ok",
    }
    for key in ("en", "ms", "zh", "mixed", "unk"):
        row[key] = counts.get(key, 0)
    return row


def _aggregate_probe_results(probe_df: pd.DataFrame, targets_df: pd.DataFrame) -> pd.DataFrame:
    if probe_df.empty:
        return targets_df.copy()
    grouped = (
        probe_df.groupby("app_id", dropna=False)[["rows", "en", "ms", "zh", "mixed", "unk"]]
        .sum()
        .reset_index()
    )
    grouped["target_lang_yield"] = grouped["ms"] + grouped["zh"] + grouped["mixed"]
    grouped["target_lang_ratio"] = (grouped["target_lang_yield"] / grouped["rows"]).fillna(0.0).round(4)
    ranked = targets_df.merge(grouped, on="app_id", how="left")
    for column in ["rows", "en", "ms", "zh", "mixed", "unk", "target_lang_yield", "target_lang_ratio"]:
        if column in ranked.columns:
            ranked[column] = ranked[column].fillna(0)
    ranked["enabled"] = ranked["priority"].astype(int) <= 2
    ranked = ranked.sort_values(
        ["priority", "target_lang_yield", "target_lang_ratio", "app_title"],
        ascending=[True, False, False, True],
    ).reset_index(drop=True)
    return ranked


def _language_snapshot(dashboard_path: Path) -> pd.DataFrame:
    if not dashboard_path.exists():
        return pd.DataFrame()
    df = pd.read_csv(dashboard_path)
    return (
        df.groupby(["platform", "final_lang"], dropna=False)
        .size()
        .reset_index(name="count")
        .sort_values(["platform", "count"], ascending=[True, False])
        .reset_index(drop=True)
    )


def _write_catalog_markdown(
    dashboard_snapshot: pd.DataFrame,
    ranked_df: pd.DataFrame,
    output_path: Path,
) -> None:
    lines = [
        "# Chinese and Malay Source Catalog",
        "",
        "## Goal",
        "",
        "Keep the project English-majority while closing the Chinese, Malay, and code-mixed gaps with sources that are immediately usable inside the current pipeline.",
        "",
        "## Current Warehouse Snapshot",
        "",
    ]
    if dashboard_snapshot.empty:
        lines.append("- Dashboard snapshot unavailable during this run.")
    else:
        for _, row in dashboard_snapshot.iterrows():
            lines.append(f"- `{row['platform']}` / `{row['final_lang']}`: `{int(row['count'])}`")

    lines.extend(
        [
            "",
            "## Immediate Use Sources",
            "",
            "- `DataForSEO Google Reviews`: best live place-review source for Malay, Chinese, and mixed reviews in Malaysian local places.",
            "- `DataForSEO Tripadvisor Reviews`: best tourism-specific live supplement for hotels, attractions, and restaurants in Malaysia.",
            "- `Google Play travel apps`: best immediately expandable multilingual support source for Chinese, Malay, and mixed reviews.",
            "",
            "## Auxiliary or Conditional Sources",
            "",
            "- `Kaggle GoogleReview_data_cleaned.csv`: useful as a training supplement, mostly English, limited Chinese/Malay benefit.",
            "- `ASAP`: auxiliary Chinese-only training data, not Malaysian tourism warehouse data.",
            "- `Booking.com Malaysia subset`: valid only if extra hotel coverage is needed, but it will remain English-heavy.",
            "- `Manual Ctrip Malaysia subset`: only usable when the reviewed place can be verified as being in Malaysia.",
            "",
            "## Google Play Priority Apps",
            "",
        ]
    )

    if ranked_df.empty:
        lines.append("- Probe run unavailable.")
    else:
        for _, row in ranked_df.iterrows():
            lines.append(
                "- "
                f"`{row['app_title']}` (`{row['app_id']}`): "
                f"priority `{int(row['priority'])}`, "
                f"recommended request langs `{row['recommended_request_langs']}`, "
                f"target-lang yield `{int(row.get('target_lang_yield', 0))}` "
                f"out of `{int(row.get('rows', 0))}` probe rows. "
                f"{row['notes']}"
            )

    lines.extend(
        [
            "",
            "## Recommended Next Acquisition Order",
            "",
            "1. Expand Google Play with the priority-1 travel apps using `zh,ms` request languages.",
            "2. Continue expanding DataForSEO Google Reviews watchlists for Malaysia local places.",
            "3. Continue DataForSEO Tripadvisor live collection for Malaysian tourism places.",
            "4. Keep Kaggle Google reviews only as a training supplement, not as a dashboard merge source.",
            "",
        ]
    )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser(SPEC)
    parser.add_argument("--country", default="my", help="Google Play country code to probe.")
    parser.add_argument("--probe-count", type=int, default=60, help="Probe sample size per app/request language.")
    parser.add_argument(
        "--request-langs",
        default="en,ms,zh",
        help="Comma-separated Google Play request languages for the probe run.",
    )
    args = parser.parse_args(argv)

    print_spec(SPEC)
    targets_df = pd.DataFrame(CANDIDATE_APPS)
    targets_df.to_csv(RAW_GOOGLE_PLAY_TRAVEL_APP_TARGETS_CSV, index=False)

    request_langs = [item.strip() for item in args.request_langs.split(",") if item.strip()]
    probe_rows: list[dict[str, object]] = []
    if reviews is not None and Sort is not None:
        for app_id in targets_df["app_id"].tolist():
            for request_lang in request_langs:
                try:
                    probe_rows.append(_probe_app_reviews(app_id, request_lang, args.probe_count, args.country))
                except Exception as exc:  # pragma: no cover - network dependent
                    probe_rows.append(
                        {
                            "app_id": app_id,
                            "request_lang": request_lang,
                            "rows": 0,
                            "status": f"error:{exc.__class__.__name__}",
                            "en": 0,
                            "ms": 0,
                            "zh": 0,
                            "mixed": 0,
                            "unk": 0,
                        }
                    )
    probe_df = pd.DataFrame(probe_rows)
    probe_df.to_csv(GOOGLE_PLAY_TRAVEL_APP_PROBE_CSV, index=False)

    ranked_df = _aggregate_probe_results(probe_df, targets_df)
    ranked_df.to_csv(GOOGLE_PLAY_TRAVEL_APP_PROBE_RANKED_CSV, index=False)

    dashboard_snapshot = _language_snapshot(PROCESSED_DASHBOARD_DATASET_CSV)
    _write_catalog_markdown(dashboard_snapshot, ranked_df, CHINESE_MALAY_SOURCE_CATALOG_MD)

    print(f"Saved targets: {RAW_GOOGLE_PLAY_TRAVEL_APP_TARGETS_CSV}")
    print(f"Saved probe rows: {GOOGLE_PLAY_TRAVEL_APP_PROBE_CSV}")
    print(f"Saved ranked probe summary: {GOOGLE_PLAY_TRAVEL_APP_PROBE_RANKED_CSV}")
    print(f"Saved source catalog: {CHINESE_MALAY_SOURCE_CATALOG_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
