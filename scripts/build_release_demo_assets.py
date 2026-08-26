from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

THEMES = [
    "Booking / Refund / Reservation problems",
    "Scam / Fake listing / Trust problems",
    "Customer support / Complaint handling problems",
    "Technical / App / Payment problems",
    "Pricing / Hidden charge / Overpricing problems",
    "Service quality / Staff attitude problems",
    "Cleanliness / Environment / Facility problems",
    "Food quality / Dining problems",
]

TEXTS = {
    "en": [
        "My reservation was cancelled and the refund is still pending.",
        "The listing details were misleading and did not match the place.",
        "Customer support did not answer after several messages.",
        "The travel app failed during payment and charged me twice.",
        "The final price included fees that were not shown earlier.",
        "The staff were dismissive and slow to help.",
        "The room was dirty and the air conditioner was broken.",
        "The meal was cold and did not taste fresh.",
    ],
    "zh": [
        "我的预订被取消了，而且退款一直没有到账。",
        "页面介绍与实际地点不一致，让人觉得被误导。",
        "我发了几次消息，客服一直没有回复。",
        "旅游应用付款时出错，还重复扣款。",
        "最后价格多了之前没有说明的费用。",
        "员工态度很差，而且处理问题很慢。",
        "房间不干净，空调也坏了。",
        "食物是冷的，而且不新鲜。",
    ],
    "ms": [
        "Tempahan saya dibatalkan dan bayaran balik masih belum diterima.",
        "Maklumat tempat dalam aplikasi tidak sama dengan keadaan sebenar.",
        "Khidmat pelanggan tidak membalas walaupun saya sudah bertanya beberapa kali.",
        "Aplikasi gagal semasa pembayaran dan caj dibuat dua kali.",
        "Harga akhir mempunyai caj tambahan yang tidak diterangkan awal.",
        "Staf tidak mesra dan lambat membantu.",
        "Bilik kotor dan penghawa dingin rosak.",
        "Makanan sejuk dan tidak segar.",
    ],
    "mixed": [
        "Booking saya cancelled，而且退款 masih belum masuk.",
        "The listing nampak bagus，但实际地点完全不一样。",
        "Customer support tidak reply，客服也没有处理。",
        "Payment gagal，而且 aplikasi charged me twice.",
        "Harga akhir terlalu mahal，还有没有说明的 fee。",
        "Staff sangat lambat，而且态度不好。",
        "Bilik sangat kotor，而且 air conditioner rosak.",
        "The food was cold，而且 tidak segar.",
    ],
}

POSITIVE_TEXTS = {
    "en": "The room was clean, the staff were friendly, and the visit went smoothly.",
    "zh": "房间很干净，员工也很友善，整个行程很顺利。",
    "ms": "Bilik bersih, staf mesra, dan perjalanan berjalan lancar.",
    "mixed": "Bilik bersih，员工很友善，and everything went smoothly.",
}

PLATFORMS = ["google_reviews", "tripadvisor", "google_play"]
PLACES = [
    ("Demo Hotel Kuala Lumpur", "Kuala Lumpur"),
    ("Demo Restaurant Penang", "Penang"),
    ("Demo Attraction Melaka", "Melaka"),
    ("Demo Travel App", "Malaysia"),
]

STAKEHOLDERS = {
    THEMES[0]: "Booking management and customer support",
    THEMES[1]: "Trust and safety",
    THEMES[2]: "Customer support operations",
    THEMES[3]: "Product engineering and payment operations",
    THEMES[4]: "Revenue management",
    THEMES[5]: "Frontline service management",
    THEMES[6]: "Housekeeping and facilities",
    THEMES[7]: "Kitchen and quality assurance",
}

ACTIONS = {
    THEMES[0]: "Review booking status and refund service levels.",
    THEMES[1]: "Audit listing accuracy and escalate trust risks.",
    THEMES[2]: "Review unanswered cases and response-time targets.",
    THEMES[3]: "Investigate payment failures and duplicate charges.",
    THEMES[4]: "Improve fee disclosure and pricing transparency.",
    THEMES[5]: "Review service coaching and repeat complaints.",
    THEMES[6]: "Prioritise cleaning and preventive maintenance.",
    THEMES[7]: "Audit food freshness and kitchen quality control.",
}


def _row(
    review_id: int,
    text: str,
    language: str,
    theme: str | None,
    positive: bool,
) -> dict[str, object]:
    platform = PLATFORMS[review_id % len(PLATFORMS)]
    item_name, location = PLACES[review_id % len(PLACES)]
    date = pd.Timestamp("2025-09-01") + pd.Timedelta(days=4 * review_id)
    unresolved = (not positive) and review_id % 3 == 0
    complaint_state = "general_opinion" if positive else ("unresolved_or_escalated" if unresolved else "complaint")
    complaint_score = 0.08 if positive else 0.91
    escalation_score = 0.03 if positive else (0.86 if unresolved else 0.34)
    final_lang = {"en": "en", "zh": "zh", "ms": "ms", "mixed": "mixed"}[language]
    signature = hashlib.sha256(f"release-fixture-{review_id}".encode()).hexdigest()
    broad_theme = theme if theme else "Outlier / Mixed"
    rating = 5.0 if positive else float(1 + (review_id % 2))
    label = "pos" if positive else "neg"
    emotion = "satisfaction" if positive else ("anger" if unresolved else "complaint")
    reply_present = review_id % 4 == 0

    return {
        "review_id": review_id,
        "source_review_id": f"synthetic-{review_id:04d}",
        "text": text,
        "rating": rating,
        "label": label,
        "date": date,
        "platform": platform,
        "source_file": "synthetic_release_fixture",
        "location": location,
        "item_name": item_name,
        "country": "MY",
        "userName": "",
        "userImage": "",
        "thumbsUpCount": 0.0,
        "review_created_version": "",
        "reply_text": "Thank you for the feedback." if reply_present else "",
        "reply_date": date.strftime("%Y-%m-%d") if reply_present else "",
        "app_version": "",
        "source": "synthetic_release_fixture",
        "lang_hint": final_lang,
        "Author": "",
        "Title": "",
        "date_raw": date.strftime("%Y-%m-%d"),
        "lang_raw": final_lang,
        "lang_prob": 1.0,
        "lang_group": final_lang,
        "is_mixed": language == "mixed",
        "lang_group_simple": final_lang,
        "final_lang": final_lang,
        "time_ago": "",
        "owner_time_ago": "",
        "profile_name": "",
        "profile_url": "",
        "review_url": "",
        "local_guide": "",
        "photos_count": 0.0,
        "reviewer_reviews_count": 0.0,
        "place_rating": np.nan,
        "place_reviews_count": np.nan,
        "feature_id": "",
        "place_id": "",
        "cid": "",
        "requested_keyword": "",
        "requested_location_name": location,
        "requested_language_name": final_lang,
        "source_task_id": "",
        "source_task_tag": "",
        "source_task_cost": 0.0,
        "check_url": "",
        "dashboard_included": 1,
        "experiment_included": 0,
        "experiment_window_start": "2025-09-01",
        "experiment_window_end": "2026-08-31",
        "review_title": "",
        "date_of_visit": "",
        "review_language": final_lang,
        "tripadvisor_url_path": "",
        "requested_url_path": "",
        "topic": float(THEMES.index(theme)) if theme else np.nan,
        "topic_confidence": 0.93 if theme else 0.51,
        "broad_theme": broad_theme,
        "review_uid": f"release-fixture-{review_id:04d}",
        "input_signature": signature,
        "complaint_state": complaint_state,
        "complaint_score": complaint_score,
        "unresolved_score": 0.88 if unresolved else 0.06,
        "escalation_score": escalation_score,
        "state_reason": "Synthetic release example for software demonstration.",
        "owner_reply_present": reply_present,
        "primary_emotion": emotion,
        "secondary_emotion": "",
        "emotion_confidence": 0.90,
        "emotion_evidence_terms": "",
    }


def build_reviews() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    review_id = 1
    for cycle in range(2):
        for language in ("en", "zh", "ms", "mixed"):
            for theme_index, theme in enumerate(THEMES):
                text = TEXTS[language][theme_index]
                if cycle:
                    text = f"{text} This is a separate synthetic demonstration case."
                rows.append(_row(review_id, text, language, theme, positive=False))
                review_id += 1
    for cycle in range(6):
        for language in ("en", "zh", "ms", "mixed"):
            text = POSITIVE_TEXTS[language]
            if cycle:
                text = f"{text} Synthetic example {cycle + 1}."
            rows.append(_row(review_id, text, language, None, positive=True))
            review_id += 1
    return pd.DataFrame(rows)


def build_assets() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    reviews = build_reviews()
    reviews.to_parquet(RESULTS / "upgrade_app_reviews_enriched.parquet", index=False)

    complaints = reviews[reviews["complaint_state"] != "general_opinion"].copy()
    recent_cutoff = reviews["date"].max() - pd.Timedelta(days=90)
    recent = complaints[complaints["date"] >= recent_cutoff]
    previous = complaints[(complaints["date"] < recent_cutoff) & (complaints["date"] >= recent_cutoff - pd.Timedelta(days=90))]

    governance_rows = []
    recent_rows = []
    for theme in THEMES:
        current = complaints[complaints["broad_theme"] == theme]
        current_recent = recent[recent["broad_theme"] == theme]
        current_previous = previous[previous["broad_theme"] == theme]
        unresolved = current["complaint_state"].eq("unresolved_or_escalated")
        recent_unresolved = current_recent["complaint_state"].eq("unresolved_or_escalated")
        trend_status = "Rising" if len(current_recent) > len(current_previous) else "Stable"
        governance_rows.append(
            {
                "broad_theme": theme,
                "count": len(current),
                "complaint_count": len(current),
                "unresolved_count": int(unresolved.sum()),
                "percentage": round(100 * len(current) / len(complaints), 4),
                "avg_rating": round(float(current["rating"].mean()), 3),
                "priority_level": "High" if unresolved.any() else "Medium",
                "priority_score": 4.5 if unresolved.any() else 3.0,
                "recent_90d_count": len(current_recent),
                "recent_90d_ratio": round(len(current_recent) / max(len(current), 1), 4),
                "recent_unresolved_count": int(recent_unresolved.sum()),
                "recent_unresolved_ratio": round(float(recent_unresolved.mean()) if len(current_recent) else 0.0, 4),
                "trend_status": trend_status,
                "stakeholder": STAKEHOLDERS[theme],
                "recommended_action": ACTIONS[theme],
                "reasoning_snippet": "Synthetic aggregate for public software demonstration.",
            }
        )
        recent_rows.append(
            {
                "broad_theme": theme,
                "total_count": len(current),
                "share_ratio": round(len(current) / max(len(complaints), 1), 4),
                "recent_90d_count": len(current_recent),
                "recent_90d_ratio": round(len(current_recent) / max(len(current), 1), 4),
                "recent_unresolved_count": int(recent_unresolved.sum()),
                "recent_unresolved_ratio": round(float(recent_unresolved.mean()) if len(current_recent) else 0.0, 4),
                "previous_90d_count": len(current_previous),
                "trend_status": trend_status,
                "trend_label": trend_status,
            }
        )

    pd.DataFrame(governance_rows).to_csv(RESULTS / "upgrade_governance_theme_summary.csv", index=False)
    pd.DataFrame(recent_rows).to_csv(RESULTS / "upgrade_theme_recent_summary.csv", index=False)

    monthly = (
        complaints.assign(year_month=complaints["date"].dt.to_period("M").astype(str))
        .pivot_table(index="year_month", columns="broad_theme", values="review_uid", aggfunc="count", fill_value=0)
        .reindex(columns=THEMES, fill_value=0)
        .reset_index()
    )
    monthly.to_csv(RESULTS / "upgrade_theme_monthly_trend_counts.csv", index=False)

    place_rows = []
    for item_name, current in reviews.groupby("item_name", sort=True):
        complaint_mask = current["complaint_state"] != "general_opinion"
        unresolved_mask = current["complaint_state"] == "unresolved_or_escalated"
        recent_mask = current["date"] >= recent_cutoff
        top_theme = current.loc[complaint_mask, "broad_theme"].mode()
        place_rows.append(
            {
                "item_name": item_name,
                "total_reviews": len(current),
                "avg_rating": round(float(current["rating"].mean()), 3),
                "negative_reviews": int(current["label"].eq("neg").sum()),
                "negative_ratio": round(float(current["label"].eq("neg").mean()), 4),
                "complaint_reviews": int(complaint_mask.sum()),
                "complaint_ratio": round(float(complaint_mask.mean()), 4),
                "unresolved_reviews": int(unresolved_mask.sum()),
                "unresolved_ratio": round(float(unresolved_mask.mean()), 4),
                "recent_reviews": int(recent_mask.sum()),
                "recent_unresolved_reviews": int((recent_mask & unresolved_mask).sum()),
                "owner_reply_coverage": round(float(current["owner_reply_present"].mean()), 4),
                "top_theme": top_theme.iloc[0] if not top_theme.empty else "Outlier / Mixed",
                "location": current["location"].iloc[0],
                "platform": current["platform"].mode().iloc[0],
                "risk_score": round(float(current["escalation_score"].mean()) * 5, 3),
            }
        )
    pd.DataFrame(place_rows).to_csv(RESULTS / "upgrade_place_intelligence_summary.csv", index=False)

    escalation_columns = [
        "date", "platform", "location", "item_name", "broad_theme",
        "complaint_state", "primary_emotion", "text", "state_reason",
    ]
    complaints.sort_values(["escalation_score", "date"], ascending=[False, False]).head(24)[escalation_columns].to_csv(
        RESULTS / "upgrade_recent_escalation_watch.csv", index=False
    )

    platform_rows = []
    for platform, current in reviews.groupby("platform", sort=True):
        complaint_mask = current["complaint_state"] != "general_opinion"
        unresolved_mask = current["complaint_state"] == "unresolved_or_escalated"
        platform_rows.append(
            {
                "platform": platform,
                "total_reviews": len(current),
                "complaint_ratio": round(float(complaint_mask.mean()), 4),
                "unresolved_ratio": round(float(unresolved_mask.mean()), 4),
                "avg_rating": round(float(current["rating"].mean()), 3),
                "platform_risk_score": round(float(current["escalation_score"].mean()) * 5, 3),
            }
        )
    pd.DataFrame(platform_rows).to_csv(RESULTS / "upgrade_platform_risk_watch.csv", index=False)

    manifest = {
        "generated_for": "public GitHub software snapshot",
        "release_fixture": True,
        "contains_real_review_text": False,
        "enriched_review_rows": len(reviews),
        "governance_signal_rows": len(complaints),
        "governance_theme_rows": len(THEMES),
        "db_backend": "sqlite_metadata_fixture",
        "db_path": "data/db/reviews.db",
        "note": "Research metrics are stored separately; these rows are synthetic UI examples only.",
    }
    (RESULTS / "upgrade_export_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Created {len(reviews)} synthetic dashboard rows and aggregate release assets in {RESULTS}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build synthetic, privacy-safe dashboard assets for GitHub.")
    parser.parse_args()
    build_assets()


if __name__ == "__main__":
    main()
