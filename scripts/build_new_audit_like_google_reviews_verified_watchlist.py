from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_RESULT = PROJECT_ROOT / "data" / "raw" / "google_reviews_dataforseo_result.json"
OUTPUT = PROJECT_ROOT / "data" / "new_audit_like_2026" / "watchlists" / "google_reviews_verified_watchlist.csv"


def main() -> int:
    if not SOURCE_RESULT.exists():
        raise FileNotFoundError(f"Cannot build verified watchlist; previous DataForSEO result is missing: {SOURCE_RESULT}")
    responses = json.loads(SOURCE_RESULT.read_text(encoding="utf-8"))
    if not isinstance(responses, list):
        responses = [responses]

    rows: list[dict[str, object]] = []
    seen: set[tuple[str, str, str]] = set()
    for response in responses:
        for task in response.get("tasks", []) or []:
            task_data = task.get("data") if isinstance(task.get("data"), dict) else {}
            if int(task.get("status_code") or 0) >= 40000:
                continue
            result = (task.get("result") or [{}])[0]
            if not isinstance(result, dict) or not result.get("items"):
                continue
            keyword = str(task_data.get("keyword") or result.get("title") or "").strip()
            location_name = str(task_data.get("location_name") or result.get("sub_title") or "").strip()
            language_name = str(task_data.get("language_name") or "Malay").strip()
            if not keyword or not location_name:
                continue
            key = (keyword.lower(), location_name.lower(), language_name.lower())
            if key in seen:
                continue
            seen.add(key)
            rows.append(
                {
                    "enabled": True,
                    "platform": "google_reviews",
                    "domain": "restaurant",
                    "city": location_name.split(",")[0],
                    "keyword": keyword,
                    "location_name": location_name,
                    "language_name": language_name,
                    "language_code": language_name[:2].lower(),
                    "depth": 30,
                    "sort_by": "newest",
                    "tag": "new_audit_like_2026_google_verified",
                    "place_id": "",
                    "cid": "",
                    "priority": 1,
                    "notes": "Verified from prior successful DataForSEO Google Reviews tasks.",
                }
            )
            if len(rows) >= 12:
                break
        if len(rows) >= 12:
            break

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUT, index=False, encoding="utf-8-sig")
    print(f"Verified Google Reviews watchlist rows: {len(rows)} -> {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
