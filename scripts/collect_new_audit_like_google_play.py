from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipelines.review_data import standardize_google_play, tag_languages

try:
    from google_play_scraper import Sort, reviews
except ImportError:  # pragma: no cover - dependency check
    Sort = None
    reviews = None


OUT_DIR = PROJECT_ROOT / "data" / "new_audit_like_2026"
TARGETS_PATH = OUT_DIR / "watchlists" / "google_play_targets.csv"
RAW_PATH = OUT_DIR / "raw" / "google_play_new_audit_like_raw.csv"
CANDIDATE_PATH = OUT_DIR / "candidates" / "google_play_new_audit_like_candidates.csv"


def _text(value: object) -> str:
    return str(value or "").strip()


def _load_existing_texts() -> set[str]:
    existing_paths = [
        PROJECT_ROOT / "data" / "processed" / "dashboard_dataset.csv",
        PROJECT_ROOT / "data" / "complaint_multilabel_round9_targeted_eval" / "train.csv",
        PROJECT_ROOT / "data" / "complaint_multilabel_round9_targeted_eval" / "val.csv",
        PROJECT_ROOT / "data" / "complaint_multilabel_round9_targeted_eval" / "test.csv",
        PROJECT_ROOT / "data" / "complaint_multilabel_round9_targeted_eval" / "natural_audit.csv",
    ]
    texts: set[str] = set()
    for path in existing_paths:
        if not path.exists():
            continue
        try:
            df = pd.read_csv(path)
        except Exception:
            continue
        text_col = "text" if "text" in df.columns else "review_text" if "review_text" in df.columns else None
        if not text_col:
            continue
        texts.update(df[text_col].dropna().astype(str).str.strip().str.lower().tolist())
    return texts


def _fetch_target(row: pd.Series, max_per_target: int) -> pd.DataFrame:
    if reviews is None or Sort is None:
        raise RuntimeError("google-play-scraper is not installed. Run: python -m pip install google-play-scraper")

    app_id = _text(row.get("app_id"))
    request_lang = _text(row.get("request_lang")) or "en"
    country = _text(row.get("country")) or "my"
    count = min(int(row.get("count") or max_per_target), max_per_target)

    result, _token = reviews(app_id, lang=request_lang, country=country, sort=Sort.NEWEST, count=count)
    df = pd.DataFrame(result)
    if df.empty:
        return df
    df = df.rename(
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
    df["platform"] = "google_play"
    df["item_name"] = app_id
    df["app_title"] = _text(row.get("app_title"))
    df["country"] = country.upper()
    df["lang_hint"] = request_lang
    df["source_file"] = f"new_audit_like_2026_google_play_{app_id}_{request_lang}"
    df["source_role"] = _text(row.get("source_role"))
    return df


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect new audit-like Google Play travel-service review candidates.")
    parser.add_argument("--targets", type=Path, default=TARGETS_PATH)
    parser.add_argument("--max-per-target", type=int, default=120)
    parser.add_argument("--include-priority-3", action="store_true")
    args = parser.parse_args(argv)

    if not args.targets.exists():
        raise FileNotFoundError(f"Target file not found: {args.targets}. Run scripts/prepare_new_audit_like_sources.py first.")

    targets = pd.read_csv(args.targets).fillna("")
    targets = targets[targets["enabled"].astype(str).str.lower().isin(["true", "1", "yes", "y"])]
    if not args.include_priority_3 and "priority" in targets.columns:
        targets = targets[pd.to_numeric(targets["priority"], errors="coerce").fillna(99) <= 2]
    if targets.empty:
        raise ValueError("No enabled Google Play targets are available.")

    frames: list[pd.DataFrame] = []
    failures: list[dict[str, str]] = []
    for _, row in targets.iterrows():
        try:
            frame = _fetch_target(row, args.max_per_target)
            if not frame.empty:
                frames.append(frame)
            print(f"Fetched {len(frame)} rows: {row.get('app_title')} / {row.get('request_lang')}")
        except Exception as exc:
            failures.append(
                {
                    "app_id": _text(row.get("app_id")),
                    "request_lang": _text(row.get("request_lang")),
                    "error": f"{exc.__class__.__name__}: {exc}",
                }
            )
            print(f"Failed: {row.get('app_id')} / {row.get('request_lang')} -> {exc}")

    OUT_DIR.joinpath("raw").mkdir(parents=True, exist_ok=True)
    OUT_DIR.joinpath("candidates").mkdir(parents=True, exist_ok=True)

    if not frames:
        pd.DataFrame(failures).to_csv(OUT_DIR / "raw" / "google_play_new_audit_like_failures.csv", index=False, encoding="utf-8-sig")
        print("No Google Play rows collected.")
        return 1

    raw = pd.concat(frames, ignore_index=True)
    raw.to_csv(RAW_PATH, index=False, encoding="utf-8-sig")

    standardized = standardize_google_play(raw)
    standardized = tag_languages(standardized, prefer_existing=False)
    standardized["candidate_source"] = "new_audit_like_2026_google_play"
    standardized["source_item"] = standardized["item_name"].astype(str)
    standardized["review_text"] = standardized["text"].astype(str)
    standardized["new_audit_candidate_id"] = [
        f"gp_{idx:05d}" for idx in range(1, len(standardized) + 1)
    ]

    existing_texts = _load_existing_texts()
    if existing_texts:
        before = len(standardized)
        standardized = standardized[
            ~standardized["text"].astype(str).str.strip().str.lower().isin(existing_texts)
        ].copy()
        print(f"Removed existing text duplicates: {before - len(standardized)}")

    standardized = standardized.drop_duplicates(subset=["platform", "text", "date"]).reset_index(drop=True)
    standardized.to_csv(CANDIDATE_PATH, index=False, encoding="utf-8-sig")
    if failures:
        pd.DataFrame(failures).to_csv(OUT_DIR / "raw" / "google_play_new_audit_like_failures.csv", index=False, encoding="utf-8-sig")

    print(f"Raw Google Play rows: {len(raw)} -> {RAW_PATH}")
    print(f"Candidate rows after standardization/dedupe: {len(standardized)} -> {CANDIDATE_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
