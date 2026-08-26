from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataforseo_client import DataForSEOClient
from pipelines.review_data import (
    normalize_dataforseo_google_reviews,
    normalize_dataforseo_tripadvisor_reviews,
    to_dataforseo_location_name,
)


OUT_DIR = PROJECT_ROOT / "data" / "new_audit_like_2026"
WATCHLIST_DIR = OUT_DIR / "watchlists"
PAYLOAD_DIR = OUT_DIR / "payloads"
RAW_DIR = OUT_DIR / "raw"
CANDIDATE_DIR = OUT_DIR / "candidates"


def _text(value: object) -> str:
    return str(value or "").strip()


def _bool(value: object) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def _read_watchlist(path: Path, max_rows: int | None) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Watchlist not found: {path}. Run scripts/prepare_new_audit_like_sources.py first.")
    df = pd.read_csv(path).fillna("")
    if "enabled" in df.columns:
        df = df[df["enabled"].map(_bool)]
    if "priority" in df.columns:
        df = df.sort_values(["priority", "domain", "city", "keyword"], ascending=[True, True, True, True])
    if max_rows and max_rows > 0:
        df = df.head(max_rows)
    if df.empty:
        raise ValueError(f"No enabled rows found in {path}")
    return df.reset_index(drop=True)


def _google_reviews_payloads(df: pd.DataFrame) -> list[dict[str, Any]]:
    payloads = []
    for _, row in df.iterrows():
        location_name = to_dataforseo_location_name(_text(row.get("location_name"))).replace(", ", ",")
        task: dict[str, Any] = {
            "keyword": _text(row.get("keyword")) or None,
            "location_name": location_name or None,
            "language_name": _text(row.get("language_name")) or "English",
            "depth": int(row.get("depth") or 30),
            "sort_by": _text(row.get("sort_by")) or "newest",
            "tag": _text(row.get("tag")) or "new_audit_like_2026_google_reviews",
            "priority": 1,
        }
        if _text(row.get("place_id")):
            task["place_id"] = _text(row.get("place_id"))
        if _text(row.get("cid")):
            task["cid"] = _text(row.get("cid"))
        payloads.append({key: value for key, value in task.items() if value not in ("", None)})
    return payloads


def _tripadvisor_search_payloads(df: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {
            "keyword": _text(row.get("keyword")),
            "location_name": to_dataforseo_location_name(_text(row.get("location_name")) or "Malaysia").replace(", ", ","),
            "depth": int(row.get("depth") or 30),
            "tag": _text(row.get("tag")) or "new_audit_like_2026_tripadvisor_search",
        }
        for _, row in df.iterrows()
    ]


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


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
            df = pd.read_csv(path, low_memory=False)
        except Exception:
            continue
        text_col = "text" if "text" in df.columns else "review_text" if "review_text" in df.columns else None
        if not text_col:
            continue
        texts.update(df[text_col].dropna().astype(str).str.strip().str.lower().tolist())
    return texts


def _extract_ready_task_ids(response: dict[str, Any]) -> list[str]:
    ids: list[str] = []
    for task in response.get("tasks", []) or []:
        for result in task.get("result", []) or []:
            task_id = result.get("id") if isinstance(result, dict) else None
            if task_id:
                ids.append(str(task_id))
    return sorted(set(ids))


def _wait_ready(fetcher, task_ids: list[str], poll_seconds: int, timeout_seconds: int) -> list[str]:
    pending = set(task_ids)
    deadline = time.time() + timeout_seconds
    ready: set[str] = set()
    while pending and time.time() < deadline:
        response = fetcher()
        latest = set(_extract_ready_task_ids(response))
        ready |= pending & latest
        pending -= latest
        if pending:
            time.sleep(poll_seconds)
    if pending:
        print(f"Pending after timeout: {sorted(pending)}")
    return sorted(ready)


def _select_tripadvisor_hits(search_responses: list[dict[str, Any]]) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    for response in search_responses:
        for task in response.get("tasks", []) or []:
            task_data = task.get("data") if isinstance(task.get("data"), dict) else {}
            task_location = _text(task_data.get("location_name"))
            task_tag = _text(task.get("tag") or task_data.get("tag"))
            for result in task.get("result", []) or []:
                items = result.get("items") if isinstance(result, dict) else []
                if not items:
                    continue
                sorted_items = sorted(
                    [item for item in items if isinstance(item, dict)],
                    key=lambda item: int(pd.to_numeric(item.get("reviews_count"), errors="coerce") or 0),
                    reverse=True,
                )
                if not sorted_items:
                    continue
                best = sorted_items[0]
                url_path = _text(best.get("url_path"))
                if url_path:
                    hits.append(
                        {
                            "url_path": url_path,
                            "location_name": task_location or "Malaysia",
                            "depth": 30,
                            "sort_by": "most_recent",
                            "tag": task_tag or "new_audit_like_2026_tripadvisor_reviews",
                        }
                    )
                break
    return hits


def _save_candidates(df: pd.DataFrame, path: Path, source_name: str) -> None:
    if df.empty:
        print(f"No normalized rows for {source_name}")
        return
    output = df.copy()
    existing_texts = _load_existing_texts()
    if existing_texts and "text" in output.columns:
        before = len(output)
        output = output[~output["text"].astype(str).str.strip().str.lower().isin(existing_texts)].copy()
        print(f"Removed existing text duplicates for {source_name}: {before - len(output)}")
    output = output.drop_duplicates(subset=["platform", "text", "date"]).reset_index(drop=True)
    if output.empty:
        print(f"No non-duplicate rows left for {source_name}")
        return
    output["candidate_source"] = source_name
    output["source_item"] = output["item_name"].astype(str)
    output["review_text"] = output["text"].astype(str)
    output["new_audit_candidate_id"] = [f"{source_name}_{idx:05d}" for idx in range(1, len(output) + 1)]
    output.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"Saved candidates: {len(output)} -> {path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect new audit-like candidates through DataForSEO.")
    parser.add_argument("--platform", choices=["google_reviews", "tripadvisor"], required=True)
    parser.add_argument("--watchlist", type=Path, help="Optional watchlist CSV path.")
    parser.add_argument("--max-rows", type=int, default=6, help="Max enabled watchlist rows to post.")
    parser.add_argument("--dry-run", action="store_true", help="Only write payload preview. This is the default safe mode unless --post is used.")
    parser.add_argument("--post", action="store_true", help="Actually post paid DataForSEO tasks.")
    parser.add_argument("--wait", action="store_true", help="Wait for results and write normalized candidate CSV.")
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--timeout-seconds", type=int, default=900)
    args = parser.parse_args(argv)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)
    PAYLOAD_DIR.mkdir(parents=True, exist_ok=True)

    if args.platform == "google_reviews":
        watchlist = _read_watchlist(args.watchlist or WATCHLIST_DIR / "google_reviews_watchlist.csv", args.max_rows)
        payloads = _google_reviews_payloads(watchlist)
        preview_path = PAYLOAD_DIR / "google_reviews_task_payload_active.json"
        _write_json(preview_path, payloads)
        print(f"Payload preview saved: {preview_path}")

        if args.dry_run or not args.post:
            print("Dry-run complete. Add --post --wait only when paid DataForSEO collection is intended.")
            return 0

        client = DataForSEOClient(os.getenv("DATAFORSEO_LOGIN", ""), os.getenv("DATAFORSEO_PASSWORD", ""))
        post_response = client.create_google_reviews_tasks(payloads)
        _write_json(RAW_DIR / "google_reviews_task_post_response.json", post_response)
        task_ids = client.extract_task_ids(post_response)
        print(f"Posted Google Reviews tasks: {len(task_ids)}")
        if args.wait:
            ready_ids = _wait_ready(client.get_task_ready_results, task_ids, args.poll_seconds, args.timeout_seconds)
            responses = [client.get_task_result(task_id) for task_id in ready_ids]
            _write_json(RAW_DIR / "google_reviews_task_results.json", responses)
            normalized = normalize_dataforseo_google_reviews(responses)
            normalized.to_csv(RAW_DIR / "google_reviews_new_audit_like_raw.csv", index=False, encoding="utf-8-sig")
            _save_candidates(
                normalized,
                CANDIDATE_DIR / "google_reviews_new_audit_like_candidates.csv",
                "google_reviews",
            )
        return 0

    watchlist = _read_watchlist(args.watchlist or WATCHLIST_DIR / "tripadvisor_watchlist.csv", args.max_rows)
    search_payloads = _tripadvisor_search_payloads(watchlist)
    preview_path = PAYLOAD_DIR / "tripadvisor_search_task_payload_active.json"
    _write_json(preview_path, search_payloads)
    print(f"Payload preview saved: {preview_path}")

    if args.dry_run or not args.post:
        print("Dry-run complete. Add --post --wait only when paid DataForSEO collection is intended.")
        return 0

    client = DataForSEOClient(os.getenv("DATAFORSEO_LOGIN", ""), os.getenv("DATAFORSEO_PASSWORD", ""))
    search_post = client.create_tripadvisor_search_tasks(search_payloads)
    _write_json(RAW_DIR / "tripadvisor_search_task_post_response.json", search_post)
    search_ids = client.extract_task_ids(search_post)
    print(f"Posted Tripadvisor search tasks: {len(search_ids)}")
    if not args.wait:
        return 0

    ready_search_ids = _wait_ready(client.get_tripadvisor_search_ready_results, search_ids, args.poll_seconds, args.timeout_seconds)
    search_responses = [client.get_tripadvisor_search_result(task_id) for task_id in ready_search_ids]
    _write_json(RAW_DIR / "tripadvisor_search_task_results.json", search_responses)
    review_payloads = _select_tripadvisor_hits(search_responses)
    _write_json(PAYLOAD_DIR / "tripadvisor_reviews_task_payload_active.json", review_payloads)
    if not review_payloads:
        raise RuntimeError("No usable Tripadvisor search hits found.")

    reviews_post = client.create_tripadvisor_reviews_tasks(review_payloads)
    _write_json(RAW_DIR / "tripadvisor_reviews_task_post_response.json", reviews_post)
    review_ids = client.extract_task_ids(reviews_post)
    print(f"Posted Tripadvisor review tasks: {len(review_ids)}")
    ready_review_ids = _wait_ready(client.get_tripadvisor_reviews_ready_results, review_ids, args.poll_seconds, args.timeout_seconds)
    review_responses = [client.get_tripadvisor_reviews_result(task_id) for task_id in ready_review_ids]
    _write_json(RAW_DIR / "tripadvisor_reviews_task_results.json", review_responses)
    normalized = normalize_dataforseo_tripadvisor_reviews(review_responses)
    normalized.to_csv(RAW_DIR / "tripadvisor_new_audit_like_raw.csv", index=False, encoding="utf-8-sig")
    _save_candidates(
        normalized,
        CANDIDATE_DIR / "tripadvisor_new_audit_like_candidates.csv",
        "tripadvisor",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
