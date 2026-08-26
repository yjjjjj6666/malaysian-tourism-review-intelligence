from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_BOOTSTRAP_PATH = (
    PROJECT_ROOT / "data" / "processed" / "dashboard_dataset.csv"
    if (PROJECT_ROOT / "data" / "processed" / "dashboard_dataset.csv").exists()
    else PROJECT_ROOT / "results" / "app_reviews_master.csv"
)

from config import (
    DEFAULT_EXPERIMENT_END_DATE,
    DEFAULT_EXPERIMENT_START_DATE,
    EXPERIMENT_NOTEBOOK_PY,
    NOTEBOOK_RELATIVE_BASE_DATE,
    RAW_DATAFORSEO_CSV,
    RAW_DATAFORSEO_PARQUET,
    RAW_DATAFORSEO_RESULT_JSON,
    RAW_DATAFORSEO_TASK_POST_JSON,
    RAW_DATAFORSEO_TASK_READY_JSON,
    RAW_DATAFORSEO_WATCHLIST_TEMPLATE_CSV,
    RAW_GOOGLE_PLAY_CSV,
    RAW_GOOGLE_PLAY_PARQUET,
    RAW_MASTER_ALL_CSV,
    RAW_MASTER_ALL_PARQUET,
    RAW_TRIPADVISOR_DATAFORSEO_CSV,
    RAW_TRIPADVISOR_DATAFORSEO_PARQUET,
    RAW_TRIPADVISOR_DATAFORSEO_REVIEWS_RESULT_JSON,
    RAW_TRIPADVISOR_DATAFORSEO_REVIEWS_TASK_POST_JSON,
    RAW_TRIPADVISOR_DATAFORSEO_REVIEWS_TASK_READY_JSON,
    RAW_TRIPADVISOR_DATAFORSEO_SEARCH_RESULT_JSON,
    RAW_TRIPADVISOR_DATAFORSEO_SEARCH_TASK_POST_JSON,
    RAW_TRIPADVISOR_DATAFORSEO_SEARCH_TASK_READY_JSON,
    RAW_TRIPADVISOR_DATAFORSEO_WATCHLIST_CSV,
    RAW_TRIPADVISOR_CSV,
    RAW_TRIPADVISOR_PARQUET,
    ensure_phase1_dirs,
)
from pipelines.common import PipelineSpec, build_parser, print_spec
from pipelines.review_data import (
    bootstrap_from_app_reviews,
    build_dataforseo_watchlist_template,
    collect_google_play_reviews,
    combine_multisource,
    load_tripadvisor_backbone,
    normalize_dataforseo_google_reviews,
    normalize_dataforseo_tripadvisor_reviews,
    read_table,
    save_table,
    slice_platform,
    standardize_google_play,
    to_dataforseo_location_name,
    write_legacy_reference,
)


SPEC = PipelineSpec(
    name="01_ingest_reviews",
    description="Ingest raw review sources into the modular project layout.",
    notebook_sections=(
        "Cell 1-6: folder setup, Kaggle auth, Google Play collection, raw merge",
    ),
    inputs=(),
    outputs=(
        RAW_MASTER_ALL_CSV,
        RAW_GOOGLE_PLAY_CSV,
        RAW_DATAFORSEO_WATCHLIST_TEMPLATE_CSV,
        PROJECT_ROOT / "data" / "raw" / "legacy_notebook_reference.py",
    ),
)


def _normalize_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if pd.isna(value):
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _text(value: object) -> str:
    return str(value or "").strip()


def _normalize_dataforseo_language_name(value: object, default: str = "English") -> str:
    text = _text(value)
    normalized = text.lower()
    mapping = {
        "english": "English",
        "en": "English",
        "malay": "Malay",
        "ms": "Malay",
        "bahasa melayu": "Malay",
        "chinese": "Chinese (Simplified)",
        "zh": "Chinese (Simplified)",
        "zh-cn": "Chinese (Simplified)",
        "chinese simplified": "Chinese (Simplified)",
        "chinese (simplified)": "Chinese (Simplified)",
        "simplified chinese": "Chinese (Simplified)",
        "zh-tw": "Chinese (Traditional)",
        "chinese traditional": "Chinese (Traditional)",
        "chinese (traditional)": "Chinese (Traditional)",
        "traditional chinese": "Chinese (Traditional)",
    }
    return mapping.get(normalized, text or default)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_dataforseo_watchlist(
    watchlist_path: Path,
    default_language: str,
    default_depth: int,
    default_sort_by: str,
    default_tag: str,
    max_rows: int | None = None,
) -> list[dict[str, object]]:
    if not watchlist_path.exists():
        return []

    watchlist_df = read_table(watchlist_path).fillna("")
    if watchlist_df.empty:
        return []

    tasks: list[dict[str, object]] = []
    for _, row in watchlist_df.iterrows():
        enabled = _normalize_bool(row.get("enabled", True))
        if not enabled:
            continue

        keyword = _text(row.get("keyword"))
        location_name = _text(row.get("location_name"))
        place_id = _text(row.get("place_id"))
        cid = _text(row.get("cid"))
        if not keyword and not place_id and not cid:
            continue
        if keyword and not location_name and not place_id and not cid:
            continue

        depth_value = pd.to_numeric(row.get("depth"), errors="coerce")
        request_locale = _normalize_dataforseo_language_name(
            _text(row.get("suggested_request_locale")) or _text(row.get("language_name")) or default_language,
            default=default_language,
        )
        task = {
            "keyword": keyword or None,
            "location_name": to_dataforseo_location_name(location_name) if location_name else None,
            "language_name": request_locale or default_language,
            "depth": int(depth_value) if pd.notna(depth_value) else int(default_depth),
            "sort_by": _text(row.get("sort_by")) or default_sort_by,
            "tag": _text(row.get("tag")) or default_tag,
            "place_id": place_id or None,
            "cid": cid or None,
            "priority": 1,
        }
        tasks.append(task)
        if max_rows is not None and len(tasks) >= max_rows:
            break

    return tasks


def _load_tripadvisor_live_watchlist(
    watchlist_path: Path,
    default_depth: int,
    default_tag: str,
    max_rows: int | None = None,
) -> list[dict[str, object]]:
    if not watchlist_path.exists():
        return []

    watchlist_df = read_table(watchlist_path).fillna("")
    if watchlist_df.empty:
        return []

    tasks: list[dict[str, object]] = []
    for _, row in watchlist_df.iterrows():
        enabled = _normalize_bool(row.get("enabled", True))
        if not enabled:
            continue
        keyword = _text(row.get("keyword"))
        location_name = _text(row.get("location_name"))
        if not keyword or not location_name:
            continue
        tasks.append(
            {
                "keyword": keyword,
                "location_name": to_dataforseo_location_name(location_name),
                "depth": int(default_depth),
                "tag": _text(row.get("tag")) or default_tag,
            }
        )
        if max_rows is not None and len(tasks) >= max_rows:
            break
    return tasks


def _keyword_tokens(value: object) -> set[str]:
    return {token.lower() for token in _text(value).replace("&", " ").replace("-", " ").split() if token.strip()}


def _tripadvisor_search_score(item: dict[str, object], keyword: str, location_name: str) -> tuple[int, int, int, int]:
    title = _text(item.get("title"))
    category = _text(item.get("category")).lower()
    url_path = _text(item.get("url_path"))
    review_count_value = pd.to_numeric(item.get("reviews_count"), errors="coerce")
    review_count = int(review_count_value) if pd.notna(review_count_value) else 0
    keyword_tokens = _keyword_tokens(keyword)
    title_tokens = _keyword_tokens(title)
    token_overlap = len(keyword_tokens & title_tokens)
    location_text = location_name.lower()
    url_lower = url_path.lower()
    malaysia_hit = int("malaysia" in url_lower or "kuala_lumpur" in url_lower or "penang" in url_lower or "langkawi" in url_lower or "melaka" in url_lower)
    category_bonus = 1 if category in {"restaurant", "hotel", "attraction", "tour"} else 0
    location_bonus = 1 if any(token in url_lower for token in ["kuala_lumpur", "penang", "langkawi", "melaka", "selangor", "johor", "sabah", "sarawak"]) or "malaysia" in location_text else 0
    return (token_overlap, category_bonus, location_bonus + malaysia_hit, review_count)


def _select_tripadvisor_search_hit(search_response: dict[str, object]) -> dict[str, object] | None:
    for task in search_response.get("tasks", []) or []:
        task_data = task.get("data") if isinstance(task.get("data"), dict) else {}
        keyword = _text(task_data.get("keyword"))
        location_name = _text(task_data.get("location_name"))
        for result in task.get("result", []) or []:
            if not isinstance(result, dict):
                continue
            items = [item for item in (result.get("items") or []) if isinstance(item, dict)]
            if not items:
                continue
            best = sorted(
                items,
                key=lambda item: _tripadvisor_search_score(item, keyword, location_name),
                reverse=True,
            )[0]
            if _text(best.get("url_path")):
                return {
                    "keyword": keyword,
                    "location_name": location_name,
                    "title": _text(best.get("title")),
                    "category": _text(best.get("category")),
                    "url_path": _text(best.get("url_path")),
                    "reviews_count": int(pd.to_numeric(best.get("reviews_count"), errors="coerce") or 0),
                    "search_task_id": _text(task.get("id")),
                    "search_task_tag": _text(task.get("tag") or task_data.get("tag")),
                }
    return None


def main(argv: list[str] | None = None) -> int:
    ensure_phase1_dirs()
    parser = build_parser(SPEC)
    parser.add_argument("--tripadvisor-path", type=Path, help="Path to TripAdvisor_data_cleaned.csv")
    parser.add_argument("--google-play-raw-path", type=Path, help="Path to google_play_reviews_5y_raw csv/parquet")
    parser.add_argument(
        "--bootstrap-path",
        type=Path,
        default=DEFAULT_BOOTSTRAP_PATH,
        help="Fallback app asset path used when raw source files are unavailable.",
    )
    parser.add_argument(
        "--experiment-start-date",
        default=DEFAULT_EXPERIMENT_START_DATE,
        help="Inclusive experiment start date. Default: 2021-03-26",
    )
    parser.add_argument(
        "--experiment-end-date",
        default=DEFAULT_EXPERIMENT_END_DATE,
        help="Exclusive experiment end date. Default: 2026-03-27",
    )
    parser.add_argument(
        "--relative-base-date",
        default=NOTEBOOK_RELATIVE_BASE_DATE,
        help="Relative base date for TripAdvisor relative dates. Default: 2026-03-26",
    )
    parser.add_argument(
        "--fetch-google-play",
        action="store_true",
        help="Fetch Google Play reviews directly via google_play_scraper.",
    )
    parser.add_argument(
        "--google-play-app-ids",
        default="com.agoda.mobile.consumer",
        help="Comma-separated Google Play app ids for live fetching.",
    )
    parser.add_argument(
        "--request-langs",
        default="en,zh,ms",
        help="Comma-separated Google Play language hints for live fetching.",
    )
    parser.add_argument(
        "--google-play-country",
        default="my",
        help="Google Play country code for live fetching.",
    )
    parser.add_argument(
        "--max-google-play",
        type=int,
        default=5000,
        help="Max reviews per app/language when live fetching.",
    )
    parser.add_argument(
        "--fetch-dataforseo",
        action="store_true",
        help="Fetch Google Reviews via DataForSEO instead of local raw files.",
    )
    parser.add_argument("--dataforseo-keyword", help="Place keyword for DataForSEO Google Reviews task.")
    parser.add_argument("--dataforseo-location", help="Location name for DataForSEO Google Reviews task.")
    parser.add_argument(
        "--dataforseo-language",
        default="English",
        help="Language name passed to DataForSEO.",
    )
    parser.add_argument(
        "--dataforseo-existing-task-id",
        help="Reuse an already-posted DataForSEO Google Reviews task id instead of creating a new one.",
    )
    parser.add_argument(
        "--dataforseo-place-id",
        help="Google place_id for DataForSEO Google Reviews task.",
    )
    parser.add_argument(
        "--dataforseo-cid",
        help="Google cid for DataForSEO Google Reviews task.",
    )
    parser.add_argument(
        "--dataforseo-watchlist-path",
        type=Path,
        default=RAW_DATAFORSEO_WATCHLIST_TEMPLATE_CSV,
        help="CSV/xlsx/json watchlist of Google places to fetch via DataForSEO.",
    )
    parser.add_argument(
        "--dataforseo-depth",
        type=int,
        default=20,
        help="Review depth per DataForSEO place task.",
    )
    parser.add_argument(
        "--dataforseo-sort-by",
        default="newest",
        help="Optional DataForSEO sort mode for Google reviews tasks.",
    )
    parser.add_argument(
        "--dataforseo-tag",
        default="manual_fetch",
        help="Tag stored on the DataForSEO task.",
    )
    parser.add_argument(
        "--dataforseo-wait",
        action="store_true",
        help="Poll DataForSEO until the posted tasks are ready, then fetch and save the review results.",
    )
    parser.add_argument(
        "--dataforseo-poll-interval",
        type=int,
        default=30,
        help="Polling interval in seconds while waiting for DataForSEO tasks to finish.",
    )
    parser.add_argument(
        "--dataforseo-timeout",
        type=int,
        default=900,
        help="Maximum time in seconds to wait for DataForSEO tasks.",
    )
    parser.add_argument(
        "--dataforseo-max-watchlist-rows",
        type=int,
        default=3,
        help="Maximum enabled watchlist rows to post in one fetch run.",
    )
    parser.add_argument(
        "--fetch-dataforseo-tripadvisor",
        action="store_true",
        help="Fetch Tripadvisor live reviews via DataForSEO search and reviews endpoints.",
    )
    parser.add_argument(
        "--dataforseo-tripadvisor-watchlist-path",
        type=Path,
        default=RAW_TRIPADVISOR_DATAFORSEO_WATCHLIST_CSV,
        help="CSV/xlsx/json watchlist of Tripadvisor targets to fetch via DataForSEO.",
    )
    parser.add_argument(
        "--dataforseo-tripadvisor-depth",
        type=int,
        default=10,
        help="Review depth per Tripadvisor live review task.",
    )
    parser.add_argument(
        "--dataforseo-tripadvisor-sort-by",
        default="most_recent",
        help="Tripadvisor reviews sort mode.",
    )
    parser.add_argument(
        "--dataforseo-tripadvisor-max-watchlist-rows",
        type=int,
        default=5,
        help="Maximum enabled Tripadvisor watchlist rows to process in one fetch run.",
    )
    parser.add_argument(
        "--refresh-dataforseo-watchlist-template",
        action="store_true",
        help="Regenerate the candidate DataForSEO watchlist template from the current raw master seed.",
    )
    parser.add_argument(
        "--dataforseo-watchlist-top-n",
        type=int,
        default=20,
        help="How many candidate places to include when auto-generating the watchlist template.",
    )
    args = parser.parse_args(argv)

    print_spec(SPEC)

    legacy_ref = PROJECT_ROOT / "data" / "raw" / "legacy_notebook_reference.py"
    write_legacy_reference(EXPERIMENT_NOTEBOOK_PY, legacy_ref)
    print(f"Saved legacy notebook reference: {legacy_ref}")

    tripadvisor_df = None
    if args.tripadvisor_path and args.tripadvisor_path.exists():
        tripadvisor_df = load_tripadvisor_backbone(
            path=args.tripadvisor_path,
            experiment_start=args.experiment_start_date,
            experiment_end=args.experiment_end_date,
            relative_base=args.relative_base_date,
        )
        save_table(tripadvisor_df, RAW_TRIPADVISOR_CSV, RAW_TRIPADVISOR_PARQUET)
        print(f"Loaded TripAdvisor backbone rows: {len(tripadvisor_df)}")

    google_play_raw = None
    if args.google_play_raw_path and args.google_play_raw_path.exists():
        google_play_raw = read_table(args.google_play_raw_path)
        print(f"Loaded Google Play raw rows from file: {len(google_play_raw)}")
    elif args.fetch_google_play:
        google_play_raw = collect_google_play_reviews(
            app_ids=[item.strip() for item in args.google_play_app_ids.split(",") if item.strip()],
            request_langs=[item.strip() for item in args.request_langs.split(",") if item.strip()],
            country=args.google_play_country,
            max_n=args.max_google_play,
            since=args.experiment_start_date,
        )
        print(f"Fetched Google Play raw rows: {len(google_play_raw)}")

    google_play_df = pd.DataFrame()
    if google_play_raw is not None and not google_play_raw.empty:
        save_table(google_play_raw, RAW_GOOGLE_PLAY_CSV, RAW_GOOGLE_PLAY_PARQUET)
        google_play_df = standardize_google_play(google_play_raw)
        print(f"Standardized Google Play rows: {len(google_play_df)}")

    base_master_all_raw: pd.DataFrame
    if tripadvisor_df is not None or not google_play_df.empty:
        base_master_all_raw = combine_multisource(tripadvisor_df, google_play_df)
        source_mode = "raw source files"
    else:
        if not args.bootstrap_path.exists():
            raise FileNotFoundError(
                f"No source files were available and bootstrap path was missing: {args.bootstrap_path}"
            )
        base_master_all_raw = bootstrap_from_app_reviews(args.bootstrap_path)
        source_mode = "bootstrap from existing app asset"

        if google_play_df.empty:
            google_play_df = slice_platform(base_master_all_raw, "google_play")
            if not google_play_df.empty:
                save_table(google_play_df, RAW_GOOGLE_PLAY_CSV, RAW_GOOGLE_PLAY_PARQUET)

        if tripadvisor_df is None:
            tripadvisor_df = slice_platform(base_master_all_raw, "tripadvisor")
            if not tripadvisor_df.empty:
                save_table(tripadvisor_df, RAW_TRIPADVISOR_CSV, RAW_TRIPADVISOR_PARQUET)

    # Preserve already-exported live/dashboard rows when new source-specific fetches
    # are run incrementally, so expanding Google Play or one live source does not
    # silently discard previously merged DataForSEO or dashboard-only records.
    if source_mode == "raw source files" and args.bootstrap_path.exists():
        bootstrap_preserve_df = bootstrap_from_app_reviews(args.bootstrap_path)
        base_master_all_raw = combine_multisource(base_master_all_raw, bootstrap_preserve_df)
        source_mode = "raw source files + bootstrap preserve"

    watchlist_template = build_dataforseo_watchlist_template(
        base_master_all_raw,
        top_n=args.dataforseo_watchlist_top_n,
        default_language=args.dataforseo_language,
        default_depth=args.dataforseo_depth,
        default_sort_by=args.dataforseo_sort_by,
    )
    if args.refresh_dataforseo_watchlist_template or not args.dataforseo_watchlist_path.exists():
        watchlist_template.to_csv(args.dataforseo_watchlist_path, index=False)
        print(f"Saved DataForSEO watchlist template: {args.dataforseo_watchlist_path}")
    if not args.dataforseo_tripadvisor_watchlist_path.exists():
        watchlist_template.to_csv(args.dataforseo_tripadvisor_watchlist_path, index=False)
        print(f"Saved Tripadvisor live watchlist template: {args.dataforseo_tripadvisor_watchlist_path}")

    dataforseo_df = pd.DataFrame()
    if args.fetch_dataforseo:
        from dataforseo_client import DataForSEOClient
        from config import get_env

        client = DataForSEOClient(
            login=get_env("DATAFORSEO_LOGIN", required=True),
            password=get_env("DATAFORSEO_PASSWORD", required=True),
        )

        task_ids: list[str]
        if _text(args.dataforseo_existing_task_id):
            task_ids = [_text(args.dataforseo_existing_task_id)]
            print(f"Reusing existing DataForSEO task id: {task_ids[0]}")
        else:
            task_payloads: list[dict[str, object]] = []
            if args.dataforseo_keyword or args.dataforseo_place_id or args.dataforseo_cid:
                if args.dataforseo_keyword and not args.dataforseo_location and not args.dataforseo_place_id and not args.dataforseo_cid:
                    raise ValueError(
                        "--dataforseo-location is required when using --dataforseo-keyword without --dataforseo-place-id or --dataforseo-cid."
                    )
                task_payloads = [
                    {
                        "keyword": _text(args.dataforseo_keyword) or None,
                        "location_name": to_dataforseo_location_name(args.dataforseo_location) if _text(args.dataforseo_location) else None,
                        "language_name": _normalize_dataforseo_language_name(_text(args.dataforseo_language) or "English"),
                        "depth": int(args.dataforseo_depth),
                        "sort_by": _text(args.dataforseo_sort_by) or None,
                        "tag": _text(args.dataforseo_tag) or None,
                        "place_id": _text(args.dataforseo_place_id) or None,
                        "cid": _text(args.dataforseo_cid) or None,
                        "priority": 1,
                    }
                ]
            else:
                task_payloads = _load_dataforseo_watchlist(
                    watchlist_path=args.dataforseo_watchlist_path,
                    default_language=args.dataforseo_language,
                    default_depth=args.dataforseo_depth,
                    default_sort_by=args.dataforseo_sort_by,
                    default_tag=args.dataforseo_tag,
                    max_rows=args.dataforseo_max_watchlist_rows if args.dataforseo_max_watchlist_rows > 0 else None,
                )

            if not task_payloads:
                raise ValueError(
                    "No DataForSEO targets were available. Edit the watchlist template or pass --dataforseo-keyword/--dataforseo-location."
                )

            post_response = client.create_google_reviews_tasks(task_payloads)
            _write_json(RAW_DATAFORSEO_TASK_POST_JSON, post_response)
            task_ids = client.extract_task_ids(post_response)
            if not task_ids:
                raise RuntimeError(
                    f"DataForSEO rejected the posted tasks. Inspect {RAW_DATAFORSEO_TASK_POST_JSON} for details."
                )
            print(f"Created DataForSEO tasks: {len(task_ids)}")
            print(f"Task post response saved to: {RAW_DATAFORSEO_TASK_POST_JSON}")

        if args.dataforseo_wait:
            ready_ids, pending_ids, ready_response = client.wait_until_ready(
                task_ids,
                poll_interval_seconds=args.dataforseo_poll_interval,
                timeout_seconds=args.dataforseo_timeout,
            )
            if ready_response is not None:
                _write_json(RAW_DATAFORSEO_TASK_READY_JSON, ready_response)
                print(f"Latest tasks_ready response saved to: {RAW_DATAFORSEO_TASK_READY_JSON}")

            result_responses = [client.get_task_result(task_id) for task_id in ready_ids]
            if result_responses:
                _write_json(RAW_DATAFORSEO_RESULT_JSON, result_responses)
                dataforseo_df = normalize_dataforseo_google_reviews(result_responses)
                if not dataforseo_df.empty:
                    save_table(dataforseo_df, RAW_DATAFORSEO_CSV, RAW_DATAFORSEO_PARQUET)
                    print(f"Saved DataForSEO review rows: {len(dataforseo_df)}")
                    print(f"DataForSEO CSV: {RAW_DATAFORSEO_CSV}")
            if pending_ids:
                print(f"Pending DataForSEO task ids after timeout: {', '.join(pending_ids)}")
        else:
            print("DataForSEO tasks were posted without waiting for completion.")
            print("Re-run with --dataforseo-wait to fetch the ready task results into local raw files.")
    elif RAW_DATAFORSEO_CSV.exists():
        dataforseo_df = read_table(RAW_DATAFORSEO_CSV)
        print(f"Loaded existing DataForSEO review rows: {len(dataforseo_df)}")

    tripadvisor_live_df = pd.DataFrame()
    if args.fetch_dataforseo_tripadvisor:
        from dataforseo_client import DataForSEOClient
        from config import get_env

        client = DataForSEOClient(
            login=get_env("DATAFORSEO_LOGIN", required=True),
            password=get_env("DATAFORSEO_PASSWORD", required=True),
        )
        search_payloads = _load_tripadvisor_live_watchlist(
            watchlist_path=args.dataforseo_tripadvisor_watchlist_path,
            default_depth=10,
            default_tag="tripadvisor_live_search",
            max_rows=args.dataforseo_tripadvisor_max_watchlist_rows if args.dataforseo_tripadvisor_max_watchlist_rows > 0 else None,
        )
        if not search_payloads:
            raise ValueError(
                "No Tripadvisor live targets were available. Edit the Tripadvisor watchlist or rerun 12_prepare_multilingual_sources.py."
            )

        search_post_response = client.create_tripadvisor_search_tasks(search_payloads)
        _write_json(RAW_TRIPADVISOR_DATAFORSEO_SEARCH_TASK_POST_JSON, search_post_response)
        search_task_ids = client.extract_task_ids(search_post_response)
        if not search_task_ids:
            raise RuntimeError(
                f"Tripadvisor search tasks were rejected. Inspect {RAW_TRIPADVISOR_DATAFORSEO_SEARCH_TASK_POST_JSON} for details."
            )
        print(f"Created Tripadvisor search tasks: {len(search_task_ids)}")

        ready_search_ids, pending_search_ids, ready_search_response = client.wait_until_tripadvisor_search_ready(
            search_task_ids,
            poll_interval_seconds=args.dataforseo_poll_interval,
            timeout_seconds=args.dataforseo_timeout,
        )
        if ready_search_response is not None:
            _write_json(RAW_TRIPADVISOR_DATAFORSEO_SEARCH_TASK_READY_JSON, ready_search_response)

        search_result_responses = [client.get_tripadvisor_search_result(task_id) for task_id in ready_search_ids]
        if search_result_responses:
            _write_json(RAW_TRIPADVISOR_DATAFORSEO_SEARCH_RESULT_JSON, search_result_responses)
        selected_hits = [hit for hit in (_select_tripadvisor_search_hit(response) for response in search_result_responses) if hit]
        if pending_search_ids:
            print(f"Pending Tripadvisor search task ids after timeout: {', '.join(pending_search_ids)}")
        if not selected_hits:
            raise RuntimeError("Tripadvisor live search returned no usable url_path targets.")

        reviews_payloads = []
        for hit in selected_hits:
            reviews_payloads.append(
                {
                    "url_path": hit["url_path"],
                    "location_name": hit["location_name"],
                    "depth": int(args.dataforseo_tripadvisor_depth),
                    "sort_by": _text(args.dataforseo_tripadvisor_sort_by) or "most_recent",
                    "tag": _text(hit.get("search_task_tag")) or "tripadvisor_live_reviews",
                }
            )

        reviews_post_response = client.create_tripadvisor_reviews_tasks(reviews_payloads)
        _write_json(RAW_TRIPADVISOR_DATAFORSEO_REVIEWS_TASK_POST_JSON, reviews_post_response)
        review_task_ids = client.extract_task_ids(reviews_post_response)
        if not review_task_ids:
            raise RuntimeError(
                f"Tripadvisor review tasks were rejected. Inspect {RAW_TRIPADVISOR_DATAFORSEO_REVIEWS_TASK_POST_JSON} for details."
            )
        print(f"Created Tripadvisor review tasks: {len(review_task_ids)}")

        ready_review_ids, pending_review_ids, ready_review_response = client.wait_until_tripadvisor_reviews_ready(
            review_task_ids,
            poll_interval_seconds=args.dataforseo_poll_interval,
            timeout_seconds=args.dataforseo_timeout,
        )
        if ready_review_response is not None:
            _write_json(RAW_TRIPADVISOR_DATAFORSEO_REVIEWS_TASK_READY_JSON, ready_review_response)
        review_result_responses = [client.get_tripadvisor_reviews_result(task_id) for task_id in ready_review_ids]
        if review_result_responses:
            _write_json(RAW_TRIPADVISOR_DATAFORSEO_REVIEWS_RESULT_JSON, review_result_responses)
            tripadvisor_live_df = normalize_dataforseo_tripadvisor_reviews(review_result_responses)
            if not tripadvisor_live_df.empty:
                save_table(tripadvisor_live_df, RAW_TRIPADVISOR_DATAFORSEO_CSV, RAW_TRIPADVISOR_DATAFORSEO_PARQUET)
                print(f"Saved Tripadvisor live review rows: {len(tripadvisor_live_df)}")
                print(f"Tripadvisor live CSV: {RAW_TRIPADVISOR_DATAFORSEO_CSV}")
        if pending_review_ids:
            print(f"Pending Tripadvisor review task ids after timeout: {', '.join(pending_review_ids)}")
    elif RAW_TRIPADVISOR_DATAFORSEO_CSV.exists():
        tripadvisor_live_df = read_table(RAW_TRIPADVISOR_DATAFORSEO_CSV)
        print(f"Loaded existing Tripadvisor live review rows: {len(tripadvisor_live_df)}")

    merge_frames = [base_master_all_raw]
    if not dataforseo_df.empty:
        merge_frames.append(dataforseo_df)
    if not tripadvisor_live_df.empty:
        merge_frames.append(tripadvisor_live_df)
    master_all_raw = combine_multisource(*merge_frames) if len(merge_frames) > 1 else base_master_all_raw
    save_table(master_all_raw, RAW_MASTER_ALL_CSV, RAW_MASTER_ALL_PARQUET)
    print(f"Saved master_all_raw rows: {len(master_all_raw)}")
    print(f"Source mode: {source_mode}")
    print(f"Master raw CSV: {RAW_MASTER_ALL_CSV}")
    print(f"Master raw Parquet: {RAW_MASTER_ALL_PARQUET}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
