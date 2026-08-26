from __future__ import annotations

import contextlib
import csv
import json
import joblib
import py_compile
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from complaint_state import classify_complaint_state, complaint_input_signature, stable_review_uid
from config import (
    CHINESE_MALAY_SOURCE_CATALOG_MD,
    DB_BACKEND,
    DB_PATH,
    DB_TARGET,
    MODELS_DIR,
    RAW_GOOGLE_PLAY_TRAVEL_APP_TARGETS_CSV,
)
from emotion_layer import split_weighted_clauses
from review_lab_analysis import build_clause_sentiment, build_theme_router, infer_theme_hybrid
from review_store import connect, database_exists, delete_missing_keys, initialize_database, load_table, query_table, upsert_dataframe
from time_intelligence import apply_time_window, compute_recent_theme_summary


ARTIFACT_DIR = Path(__file__).resolve().parent
BLACK_BOX_CSV = ARTIFACT_DIR / "black_box_test_cases.csv"
WHITE_BOX_CSV = ARTIFACT_DIR / "white_box_test_cases.csv"
INTEGRATION_CSV = ARTIFACT_DIR / "integration_test_cases.csv"
REGRESSION_CSV = ARTIFACT_DIR / "regression_test_cases.csv"
DATA_QUALITY_CSV = ARTIFACT_DIR / "data_quality_test_cases.csv"
PERFORMANCE_CSV = ARTIFACT_DIR / "performance_test_cases.csv"
COMPATIBILITY_CSV = ARTIFACT_DIR / "compatibility_test_cases.csv"
SUPERVISED_CSV = ARTIFACT_DIR / "supervised_model_test_cases.csv"
RESULTS_JSON = ARTIFACT_DIR / "test_execution_results.json"
REPORT_MD = ARTIFACT_DIR / "SOFTWARE_TEST_REPORT.md"
MANUAL_UAT_MD = ARTIFACT_DIR / "MANUAL_UAT_CHECKLIST.md"
STREAMLIT_LOG = ARTIFACT_DIR / "streamlit_smoke_output.txt"

LABEL_MAP = {0: "neg", 1: "neu", 2: "pos"}
THEME_RULES = {
    "Booking / Refund / Reservation problems": ["booking", "reservation", "refund", "cancel", "voucher", "ticket", "tempahan", "batal"],
    "Customer support / Complaint handling problems": ["customer service", "support", "hotline", "no response", "no reply", "客服", "aduan", "sokongan", "complaint", "投诉"],
    "Scam / Fake listing / Trust problems": ["scam", "fake", "fraud", "misleading", "骗局", "虚假", "tipu", "penipuan"],
    "Service quality / Staff attitude problems": ["rude", "staff", "attitude", "poor service", "waiter", "服务", "态度", "layanan"],
    "Cleanliness / Environment / Facility problems": ["dirty", "filthy", "unclean", "smell", "noise", "toilet", "bathroom", "卫生", "脏", "kotor", "busuk", "bising"],
    "Food quality / Dining problems": ["food", "meal", "dish", "restaurant", "breakfast", "晚餐", "食物", "makanan", "sedap"],
    "Technical / App / Payment problems": ["app", "payment", "login", "error", "bug", "button", "支付", "pembayaran"],
    "Pricing / Hidden charge / Overpricing problems": ["price", "pricing", "hidden fee", "overcharge", "expensive", "价格", "收费", "mahal", "caj"],
}


@dataclass
class TestCase:
    test_id: str
    category: str
    title: str
    objective: str
    input_summary: str
    expected_result: str


@dataclass
class TestExecution:
    test_id: str
    category: str
    title: str
    status: str
    duration_seconds: float
    details: str


_MODEL_CACHE: tuple[Path | None, object, object] | None = None
_THEME_ROUTER = None


def _write_case_csv(path: Path, cases: list[TestCase]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["test_id", "category", "title", "objective", "input_summary", "expected_result"],
        )
        writer.writeheader()
        for case in cases:
            writer.writerow(case.__dict__)


def _load_model_assets() -> tuple[Path | None, object, object]:
    global _MODEL_CACHE
    if _MODEL_CACHE is not None:
        return _MODEL_CACHE
    candidates = [
        MODELS_DIR / "mbert_main_v1",
        MODELS_DIR / "xlmr_main_v2",
        PROJECT_ROOT / "xlmr_main_v1",
    ]
    model_dir = next((path for path in candidates if path.exists()), None)
    if model_dir is None:
        _MODEL_CACHE = (None, None, None)
        return _MODEL_CACHE
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()
    _MODEL_CACHE = (model_dir, tokenizer, model)
    return _MODEL_CACHE


def _load_theme_router():
    global _THEME_ROUTER
    if _THEME_ROUTER is None:
        _THEME_ROUTER = build_theme_router(THEME_RULES)
    return _THEME_ROUTER


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _run_case(case: TestCase, fn: Callable[[], str]) -> TestExecution:
    started = time.perf_counter()
    try:
        details = fn()
        status = "PASS"
    except Exception as exc:  # noqa: BLE001
        details = f"{type(exc).__name__}: {exc}"
        status = "FAIL"
    duration = round(time.perf_counter() - started, 3)
    return TestExecution(
        test_id=case.test_id,
        category=case.category,
        title=case.title,
        status=status,
        duration_seconds=duration,
        details=details,
    )


def _pick_free_port() -> int:
    with contextlib.closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_http_200(url: str, timeout_seconds: int = 45) -> None:
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=5) as response:
                if response.status == 200:
                    return
        except Exception:
            time.sleep(1)
    raise RuntimeError(f"Timed out waiting for {url}")


def build_black_box_cases() -> list[TestCase]:
    return [
        TestCase(
            "BB-01",
            "black_box",
            "Positive review sentiment",
            "Check that a clearly positive English review is predicted as positive.",
            "Excellent service, very clean room, friendly staff, will come again.",
            "Sentiment should be pos.",
        ),
        TestCase(
            "BB-02",
            "black_box",
            "Code-mixed complaint sentiment",
            "Check clause-level aggregation on long mixed Chinese-English-Malay complaint text.",
            "Positive opening clause + dirty bathroom + mahu tukar hotel.",
            "Sentiment should be neg after clause aggregation.",
        ),
        TestCase(
            "BB-03",
            "black_box",
            "Complaint-state complaint case",
            "Check that a direct hygiene complaint is classified as complaint.",
            "The bathroom was dirty and I want to change hotel.",
            "Complaint state should be complaint.",
        ),
        TestCase(
            "BB-04",
            "black_box",
            "Complaint-state unresolved case",
            "Check that refund/support/no-response text is classified as unresolved_or_escalated.",
            "Refund still pending, support gave no response, still waiting.",
            "Complaint state should be unresolved_or_escalated.",
        ),
        TestCase(
            "BB-05",
            "black_box",
            "Theme routing cleanliness",
            "Check that a hygiene-focused complaint routes to the cleanliness broad theme.",
            "Dirty bathroom, kotor room, poor hygiene complaint.",
            "Top theme should be Cleanliness / Environment / Facility problems.",
        ),
        TestCase(
            "BB-06",
            "black_box",
            "Empty review robustness",
            "Check that empty or whitespace-only input does not crash the clause sentiment layer.",
            "Whitespace-only review text.",
            "System should return a safe neutral fallback instead of raising an exception.",
        ),
        TestCase(
            "BB-07",
            "black_box",
            "Emoji and noisy complaint robustness",
            "Check that noisy emoji-heavy complaint text still returns a valid sentiment result.",
            "Emoji-heavy short complaint with refund wording.",
            "System should return a valid label and clause breakdown without crashing.",
        ),
    ]


def build_white_box_cases() -> list[TestCase]:
    return [
        TestCase(
            "WB-01",
            "white_box",
            "Clause splitter weighting",
            "Verify contrastive connectors raise the weight of the following clause.",
            "good room but dirty bathroom",
            "Second clause weight should be higher than the first.",
        ),
        TestCase(
            "WB-02",
            "white_box",
            "Stable UID determinism",
            "Verify stable_review_uid returns the same hash for identical rows.",
            "Two identical review dictionaries",
            "UID hashes should match.",
        ),
        TestCase(
            "WB-03",
            "white_box",
            "Input signature sensitivity",
            "Verify complaint_input_signature changes when review text changes.",
            "Same review metadata but different text",
            "Input signatures should differ.",
        ),
        TestCase(
            "WB-04",
            "white_box",
            "Time window filtering",
            "Verify apply_time_window keeps only rows inside the chosen 90-day window.",
            "Sample dates across 2025-12 to 2026-04 with reference 2026-04-08",
            "Only rows in the recent 90-day range should remain.",
        ),
        TestCase(
            "WB-05",
            "white_box",
            "Non-actionable theme exclusion",
            "Verify compute_recent_theme_summary excludes Outlier / Mixed buckets.",
            "Sample rows containing actionable theme and Outlier / Mixed",
            "Summary should not contain Outlier / Mixed.",
        ),
        TestCase(
            "WB-06",
            "white_box",
            "SQLite upsert and deletion",
            "Verify upsert_dataframe updates rows and delete_missing_keys removes stale rows.",
            "Temporary SQLite table with two rows then one retained row",
            "Database should end with one updated row.",
        ),
    ]


def build_integration_cases() -> list[TestCase]:
    return [
        TestCase(
            "IT-01",
            "integration",
            "Production database availability",
            "Verify the configured production database exists and key tables contain data.",
            "Configured DB target",
            "Database should exist and core tables should be non-empty.",
        ),
        TestCase(
            "IT-02",
            "integration",
            "Dashboard source coverage",
            "Verify the processed dashboard dataset contains the three active platform sources.",
            "dashboard_dataset.csv platform distribution",
            "tripadvisor, google_play, and google_reviews should all be present.",
        ),
        TestCase(
            "IT-03",
            "integration",
            "Streamlit smoke test",
            "Verify the upgraded app starts and responds with HTTP 200 in headless mode.",
            "app_upgrade.py via streamlit run",
            "Local smoke test should return HTTP 200.",
        ),
        TestCase(
            "IT-04",
            "integration",
            "End-to-end export and database consistency",
            "Verify dashboard rows, enriched export rows, and database core table counts stay aligned in the frozen package.",
            "dashboard_dataset.csv + upgrade_app_reviews_enriched.csv + SQLite tables",
            "Core export and database row counts should stay aligned with the dashboard snapshot.",
        ),
    ]


def build_regression_cases() -> list[TestCase]:
    return [
        TestCase(
            "RG-01",
            "regression",
            "Complaint-state evaluation threshold",
            "Verify the manually reviewed complaint-state evaluation still stays above the target threshold.",
            "results/complaint_state_eval_summary.csv",
            "Accuracy and Macro-F1 should both be at least 0.90.",
        ),
        TestCase(
            "RG-02",
            "regression",
            "Actionable theme outputs stay clean",
            "Verify exported user-facing theme tables do not reintroduce Outlier / Mixed or similar non-actionable buckets.",
            "upgrade_theme_recent_summary.csv + upgrade_governance_theme_summary.csv",
            "No non-actionable theme bucket should appear.",
        ),
        TestCase(
            "RG-03",
            "regression",
            "Page manifest coverage",
            "Verify the final page manifest still declares the four upgraded pages and custom date support.",
            "results/final_page_manifest.json",
            "Manifest should list four pages and support custom dates.",
        ),
        TestCase(
            "RG-04",
            "regression",
            "Place-based platform support",
            "Verify place-based scope still includes both Tripadvisor and Google Reviews after prior bug fixes.",
            "dashboard_dataset.csv filtered to place-based sources",
            "tripadvisor and google_reviews should both remain available.",
        ),
        TestCase(
            "RG-05",
            "regression",
            "Chinese/Malay source assets exist",
            "Verify the new source-expansion catalog and Google Play target list were generated after the multilingual source upgrade.",
            "results/chinese_malay_source_catalog.md + data/raw/google_play_travel_app_targets.csv",
            "Both source-expansion artifacts should exist and be non-empty.",
        ),
        TestCase(
            "RG-06",
            "regression",
            "Theme-routing review pack exists",
            "Verify the formal theme-routing evaluation sample and manual review template are present for supervisor review.",
            "results/eval/theme_routing_eval_sample.csv + guide + manual review template",
            "Evaluation pack should exist, be non-empty, and cover multiple themes.",
        ),
    ]


def build_data_quality_cases() -> list[TestCase]:
    return [
        TestCase(
            "DQ-01",
            "data_quality",
            "Dashboard row consistency",
            "Verify dashboard dataset and enriched export row counts remain aligned.",
            "dashboard_dataset.csv + upgrade_app_reviews_enriched.csv",
            "Both row counts should match.",
        ),
        TestCase(
            "DQ-02",
            "data_quality",
            "Required column presence",
            "Verify key analytical columns exist in the dashboard dataset.",
            "platform, date, text, rating, final_lang, label",
            "All required columns should exist.",
        ),
        TestCase(
            "DQ-03",
            "data_quality",
            "Date parse integrity",
            "Verify dashboard date parsing success rate remains effectively complete.",
            "dashboard_dataset.csv date column",
            "Date parse rate should be at least 0.99.",
        ),
        TestCase(
            "DQ-04",
            "data_quality",
            "Language coverage",
            "Verify multilingual coverage still includes English, Malay, Chinese, and mixed-language rows.",
            "dashboard_dataset.csv final_lang",
            "en, ms, zh, and mixed should all be present.",
        ),
        TestCase(
            "DQ-05",
            "data_quality",
            "Platform coverage",
            "Verify the active sources still include the three expected platforms.",
            "dashboard_dataset.csv platform",
            "google_play, tripadvisor, and google_reviews should all be present.",
        ),
        TestCase(
            "DQ-06",
            "data_quality",
            "Google Play source diversity",
            "Verify the expanded Google Play travel-app source set is no longer limited to Agoda only.",
            "dashboard_dataset.csv google_play item_name distribution",
            "At least three distinct Google Play app ids should be present, including one non-Agoda travel app.",
        ),
    ]


def build_performance_cases() -> list[TestCase]:
    return [
        TestCase(
            "PF-01",
            "performance",
            "Warm clause sentiment latency",
            "Measure the latency of one warm clause-level sentiment inference.",
            "One code-mixed review after model load",
            "Warm inference should finish within 10 seconds.",
        ),
        TestCase(
            "PF-02",
            "performance",
            "Theme router build latency",
            "Measure the latency of building the lightweight semantic theme router.",
            "Historical negative theme examples",
            "Theme router build should finish within 30 seconds.",
        ),
        TestCase(
            "PF-03",
            "performance",
            "Production database read latency",
            "Measure the latency of loading a key production table from the active database backend.",
            "raw_reviews from configured DB target",
            "Table read should finish within 5 seconds.",
        ),
        TestCase(
            "PF-04",
            "performance",
            "Streamlit startup latency",
            "Measure time-to-HTTP-200 for the upgraded app in headless mode.",
            "app_upgrade.py via streamlit run",
            "Startup should succeed within 60 seconds.",
        ),
    ]


def build_compatibility_cases() -> list[TestCase]:
    return [
        TestCase(
            "CP-01",
            "compatibility",
            "Core Python compile check",
            "Verify the main upgraded Python files compile successfully.",
            "app_upgrade.py + key logic modules + pipeline 09/10",
            "All selected files should compile without syntax errors.",
        ),
        TestCase(
            "CP-02",
            "compatibility",
            "Environment template presence",
            "Verify env.example exists and includes DataForSEO and database placeholder keys.",
            "env.example",
            "Template should contain DataForSEO and database placeholders.",
        ),
        TestCase(
            "CP-03",
            "compatibility",
            "No hardcoded DataForSEO secret in repo files",
            "Scan text files for obvious DataForSEO credential assignment patterns.",
            "project text files",
            "No hardcoded login/password literal should be found.",
        ),
        TestCase(
            "CP-04",
            "compatibility",
            "Operational refresh runner presence",
            "Verify the scheduler-ready refresh runner exists and compiles.",
            "pipelines/11_operational_refresh.py + ops/run_operational_refresh.ps1",
            "Runner should compile and wrapper script should exist.",
        ),
    ]


def build_supervised_cases() -> list[TestCase]:
    return [
        TestCase(
            "SM-01",
            "supervised_models",
            "Complaint-state supervised artifact quality",
            "Verify the reviewed complaint-state supervised model artifacts exist and remain above the agreed sanity threshold.",
            "models/complaint_state_supervised_linear_svc.joblib + results/complaint_state_supervised_metrics.json",
            "Artifacts should exist and complaint-state Macro-F1 should be at least 0.68.",
        ),
        TestCase(
            "SM-02",
            "supervised_models",
            "Theme-routing supervised artifact quality",
            "Verify the reviewed supervised theme-routing model artifacts exist and remain above the agreed sanity threshold.",
            "models/theme_routing_supervised_linear_svc.joblib + results/theme_routing_supervised_metrics.json",
            "Artifacts should exist and theme-routing Macro-F1 should be at least 0.68.",
        ),
        TestCase(
            "SM-03",
            "supervised_models",
            "Supervised inference sanity check",
            "Verify the supervised heads produce a plausible cleanliness complaint result on a mixed-language hygiene complaint.",
            "dirty bathroom + kotor room + mahu tukar hotel",
            "Theme should route to cleanliness and complaint-state should be complaint or unresolved_or_escalated.",
        ),
    ]


def run_black_box_cases(cases: list[TestCase]) -> list[TestExecution]:
    model_dir, tokenizer, model = _load_model_assets()
    router = _load_theme_router()
    executions: list[TestExecution] = []

    def bb01() -> str:
        text = "Excellent service, very clean room, friendly staff, and I will come again."
        result = build_clause_sentiment(text, tokenizer, model, LABEL_MAP)
        _assert(result["sentiment_label"] == "pos", f"Expected pos, got {result['sentiment_label']}")
        return f"sentiment={result['sentiment_label']} probs=({result['neg_prob']},{result['neu_prob']},{result['pos_prob']}) model={model_dir}"

    def bb02() -> str:
        text = (
            "The room looked fine at first, but the bathroom was dirty. "
            "Saya rasa hotel ini sangat kotor dan saya mahu tukar hotel jika boleh. "
            "我觉得如果可以我就会换酒店，而且前台也没有认真处理投诉。"
        )
        result = build_clause_sentiment(text, tokenizer, model, LABEL_MAP)
        _assert(result["sentiment_label"] == "neg", f"Expected neg, got {result['sentiment_label']}")
        _assert(len(result["clause_breakdown"]) >= 2, "Expected multiple clauses in clause breakdown.")
        return f"sentiment={result['sentiment_label']} clauses={len(result['clause_breakdown'])}"

    def bb03() -> str:
        result = classify_complaint_state(
            "The bathroom was dirty and I want to change hotel.",
            sentiment_label="neg",
            broad_theme="Cleanliness / Environment / Facility problems",
        )
        _assert(result["complaint_state"] == "complaint", f"Expected complaint, got {result['complaint_state']}")
        return f"state={result['complaint_state']} complaint_score={result['complaint_score']}"

    def bb04() -> str:
        result = classify_complaint_state(
            "My refund is still pending, support gave no response, and I am still waiting.",
            sentiment_label="neg",
            broad_theme="Customer support / Complaint handling problems",
        )
        _assert(
            result["complaint_state"] == "unresolved_or_escalated",
            f"Expected unresolved_or_escalated, got {result['complaint_state']}",
        )
        return (
            f"state={result['complaint_state']} unresolved_score={result['unresolved_score']} "
            f"escalation_score={result['escalation_score']}"
        )

    def bb05() -> str:
        text = "The bathroom was dirty, the room was kotor, and the hygiene complaint was serious."
        theme_name, score_df = infer_theme_hybrid(text, THEME_RULES, router)
        expected = "Cleanliness / Environment / Facility problems"
        _assert(theme_name == expected, f"Expected {expected}, got {theme_name}")
        top = score_df.iloc[0].to_dict()
        return f"theme={theme_name} hybrid_score={top.get('hybrid_score')}"

    def bb06() -> str:
        result = build_clause_sentiment("   ", tokenizer, model, LABEL_MAP)
        _assert(result["sentiment_label"] == "neu", f"Expected safe neutral fallback, got {result['sentiment_label']}")
        _assert(
            str(result.get("prediction_source", "")).startswith("fallback_empty"),
            f"Expected empty-text fallback source, got {result.get('prediction_source')}",
        )
        _assert(len(result["clause_breakdown"]) == 1, "Expected a single fallback clause row.")
        return f"sentiment={result['sentiment_label']} source={result['prediction_source']}"

    def bb07() -> str:
        text = "🙂🙂 terrible app 😡 refund???"
        result = build_clause_sentiment(text, tokenizer, model, LABEL_MAP)
        _assert(result["sentiment_label"] in {"neg", "neu", "pos"}, f"Unexpected label: {result['sentiment_label']}")
        _assert(len(result["clause_breakdown"]) >= 1, "Expected at least one clause row for noisy text.")
        return f"sentiment={result['sentiment_label']} clauses={len(result['clause_breakdown'])}"

    funcs = [bb01, bb02, bb03, bb04, bb05, bb06, bb07]
    for case, fn in zip(cases, funcs, strict=True):
        executions.append(_run_case(case, fn))
    return executions


def run_white_box_cases(cases: list[TestCase]) -> list[TestExecution]:
    executions: list[TestExecution] = []

    def wb01() -> str:
        clauses = split_weighted_clauses("The room is good but the bathroom is dirty")
        _assert(len(clauses) >= 2, "Expected at least two clauses.")
        _assert(clauses[1][1] > clauses[0][1], f"Expected higher post-contrast weight, got {clauses}")
        return f"clauses={clauses}"

    def wb02() -> str:
        row = {
            "platform": "tripadvisor",
            "item_name": "Demo Hotel",
            "source_review_id": "abc123",
            "date": "2026-04-01",
            "text": "Very clean and friendly.",
        }
        first = stable_review_uid(row)
        second = stable_review_uid(row)
        _assert(first == second, "Stable review UID should be deterministic.")
        return f"uid={first}"

    def wb03() -> str:
        base_row = {
            "platform": "tripadvisor",
            "item_name": "Demo Hotel",
            "source_review_id": "abc123",
            "date": "2026-04-01",
            "text": "Very clean and friendly.",
            "label": "pos",
            "rating": 5,
            "broad_theme": "",
            "reply_text": "",
            "reply_date": "",
        }
        changed_row = dict(base_row)
        changed_row["text"] = "Bathroom was dirty and support was rude."
        first = complaint_input_signature(base_row)
        second = complaint_input_signature(changed_row)
        _assert(first != second, "Input signature should change when the text changes.")
        return f"signature_1={first} signature_2={second}"

    def wb04() -> str:
        df = pd.DataFrame(
            {
                "date": ["2025-12-01", "2026-03-01", "2026-04-05"],
                "value": [1, 2, 3],
            }
        )
        filtered = apply_time_window(df, preset="90d", reference_date="2026-04-08")
        _assert(len(filtered) == 2, f"Expected 2 rows, got {len(filtered)}")
        return f"remaining_dates={filtered['date'].dt.strftime('%Y-%m-%d').tolist()}"

    def wb05() -> str:
        df = pd.DataFrame(
            {
                "date": ["2026-03-20", "2026-03-21", "2026-03-22"],
                "complaint_state": ["complaint", "complaint", "complaint"],
                "broad_theme": ["Outlier / Mixed", "Cleanliness / Environment / Facility problems", "Outlier / Mixed"],
            }
        )
        summary = compute_recent_theme_summary(df, reference_date="2026-04-08", recent_days=90)
        themes = summary["broad_theme"].astype(str).tolist() if not summary.empty else []
        _assert("Outlier / Mixed" not in themes, f"Outlier / Mixed should be excluded, got {themes}")
        _assert(
            "Cleanliness / Environment / Facility problems" in themes,
            f"Expected actionable theme in summary, got {themes}",
        )
        return f"themes={themes}"

    def wb06() -> str:
        with tempfile.TemporaryDirectory(dir=ARTIFACT_DIR) as temp_dir:
            temp_db = Path(temp_dir) / "temp_test.db"
            initialize_database(temp_db)
            with connect(temp_db) as conn:
                initial = pd.DataFrame(
                    [
                        {"review_uid": "uid-1", "sentiment_label": "neg", "neg_prob": 0.9, "neu_prob": 0.05, "pos_prob": 0.05, "prediction_source": "test"},
                        {"review_uid": "uid-2", "sentiment_label": "pos", "neg_prob": 0.05, "neu_prob": 0.05, "pos_prob": 0.9, "prediction_source": "test"},
                    ]
                )
                upsert_dataframe(conn, "sentiment_predictions", initial, key_columns=["review_uid"])

                update = pd.DataFrame(
                    [
                        {"review_uid": "uid-1", "sentiment_label": "neu", "neg_prob": 0.2, "neu_prob": 0.7, "pos_prob": 0.1, "prediction_source": "updated"},
                    ]
                )
                upsert_dataframe(conn, "sentiment_predictions", update, key_columns=["review_uid"])
                delete_missing_keys(conn, "sentiment_predictions", "review_uid", ["uid-1"])

            loaded = load_table(temp_db, "sentiment_predictions")
            _assert(len(loaded) == 1, f"Expected 1 row after deletion, got {len(loaded)}")
            _assert(str(loaded.iloc[0]["sentiment_label"]) == "neu", "Expected updated sentiment_label to persist.")
            return loaded.to_dict(orient="records")[0].__repr__()

    funcs = [wb01, wb02, wb03, wb04, wb05, wb06]
    for case, fn in zip(cases, funcs, strict=True):
        executions.append(_run_case(case, fn))
    return executions


def run_integration_cases(cases: list[TestCase]) -> list[TestExecution]:
    executions: list[TestExecution] = []

    def it01() -> str:
        _assert(database_exists(DB_TARGET), f"Database target not available: {DB_TARGET}")
        required = [
            "raw_reviews",
            "processed_reviews",
            "sentiment_predictions",
            "theme_predictions",
            "complaint_state_predictions",
        ]
        counts = {}
        for table in required:
            df = query_table(DB_TARGET, f"SELECT * FROM {table} LIMIT 1")
            _assert(not df.empty, f"Expected rows in {table}, got 0")
            counts[table] = len(df)
        return f"db_backend={DB_BACKEND} db_target={DB_TARGET} core_tables_ok={required}"

    def it02() -> str:
        path = PROJECT_ROOT / "data" / "processed" / "dashboard_dataset.csv"
        _assert(path.exists(), f"Missing dashboard dataset: {path}")
        df = pd.read_csv(path)
        counts = df["platform"].astype(str).value_counts().to_dict()
        for platform in ["tripadvisor", "google_play", "google_reviews"]:
            _assert(counts.get(platform, 0) > 0, f"Expected platform rows for {platform}, got {counts.get(platform, 0)}")
        return f"platform_counts={counts}"

    def it03() -> str:
        python_exe = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
        _assert(python_exe.exists(), f"Missing project Python executable: {python_exe}")
        port = _pick_free_port()
        started = time.perf_counter()
        command = [
            str(python_exe),
            "-m",
            "streamlit",
            "run",
            str(PROJECT_ROOT / "app_upgrade.py"),
            "--server.headless",
            "true",
            "--server.port",
            str(port),
            "--browser.gatherUsageStats",
            "false",
        ]
        process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        try:
            _wait_for_http_200(f"http://127.0.0.1:{port}", timeout_seconds=60)
            startup_seconds = round(time.perf_counter() - started, 3)
            STREAMLIT_LOG.write_text(f"streamlit_ok http://127.0.0.1:{port} startup_seconds={startup_seconds}", encoding="utf-8")
            return f"streamlit_ok http://127.0.0.1:{port} startup_seconds={startup_seconds}"
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()

    def it04() -> str:
        dashboard = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "dashboard_dataset.csv")
        enriched = pd.read_csv(PROJECT_ROOT / "results" / "upgrade_app_reviews_enriched.csv")
        _assert(len(dashboard) == len(enriched), f"Dashboard/export mismatch: {len(dashboard)} vs {len(enriched)}")

        table_counts = {}
        for table in ["raw_reviews", "processed_reviews", "sentiment_predictions", "theme_predictions", "complaint_state_predictions"]:
            count_df = query_table(DB_TARGET, f"SELECT COUNT(*) AS c FROM {table}")
            table_counts[table] = int(count_df.iloc[0]["c"])
            _assert(
                table_counts[table] == len(dashboard),
                f"Expected {table} count {len(dashboard)}, got {table_counts[table]}",
            )

        for path in [
            PROJECT_ROOT / "results" / "upgrade_export_manifest.json",
            PROJECT_ROOT / "results" / "final_page_manifest.json",
        ]:
            _assert(path.exists(), f"Missing manifest: {path}")

        return f"dashboard_rows={len(dashboard)} table_counts={table_counts}"

    funcs = [it01, it02, it03, it04]
    for case, fn in zip(cases, funcs, strict=True):
        executions.append(_run_case(case, fn))
    return executions


def run_regression_cases(cases: list[TestCase]) -> list[TestExecution]:
    executions: list[TestExecution] = []

    def rg01() -> str:
        path = PROJECT_ROOT / "results" / "complaint_state_eval_summary.csv"
        _assert(path.exists(), f"Missing file: {path}")
        df = pd.read_csv(path)
        metrics = dict(zip(df["metric"].astype(str), df["value"]))
        accuracy = float(metrics["accuracy"])
        macro_f1 = float(metrics["macro_f1"])
        _assert(accuracy >= 0.90, f"Accuracy below threshold: {accuracy}")
        _assert(macro_f1 >= 0.90, f"Macro-F1 below threshold: {macro_f1}")
        return f"accuracy={accuracy} macro_f1={macro_f1}"

    def rg02() -> str:
        non_actionable = {"outlier / mixed", "unassigned", "none", "nan", ""}
        checked = {}
        for name in ["upgrade_theme_recent_summary.csv", "upgrade_governance_theme_summary.csv"]:
            path = PROJECT_ROOT / "results" / name
            _assert(path.exists(), f"Missing file: {path}")
            df = pd.read_csv(path)
            themes = [str(value).strip().lower() for value in df.get("broad_theme", pd.Series(dtype=object)).tolist()]
            bad = [theme for theme in themes if theme in non_actionable]
            _assert(not bad, f"Found non-actionable themes in {name}: {bad}")
            checked[name] = len(df)
        return f"checked={checked}"

    def rg03() -> str:
        path = PROJECT_ROOT / "results" / "final_page_manifest.json"
        _assert(path.exists(), f"Missing file: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        pages = payload.get("page_states", [])
        _assert(len(pages) == 4, f"Expected 4 page states, got {len(pages)}")
        for page in pages:
            modes = page.get("supported_time_modes", [])
            _assert("Use custom dates" in modes, f"Custom date mode missing in page state: {page}")
        return f"pages={[page.get('page') for page in pages]}"

    def rg04() -> str:
        path = PROJECT_ROOT / "data" / "processed" / "dashboard_dataset.csv"
        df = pd.read_csv(path)
        place_df = df[df["platform"].astype(str).isin(["tripadvisor", "google_reviews"])].copy()
        place_df = place_df[place_df["item_name"].astype(str).str.strip().ne("")]
        counts = place_df["platform"].astype(str).value_counts().to_dict()
        _assert(counts.get("tripadvisor", 0) > 0, f"Missing tripadvisor in place scope: {counts}")
        _assert(counts.get("google_reviews", 0) > 0, f"Missing google_reviews in place scope: {counts}")
        return f"place_platform_counts={counts}"

    def rg05() -> str:
        _assert(CHINESE_MALAY_SOURCE_CATALOG_MD.exists(), f"Missing source catalog: {CHINESE_MALAY_SOURCE_CATALOG_MD}")
        _assert(RAW_GOOGLE_PLAY_TRAVEL_APP_TARGETS_CSV.exists(), f"Missing travel app targets: {RAW_GOOGLE_PLAY_TRAVEL_APP_TARGETS_CSV}")
        catalog_text = CHINESE_MALAY_SOURCE_CATALOG_MD.read_text(encoding="utf-8")
        _assert("Google Play Priority Apps" in catalog_text, "Source catalog missing Google Play priority section.")
        targets = pd.read_csv(RAW_GOOGLE_PLAY_TRAVEL_APP_TARGETS_CSV)
        _assert(len(targets) >= 5, f"Expected at least 5 travel app targets, got {len(targets)}")
        return f"source_catalog_ok targets={len(targets)}"

    def rg06() -> str:
        sample_path = PROJECT_ROOT / "results" / "eval" / "theme_routing_eval_sample.csv"
        template_path = PROJECT_ROOT / "results" / "eval" / "theme_routing_eval_manual_review_template.csv"
        guide_path = PROJECT_ROOT / "results" / "eval" / "theme_routing_eval_review_guide.md"
        for path in [sample_path, template_path, guide_path]:
            _assert(path.exists(), f"Missing theme-routing evaluation asset: {path}")
        sample_df = pd.read_csv(sample_path)
        template_df = pd.read_csv(template_path)
        _assert(len(sample_df) >= 30, f"Expected at least 30 sampled rows, got {len(sample_df)}")
        _assert(len(sample_df) == len(template_df), "Sample and manual review template row counts should match.")
        _assert(sample_df["broad_theme"].astype(str).nunique() >= 5, "Expected multi-theme coverage in eval pack.")
        return f"sample_rows={len(sample_df)} unique_themes={sample_df['broad_theme'].astype(str).nunique()}"

    funcs = [rg01, rg02, rg03, rg04, rg05, rg06]
    for case, fn in zip(cases, funcs, strict=True):
        executions.append(_run_case(case, fn))
    return executions


def run_data_quality_cases(cases: list[TestCase]) -> list[TestExecution]:
    executions: list[TestExecution] = []

    def dq01() -> str:
        dashboard = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "dashboard_dataset.csv")
        enriched = pd.read_csv(PROJECT_ROOT / "results" / "upgrade_app_reviews_enriched.csv")
        _assert(len(dashboard) == len(enriched), f"Row mismatch: dashboard={len(dashboard)} enriched={len(enriched)}")
        return f"rows={len(dashboard)}"

    def dq02() -> str:
        df = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "dashboard_dataset.csv")
        required = {"platform", "date", "text", "rating", "final_lang", "label"}
        missing = sorted(required - set(df.columns))
        _assert(not missing, f"Missing columns: {missing}")
        return f"required_columns_present={sorted(required)}"

    def dq03() -> str:
        df = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "dashboard_dataset.csv")
        dates = pd.to_datetime(df["date"], errors="coerce", format="mixed")
        parse_rate = float(dates.notna().mean())
        _assert(parse_rate >= 0.99, f"Date parse rate too low: {parse_rate}")
        return f"date_parse_rate={round(parse_rate, 4)}"

    def dq04() -> str:
        df = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "dashboard_dataset.csv")
        counts = df["final_lang"].astype(str).value_counts().to_dict()
        for lang in ["en", "ms", "zh", "mixed"]:
            _assert(counts.get(lang, 0) > 0, f"Missing language rows for {lang}: {counts}")
        return f"language_counts={counts}"

    def dq05() -> str:
        df = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "dashboard_dataset.csv")
        counts = df["platform"].astype(str).value_counts().to_dict()
        for platform in ["google_play", "tripadvisor", "google_reviews"]:
            _assert(counts.get(platform, 0) > 0, f"Missing platform rows for {platform}: {counts}")
        return f"platform_counts={counts}"

    def dq06() -> str:
        df = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "dashboard_dataset.csv")
        gp = df[df["platform"].astype(str) == "google_play"].copy()
        counts = gp["item_name"].astype(str).value_counts().to_dict()
        _assert(len(counts) >= 3, f"Expected at least 3 distinct Google Play app ids, got {counts}")
        non_agoda = {name: count for name, count in counts.items() if name != "com.agoda.mobile.consumer"}
        _assert(non_agoda, f"Expected at least one non-Agoda Google Play source, got {counts}")
        return f"google_play_item_counts={counts}"

    funcs = [dq01, dq02, dq03, dq04, dq05, dq06]
    for case, fn in zip(cases, funcs, strict=True):
        executions.append(_run_case(case, fn))
    return executions


def run_performance_cases(cases: list[TestCase]) -> list[TestExecution]:
    executions: list[TestExecution] = []

    def pf01() -> str:
        _, tokenizer, model = _load_model_assets()
        _assert(tokenizer is not None and model is not None, "Sentiment model not available.")
        text = (
            "The room looked fine at first, but the bathroom was dirty. "
            "Saya rasa hotel ini sangat kotor dan saya mahu tukar hotel jika boleh. "
            "我觉得如果可以我就会换酒店。"
        )
        build_clause_sentiment(text, tokenizer, model, LABEL_MAP)  # warm-up
        started = time.perf_counter()
        result = build_clause_sentiment(text, tokenizer, model, LABEL_MAP)
        latency = round(time.perf_counter() - started, 3)
        _assert(latency <= 10.0, f"Warm inference latency too high: {latency}s")
        return f"latency_seconds={latency} sentiment={result['sentiment_label']}"

    def pf02() -> str:
        global _THEME_ROUTER
        _THEME_ROUTER = None
        started = time.perf_counter()
        router = _load_theme_router()
        latency = round(time.perf_counter() - started, 3)
        _assert(router is not None, "Theme router failed to build.")
        _assert(latency <= 30.0, f"Theme router build latency too high: {latency}s")
        return f"latency_seconds={latency}"

    def pf03() -> str:
        _assert(database_exists(DB_TARGET), f"Database target not available: {DB_TARGET}")
        started = time.perf_counter()
        df = query_table(DB_TARGET, "SELECT * FROM raw_reviews LIMIT 5000")
        latency = round(time.perf_counter() - started, 3)
        _assert(not df.empty, "Expected raw_reviews query to return rows.")
        _assert(latency <= 5.0, f"Database read latency too high: {latency}s")
        return f"backend={DB_BACKEND} latency_seconds={latency} rows={len(df)}"

    def pf04() -> str:
        python_exe = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
        port = _pick_free_port()
        command = [
            str(python_exe),
            "-m",
            "streamlit",
            "run",
            str(PROJECT_ROOT / "app_upgrade.py"),
            "--server.headless",
            "true",
            "--server.port",
            str(port),
            "--browser.gatherUsageStats",
            "false",
        ]
        started = time.perf_counter()
        process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            _wait_for_http_200(f"http://127.0.0.1:{port}", timeout_seconds=60)
            latency = round(time.perf_counter() - started, 3)
            _assert(latency <= 60.0, f"Streamlit startup latency too high: {latency}s")
            return f"startup_seconds={latency}"
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()

    funcs = [pf01, pf02, pf03, pf04]
    for case, fn in zip(cases, funcs, strict=True):
        executions.append(_run_case(case, fn))
    return executions


def run_compatibility_cases(cases: list[TestCase]) -> list[TestExecution]:
    executions: list[TestExecution] = []

    def cp01() -> str:
        files = [
            PROJECT_ROOT / "app_upgrade.py",
            PROJECT_ROOT / "complaint_state.py",
            PROJECT_ROOT / "review_lab_analysis.py",
            PROJECT_ROOT / "review_store.py",
            PROJECT_ROOT / "time_intelligence.py",
            PROJECT_ROOT / "pipelines" / "01_ingest_reviews.py",
            PROJECT_ROOT / "pipelines" / "09_export_app_assets.py",
            PROJECT_ROOT / "pipelines" / "10_generate_defense_assets.py",
            PROJECT_ROOT / "pipelines" / "17_probe_google_play_travel_apps.py",
        ]
        for file in files:
            py_compile.compile(str(file), doraise=True)
        return f"compiled_files={len(files)}"

    def cp02() -> str:
        path = PROJECT_ROOT / "env.example"
        _assert(path.exists(), f"Missing env.example: {path}")
        text = path.read_text(encoding="utf-8")
        for key in ["DATAFORSEO_LOGIN", "DATAFORSEO_PASSWORD", "DATABASE_URL", "DB_PATH"]:
            _assert(key in text, f"Missing placeholder key in env.example: {key}")
        return "env_example_keys_ok"

    def cp03() -> str:
        suspicious = []
        for path in PROJECT_ROOT.rglob("*"):
            if not path.is_file():
                continue
            if path.resolve() == Path(__file__).resolve():
                continue
            if path.suffix.lower() not in {".py", ".md", ".txt", ".json", ".csv", ".yml", ".yaml", ".toml", ".env", ".example"}:
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            for line in text.splitlines():
                stripped = line.strip()
                if "DATAFORSEO_" not in stripped:
                    continue
                if "os.getenv(" in stripped or "get_env(" in stripped:
                    continue
                if re.search(r'DATAFORSEO_(LOGIN|PASSWORD)\s*=\s*["\']', stripped):
                    suspicious.append(str(path.relative_to(PROJECT_ROOT)))
                    break
        _assert(not suspicious, f"Found suspicious hardcoded DataForSEO assignments: {suspicious}")
        return "no_hardcoded_dataforseo_assignments_found"

    def cp04() -> str:
        runner = PROJECT_ROOT / "pipelines" / "11_operational_refresh.py"
        wrapper = PROJECT_ROOT / "ops" / "run_operational_refresh.ps1"
        _assert(runner.exists(), f"Missing runner: {runner}")
        _assert(wrapper.exists(), f"Missing wrapper: {wrapper}")
        py_compile.compile(str(runner), doraise=True)
        return "operational_refresh_runner_ok"

    funcs = [cp01, cp02, cp03, cp04]
    for case, fn in zip(cases, funcs, strict=True):
        executions.append(_run_case(case, fn))
    return executions


def run_supervised_cases(cases: list[TestCase]) -> list[TestExecution]:
    executions: list[TestExecution] = []

    def sm01() -> str:
        model_path = PROJECT_ROOT / "models" / "complaint_state_supervised_linear_svc.joblib"
        metrics_path = PROJECT_ROOT / "results" / "complaint_state_supervised_metrics.json"
        _assert(model_path.exists(), f"Missing complaint-state supervised model: {model_path}")
        _assert(metrics_path.exists(), f"Missing complaint-state supervised metrics: {metrics_path}")
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        macro_f1 = float(metrics["macro_f1"])
        accuracy = float(metrics["accuracy"])
        _assert(macro_f1 >= 0.68, f"Complaint-state supervised Macro-F1 below threshold: {macro_f1}")
        _assert(accuracy >= 0.68, f"Complaint-state supervised accuracy below threshold: {accuracy}")
        model = joblib.load(model_path)
        _assert(hasattr(model, "predict"), "Complaint-state supervised model is not a valid predictor.")
        return f"accuracy={accuracy} macro_f1={macro_f1}"

    def sm02() -> str:
        model_path = PROJECT_ROOT / "models" / "theme_routing_supervised_linear_svc.joblib"
        metrics_path = PROJECT_ROOT / "results" / "theme_routing_supervised_metrics.json"
        _assert(model_path.exists(), f"Missing theme-routing supervised model: {model_path}")
        _assert(metrics_path.exists(), f"Missing theme-routing supervised metrics: {metrics_path}")
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        macro_f1 = float(metrics["macro_f1"])
        accuracy = float(metrics["accuracy"])
        _assert(macro_f1 >= 0.68, f"Theme-routing supervised Macro-F1 below threshold: {macro_f1}")
        _assert(accuracy >= 0.68, f"Theme-routing supervised accuracy below threshold: {accuracy}")
        model = joblib.load(model_path)
        _assert(hasattr(model, "predict"), "Theme-routing supervised model is not a valid predictor.")
        return f"accuracy={accuracy} macro_f1={macro_f1}"

    def sm03() -> str:
        complaint_model = joblib.load(PROJECT_ROOT / "models" / "complaint_state_supervised_linear_svc.joblib")
        theme_model = joblib.load(PROJECT_ROOT / "models" / "theme_routing_supervised_linear_svc.joblib")
        sample = pd.DataFrame(
            [
                {
                    "text": (
                        "The bathroom was dirty, bilik sangat kotor, and if possible saya mahu tukar hotel. "
                        "The staff did not handle the hygiene complaint properly."
                    )
                }
            ]
        )
        complaint_label = str(complaint_model.predict(sample)[0])
        theme_label = str(theme_model.predict(sample)[0])
        _assert(
            complaint_label in {"complaint", "unresolved_or_escalated"},
            f"Unexpected supervised complaint-state label: {complaint_label}",
        )
        _assert(
            theme_label == "Cleanliness / Environment / Facility problems",
            f"Unexpected supervised theme label: {theme_label}",
        )
        return f"complaint_state={complaint_label} theme={theme_label}"

    funcs = [sm01, sm02, sm03]
    for case, fn in zip(cases, funcs, strict=True):
        executions.append(_run_case(case, fn))
    return executions


def _write_results(results: list[TestExecution]) -> None:
    payload = {
        "generated_at": pd.Timestamp.now().isoformat(),
        "project_root": str(PROJECT_ROOT),
        "summary": {
            "total": len(results),
            "passed": sum(item.status == "PASS" for item in results),
            "failed": sum(item.status == "FAIL" for item in results),
        },
        "results": [item.__dict__ for item in results],
    }
    RESULTS_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _write_manual_uat_checklist() -> None:
    lines = [
        "# Manual UAT Checklist",
        "",
        "Use this checklist during final acceptance testing and defense rehearsal.",
        "",
        "## Home / Research Overview",
        "",
        "- [ ] Page opens without error.",
        "- [ ] Global time filter changes the scope correctly.",
        "- [ ] Rising Theme Watch shows actionable themes only.",
        "- [ ] Platform Risk Watch is visible and non-empty.",
        "",
        "## Place Intelligence",
        "",
        "- [ ] Page opens without error.",
        "- [ ] Platform filter includes `tripadvisor` and `google_reviews` when available.",
        "- [ ] Location and place filters update the metrics.",
        "- [ ] Recent Escalations table changes with filters.",
        "- [ ] Google Play source expansion is documented in the current package materials.",
        "",
        "## Review Intelligence Lab",
        "",
        "- [ ] Pure English positive review returns reasonable positive output.",
        "- [ ] Pure Chinese complaint returns reasonable complaint output.",
        "- [ ] Pure Malay complaint returns reasonable complaint output.",
        "- [ ] Code-mixed review shows clause-level sentiment breakdown.",
        "- [ ] `Supervised experimental heads` mode loads and returns a plausible complaint-state/theme label.",
        "- [ ] Theme routing result and governance recommendation look consistent.",
        "",
        "## Governance & Action Center",
        "",
        "- [ ] Page opens without error.",
        "- [ ] Theme Evolution Watch is visible.",
        "- [ ] Recent Escalation Watch is visible.",
        "- [ ] Selecting a theme updates the detail panel correctly.",
        "",
        "## Final Packaging",
        "",
        "- [ ] `FINAL_REPORT_PACKAGE.md` matches the current system state.",
        "- [ ] `results/final_frozen_snapshot.md` matches the current frozen numbers used in the thesis and slides.",
        "- [ ] `final_page_manifest.json` matches the current pages.",
        "- [ ] Screenshots match the actual latest UI.",
        "- [ ] Complaint-state evaluation files are the manually reviewed final version.",
        "- [ ] Neutral error analysis files are present.",
        "- [ ] Theme-routing review pack exists for manual spot-check and supervisor review.",
        "- [ ] `results/chinese_malay_source_catalog.md` reflects the latest source-expansion strategy.",
    ]
    MANUAL_UAT_MD.write_text("\n".join(lines), encoding="utf-8")


def _write_report(cases: list[TestCase], results: list[TestExecution]) -> None:
    case_map = {case.test_id: case for case in cases}
    passed = sum(item.status == "PASS" for item in results)
    failed = sum(item.status == "FAIL" for item in results)
    lines = [
        "# Software Test Report",
        "",
        "## Scope",
        "",
        "This package applies software-engineering-style testing to the current thesis system.",
        "It includes black-box testing, white-box testing, and integration/smoke testing.",
        "",
        "## Summary",
        "",
        f"- Total tests: {len(results)}",
        f"- Passed: {passed}",
        f"- Failed: {failed}",
        "",
        "## Category Breakdown",
        "",
    ]
    category_order = [
        "black_box",
        "white_box",
        "integration",
        "regression",
        "data_quality",
        "performance",
        "compatibility",
        "supervised_models",
    ]
    for category in category_order:
        subset = [item for item in results if item.category == category]
        if not subset:
            continue
        lines.append(
            f"- `{category}`: {sum(item.status == 'PASS' for item in subset)}/{len(subset)} passed"
        )
    lines.extend(["", "## Detailed Results", ""])
    for item in results:
        case = case_map[item.test_id]
        lines.extend(
            [
                f"### {item.test_id} - {case.title}",
                "",
                f"- Category: `{item.category}`",
                f"- Objective: {case.objective}",
                f"- Input Summary: {case.input_summary}",
                f"- Expected Result: {case.expected_result}",
                f"- Status: **{item.status}**",
                f"- Duration: `{item.duration_seconds}s`",
                f"- Details: {item.details}",
                "",
            ]
        )

    lines.extend(
        [
            "## Notes",
            "",
            "- Black-box tests focus on externally observable system behavior for review analysis scenarios.",
            "- White-box tests focus on internal logic such as hashing, clause weighting, time filtering, and SQLite upsert behavior.",
            "- Integration tests verify the production database, the processed dataset, and Streamlit startup behavior.",
            "- Regression tests protect the key thesis-facing outputs from accidental rollback.",
            "- Data-quality tests verify source coverage, language coverage, dates, and required columns.",
            "- Performance tests provide a lightweight latency check rather than a full load test.",
            "- Supervised-model tests verify the newly trained complaint-state and theme-routing heads remain available and above the current sanity threshold.",
            f"- Manual acceptance testing checklist: `{MANUAL_UAT_MD.name}`",
        ]
    )
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    black_box_cases = build_black_box_cases()
    white_box_cases = build_white_box_cases()
    integration_cases = build_integration_cases()
    regression_cases = build_regression_cases()
    data_quality_cases = build_data_quality_cases()
    performance_cases = build_performance_cases()
    compatibility_cases = build_compatibility_cases()
    supervised_cases = build_supervised_cases()

    _write_case_csv(BLACK_BOX_CSV, black_box_cases)
    _write_case_csv(WHITE_BOX_CSV, white_box_cases)
    _write_case_csv(INTEGRATION_CSV, integration_cases)
    _write_case_csv(REGRESSION_CSV, regression_cases)
    _write_case_csv(DATA_QUALITY_CSV, data_quality_cases)
    _write_case_csv(PERFORMANCE_CSV, performance_cases)
    _write_case_csv(COMPATIBILITY_CSV, compatibility_cases)
    _write_case_csv(SUPERVISED_CSV, supervised_cases)
    _write_manual_uat_checklist()

    results: list[TestExecution] = []
    results.extend(run_black_box_cases(black_box_cases))
    results.extend(run_white_box_cases(white_box_cases))
    results.extend(run_integration_cases(integration_cases))
    results.extend(run_regression_cases(regression_cases))
    results.extend(run_data_quality_cases(data_quality_cases))
    results.extend(run_performance_cases(performance_cases))
    results.extend(run_compatibility_cases(compatibility_cases))
    results.extend(run_supervised_cases(supervised_cases))

    all_cases = (
        black_box_cases
        + white_box_cases
        + integration_cases
        + regression_cases
        + data_quality_cases
        + performance_cases
        + compatibility_cases
        + supervised_cases
    )
    _write_results(results)
    _write_report(all_cases, results)

    print(f"Generated: {BLACK_BOX_CSV}")
    print(f"Generated: {WHITE_BOX_CSV}")
    print(f"Generated: {INTEGRATION_CSV}")
    print(f"Generated: {REGRESSION_CSV}")
    print(f"Generated: {DATA_QUALITY_CSV}")
    print(f"Generated: {PERFORMANCE_CSV}")
    print(f"Generated: {COMPATIBILITY_CSV}")
    print(f"Generated: {SUPERVISED_CSV}")
    print(f"Generated: {MANUAL_UAT_MD}")
    print(f"Generated: {RESULTS_JSON}")
    print(f"Generated: {REPORT_MD}")
    print(f"Passed: {sum(item.status == 'PASS' for item in results)}/{len(results)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
