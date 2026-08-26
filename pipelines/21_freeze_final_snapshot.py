from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    FINAL_MODEL_SUMMARY_CSV,
    PROCESSED_DASHBOARD_DATASET_CSV,
    PROCESSED_DASHBOARD_DATASET_PARQUET,
    RESULTS_DIR,
    UPGRADE_REVIEWS_ENRICHED_CSV,
    UPGRADE_REVIEWS_ENRICHED_PARQUET,
    XLMR_METRICS_JSON,
    ensure_phase1_dirs,
)
from pipelines.common import PipelineSpec, build_parser, print_spec
from pipelines.review_data import read_table


SNAPSHOT_CSV = RESULTS_DIR / "final_frozen_snapshot.csv"
SNAPSHOT_JSON = RESULTS_DIR / "final_frozen_snapshot.json"
SNAPSHOT_MD = RESULTS_DIR / "final_frozen_snapshot.md"
COMPLAINT_EVAL_CSV = RESULTS_DIR / "complaint_state_eval_summary.csv"
MBERT_METRICS_JSON = RESULTS_DIR / "mbert_metrics.json"
TEST_RESULTS_JSON = PROJECT_ROOT / "software_testing" / "test_execution_results.json"


SPEC = PipelineSpec(
    name="21_freeze_final_snapshot",
    description="Freeze a single final thesis-ready snapshot of current data, model, evaluation, and testing numbers.",
    notebook_sections=(
        "Final packaging: unify one frozen snapshot across reports, teacher package, and defense materials",
    ),
    inputs=(
        XLMR_METRICS_JSON,
        MBERT_METRICS_JSON,
        COMPLAINT_EVAL_CSV,
        TEST_RESULTS_JSON,
        FINAL_MODEL_SUMMARY_CSV,
    ),
    outputs=(
        SNAPSHOT_CSV,
        SNAPSHOT_JSON,
        SNAPSHOT_MD,
    ),
)


def _dataset_path(csv_path: Path, parquet_path: Path) -> Path:
    return parquet_path if parquet_path.exists() else csv_path


def _load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _rounded(value: object) -> float:
    return round(float(value), 4)


def _published_model_from_dashboard(dashboard_df: pd.DataFrame) -> str:
    if "published_sentiment_model" not in dashboard_df.columns:
        return "XLM-R"
    values = [
        str(value).strip()
        for value in dashboard_df["published_sentiment_model"].dropna().astype(str).tolist()
        if str(value).strip()
    ]
    if not values:
        return "XLM-R"
    top_value = pd.Series(values).value_counts().idxmax()
    return str(top_value)


def _published_text_char_cap(dashboard_df: pd.DataFrame) -> int | None:
    if "published_text_char_cap" not in dashboard_df.columns:
        return None
    values = pd.to_numeric(dashboard_df["published_text_char_cap"], errors="coerce").dropna()
    if values.empty:
        return None
    top_value = int(values.astype(int).value_counts().idxmax())
    return top_value if top_value > 0 else None


def _metric_rows(payload: dict[str, object], model_label: str, role: str) -> list[dict[str, object]]:
    test_report = payload.get("test_report") or {}
    neu_f1 = float((test_report.get("neu") or {}).get("f1-score", 0.0)) if isinstance(test_report, dict) else 0.0
    return [
        {"category": "model_selection", "metric": f"{role}_model", "value": model_label, "note": ""},
        {"category": "model_selection", "metric": f"{role}_val_accuracy", "value": _rounded(payload.get("validation_accuracy", 0.0)), "note": ""},
        {"category": "model_selection", "metric": f"{role}_val_macro_f1", "value": _rounded(payload.get("validation_macro_f1", 0.0)), "note": ""},
        {"category": "model_selection", "metric": f"{role}_test_accuracy", "value": _rounded(payload.get("test_accuracy", 0.0)), "note": ""},
        {"category": "model_selection", "metric": f"{role}_test_macro_f1", "value": _rounded(payload.get("test_macro_f1", 0.0)), "note": ""},
        {"category": "model_selection", "metric": f"{role}_test_neutral_f1", "value": _rounded(neu_f1), "note": ""},
    ]


def main(argv: list[str] | None = None) -> int:
    ensure_phase1_dirs()
    parser = build_parser(SPEC)
    args = parser.parse_args(argv)
    print_spec(SPEC)

    dashboard_df = read_table(_dataset_path(PROCESSED_DASHBOARD_DATASET_CSV, PROCESSED_DASHBOARD_DATASET_PARQUET))
    enriched_df = read_table(_dataset_path(UPGRADE_REVIEWS_ENRICHED_CSV, UPGRADE_REVIEWS_ENRICHED_PARQUET))
    xlmr_metrics = _load_json(XLMR_METRICS_JSON)
    mbert_metrics = _load_json(MBERT_METRICS_JSON)
    complaint_eval = pd.read_csv(COMPLAINT_EVAL_CSV)
    testing_payload = _load_json(TEST_RESULTS_JSON)
    comparison_df = pd.read_csv(FINAL_MODEL_SUMMARY_CSV)

    complaint_metrics = dict(zip(complaint_eval["metric"].astype(str), complaint_eval["value"]))
    testing_summary = testing_payload.get("summary", {})
    language_counts = dashboard_df["final_lang"].astype(str).value_counts().to_dict() if "final_lang" in dashboard_df.columns else {}
    platform_counts = dashboard_df["platform"].astype(str).value_counts().to_dict() if "platform" in dashboard_df.columns else {}
    frozen_operational_model = _published_model_from_dashboard(dashboard_df)
    published_text_char_cap = _published_text_char_cap(dashboard_df)
    frozen_metrics = mbert_metrics if frozen_operational_model == "mBERT" else xlmr_metrics

    comparison_top = comparison_df.sort_values(["Test_Macro_F1", "Neu_Test_F1"], ascending=[False, False]).iloc[0]
    strongest_model = str(comparison_top["Model"])
    if strongest_model == frozen_operational_model:
        strongest_note = "Matches the frozen operational model and the strongest current classifier."
    else:
        strongest_note = "Standalone held-out classifier comparison on the current split."

    rows: list[dict[str, object]] = [
        {"category": "snapshot", "metric": "frozen_snapshot_date", "value": pd.Timestamp.now().strftime("%Y-%m-%d"), "note": ""},
        {"category": "snapshot", "metric": "frozen_operational_model", "value": frozen_operational_model, "note": "Current downstream dashboard exports and review package are aligned to the published operational model."},
        {"category": "snapshot", "metric": "strongest_current_classifier", "value": strongest_model, "note": strongest_note},
        {"category": "snapshot", "metric": "operational_publish_text_char_cap", "value": published_text_char_cap or "", "note": "Optional CPU-side raw text cap used only for operational dashboard publishing."},
        {"category": "data_snapshot", "metric": "dashboard_rows", "value": int(len(dashboard_df)), "note": ""},
        {"category": "data_snapshot", "metric": "enriched_export_rows", "value": int(len(enriched_df)), "note": ""},
        {"category": "data_snapshot", "metric": "platform_google_play", "value": int(platform_counts.get("google_play", 0)), "note": ""},
        {"category": "data_snapshot", "metric": "platform_tripadvisor", "value": int(platform_counts.get("tripadvisor", 0)), "note": ""},
        {"category": "data_snapshot", "metric": "platform_google_reviews", "value": int(platform_counts.get("google_reviews", 0)), "note": ""},
        {"category": "data_snapshot", "metric": "lang_en", "value": int(language_counts.get("en", 0)), "note": ""},
        {"category": "data_snapshot", "metric": "lang_zh", "value": int(language_counts.get("zh", 0)), "note": ""},
        {"category": "data_snapshot", "metric": "lang_ms", "value": int(language_counts.get("ms", 0)), "note": ""},
        {"category": "data_snapshot", "metric": "lang_mixed", "value": int(language_counts.get("mixed", 0)), "note": ""},
        {"category": "data_snapshot", "metric": "lang_unk", "value": int(language_counts.get("unk", 0)), "note": ""},
    ]
    rows.extend(_metric_rows(frozen_metrics, frozen_operational_model, "frozen_operational"))
    rows.extend(_metric_rows(mbert_metrics, "mBERT", "current_standalone"))
    rows.extend(
        [
            {"category": "complaint_state", "metric": "complaint_state_accuracy", "value": _rounded(complaint_metrics.get("accuracy", 0.0)), "note": "Manual reviewed sample."},
            {"category": "complaint_state", "metric": "complaint_state_macro_f1", "value": _rounded(complaint_metrics.get("macro_f1", 0.0)), "note": "Manual reviewed sample."},
            {"category": "complaint_state", "metric": "complaint_state_sample_size", "value": int(float(complaint_metrics.get("sample_size", 0.0))), "note": ""},
            {"category": "software_testing", "metric": "tests_total", "value": int(testing_summary.get("total", 0)), "note": ""},
            {"category": "software_testing", "metric": "tests_passed", "value": int(testing_summary.get("passed", 0)), "note": ""},
            {"category": "software_testing", "metric": "tests_failed", "value": int(testing_summary.get("failed", 0)), "note": ""},
        ]
    )

    snapshot_df = pd.DataFrame(rows)
    snapshot_df.to_csv(SNAPSHOT_CSV, index=False, encoding="utf-8-sig")

    snapshot_json = {
        "frozen_snapshot_date": pd.Timestamp.now().strftime("%Y-%m-%d"),
        "frozen_operational_model": frozen_operational_model,
        "strongest_current_classifier": strongest_model,
        "operational_publish_text_char_cap": published_text_char_cap,
        "data_snapshot": {
            "dashboard_rows": int(len(dashboard_df)),
            "enriched_export_rows": int(len(enriched_df)),
            "platform_counts": {key: int(value) for key, value in platform_counts.items()},
            "language_counts": {key: int(value) for key, value in language_counts.items()},
        },
        "frozen_operational_metrics": {
            "model": frozen_operational_model,
            "validation_accuracy": frozen_metrics.get("validation_accuracy"),
            "validation_macro_f1": frozen_metrics.get("validation_macro_f1"),
            "test_accuracy": frozen_metrics.get("test_accuracy"),
            "test_macro_f1": frozen_metrics.get("test_macro_f1"),
            "test_neutral_f1": float((frozen_metrics.get("test_report") or {}).get("neu", {}).get("f1-score", 0.0)),
        },
        "current_standalone_metrics": {
            "model": "mBERT",
            "validation_accuracy": mbert_metrics.get("validation_accuracy"),
            "validation_macro_f1": mbert_metrics.get("validation_macro_f1"),
            "test_accuracy": mbert_metrics.get("test_accuracy"),
            "test_macro_f1": mbert_metrics.get("test_macro_f1"),
            "test_neutral_f1": float((mbert_metrics.get("test_report") or {}).get("neu", {}).get("f1-score", 0.0)),
        },
        "complaint_state_evaluation": {
            "accuracy": float(complaint_metrics.get("accuracy", 0.0)),
            "macro_f1": float(complaint_metrics.get("macro_f1", 0.0)),
            "sample_size": int(float(complaint_metrics.get("sample_size", 0.0))),
        },
        "software_testing": testing_summary,
        "boundary_notes": [
            "The frozen operational package is aligned to the currently published dashboard/export model.",
            "The current standalone classifier comparison is reported on the same held-out split for fairness.",
            "Complaint-state is a governance-oriented interpretation layer, not a replacement for the sentiment model.",
            "Trend and governance outputs are monitoring and decision-support signals, not causal claims or automatic decisions.",
        ],
    }
    SNAPSHOT_JSON.write_text(json.dumps(snapshot_json, indent=2, ensure_ascii=False), encoding="utf-8")

    markdown = f"""# Final Frozen Snapshot

## Frozen Final Snapshot Date

- `{snapshot_json['frozen_snapshot_date']}`

## Snapshot Rule

- Frozen operational dashboard/export snapshot: `{frozen_operational_model}`
- Strongest current standalone classifier on the same held-out split: `{strongest_model}`
- Operational publish raw text cap: `{published_text_char_cap if published_text_char_cap else 'not used'}`

This package reports the currently published operational model and the strongest current same-split classifier explicitly so that downstream exported assets and checkpoint-level evidence do not get mixed.

## Data Snapshot

- Dashboard rows: `{len(dashboard_df)}`
- Enriched export rows: `{len(enriched_df)}`
- Google Play: `{platform_counts.get('google_play', 0)}`
- Tripadvisor: `{platform_counts.get('tripadvisor', 0)}`
- Google Reviews: `{platform_counts.get('google_reviews', 0)}`
- English: `{language_counts.get('en', 0)}`
- Chinese: `{language_counts.get('zh', 0)}`
- Malay: `{language_counts.get('ms', 0)}`
- Mixed: `{language_counts.get('mixed', 0)}`
- Unknown/other: `{language_counts.get('unk', 0)}`

## Frozen Operational Model Metrics

- Model: `{frozen_operational_model}`
- Validation Accuracy: `{_rounded(frozen_metrics.get('validation_accuracy', 0.0))}`
- Validation Macro-F1: `{_rounded(frozen_metrics.get('validation_macro_f1', 0.0))}`
- Test Accuracy: `{_rounded(frozen_metrics.get('test_accuracy', 0.0))}`
- Test Macro-F1: `{_rounded(frozen_metrics.get('test_macro_f1', 0.0))}`
- Neutral Test F1: `{_rounded((frozen_metrics.get('test_report') or {}).get('neu', {}).get('f1-score', 0.0))}`

## Same-Split Standalone Classifier Comparison

- Model: `mBERT`
- Validation Accuracy: `{_rounded(mbert_metrics.get('validation_accuracy', 0.0))}`
- Validation Macro-F1: `{_rounded(mbert_metrics.get('validation_macro_f1', 0.0))}`
- Test Accuracy: `{_rounded(mbert_metrics.get('test_accuracy', 0.0))}`
- Test Macro-F1: `{_rounded(mbert_metrics.get('test_macro_f1', 0.0))}`
- Neutral Test F1: `{_rounded((mbert_metrics.get('test_report') or {}).get('neu', {}).get('f1-score', 0.0))}`

## Complaint-State Evaluation

- Accuracy: `{_rounded(complaint_metrics.get('accuracy', 0.0))}`
- Macro-F1: `{_rounded(complaint_metrics.get('macro_f1', 0.0))}`
- Sample size: `{int(float(complaint_metrics.get('sample_size', 0.0)))}`

## Software Testing

- Total tests: `{int(testing_summary.get('total', 0))}`
- Passed: `{int(testing_summary.get('passed', 0))}`
- Failed: `{int(testing_summary.get('failed', 0))}`

## Boundary Statements

- Governance recommendation is a decision-support layer, not an automatic decision engine.
- Trend outputs are monitoring signals derived from the current review warehouse, not causal findings.
- Complaint-state is an interpretation layer that compensates for the limits of tri-class sentiment, especially on neutral and mixed-language reviews.
- If an operational raw-text cap is recorded above, it applies only to the local CPU dashboard publish path and does not change the held-out model evaluation metrics.
- The strongest classifier checkpoint and the frozen operational export snapshot are reported explicitly so version differences stay visible.
"""
    SNAPSHOT_MD.write_text(markdown, encoding="utf-8")

    print(f"Frozen snapshot CSV: {SNAPSHOT_CSV}")
    print(f"Frozen snapshot JSON: {SNAPSHOT_JSON}")
    print(f"Frozen snapshot MD: {SNAPSHOT_MD}")
    print(f"Strongest current standalone classifier: {strongest_model}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
