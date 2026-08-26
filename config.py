import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
PHASE0_BRANCH = "upgrade/time-intelligence-complaint-state"
PHASE0_ARCHIVE_DATE = os.getenv("PHASE0_ARCHIVE_DATE", "2026-04-05")

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
DB_DIR = DATA_DIR / "db"
EXTERNAL_SOURCES_DIR = DATA_DIR / "external_sources"
DB_PATH = DB_DIR / "reviews.db"
MODELS_DIR = PROJECT_ROOT / "models"
PIPELINES_DIR = PROJECT_ROOT / "pipelines"
RESULTS_DIR = PROJECT_ROOT / "results"
OPS_DIR = PROJECT_ROOT / "ops"

LIVE_DEMO_APP = PROJECT_ROOT / "app.py"
LEGACY_APP_BACKUP = PROJECT_ROOT / "app_legacy_backup.py"
LIVE_RESULTS_DIR = RESULTS_DIR
LIVE_MODEL_DIR = PROJECT_ROOT / "xlmr_main_v1"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
EXPERIMENT_NOTEBOOK = NOTEBOOKS_DIR / "thesis_experiments.ipynb"
EXPERIMENT_NOTEBOOK_PY = NOTEBOOKS_DIR / "thesis_experiments.py"
LEGACY_NOTEBOOK_BACKUP = NOTEBOOKS_DIR / "thesis_experiments_backup.ipynb"
LEGACY_NOTEBOOK_SCRIPT = NOTEBOOKS_DIR / "thesis_experiments_backup.py"

PHASE0_SNAPSHOT_DIR = PROJECT_ROOT / os.getenv(
    "PHASE0_SNAPSHOT_DIR",
    "phase0_freeze/current_demo",
)
PHASE0_ARCHIVE_DIR = PROJECT_ROOT / "phase0_freeze" / f"{PHASE0_ARCHIVE_DATE}_baseline"
PHASE0_SNAPSHOT_APP = PHASE0_SNAPSHOT_DIR / "app.py"
PHASE0_SNAPSHOT_RESULTS_DIR = PHASE0_SNAPSHOT_DIR / "results"
PHASE0_SNAPSHOT_MODEL_DIR = PHASE0_SNAPSHOT_DIR / "xlmr_main_v1"
PHASE0_SNAPSHOT_NOTEBOOK_DIR = PHASE0_SNAPSHOT_DIR / "notebook"
PHASE0_ARCHIVE_RESULTS_DIR = PHASE0_ARCHIVE_DIR / "results"
PHASE0_ARCHIVE_MODEL_DIR = PHASE0_ARCHIVE_DIR / "xlmr_main_v1"

DEFAULT_EXPERIMENT_YEARS = int(os.getenv("DEFAULT_EXPERIMENT_YEARS", "5"))
DEFAULT_HISTORY_MODE = os.getenv("DEFAULT_HISTORY_MODE", "all")
DEFAULT_EXPERIMENT_START_DATE = os.getenv("DEFAULT_EXPERIMENT_START_DATE", "2021-03-26")
DEFAULT_EXPERIMENT_END_DATE = os.getenv("DEFAULT_EXPERIMENT_END_DATE", "2026-03-27")
DEFAULT_EXPERIMENT_PLATFORMS = os.getenv("DEFAULT_EXPERIMENT_PLATFORMS", "tripadvisor,google_play")
NOTEBOOK_RELATIVE_BASE_DATE = os.getenv("NOTEBOOK_RELATIVE_BASE_DATE", "2026-03-26")
DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
DB_TARGET = DATABASE_URL or str(DB_PATH)
DB_BACKEND = "postgresql" if DATABASE_URL.startswith(("postgresql://", "postgres://")) else "sqlite"
DATAFORSEO_LOGIN = os.getenv("DATAFORSEO_LOGIN", "")
DATAFORSEO_PASSWORD = os.getenv("DATAFORSEO_PASSWORD", "")

RAW_MASTER_ALL_CSV = RAW_DATA_DIR / "master_all_raw.csv"
RAW_MASTER_ALL_PARQUET = RAW_DATA_DIR / "master_all_raw.parquet"
RAW_GOOGLE_PLAY_CSV = RAW_DATA_DIR / "google_play_reviews_5y_raw.csv"
RAW_GOOGLE_PLAY_PARQUET = RAW_DATA_DIR / "google_play_reviews_5y_raw.parquet"
RAW_GOOGLE_PLAY_TRAVEL_APP_TARGETS_CSV = RAW_DATA_DIR / "google_play_travel_app_targets.csv"
RAW_TRIPADVISOR_CSV = RAW_DATA_DIR / "tripadvisor_backbone_5y.csv"
RAW_TRIPADVISOR_PARQUET = RAW_DATA_DIR / "tripadvisor_backbone_5y.parquet"
RAW_DATAFORSEO_CSV = RAW_DATA_DIR / "google_reviews_dataforseo_raw.csv"
RAW_DATAFORSEO_PARQUET = RAW_DATA_DIR / "google_reviews_dataforseo_raw.parquet"
RAW_DATAFORSEO_TASK_POST_JSON = RAW_DATA_DIR / "google_reviews_dataforseo_task_post.json"
RAW_DATAFORSEO_TASK_READY_JSON = RAW_DATA_DIR / "google_reviews_dataforseo_tasks_ready.json"
RAW_DATAFORSEO_RESULT_JSON = RAW_DATA_DIR / "google_reviews_dataforseo_result.json"
RAW_DATAFORSEO_WATCHLIST_TEMPLATE_CSV = RAW_DATA_DIR / "google_reviews_dataforseo_watchlist_template.csv"
RAW_TRIPADVISOR_DATAFORSEO_CSV = RAW_DATA_DIR / "tripadvisor_reviews_dataforseo_raw.csv"
RAW_TRIPADVISOR_DATAFORSEO_PARQUET = RAW_DATA_DIR / "tripadvisor_reviews_dataforseo_raw.parquet"
RAW_TRIPADVISOR_DATAFORSEO_SEARCH_TASK_POST_JSON = RAW_DATA_DIR / "tripadvisor_dataforseo_search_task_post.json"
RAW_TRIPADVISOR_DATAFORSEO_SEARCH_TASK_READY_JSON = RAW_DATA_DIR / "tripadvisor_dataforseo_search_tasks_ready.json"
RAW_TRIPADVISOR_DATAFORSEO_SEARCH_RESULT_JSON = RAW_DATA_DIR / "tripadvisor_dataforseo_search_result.json"
RAW_TRIPADVISOR_DATAFORSEO_REVIEWS_TASK_POST_JSON = RAW_DATA_DIR / "tripadvisor_dataforseo_reviews_task_post.json"
RAW_TRIPADVISOR_DATAFORSEO_REVIEWS_TASK_READY_JSON = RAW_DATA_DIR / "tripadvisor_dataforseo_reviews_tasks_ready.json"
RAW_TRIPADVISOR_DATAFORSEO_REVIEWS_RESULT_JSON = RAW_DATA_DIR / "tripadvisor_dataforseo_reviews_result.json"
RAW_TRIPADVISOR_DATAFORSEO_WATCHLIST_CSV = RAW_DATA_DIR / "tripadvisor_dataforseo_watchlist_multilingual_priority.csv"
RAW_CTRIP_MALAYSIA_CLEAN_CSV = RAW_DATA_DIR / "ctrip_malaysia_subset_clean.csv"
RAW_CTRIP_MALAYSIA_CLEAN_PARQUET = RAW_DATA_DIR / "ctrip_malaysia_subset_clean.parquet"
EXTERNAL_KAGGLE_MALAYSIA_DIR = EXTERNAL_SOURCES_DIR / "kaggle_malaysia_restaurant_review_datasets"
EXTERNAL_KAGGLE_GOOGLE_CLEAN_CSV = EXTERNAL_KAGGLE_MALAYSIA_DIR / "GoogleReview_data_cleaned.csv"
EXTERNAL_KAGGLE_TRIPADVISOR_CLEAN_CSV = EXTERNAL_KAGGLE_MALAYSIA_DIR / "TripAdvisor_data_cleaned.csv"
EXTERNAL_KAGGLE_RESTAURANTS_ORI_CSV = EXTERNAL_KAGGLE_MALAYSIA_DIR / "restaurants_ori.csv"

PROCESSED_MASTER_LANG_CSV = PROCESSED_DATA_DIR / "master_lang.csv"
PROCESSED_MASTER_LANG_PARQUET = PROCESSED_DATA_DIR / "master_lang.parquet"
PROCESSED_MASTER_LANGTAGGED_CSV = PROCESSED_DATA_DIR / "master_all_langtagged.csv"
PROCESSED_MASTER_LANGTAGGED_PARQUET = PROCESSED_DATA_DIR / "master_all_langtagged.parquet"
PROCESSED_DATASET_MASTER_CSV = PROCESSED_DATA_DIR / "dataset_master.csv"
PROCESSED_DATASET_MASTER_PARQUET = PROCESSED_DATA_DIR / "dataset_master.parquet"
PROCESSED_MASTER_FINAL_TRAINABLE_CSV = PROCESSED_DATA_DIR / "master_final_trainable.csv"
PROCESSED_MASTER_FINAL_TRAINABLE_PARQUET = PROCESSED_DATA_DIR / "master_final_trainable.parquet"
PROCESSED_TRAIN_CSV = PROCESSED_DATA_DIR / "train.csv"
PROCESSED_TRAIN_PARQUET = PROCESSED_DATA_DIR / "train.parquet"
PROCESSED_VAL_CSV = PROCESSED_DATA_DIR / "val.csv"
PROCESSED_VAL_PARQUET = PROCESSED_DATA_DIR / "val.parquet"
PROCESSED_TEST_CSV = PROCESSED_DATA_DIR / "test.csv"
PROCESSED_TEST_PARQUET = PROCESSED_DATA_DIR / "test.parquet"
PROCESSED_DASHBOARD_DATASET_CSV = PROCESSED_DATA_DIR / "dashboard_dataset.csv"
PROCESSED_DASHBOARD_DATASET_PARQUET = PROCESSED_DATA_DIR / "dashboard_dataset.parquet"
PROCESSED_COMPLAINT_STATE_CSV = PROCESSED_DATA_DIR / "complaint_state_predictions.csv"
PROCESSED_COMPLAINT_STATE_PARQUET = PROCESSED_DATA_DIR / "complaint_state_predictions.parquet"
PROCESSED_GOVERNANCE_SIGNALS_CSV = PROCESSED_DATA_DIR / "governance_signals.csv"
PROCESSED_GOVERNANCE_SIGNALS_PARQUET = PROCESSED_DATA_DIR / "governance_signals.parquet"
PROCESSED_CTRIP_MALAYSIA_TRAINING_POOL_CSV = PROCESSED_DATA_DIR / "ctrip_malaysia_training_pool.csv"
PROCESSED_CTRIP_MALAYSIA_TRAINING_POOL_PARQUET = PROCESSED_DATA_DIR / "ctrip_malaysia_training_pool.parquet"
PROCESSED_KAGGLE_GOOGLE_TRAINING_POOL_CSV = PROCESSED_DATA_DIR / "kaggle_google_review_training_pool.csv"
PROCESSED_KAGGLE_GOOGLE_TRAINING_POOL_PARQUET = PROCESSED_DATA_DIR / "kaggle_google_review_training_pool.parquet"
PROCESSED_TRAIN_LANGUAGE_BALANCED_CSV = PROCESSED_DATA_DIR / "train_language_balanced.csv"
PROCESSED_TRAIN_LANGUAGE_BALANCED_PARQUET = PROCESSED_DATA_DIR / "train_language_balanced.parquet"

BASELINE_LINEAR_SVC_MODEL = MODELS_DIR / "baseline_linear_svc.joblib"
BASELINE_MULTINOMIAL_NB_MODEL = MODELS_DIR / "baseline_multinomial_nb.joblib"
BASELINE_LINEAR_SVC_METRICS_JSON = MODELS_DIR / "baseline_linear_svc_metrics.json"
BASELINE_MULTINOMIAL_NB_METRICS_JSON = MODELS_DIR / "baseline_multinomial_nb_metrics.json"
XLMR_TRAINED_MODEL_DIR = MODELS_DIR / "xlmr_main_v2"
MBERT_TRAINED_MODEL_DIR = MODELS_DIR / "mbert_main_v1"
GROUPED_SENTIMENT_XLMR_MODEL_DIR = MODELS_DIR / "xlmr_sentiment_grouped_v1_seed42"
GROUPED_SENTIMENT_MBERT_MODEL_DIR = MODELS_DIR / "mbert_sentiment_grouped_v1_seed42"

SVM_VAL_PREDICTIONS_CSV = RESULTS_DIR / "svm_val_predictions.csv"
SVM_VAL_PREDICTIONS_PARQUET = RESULTS_DIR / "svm_val_predictions.parquet"
SVM_TEST_PREDICTIONS_CSV = RESULTS_DIR / "svm_test_predictions.csv"
SVM_TEST_PREDICTIONS_PARQUET = RESULTS_DIR / "svm_test_predictions.parquet"
NB_VAL_PREDICTIONS_CSV = RESULTS_DIR / "nb_val_predictions.csv"
NB_VAL_PREDICTIONS_PARQUET = RESULTS_DIR / "nb_val_predictions.parquet"
NB_TEST_PREDICTIONS_CSV = RESULTS_DIR / "nb_test_predictions.csv"
NB_TEST_PREDICTIONS_PARQUET = RESULTS_DIR / "nb_test_predictions.parquet"
XLMR_VAL_PREDICTIONS_CSV = RESULTS_DIR / "xlmr_val_predictions.csv"
XLMR_VAL_PREDICTIONS_PARQUET = RESULTS_DIR / "xlmr_val_predictions.parquet"
XLMR_TEST_PREDICTIONS_CSV = RESULTS_DIR / "xlmr_test_predictions.csv"
XLMR_TEST_PREDICTIONS_PARQUET = RESULTS_DIR / "xlmr_test_predictions.parquet"
XLMR_METRICS_JSON = RESULTS_DIR / "xlmr_metrics.json"
MBERT_VAL_PREDICTIONS_CSV = RESULTS_DIR / "mbert_val_predictions.csv"
MBERT_VAL_PREDICTIONS_PARQUET = RESULTS_DIR / "mbert_val_predictions.parquet"
MBERT_TEST_PREDICTIONS_CSV = RESULTS_DIR / "mbert_test_predictions.csv"
MBERT_TEST_PREDICTIONS_PARQUET = RESULTS_DIR / "mbert_test_predictions.parquet"
MBERT_METRICS_JSON = RESULTS_DIR / "mbert_metrics.json"
MBERT_BOOTSTRAP_METADATA_JSON = MODELS_DIR / "mbert_bootstrap_metadata.json"
MODEL_COMPARISON_SUMMARY_CSV = RESULTS_DIR / "model_comparison_summary.csv"
MODEL_COMPARISON_SUMMARY_PARQUET = RESULTS_DIR / "model_comparison_summary.parquet"
MODEL_COMPARISON_BY_LANGUAGE_CSV = RESULTS_DIR / "model_comparison_by_language.csv"
MODEL_COMPARISON_BY_LANGUAGE_PARQUET = RESULTS_DIR / "model_comparison_by_language.parquet"
MODEL_COMPARISON_CODE_MIXED_TEST_CSV = RESULTS_DIR / "model_comparison_code_mixed_test.csv"
MODEL_COMPARISON_CODE_MIXED_TEST_PARQUET = RESULTS_DIR / "model_comparison_code_mixed_test.parquet"
FINAL_MODEL_SUMMARY_CSV = RESULTS_DIR / "final_model_summary.csv"
APP_REVIEWS_MASTER_CSV = RESULTS_DIR / "app_reviews_master.csv"
APP_REVIEWS_MASTER_PARQUET = RESULTS_DIR / "app_reviews_master.parquet"
NEGATIVE_REVIEWS_WITH_TOPICS_CSV = RESULTS_DIR / "negative_reviews_with_topics.csv"
NEGATIVE_REVIEWS_WITH_BROAD_THEMES_FIXED_CSV = RESULTS_DIR / "negative_reviews_with_broad_themes_fixed.csv"
NEGATIVE_REVIEWS_WITH_BROAD_THEMES_FIXED_PARQUET = RESULTS_DIR / "negative_reviews_with_broad_themes_fixed.parquet"
BERTOPIC_TOPIC_LOOKUP_JSON = RESULTS_DIR / "bertopic_topic_lookup.json"
BERTOPIC_TOPIC_INFO_CSV = RESULTS_DIR / "bertopic_topic_info.csv"
BROAD_THEME_SUMMARY_FIXED_CSV = RESULTS_DIR / "broad_theme_summary_fixed.csv"
FINAL_THEME_SUMMARY_CSV = RESULTS_DIR / "final_theme_summary.csv"
FINAL_CASE_EXAMPLES_CSV = RESULTS_DIR / "final_case_examples.csv"
THEME_RECENT_90D_SUMMARY_CSV = RESULTS_DIR / "theme_recent_90d_summary.csv"
THEME_MONTHLY_TREND_COUNTS_CSV = RESULTS_DIR / "theme_monthly_trend_counts.csv"
FINAL_GOVERNANCE_SUMMARY_TABLE_CSV = RESULTS_DIR / "final_governance_summary_table.csv"
MANAGEMENT_RECOMMENDATIONS_PRIORITY_TABLE_CSV = RESULTS_DIR / "management_recommendations_priority_table.csv"
MANAGEMENT_RECOMMENDATIONS_WITH_TREND_CSV = RESULTS_DIR / "management_recommendations_with_trend.csv"
EMBEDDING_MODEL_NAME_TXT = RESULTS_DIR / "embedding_model_name.txt"
NEGATIVE_EMBEDDINGS_NPY = RESULTS_DIR / "negative_embeddings.npy"

UPGRADE_REVIEWS_ENRICHED_CSV = RESULTS_DIR / "upgrade_app_reviews_enriched.csv"
UPGRADE_REVIEWS_ENRICHED_PARQUET = RESULTS_DIR / "upgrade_app_reviews_enriched.parquet"
UPGRADE_THEME_MONTHLY_COUNTS_CSV = RESULTS_DIR / "upgrade_theme_monthly_trend_counts.csv"
UPGRADE_THEME_RECENT_SUMMARY_CSV = RESULTS_DIR / "upgrade_theme_recent_summary.csv"
UPGRADE_PLACE_SUMMARY_CSV = RESULTS_DIR / "upgrade_place_intelligence_summary.csv"
UPGRADE_ESCALATION_WATCH_CSV = RESULTS_DIR / "upgrade_recent_escalation_watch.csv"
UPGRADE_PLATFORM_RISK_CSV = RESULTS_DIR / "upgrade_platform_risk_watch.csv"
UPGRADE_GOVERNANCE_THEME_SUMMARY_CSV = RESULTS_DIR / "upgrade_governance_theme_summary.csv"
UPGRADE_GOVERNANCE_SIGNALS_CSV = RESULTS_DIR / "upgrade_governance_signals.csv"
UPGRADE_EXPORT_MANIFEST_JSON = RESULTS_DIR / "upgrade_export_manifest.json"
DATA_SOURCE_EXPANSION_REPORT_EN_MD = RESULTS_DIR / "data_source_expansion_report_en.md"
CTRIP_MALAYSIA_INTAKE_SUMMARY_JSON = RESULTS_DIR / "ctrip_malaysia_intake_summary.json"
CTRIP_MALAYSIA_PLACE_COUNTS_CSV = RESULTS_DIR / "ctrip_malaysia_place_counts.csv"
KAGGLE_SOURCE_SCHEMA_AUDIT_CSV = RESULTS_DIR / "kaggle_source_schema_audit.csv"
KAGGLE_SOURCE_OVERLAP_AUDIT_CSV = RESULTS_DIR / "kaggle_source_overlap_audit.csv"
KAGGLE_SOURCE_AUDIT_SUMMARY_JSON = RESULTS_DIR / "kaggle_source_audit_summary.json"
KAGGLE_SOURCE_AUDIT_REPORT_MD = RESULTS_DIR / "kaggle_source_audit_report.md"
KAGGLE_GOOGLE_LANGUAGE_AUDIT_CSV = RESULTS_DIR / "kaggle_google_language_audit.csv"
LANGUAGE_BALANCED_TRAIN_AUDIT_CSV = RESULTS_DIR / "language_balanced_train_audit.csv"
LANGUAGE_BALANCED_TRAIN_MANIFEST_JSON = RESULTS_DIR / "language_balanced_train_manifest.json"
LANGUAGE_BALANCED_BASELINE_COMPARISON_CSV = RESULTS_DIR / "language_balanced_baseline_comparison.csv"
LANGUAGE_BALANCED_BASELINE_BY_LANGUAGE_CSV = RESULTS_DIR / "language_balanced_baseline_by_language.csv"
LANGUAGE_BALANCED_BASELINE_REPORT_MD = RESULTS_DIR / "language_balanced_baseline_report.md"
GOOGLE_PLAY_TRAVEL_APP_PROBE_CSV = RESULTS_DIR / "google_play_travel_app_probe.csv"
GOOGLE_PLAY_TRAVEL_APP_PROBE_RANKED_CSV = RESULTS_DIR / "google_play_travel_app_probe_ranked.csv"
CHINESE_MALAY_SOURCE_CATALOG_MD = RESULTS_DIR / "chinese_malay_source_catalog.md"
UPGRADE_TIME_FILTER_OPTIONS = ("30d", "90d", "1y", "5y", "all", "custom")
REFRESH_LOG_DIR = RESULTS_DIR / "automation"
REFRESH_RUNS_JSONL = REFRESH_LOG_DIR / "refresh_runs.jsonl"
REFRESH_LATEST_SUMMARY_JSON = REFRESH_LOG_DIR / "latest_refresh_summary.json"

NON_ACTIONABLE_THEMES = (
    "Outlier / Mixed",
    "Unassigned",
    "None",
    "nan",
    "",
)

PLACE_INTELLIGENCE_SUPPORTED_PLATFORMS = (
    "tripadvisor",
    "google_reviews",
)

COMPLAINT_STATES = (
    "general_opinion",
    "complaint",
    "unresolved_or_escalated",
)

BROAD_THEME_NAMES = (
    "Booking / Refund / Reservation problems",
    "Customer support / Complaint handling problems",
    "Service quality / Staff attitude problems",
    "Food quality / Dining problems",
    "Technical / App / Payment problems",
    "Scam / Fake listing / Trust problems",
    "Pricing / Hidden charge / Overpricing problems",
    "Cleanliness / Environment / Facility problems",
)

APP_ASSET_FILES = {
    "all_reviews": "app_reviews_master.csv",
    "model_summary": "final_model_summary.csv",
    "model_summary_fallback": "model_comparison_summary.csv",
    "model_by_language": "model_comparison_by_language.csv",
    "theme_summary": "final_theme_summary.csv",
    "case_examples": "final_case_examples.csv",
    "governance_summary": "final_governance_summary_table.csv",
    "governance_priority": "management_recommendations_priority_table.csv",
    "governance_trend": "management_recommendations_with_trend.csv",
    "recent_90d": "theme_recent_90d_summary.csv",
    "monthly_theme_trends": "theme_monthly_trend_counts.csv",
    "negative_reviews": "negative_reviews_with_broad_themes_fixed.csv",
    "negative_reviews_parquet": "negative_reviews_with_broad_themes_fixed.parquet",
    "negative_topics": "negative_reviews_with_topics.csv",
    "topic_lookup": "bertopic_topic_lookup.json",
    "embedding_model_name": "embedding_model_name.txt",
    "negative_embeddings": "negative_embeddings.npy",
}


def get_env(name: str, default: str | None = None, required: bool = False) -> str:
    value = os.getenv(name, default)
    if required and not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value or ""


def asset_path(asset_name: str) -> Path:
    return RESULTS_DIR / APP_ASSET_FILES[asset_name]


def ensure_phase1_dirs() -> tuple[Path, ...]:
    directories = (
        DATA_DIR,
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        DB_DIR,
        EXTERNAL_SOURCES_DIR,
        MODELS_DIR,
        PIPELINES_DIR,
        NOTEBOOKS_DIR,
        RESULTS_DIR,
        OPS_DIR,
        REFRESH_LOG_DIR,
    )
    for path in directories:
        path.mkdir(parents=True, exist_ok=True)
    return directories


def phase0_snapshot_ready() -> bool:
    required_paths = (
        PHASE0_SNAPSHOT_APP,
        PHASE0_SNAPSHOT_RESULTS_DIR,
        PHASE0_SNAPSHOT_MODEL_DIR,
        PHASE0_SNAPSHOT_NOTEBOOK_DIR,
        LEGACY_APP_BACKUP,
        LEGACY_NOTEBOOK_BACKUP,
        PHASE0_ARCHIVE_RESULTS_DIR,
        PHASE0_ARCHIVE_MODEL_DIR,
    )
    return all(path.exists() for path in required_paths)
