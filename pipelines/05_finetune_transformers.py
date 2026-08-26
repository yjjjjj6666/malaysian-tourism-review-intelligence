from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    APP_REVIEWS_MASTER_CSV,
    APP_REVIEWS_MASTER_PARQUET,
    BASELINE_LINEAR_SVC_METRICS_JSON,
    BASELINE_MULTINOMIAL_NB_METRICS_JSON,
    FINAL_MODEL_SUMMARY_CSV,
    LIVE_MODEL_DIR,
    MBERT_BOOTSTRAP_METADATA_JSON,
    MBERT_METRICS_JSON,
    MBERT_TEST_PREDICTIONS_CSV,
    MBERT_TEST_PREDICTIONS_PARQUET,
    MBERT_TRAINED_MODEL_DIR,
    MBERT_VAL_PREDICTIONS_CSV,
    MBERT_VAL_PREDICTIONS_PARQUET,
    MODEL_COMPARISON_BY_LANGUAGE_CSV,
    MODEL_COMPARISON_BY_LANGUAGE_PARQUET,
    MODEL_COMPARISON_SUMMARY_CSV,
    MODEL_COMPARISON_SUMMARY_PARQUET,
    PHASE0_ARCHIVE_RESULTS_DIR,
    PHASE0_SNAPSHOT_RESULTS_DIR,
    PROCESSED_DASHBOARD_DATASET_CSV,
    PROCESSED_DASHBOARD_DATASET_PARQUET,
    PROCESSED_TEST_CSV,
    PROCESSED_TEST_PARQUET,
    PROCESSED_TRAIN_CSV,
    PROCESSED_TRAIN_LANGUAGE_BALANCED_CSV,
    PROCESSED_TRAIN_LANGUAGE_BALANCED_PARQUET,
    PROCESSED_TRAIN_PARQUET,
    PROCESSED_VAL_CSV,
    PROCESSED_VAL_PARQUET,
    XLMR_METRICS_JSON,
    XLMR_TRAINED_MODEL_DIR,
    XLMR_TEST_PREDICTIONS_CSV,
    XLMR_TEST_PREDICTIONS_PARQUET,
    XLMR_VAL_PREDICTIONS_CSV,
    XLMR_VAL_PREDICTIONS_PARQUET,
    ensure_phase1_dirs,
)
from pipelines.common import PipelineSpec, build_parser, print_spec
from pipelines.review_data import read_table, save_table
from pipelines.transformer_training import train_transformer_model


LABEL_ORDER = ["neg", "neu", "pos"]
MODEL_ORDER = ["XLM-R", "mBERT", "TF-IDF + LinearSVC", "TF-IDF + MultinomialNB"]
PHASE0_RESULTS_DIRS = [PHASE0_SNAPSHOT_RESULTS_DIR, PHASE0_ARCHIVE_RESULTS_DIR]

SPEC = PipelineSpec(
    name="05_finetune_transformers",
    description="Rebuild transformer comparison assets by validating the current XLM-R checkpoint and bootstrapping legacy thesis summaries when local CPU reruns are too slow.",
    notebook_sections=(
        "Cell 11-15: XLM-R and mBERT fine-tuning, evaluation, and summary export",
        "Execution adjustment: local branch uses checkpoint smoke validation by default and keeps GPU-heavy retraining optional",
    ),
    inputs=(
        PROCESSED_TRAIN_CSV,
        PROCESSED_VAL_CSV,
        PROCESSED_TEST_CSV,
        LIVE_MODEL_DIR,
    ),
    outputs=(
        XLMR_METRICS_JSON,
        FINAL_MODEL_SUMMARY_CSV,
        APP_REVIEWS_MASTER_CSV,
    ),
)


def _dataset_path(csv_path: Path, parquet_path: Path) -> Path:
    return parquet_path if parquet_path.exists() else csv_path


def _load_split(path: Path) -> pd.DataFrame:
    df = read_table(path).copy()
    if "text" in df.columns:
        df["text"] = df["text"].fillna("").astype(str)
    if "label" in df.columns:
        df["label"] = df["label"].astype(str)
    return df


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_existing_metrics(path: Path) -> dict[str, object] | None:
    if not path.exists():
        return None
    payload = _load_json(path)
    return payload if payload else None


def _load_existing_predictions(csv_path: Path, parquet_path: Path) -> pd.DataFrame:
    path = _dataset_path(csv_path, parquet_path)
    if not path.exists():
        return pd.DataFrame()
    df = read_table(path)
    if df.empty:
        return pd.DataFrame()
    required = {"true_label", "pred_label"}
    return df if required.issubset(df.columns) else pd.DataFrame()


def _normalize_label(value: object) -> str:
    label = str(value or "").strip().lower()
    if label in LABEL_ORDER:
        return label
    if label.startswith("label_"):
        try:
            return LABEL_ORDER[int(label.split("_")[-1])]
        except Exception:
            return label
    return label


def _load_transformer(model_dir: Path) -> tuple[AutoTokenizer, AutoModelForSequenceClassification]:
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()
    return tokenizer, model


def _predict_batches(
    df: pd.DataFrame,
    tokenizer: AutoTokenizer,
    model: AutoModelForSequenceClassification,
    batch_size: int,
    max_length: int,
) -> pd.DataFrame:
    texts = df["text"].fillna("").astype(str).tolist()
    probabilities: list[list[float]] = []
    pred_ids: list[int] = []
    label_map = {int(key): _normalize_label(value) for key, value in model.config.id2label.items()}

    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start : start + batch_size]
            encoded = tokenizer(
                batch_texts,
                truncation=True,
                padding=True,
                max_length=max_length,
                return_tensors="pt",
            )
            logits = model(**encoded).logits.detach().cpu()
            probs = torch.softmax(logits, dim=1).numpy()
            batch_pred_ids = probs.argmax(axis=1)
            probabilities.extend(probs.tolist())
            pred_ids.extend(batch_pred_ids.tolist())

    output = df.copy().reset_index(drop=True)
    output["pred_id"] = pred_ids
    output["pred_label"] = [_normalize_label(label_map.get(pred_id, pred_id)) for pred_id in pred_ids]
    prob_df = pd.DataFrame(probabilities, columns=[f"prob_{label}" for label in LABEL_ORDER])
    output = pd.concat([output.reset_index(drop=True), prob_df.reset_index(drop=True)], axis=1)
    output["confidence"] = prob_df.max(axis=1)
    if "label" in output.columns:
        output["true_label"] = output["label"].astype(str)
    return output


def _metrics_from_predictions(model_name: str, val_df: pd.DataFrame, test_df: pd.DataFrame) -> dict[str, object]:
    return {
        "model_name": model_name,
        "validation_accuracy": float(accuracy_score(val_df["true_label"], val_df["pred_label"])),
        "validation_macro_f1": float(f1_score(val_df["true_label"], val_df["pred_label"], average="macro", zero_division=0)),
        "validation_weighted_f1": float(f1_score(val_df["true_label"], val_df["pred_label"], average="weighted", zero_division=0)),
        "test_accuracy": float(accuracy_score(test_df["true_label"], test_df["pred_label"])),
        "test_macro_f1": float(f1_score(test_df["true_label"], test_df["pred_label"], average="macro", zero_division=0)),
        "test_weighted_f1": float(f1_score(test_df["true_label"], test_df["pred_label"], average="weighted", zero_division=0)),
        "validation_report": classification_report(val_df["true_label"], val_df["pred_label"], labels=LABEL_ORDER, output_dict=True, zero_division=0),
        "test_report": classification_report(test_df["true_label"], test_df["pred_label"], labels=LABEL_ORDER, output_dict=True, zero_division=0),
        "validation_confusion_matrix": confusion_matrix(val_df["true_label"], val_df["pred_label"], labels=LABEL_ORDER).tolist(),
        "test_confusion_matrix": confusion_matrix(test_df["true_label"], test_df["pred_label"], labels=LABEL_ORDER).tolist(),
    }


def _load_summary_row(model_label: str) -> dict[str, object] | None:
    candidate_paths = [
        FINAL_MODEL_SUMMARY_CSV,
        PHASE0_SNAPSHOT_RESULTS_DIR / "final_model_summary.csv",
        PHASE0_ARCHIVE_RESULTS_DIR / "final_model_summary.csv",
        PHASE0_SNAPSHOT_RESULTS_DIR / "model_comparison_summary.csv",
        PHASE0_ARCHIVE_RESULTS_DIR / "model_comparison_summary.csv",
    ]
    for path in candidate_paths:
        if not path.exists():
            continue
        df = pd.read_csv(path)
        row = df[df["Model"].astype(str) == model_label]
        if not row.empty:
            return row.iloc[0].to_dict()
    return None


def _load_legacy_by_language(model_label: str) -> pd.DataFrame:
    candidate_paths = [
        PHASE0_SNAPSHOT_RESULTS_DIR / "model_comparison_by_language.csv",
        PHASE0_ARCHIVE_RESULTS_DIR / "model_comparison_by_language.csv",
    ]
    for path in candidate_paths:
        if not path.exists():
            continue
        df = pd.read_csv(path)
        filtered = df[df["Model"].astype(str) == model_label].copy()
        if not filtered.empty:
            return filtered
    return pd.DataFrame()


def _bootstrap_metrics(model_label: str, hf_name: str, extra_note: str) -> dict[str, object] | None:
    row = _load_summary_row(model_label)
    if row is None:
        return None
    return {
        "model_name": hf_name,
        "validation_accuracy": float(row.get("Val_Accuracy", 0.0)),
        "validation_macro_f1": float(row.get("Val_Macro_F1", 0.0)),
        "validation_weighted_f1": None,
        "test_accuracy": float(row.get("Test_Accuracy", 0.0)),
        "test_macro_f1": float(row.get("Test_Macro_F1", 0.0)),
        "test_weighted_f1": None,
        "validation_report": {},
        "test_report": {"neu": {"f1-score": float(row.get("Neu_Test_F1", 0.0))}},
        "validation_confusion_matrix": [],
        "test_confusion_matrix": [],
        "bootstrap_source": "legacy_thesis_summary",
        "notes": f"{row.get('Notes', '')} {extra_note}".strip(),
    }


def _comparison_row_from_metrics(model_label: str, metrics: dict[str, object], note_override: str | None = None) -> dict[str, object]:
    test_report = metrics.get("test_report") or {}
    neu_f1 = 0.0
    if isinstance(test_report, dict):
        neu_f1 = float((test_report.get("neu") or {}).get("f1-score", 0.0))
    return {
        "Model": model_label,
        "Val_Accuracy": metrics.get("validation_accuracy"),
        "Val_Macro_F1": metrics.get("validation_macro_f1"),
        "Test_Accuracy": metrics.get("test_accuracy"),
        "Test_Macro_F1": metrics.get("test_macro_f1"),
        "Neu_Test_F1": neu_f1,
        "Notes": note_override or metrics.get("notes") or "",
    }


def _load_baseline_metrics() -> list[dict[str, object]]:
    metrics = []
    for path in [BASELINE_LINEAR_SVC_METRICS_JSON, BASELINE_MULTINOMIAL_NB_METRICS_JSON]:
        if path.exists():
            metrics.append(_load_json(path))
    return metrics


def _group_metrics(prediction_df: pd.DataFrame, model_label: str, split_name: str) -> list[dict[str, object]]:
    if "final_lang" not in prediction_df.columns:
        return []
    rows: list[dict[str, object]] = []
    for language in sorted(prediction_df["final_lang"].dropna().astype(str).unique()):
        subset = prediction_df[prediction_df["final_lang"].astype(str) == language].copy()
        if subset.empty:
            continue
        rows.append(
            {
                "Model": model_label,
                "Split": split_name,
                "Language": language,
                "Support": int(len(subset)),
                "Accuracy": float(accuracy_score(subset["true_label"], subset["pred_label"])),
                "Macro_F1": float(f1_score(subset["true_label"], subset["pred_label"], average="macro", zero_division=0)),
                "Weighted_F1": float(f1_score(subset["true_label"], subset["pred_label"], average="weighted", zero_division=0)),
            }
        )
    return rows


def _build_comparison_df(rows: list[dict[str, object]]) -> pd.DataFrame:
    output = pd.DataFrame(rows)
    if output.empty:
        return output
    output["Model"] = pd.Categorical(output["Model"], categories=MODEL_ORDER, ordered=True)
    output = output.sort_values("Model").reset_index(drop=True)
    output["Model"] = output["Model"].astype(str)
    return output


def _publish_dashboard_predictions(
    dashboard_df: pd.DataFrame,
    prediction_df: pd.DataFrame,
    *,
    model_label: str,
    model_dir: Path,
    text_char_cap: int | None = None,
) -> pd.DataFrame:
    if prediction_df is None or prediction_df.empty:
        return dashboard_df.copy()

    published = dashboard_df.copy()
    merge_cols = ["review_id", "pred_label", "pred_id", "prob_neg", "prob_neu", "prob_pos", "confidence"]
    extra = prediction_df[merge_cols].drop_duplicates(subset=["review_id"]).rename(
        columns={
            "pred_label": "published_sentiment_label",
            "pred_id": "published_pred_id",
            "prob_neg": "published_neg_prob",
            "prob_neu": "published_neu_prob",
            "prob_pos": "published_pos_prob",
            "confidence": "published_confidence",
        }
    )
    published = published.merge(extra, on="review_id", how="left")
    if "label" not in published.columns:
        published["label"] = None
    if "label_previous" not in published.columns:
        published["label_previous"] = published["label"]
    published["label_previous"] = published["label_previous"].where(
        published["label_previous"].notna(),
        published["label"],
    )
    published["label"] = published["published_sentiment_label"].combine_first(published["label"])
    published["published_sentiment_model"] = model_label
    published["published_sentiment_model_dir"] = str(model_dir)
    published["published_text_char_cap"] = text_char_cap if text_char_cap and text_char_cap > 0 else None
    return published


def _build_app_reviews_master(dashboard_df: pd.DataFrame) -> pd.DataFrame:
    keep_cols = [
        "review_id",
        "source_review_id",
        "text",
        "rating",
        "label",
        "date",
        "platform",
        "source_file",
        "location",
        "item_name",
        "country",
        "lang_raw",
        "lang_prob",
        "lang_group",
        "is_mixed",
        "lang_group_simple",
        "final_lang",
        "label_previous",
        "published_sentiment_model",
        "published_sentiment_model_dir",
        "published_text_char_cap",
        "published_sentiment_label",
        "published_pred_id",
        "published_neg_prob",
        "published_neu_prob",
        "published_pos_prob",
        "published_confidence",
    ]
    output = dashboard_df.copy()
    for column in keep_cols:
        if column not in output.columns:
            output[column] = None
    output = output[keep_cols]
    return output


def _published_model_from_dashboard(dashboard_df: pd.DataFrame) -> str | None:
    if "published_sentiment_model" not in dashboard_df.columns:
        return None
    values = [
        str(value).strip()
        for value in dashboard_df["published_sentiment_model"].dropna().astype(str).tolist()
        if str(value).strip()
    ]
    if not values:
        return None
    return str(pd.Series(values).value_counts().idxmax())


def _resolve_transformer_note(
    *,
    model_label: str,
    metrics: dict[str, object],
    did_local_eval: bool,
    did_dashboard_rescore: bool,
    is_published_operational: bool,
) -> str:
    test_report = metrics.get("test_report") if isinstance(metrics, dict) else {}
    support = 0.0
    if isinstance(test_report, dict):
        support = float((test_report.get("macro avg") or {}).get("support", 0.0) or 0.0)
    if is_published_operational and did_local_eval and did_dashboard_rescore:
        return f"{model_label} checkpoint validated locally and published as the current operational dashboard snapshot"
    if is_published_operational and did_dashboard_rescore:
        return f"{model_label} checkpoint imported and published as the current operational dashboard snapshot"
    if is_published_operational and did_local_eval:
        return f"{model_label} checkpoint validated locally; current published operational dashboard snapshot"
    if is_published_operational:
        return f"Current published operational dashboard snapshot ({model_label})"
    if did_local_eval and did_dashboard_rescore:
        return f"{model_label} checkpoint validated locally and published as the operational dashboard snapshot"
    if model_label == "mBERT" and (did_local_eval or support >= 3000):
        return (
            "mBERT checkpoint re-evaluated locally on the current held-out split; "
            "same-split standalone classifier comparison refreshed for fairness"
        )
    if model_label == "XLM-R" and not did_local_eval and not did_dashboard_rescore:
        return "Legacy XLM-R operational snapshot retained for backward comparison"
    if did_local_eval:
        return f"{model_label} GPU-trained checkpoint validated locally"
    if did_dashboard_rescore:
        return f"{model_label} checkpoint imported and dashboard re-scored locally"
    if metrics.get("bootstrap_source"):
        if model_label == "mBERT":
            return "Comparison transformer model (legacy thesis bootstrap)"
        return "Best final model (local checkpoint bootstrap)"
    return f"{model_label} GPU-trained checkpoint imported from Colab run"


def _run_smoke_test(tokenizer: AutoTokenizer, model: AutoModelForSequenceClassification, sample_df: pd.DataFrame, batch_size: int, max_length: int) -> dict[str, object]:
    sample = sample_df.head(min(len(sample_df), batch_size)).copy()
    if sample.empty:
        return {"smoke_test_passed": False, "smoke_rows": 0}
    pred_df = _predict_batches(sample, tokenizer, model, batch_size=batch_size, max_length=max_length)
    return {
        "smoke_test_passed": True,
        "smoke_rows": int(len(pred_df)),
        "smoke_accuracy": float(accuracy_score(pred_df["true_label"], pred_df["pred_label"])) if "true_label" in pred_df.columns else None,
    }


def main(argv: list[str] | None = None) -> int:
    ensure_phase1_dirs()
    parser = build_parser(SPEC)
    parser.add_argument(
        "--use-language-balanced-train",
        action="store_true",
        help="Use train_language_balanced.csv/parquet as the training split. Recommended for Colab multilingual retraining.",
    )
    parser.add_argument(
        "--train-path",
        type=Path,
        default=_dataset_path(PROCESSED_TRAIN_CSV, PROCESSED_TRAIN_PARQUET),
        help="Path to the train split csv/parquet.",
    )
    parser.add_argument(
        "--val-path",
        type=Path,
        default=_dataset_path(PROCESSED_VAL_CSV, PROCESSED_VAL_PARQUET),
        help="Path to the validation split csv/parquet.",
    )
    parser.add_argument(
        "--test-path",
        type=Path,
        default=_dataset_path(PROCESSED_TEST_CSV, PROCESSED_TEST_PARQUET),
        help="Path to the test split csv/parquet.",
    )
    parser.add_argument(
        "--dashboard-path",
        type=Path,
        default=_dataset_path(PROCESSED_DASHBOARD_DATASET_CSV, PROCESSED_DASHBOARD_DATASET_PARQUET),
        help="Path to the dashboard dataset csv/parquet.",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=XLMR_TRAINED_MODEL_DIR if XLMR_TRAINED_MODEL_DIR.exists() else LIVE_MODEL_DIR,
        help="Path to the validated XLM-R checkpoint.",
    )
    parser.add_argument(
        "--mbert-model-dir",
        type=Path,
        default=MBERT_TRAINED_MODEL_DIR,
        help="Path to the validated mBERT checkpoint.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size for local checkpoint inference.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=128,
        help="Tokenizer truncation length.",
    )
    parser.add_argument(
        "--run-local-xlmr-eval",
        action="store_true",
        help="Run full local validation/test inference for XLM-R. Default is off because CPU reruns are very slow.",
    )
    parser.add_argument(
        "--run-local-mbert-eval",
        action="store_true",
        help="Run full local validation/test inference for mBERT on the current held-out split.",
    )
    parser.add_argument(
        "--predict-dashboard",
        action="store_true",
        help="Score the full dashboard dataset with the selected dashboard model.",
    )
    parser.add_argument(
        "--dashboard-model",
        choices=["xlmr", "mbert"],
        default="xlmr",
        help="Which transformer to use when scoring or publishing dashboard predictions.",
    )
    parser.add_argument(
        "--publish-dashboard-predictions",
        action="store_true",
        help="Overwrite dashboard_dataset/app_reviews_master with the selected dashboard model predictions.",
    )
    parser.add_argument(
        "--skip-smoke-test",
        action="store_true",
        help="Skip the quick checkpoint smoke validation.",
    )
    parser.add_argument(
        "--train-xlmr",
        action="store_true",
        help="Run real XLM-R fine-tuning. Intended for Colab/GPU sessions.",
    )
    parser.add_argument(
        "--train-mbert",
        action="store_true",
        help="Run real mBERT fine-tuning. Intended for Colab/GPU sessions.",
    )
    parser.add_argument(
        "--xlmr-model-name",
        default="FacebookAI/xlm-roberta-base",
        help="Base checkpoint for real XLM-R fine-tuning.",
    )
    parser.add_argument(
        "--mbert-model-name",
        default="google-bert/bert-base-multilingual-cased",
        help="Base checkpoint for real mBERT fine-tuning.",
    )
    parser.add_argument(
        "--xlmr-output-dir",
        type=Path,
        default=XLMR_TRAINED_MODEL_DIR,
        help="Destination directory for a newly trained XLM-R model.",
    )
    parser.add_argument(
        "--mbert-output-dir",
        type=Path,
        default=MBERT_TRAINED_MODEL_DIR,
        help="Destination directory for a newly trained mBERT model.",
    )
    parser.add_argument(
        "--num-train-epochs",
        type=int,
        default=3,
        help="Epoch count for GPU/Colab transformer training.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=2e-5,
        help="Learning rate for GPU/Colab transformer training.",
    )
    parser.add_argument(
        "--train-batch-size",
        type=int,
        default=4,
        help="Per-device train batch size for GPU/Colab transformer training.",
    )
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=8,
        help="Per-device eval batch size for GPU/Colab transformer training.",
    )
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=4,
        help="Gradient accumulation steps for GPU/Colab transformer training.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for GPU/Colab transformer training.",
    )
    parser.add_argument(
        "--label-smoothing",
        type=float,
        default=0.0,
        help="Optional label smoothing for transformer training. Small values like 0.03-0.08 can improve robustness.",
    )
    parser.add_argument(
        "--neutral-oversample-factor",
        type=float,
        default=1.0,
        help="Duplicate neutral training rows by this factor before fine-tuning. Use values like 2.0-4.0 for neutral recovery.",
    )
    parser.add_argument(
        "--label-floor-ratio",
        type=float,
        default=0.0,
        help="Oversample labels up to this ratio of the largest label count. Example: 0.25.",
    )
    parser.add_argument(
        "--language-floor-ratio",
        type=float,
        default=0.0,
        help="Oversample final_lang groups up to this ratio of the largest language group. Example: 0.08-0.12.",
    )
    args = parser.parse_args(argv)

    print_spec(SPEC)

    if args.use_language_balanced_train:
        balanced_train_path = _dataset_path(PROCESSED_TRAIN_LANGUAGE_BALANCED_CSV, PROCESSED_TRAIN_LANGUAGE_BALANCED_PARQUET)
        if not balanced_train_path.exists():
            raise FileNotFoundError(
                "Missing language-balanced training split. Build it first with "
                "pipelines/15_build_language_balanced_train.py."
            )
        args.train_path = balanced_train_path

    train_df = _load_split(args.train_path)
    val_df = _load_split(args.val_path)
    test_df = _load_split(args.test_path)
    dashboard_df = _load_split(args.dashboard_path)

    xlmr_metrics: dict[str, object] | None = None
    mbert_metrics: dict[str, object] | None = None
    val_pred_df = pd.DataFrame()
    test_pred_df = pd.DataFrame()
    dashboard_pred_df = pd.DataFrame()
    mbert_val_pred_df = pd.DataFrame()
    mbert_test_pred_df = pd.DataFrame()
    mbert_dashboard_pred_df = pd.DataFrame()

    if args.train_xlmr:
        xlmr_artifacts = train_transformer_model(
            model_name=args.xlmr_model_name,
            output_dir=args.xlmr_output_dir,
            train_df=train_df,
            val_df=val_df,
            test_df=test_df,
            num_train_epochs=args.num_train_epochs,
            learning_rate=args.learning_rate,
            train_batch_size=args.train_batch_size,
            eval_batch_size=args.eval_batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            max_length=args.max_length,
            seed=args.seed,
            label_smoothing=args.label_smoothing,
            neutral_oversample_factor=args.neutral_oversample_factor,
            label_floor_ratio=args.label_floor_ratio,
            language_floor_ratio=args.language_floor_ratio,
        )
        val_pred_df = xlmr_artifacts.val_predictions
        test_pred_df = xlmr_artifacts.test_predictions
        xlmr_metrics = xlmr_artifacts.metrics
        save_table(val_pred_df, XLMR_VAL_PREDICTIONS_CSV, XLMR_VAL_PREDICTIONS_PARQUET)
        save_table(test_pred_df, XLMR_TEST_PREDICTIONS_CSV, XLMR_TEST_PREDICTIONS_PARQUET)
        if args.predict_dashboard:
            tokenizer, model = _load_transformer(args.xlmr_output_dir)
            dashboard_pred_df = _predict_batches(dashboard_df, tokenizer, model, batch_size=args.batch_size, max_length=args.max_length)

    if args.train_mbert:
        mbert_artifacts = train_transformer_model(
            model_name=args.mbert_model_name,
            output_dir=args.mbert_output_dir,
            train_df=train_df,
            val_df=val_df,
            test_df=test_df,
            num_train_epochs=args.num_train_epochs,
            learning_rate=args.learning_rate,
            train_batch_size=args.train_batch_size,
            eval_batch_size=args.eval_batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            max_length=args.max_length,
            seed=args.seed,
            label_smoothing=args.label_smoothing,
            neutral_oversample_factor=args.neutral_oversample_factor,
            label_floor_ratio=args.label_floor_ratio,
            language_floor_ratio=args.language_floor_ratio,
        )
        mbert_val_pred_df = mbert_artifacts.val_predictions
        mbert_test_pred_df = mbert_artifacts.test_predictions
        mbert_metrics = mbert_artifacts.metrics
        save_table(mbert_val_pred_df, MBERT_VAL_PREDICTIONS_CSV, MBERT_VAL_PREDICTIONS_PARQUET)
        save_table(mbert_test_pred_df, MBERT_TEST_PREDICTIONS_CSV, MBERT_TEST_PREDICTIONS_PARQUET)
        if args.predict_dashboard:
            mbert_tokenizer, mbert_model = _load_transformer(args.mbert_output_dir)
            mbert_dashboard_pred_df = _predict_batches(
                dashboard_df,
                mbert_tokenizer,
                mbert_model,
                batch_size=args.batch_size,
                max_length=args.max_length,
            )

    tokenizer = None
    model = None
    mbert_tokenizer = None
    mbert_model = None
    smoke_details: dict[str, object] = {"smoke_test_passed": False, "smoke_rows": 0}
    if (args.run_local_xlmr_eval or not args.skip_smoke_test) and not args.train_xlmr:
        tokenizer, model = _load_transformer(args.model_dir)
        if not args.skip_smoke_test:
            smoke_details = _run_smoke_test(tokenizer, model, val_df, batch_size=min(args.batch_size, 8), max_length=args.max_length)

    if args.predict_dashboard and not args.train_xlmr and dashboard_pred_df.empty:
        if tokenizer is None or model is None:
            tokenizer, model = _load_transformer(args.model_dir)
        dashboard_pred_df = _predict_batches(dashboard_df, tokenizer, model, batch_size=args.batch_size, max_length=args.max_length)

    if args.run_local_xlmr_eval and not args.train_xlmr:
        if tokenizer is None or model is None:
            tokenizer, model = _load_transformer(args.model_dir)
        val_pred_df = _predict_batches(val_df, tokenizer, model, batch_size=args.batch_size, max_length=args.max_length)
        test_pred_df = _predict_batches(test_df, tokenizer, model, batch_size=args.batch_size, max_length=args.max_length)
        save_table(val_pred_df, XLMR_VAL_PREDICTIONS_CSV, XLMR_VAL_PREDICTIONS_PARQUET)
        save_table(test_pred_df, XLMR_TEST_PREDICTIONS_CSV, XLMR_TEST_PREDICTIONS_PARQUET)
        if args.predict_dashboard:
            dashboard_pred_df = _predict_batches(dashboard_df, tokenizer, model, batch_size=args.batch_size, max_length=args.max_length)

    if args.run_local_mbert_eval and not args.train_mbert:
        mbert_tokenizer, mbert_model = _load_transformer(args.mbert_model_dir)
        mbert_val_pred_df = _predict_batches(val_df, mbert_tokenizer, mbert_model, batch_size=args.batch_size, max_length=args.max_length)
        mbert_test_pred_df = _predict_batches(test_df, mbert_tokenizer, mbert_model, batch_size=args.batch_size, max_length=args.max_length)
        save_table(mbert_val_pred_df, MBERT_VAL_PREDICTIONS_CSV, MBERT_VAL_PREDICTIONS_PARQUET)
        save_table(mbert_test_pred_df, MBERT_TEST_PREDICTIONS_CSV, MBERT_TEST_PREDICTIONS_PARQUET)
        if args.predict_dashboard:
            mbert_dashboard_pred_df = _predict_batches(
                dashboard_df,
                mbert_tokenizer,
                mbert_model,
                batch_size=args.batch_size,
                max_length=args.max_length,
            )

    if xlmr_metrics is None:
        if not val_pred_df.empty and not test_pred_df.empty:
            xlmr_metrics = _metrics_from_predictions("FacebookAI/xlm-roberta-base", val_pred_df, test_pred_df)
        else:
            xlmr_metrics = (
                _load_existing_metrics(XLMR_METRICS_JSON)
                or _bootstrap_metrics("XLM-R", "FacebookAI/xlm-roberta-base", "checkpoint smoke-validated on local CPU")
                or {}
            )
    xlmr_metrics["smoke_test"] = smoke_details
    _write_json(XLMR_METRICS_JSON, xlmr_metrics)

    if mbert_metrics is None:
        if not mbert_val_pred_df.empty and not mbert_test_pred_df.empty:
            mbert_metrics = _metrics_from_predictions("google-bert/bert-base-multilingual-cased", mbert_val_pred_df, mbert_test_pred_df)
        else:
            mbert_metrics = (
                _load_existing_metrics(MBERT_METRICS_JSON)
                or _bootstrap_metrics("mBERT", "google-bert/bert-base-multilingual-cased", "legacy comparison retained until GPU retraining is requested")
            )
    if mbert_metrics is not None:
        _write_json(MBERT_METRICS_JSON, mbert_metrics)
        _write_json(MBERT_BOOTSTRAP_METADATA_JSON, mbert_metrics)

    baseline_metrics = _load_baseline_metrics()
    published_model_name = _published_model_from_dashboard(dashboard_df)
    if args.publish_dashboard_predictions:
        published_model_name = "mBERT" if args.dashboard_model == "mbert" else "XLM-R"
    xlmr_note = _resolve_transformer_note(
        model_label="XLM-R",
        metrics=xlmr_metrics,
        did_local_eval=not val_pred_df.empty and not test_pred_df.empty,
        did_dashboard_rescore=not dashboard_pred_df.empty,
        is_published_operational=published_model_name == "XLM-R",
    )
    comparison_rows = [
        _comparison_row_from_metrics(
            "XLM-R",
            xlmr_metrics,
            xlmr_note,
        ),
    ]
    if mbert_metrics is not None:
        mbert_note = _resolve_transformer_note(
            model_label="mBERT",
            metrics=mbert_metrics,
            did_local_eval=not mbert_val_pred_df.empty and not mbert_test_pred_df.empty,
            did_dashboard_rescore=False,
            is_published_operational=published_model_name == "mBERT",
        )
        comparison_rows.append(
            _comparison_row_from_metrics("mBERT", mbert_metrics, mbert_note)
        )
    for metrics in baseline_metrics:
        model_label = str(metrics.get("model_name"))
        note = "Strong traditional baseline" if "LinearSVC" in model_label else "Weak baseline; poor neu prediction"
        comparison_rows.append(_comparison_row_from_metrics(model_label, metrics, note))

    comparison_df = _build_comparison_df(comparison_rows)
    save_table(comparison_df, MODEL_COMPARISON_SUMMARY_CSV, MODEL_COMPARISON_SUMMARY_PARQUET)
    comparison_df.to_csv(FINAL_MODEL_SUMMARY_CSV, index=False)

    by_language_rows: list[dict[str, object]] = []
    if MODEL_COMPARISON_BY_LANGUAGE_CSV.exists():
        current_by_language = pd.read_csv(MODEL_COMPARISON_BY_LANGUAGE_CSV)
        if "Model" in current_by_language.columns:
            current_by_language = current_by_language[
                ~current_by_language["Model"].astype(str).isin(["XLM-R", "mBERT"])
            ].copy()
        by_language_rows.extend(current_by_language.to_dict(orient="records"))
    effective_xlmr_val = val_pred_df if not val_pred_df.empty else _load_existing_predictions(XLMR_VAL_PREDICTIONS_CSV, XLMR_VAL_PREDICTIONS_PARQUET)
    effective_xlmr_test = test_pred_df if not test_pred_df.empty else _load_existing_predictions(XLMR_TEST_PREDICTIONS_CSV, XLMR_TEST_PREDICTIONS_PARQUET)
    if not effective_xlmr_val.empty and not effective_xlmr_test.empty:
        by_language_rows.extend(_group_metrics(effective_xlmr_val, "XLM-R", "Validation"))
        by_language_rows.extend(_group_metrics(effective_xlmr_test, "XLM-R", "Test"))
    else:
        by_language_rows.extend(_load_legacy_by_language("XLM-R").to_dict(orient="records"))
    effective_mbert_val = mbert_val_pred_df if not mbert_val_pred_df.empty else _load_existing_predictions(MBERT_VAL_PREDICTIONS_CSV, MBERT_VAL_PREDICTIONS_PARQUET)
    effective_mbert_test = mbert_test_pred_df if not mbert_test_pred_df.empty else _load_existing_predictions(MBERT_TEST_PREDICTIONS_CSV, MBERT_TEST_PREDICTIONS_PARQUET)
    if not effective_mbert_val.empty and not effective_mbert_test.empty:
        by_language_rows.extend(_group_metrics(effective_mbert_val, "mBERT", "Validation"))
        by_language_rows.extend(_group_metrics(effective_mbert_test, "mBERT", "Test"))
    else:
        by_language_rows.extend(_load_legacy_by_language("mBERT").to_dict(orient="records"))

    by_language_df = pd.DataFrame(by_language_rows)
    if not by_language_df.empty:
        by_language_df = by_language_df.drop_duplicates(subset=["Model", "Split", "Language"], keep="last")
    save_table(by_language_df, MODEL_COMPARISON_BY_LANGUAGE_CSV, MODEL_COMPARISON_BY_LANGUAGE_PARQUET)

    published_dashboard_df = dashboard_df.copy()
    if args.publish_dashboard_predictions:
        if args.dashboard_model == "xlmr":
            if dashboard_pred_df.empty:
                if tokenizer is None or model is None:
                    tokenizer, model = _load_transformer(args.model_dir)
                dashboard_pred_df = _predict_batches(
                    dashboard_df,
                    tokenizer,
                    model,
                    batch_size=args.batch_size,
                    max_length=args.max_length,
                )
            published_dashboard_df = _publish_dashboard_predictions(
                dashboard_df,
                dashboard_pred_df,
                model_label="XLM-R",
                model_dir=args.model_dir,
            )
        else:
            if mbert_dashboard_pred_df.empty:
                if mbert_tokenizer is None or mbert_model is None:
                    mbert_tokenizer, mbert_model = _load_transformer(args.mbert_model_dir)
                mbert_dashboard_pred_df = _predict_batches(
                    dashboard_df,
                    mbert_tokenizer,
                    mbert_model,
                    batch_size=args.batch_size,
                    max_length=args.max_length,
                )
            published_dashboard_df = _publish_dashboard_predictions(
                dashboard_df,
                mbert_dashboard_pred_df,
                model_label="mBERT",
                model_dir=args.mbert_model_dir,
            )
        save_table(published_dashboard_df, PROCESSED_DASHBOARD_DATASET_CSV, PROCESSED_DASHBOARD_DATASET_PARQUET)

    app_reviews_master = _build_app_reviews_master(published_dashboard_df)
    save_table(app_reviews_master, APP_REVIEWS_MASTER_CSV, APP_REVIEWS_MASTER_PARQUET)

    print(f"Train rows: {len(train_df)}")
    print(f"Validation rows: {len(val_df)}")
    print(f"Test rows: {len(test_df)}")
    print(f"Dashboard rows: {len(dashboard_df)}")
    print(f"Training source: {args.train_path}")
    print(f"Language-balanced train enabled: {args.use_language_balanced_train}")
    print(f"XLM-R train mode: {args.train_xlmr}")
    print(f"mBERT train mode: {args.train_mbert}")
    print(f"XLM-R local eval mode: {args.run_local_xlmr_eval}")
    print(f"mBERT local eval mode: {args.run_local_mbert_eval}")
    print(f"XLM-R smoke test passed: {smoke_details['smoke_test_passed']}")
    print(f"Final model summary: {FINAL_MODEL_SUMMARY_CSV}")
    print(f"App review master: {APP_REVIEWS_MASTER_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
