from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    BASELINE_LINEAR_SVC_METRICS_JSON,
    BASELINE_LINEAR_SVC_MODEL,
    BASELINE_MULTINOMIAL_NB_METRICS_JSON,
    BASELINE_MULTINOMIAL_NB_MODEL,
    MODEL_COMPARISON_BY_LANGUAGE_CSV,
    MODEL_COMPARISON_BY_LANGUAGE_PARQUET,
    MODEL_COMPARISON_CODE_MIXED_TEST_CSV,
    MODEL_COMPARISON_CODE_MIXED_TEST_PARQUET,
    MODEL_COMPARISON_SUMMARY_CSV,
    MODEL_COMPARISON_SUMMARY_PARQUET,
    NB_TEST_PREDICTIONS_CSV,
    NB_TEST_PREDICTIONS_PARQUET,
    NB_VAL_PREDICTIONS_CSV,
    NB_VAL_PREDICTIONS_PARQUET,
    PROCESSED_TEST_CSV,
    PROCESSED_TEST_PARQUET,
    PROCESSED_TRAIN_CSV,
    PROCESSED_TRAIN_PARQUET,
    PROCESSED_VAL_CSV,
    PROCESSED_VAL_PARQUET,
    SVM_TEST_PREDICTIONS_CSV,
    SVM_TEST_PREDICTIONS_PARQUET,
    SVM_VAL_PREDICTIONS_CSV,
    SVM_VAL_PREDICTIONS_PARQUET,
    ensure_phase1_dirs,
)
from pipelines.common import PipelineSpec, build_parser, print_spec
from pipelines.review_data import read_table, save_table


LABEL_ORDER = ["neg", "neu", "pos"]
CODE_MIXED_LANGUAGE_ORDER = ["English", "Chinese", "Malay", "Code-Mixed"]
CODE_MIXED_MODEL_ORDER = ["TF-IDF + LinearSVC", "TF-IDF + MultinomialNB", "mBERT", "XLM-R"]
LANGUAGE_LABELS = {
    "en": "English",
    "zh": "Chinese",
    "ms": "Malay",
    "mixed": "Code-Mixed",
}

SPEC = PipelineSpec(
    name="04_train_baselines",
    description="Train and evaluate the TF-IDF baseline classifiers.",
    notebook_sections=(
        "Cell 9-10.5: LinearSVC and MultinomialNB baselines",
        "Cell 16-16C: comparison, per-language evaluation, code-mixed analysis",
    ),
    inputs=(
        PROCESSED_TRAIN_CSV,
        PROCESSED_VAL_CSV,
        PROCESSED_TEST_CSV,
    ),
    outputs=(
        BASELINE_LINEAR_SVC_METRICS_JSON,
        BASELINE_MULTINOMIAL_NB_METRICS_JSON,
        MODEL_COMPARISON_SUMMARY_CSV,
        MODEL_COMPARISON_BY_LANGUAGE_CSV,
    ),
)


def _dataset_path(csv_path: Path, parquet_path: Path) -> Path:
    return parquet_path if parquet_path.exists() else csv_path


def _load_split(path: Path) -> pd.DataFrame:
    split_df = read_table(path).copy()
    split_df["text"] = split_df["text"].fillna("").astype(str)
    split_df["label"] = split_df["label"].astype(str)
    return split_df


def _build_baseline_pipeline(model_name: str, max_features: int, min_df: int, random_state: int) -> Pipeline:
    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=min_df,
        max_features=max_features,
        sublinear_tf=True,
    )
    if model_name == "svm":
        classifier = LinearSVC(class_weight="balanced", random_state=random_state)
    elif model_name == "nb":
        classifier = MultinomialNB()
    else:
        raise ValueError(f"Unsupported baseline model: {model_name}")
    return Pipeline([("tfidf", vectorizer), ("clf", classifier)])


def _build_prediction_frame(split_df: pd.DataFrame, predictions: list[str] | pd.Series) -> pd.DataFrame:
    output = split_df.copy().reset_index(drop=True)
    output["true_label"] = output["label"].astype(str)
    output["pred_label"] = pd.Series(predictions).astype(str)
    return output


def _metrics_payload(model_name: str, y_val: pd.Series, val_pred: pd.Series, y_test: pd.Series, test_pred: pd.Series) -> dict[str, object]:
    return {
        "model_name": model_name,
        "validation_accuracy": float(accuracy_score(y_val, val_pred)),
        "validation_macro_f1": float(f1_score(y_val, val_pred, average="macro", zero_division=0)),
        "validation_weighted_f1": float(f1_score(y_val, val_pred, average="weighted", zero_division=0)),
        "test_accuracy": float(accuracy_score(y_test, test_pred)),
        "test_macro_f1": float(f1_score(y_test, test_pred, average="macro", zero_division=0)),
        "test_weighted_f1": float(f1_score(y_test, test_pred, average="weighted", zero_division=0)),
        "validation_report": classification_report(
            y_val,
            val_pred,
            labels=LABEL_ORDER,
            output_dict=True,
            zero_division=0,
        ),
        "test_report": classification_report(
            y_test,
            test_pred,
            labels=LABEL_ORDER,
            output_dict=True,
            zero_division=0,
        ),
        "validation_confusion_matrix": confusion_matrix(y_val, val_pred, labels=LABEL_ORDER).tolist(),
        "test_confusion_matrix": confusion_matrix(y_test, test_pred, labels=LABEL_ORDER).tolist(),
    }


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _build_comparison_row(metrics: dict[str, object], notes: str) -> dict[str, object]:
    test_report = metrics.get("test_report", {})
    neu_report = test_report.get("neu", {}) if isinstance(test_report, dict) else {}
    return {
        "Model": metrics["model_name"],
        "Val_Accuracy": metrics["validation_accuracy"],
        "Val_Macro_F1": metrics["validation_macro_f1"],
        "Test_Accuracy": metrics["test_accuracy"],
        "Test_Macro_F1": metrics["test_macro_f1"],
        "Neu_Test_F1": float(neu_report.get("f1-score", 0.0)),
        "Notes": notes,
    }


def _group_metrics(prediction_df: pd.DataFrame, model_label: str, split_name: str, lang_col: str = "final_lang") -> list[dict[str, object]]:
    if lang_col not in prediction_df.columns:
        return []
    rows: list[dict[str, object]] = []
    for language in sorted(prediction_df[lang_col].dropna().astype(str).unique()):
        subset = prediction_df[prediction_df[lang_col].astype(str) == language].copy()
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


def _safe_class_f1(y_true: pd.Series, y_pred: pd.Series, label_name: str) -> float:
    labels = sorted(set(y_true.astype(str).tolist()) | set(y_pred.astype(str).tolist()))
    if label_name not in labels:
        return 0.0
    return float(f1_score(y_true, y_pred, labels=[label_name], average="macro", zero_division=0))


def _build_code_mixed_rows(prediction_df: pd.DataFrame, model_label: str) -> list[dict[str, object]]:
    if "final_lang" not in prediction_df.columns:
        return []
    output = prediction_df.copy()
    output["final_lang"] = output["final_lang"].astype(str).str.strip().str.lower()
    output = output[output["final_lang"].isin(LANGUAGE_LABELS)]
    rows: list[dict[str, object]] = []
    for language_key in ["en", "zh", "ms", "mixed"]:
        subset = output[output["final_lang"] == language_key].copy()
        if subset.empty:
            continue
        y_true = subset["true_label"].astype(str)
        y_pred = subset["pred_label"].astype(str)
        rows.append(
            {
                "Model": model_label,
                "Language_Group": LANGUAGE_LABELS[language_key],
                "Support": int(len(subset)),
                "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
                "Macro_F1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
                "Weighted_F1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
                "Neg_F1": round(_safe_class_f1(y_true, y_pred, "neg"), 4),
                "Neu_F1": round(_safe_class_f1(y_true, y_pred, "neu"), 4),
                "Pos_F1": round(_safe_class_f1(y_true, y_pred, "pos"), 4),
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    ensure_phase1_dirs()
    parser = build_parser(SPEC)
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
        "--max-features",
        type=int,
        default=50000,
        help="Maximum TF-IDF vocabulary size.",
    )
    parser.add_argument(
        "--min-df",
        type=int,
        default=2,
        help="Minimum document frequency for the TF-IDF vectorizer.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for deterministic baseline behavior.",
    )
    args = parser.parse_args(argv)

    print_spec(SPEC)

    train_df = _load_split(args.train_path)
    val_df = _load_split(args.val_path)
    test_df = _load_split(args.test_path)

    x_train = train_df["text"]
    y_train = train_df["label"]
    x_val = val_df["text"]
    y_val = val_df["label"]
    x_test = test_df["text"]
    y_test = test_df["label"]

    svm_pipeline = _build_baseline_pipeline("svm", args.max_features, args.min_df, args.random_state)
    svm_pipeline.fit(x_train, y_train)
    svm_val_pred = pd.Series(svm_pipeline.predict(x_val))
    svm_test_pred = pd.Series(svm_pipeline.predict(x_test))
    svm_val_df = _build_prediction_frame(val_df, svm_val_pred)
    svm_test_df = _build_prediction_frame(test_df, svm_test_pred)
    svm_metrics = _metrics_payload("TF-IDF + LinearSVC", y_val, svm_val_pred, y_test, svm_test_pred)

    nb_pipeline = _build_baseline_pipeline("nb", args.max_features, args.min_df, args.random_state)
    nb_pipeline.fit(x_train, y_train)
    nb_val_pred = pd.Series(nb_pipeline.predict(x_val))
    nb_test_pred = pd.Series(nb_pipeline.predict(x_test))
    nb_val_df = _build_prediction_frame(val_df, nb_val_pred)
    nb_test_df = _build_prediction_frame(test_df, nb_test_pred)
    nb_metrics = _metrics_payload("TF-IDF + MultinomialNB", y_val, nb_val_pred, y_test, nb_test_pred)

    joblib.dump(svm_pipeline, BASELINE_LINEAR_SVC_MODEL)
    joblib.dump(nb_pipeline, BASELINE_MULTINOMIAL_NB_MODEL)
    _write_json(BASELINE_LINEAR_SVC_METRICS_JSON, svm_metrics)
    _write_json(BASELINE_MULTINOMIAL_NB_METRICS_JSON, nb_metrics)

    save_table(svm_val_df, SVM_VAL_PREDICTIONS_CSV, SVM_VAL_PREDICTIONS_PARQUET)
    save_table(svm_test_df, SVM_TEST_PREDICTIONS_CSV, SVM_TEST_PREDICTIONS_PARQUET)
    save_table(nb_val_df, NB_VAL_PREDICTIONS_CSV, NB_VAL_PREDICTIONS_PARQUET)
    save_table(nb_test_df, NB_TEST_PREDICTIONS_CSV, NB_TEST_PREDICTIONS_PARQUET)

    comparison_df = pd.DataFrame(
        [
            _build_comparison_row(svm_metrics, "Strong traditional baseline"),
            _build_comparison_row(nb_metrics, "Weak baseline; poor neu prediction"),
        ]
    )
    save_table(comparison_df, MODEL_COMPARISON_SUMMARY_CSV, MODEL_COMPARISON_SUMMARY_PARQUET)

    by_language_rows: list[dict[str, object]] = []
    by_language_rows.extend(_group_metrics(svm_val_df, "TF-IDF + LinearSVC", "Validation"))
    by_language_rows.extend(_group_metrics(svm_test_df, "TF-IDF + LinearSVC", "Test"))
    by_language_rows.extend(_group_metrics(nb_val_df, "TF-IDF + MultinomialNB", "Validation"))
    by_language_rows.extend(_group_metrics(nb_test_df, "TF-IDF + MultinomialNB", "Test"))
    by_language_df = pd.DataFrame(by_language_rows)
    save_table(by_language_df, MODEL_COMPARISON_BY_LANGUAGE_CSV, MODEL_COMPARISON_BY_LANGUAGE_PARQUET)

    code_mixed_rows: list[dict[str, object]] = []
    code_mixed_rows.extend(_build_code_mixed_rows(svm_test_df, "TF-IDF + LinearSVC"))
    code_mixed_rows.extend(_build_code_mixed_rows(nb_test_df, "TF-IDF + MultinomialNB"))
    code_mixed_df = pd.DataFrame(code_mixed_rows)
    if not code_mixed_df.empty:
        code_mixed_df["Language_Group"] = pd.Categorical(
            code_mixed_df["Language_Group"],
            categories=CODE_MIXED_LANGUAGE_ORDER,
            ordered=True,
        )
        code_mixed_df["Model"] = pd.Categorical(
            code_mixed_df["Model"],
            categories=CODE_MIXED_MODEL_ORDER,
            ordered=True,
        )
        code_mixed_df = code_mixed_df.sort_values(["Language_Group", "Model"]).reset_index(drop=True)
    save_table(code_mixed_df, MODEL_COMPARISON_CODE_MIXED_TEST_CSV, MODEL_COMPARISON_CODE_MIXED_TEST_PARQUET)

    print(f"Train rows: {len(train_df)}")
    print(f"Validation rows: {len(val_df)}")
    print(f"Test rows: {len(test_df)}")
    print(f"SVM test macro F1: {svm_metrics['test_macro_f1']:.4f}")
    print(f"NB test macro F1: {nb_metrics['test_macro_f1']:.4f}")
    print(f"Saved comparison table: {MODEL_COMPARISON_SUMMARY_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
