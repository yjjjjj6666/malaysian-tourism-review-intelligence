from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    LANGUAGE_BALANCED_BASELINE_BY_LANGUAGE_CSV,
    LANGUAGE_BALANCED_BASELINE_COMPARISON_CSV,
    LANGUAGE_BALANCED_BASELINE_REPORT_MD,
    PROCESSED_TEST_CSV,
    PROCESSED_TEST_PARQUET,
    PROCESSED_TRAIN_CSV,
    PROCESSED_TRAIN_LANGUAGE_BALANCED_CSV,
    PROCESSED_TRAIN_LANGUAGE_BALANCED_PARQUET,
    PROCESSED_TRAIN_PARQUET,
    PROCESSED_VAL_CSV,
    PROCESSED_VAL_PARQUET,
    ensure_phase1_dirs,
)
from pipelines.common import PipelineSpec, build_parser, print_spec
from pipelines.review_data import read_table


SPEC = PipelineSpec(
    name="16_compare_language_balanced_baselines",
    description="Compare TF-IDF baseline performance between the original train split and the language-balanced train split.",
    notebook_sections=(
        "Supplemental multilingual training validation",
        "Original-vs-balanced baseline comparison",
    ),
    inputs=(
        PROCESSED_TRAIN_CSV,
        PROCESSED_TRAIN_LANGUAGE_BALANCED_CSV,
        PROCESSED_VAL_CSV,
        PROCESSED_TEST_CSV,
    ),
    outputs=(
        LANGUAGE_BALANCED_BASELINE_COMPARISON_CSV,
        LANGUAGE_BALANCED_BASELINE_BY_LANGUAGE_CSV,
        LANGUAGE_BALANCED_BASELINE_REPORT_MD,
    ),
)


def _load_split(path: Path) -> pd.DataFrame:
    df = read_table(path).copy()
    df["text"] = df["text"].fillna("").astype(str)
    df["label"] = df["label"].astype(str)
    if "final_lang" in df.columns:
        df["final_lang"] = df["final_lang"].fillna("unk").astype(str)
    return df


def _build_pipeline(model_name: str, max_features: int, min_df: int, random_state: int) -> Pipeline:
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
        raise ValueError(model_name)
    return Pipeline([("tfidf", vectorizer), ("clf", classifier)])


def _overall_row(training_mode: str, model_label: str, val_df: pd.DataFrame, val_pred: pd.Series, test_df: pd.DataFrame, test_pred: pd.Series) -> dict[str, object]:
    return {
        "training_mode": training_mode,
        "model": model_label,
        "val_accuracy": float(accuracy_score(val_df["label"], val_pred)),
        "val_macro_f1": float(f1_score(val_df["label"], val_pred, average="macro", zero_division=0)),
        "test_accuracy": float(accuracy_score(test_df["label"], test_pred)),
        "test_macro_f1": float(f1_score(test_df["label"], test_pred, average="macro", zero_division=0)),
        "test_weighted_f1": float(f1_score(test_df["label"], test_pred, average="weighted", zero_division=0)),
    }


def _per_language_rows(training_mode: str, model_label: str, split_name: str, df: pd.DataFrame, predictions: pd.Series) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    working = df.copy().reset_index(drop=True)
    working["pred_label"] = predictions.astype(str).reset_index(drop=True)
    if "final_lang" not in working.columns:
        return output
    for language in sorted(working["final_lang"].dropna().astype(str).unique()):
        subset = working[working["final_lang"] == language].copy()
        if subset.empty:
            continue
        output.append(
            {
                "training_mode": training_mode,
                "model": model_label,
                "split": split_name,
                "language": language,
                "support": int(len(subset)),
                "accuracy": float(accuracy_score(subset["label"], subset["pred_label"])),
                "macro_f1": float(f1_score(subset["label"], subset["pred_label"], average="macro", zero_division=0)),
                "weighted_f1": float(f1_score(subset["label"], subset["pred_label"], average="weighted", zero_division=0)),
            }
        )
    return output


def _fit_and_score(training_mode: str, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, max_features: int, min_df: int, random_state: int) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    overall_rows: list[dict[str, object]] = []
    language_rows: list[dict[str, object]] = []
    for key, label in [("svm", "TF-IDF + LinearSVC"), ("nb", "TF-IDF + MultinomialNB")]:
        pipe = _build_pipeline(key, max_features=max_features, min_df=min_df, random_state=random_state)
        pipe.fit(train_df["text"], train_df["label"])
        val_pred = pd.Series(pipe.predict(val_df["text"]))
        test_pred = pd.Series(pipe.predict(test_df["text"]))
        overall_rows.append(_overall_row(training_mode, label, val_df, val_pred, test_df, test_pred))
        language_rows.extend(_per_language_rows(training_mode, label, "Validation", val_df, val_pred))
        language_rows.extend(_per_language_rows(training_mode, label, "Test", test_df, test_pred))
    return overall_rows, language_rows


def _build_report(overall_df: pd.DataFrame, language_df: pd.DataFrame) -> str:
    lines = [
        "# Language-Balanced Baseline Comparison",
        "",
        "## Purpose",
        "",
        "Compare the current baseline models when trained on:",
        "",
        "- the original train split",
        "- the language-balanced train split",
        "",
    ]
    for model in overall_df["model"].drop_duplicates().tolist():
        subset = overall_df[overall_df["model"] == model].copy()
        lines.extend([f"## {model}", ""])
        for _, row in subset.iterrows():
            lines.extend(
                [
                    f"### {row['training_mode']}",
                    "",
                    f"- validation accuracy: `{row['val_accuracy']:.4f}`",
                    f"- validation macro F1: `{row['val_macro_f1']:.4f}`",
                    f"- test accuracy: `{row['test_accuracy']:.4f}`",
                    f"- test macro F1: `{row['test_macro_f1']:.4f}`",
                    f"- test weighted F1: `{row['test_weighted_f1']:.4f}`",
                    "",
                ]
            )
        test_rows = language_df[(language_df["model"] == model) & (language_df["split"] == "Test")].copy()
        if not test_rows.empty:
            lines.extend(["### Test By Language", ""])
            for _, row in test_rows.iterrows():
                lines.append(
                    f"- {row['training_mode']} / {row['language']}: support `{int(row['support'])}`, accuracy `{row['accuracy']:.4f}`, macro F1 `{row['macro_f1']:.4f}`"
                )
            lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ensure_phase1_dirs()
    parser = build_parser(SPEC)
    parser.add_argument(
        "--train-path",
        type=Path,
        default=PROCESSED_TRAIN_PARQUET if PROCESSED_TRAIN_PARQUET.exists() else PROCESSED_TRAIN_CSV,
        help="Original train split path.",
    )
    parser.add_argument(
        "--balanced-train-path",
        type=Path,
        default=PROCESSED_TRAIN_LANGUAGE_BALANCED_PARQUET if PROCESSED_TRAIN_LANGUAGE_BALANCED_PARQUET.exists() else PROCESSED_TRAIN_LANGUAGE_BALANCED_CSV,
        help="Language-balanced train split path.",
    )
    parser.add_argument(
        "--val-path",
        type=Path,
        default=PROCESSED_VAL_PARQUET if PROCESSED_VAL_PARQUET.exists() else PROCESSED_VAL_CSV,
        help="Validation split path.",
    )
    parser.add_argument(
        "--test-path",
        type=Path,
        default=PROCESSED_TEST_PARQUET if PROCESSED_TEST_PARQUET.exists() else PROCESSED_TEST_CSV,
        help="Test split path.",
    )
    parser.add_argument("--max-features", type=int, default=50000)
    parser.add_argument("--min-df", type=int, default=2)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args(argv)

    print_spec(SPEC)

    original_train = _load_split(args.train_path)
    balanced_train = _load_split(args.balanced_train_path)
    val_df = _load_split(args.val_path)
    test_df = _load_split(args.test_path)

    overall_rows: list[dict[str, object]] = []
    language_rows: list[dict[str, object]] = []

    for mode_name, train_df in [("original_train", original_train), ("language_balanced_train", balanced_train)]:
        mode_overall, mode_language = _fit_and_score(
            mode_name,
            train_df,
            val_df,
            test_df,
            max_features=args.max_features,
            min_df=args.min_df,
            random_state=args.random_state,
        )
        overall_rows.extend(mode_overall)
        language_rows.extend(mode_language)

    overall_df = pd.DataFrame(overall_rows)
    language_df = pd.DataFrame(language_rows)
    overall_df.to_csv(LANGUAGE_BALANCED_BASELINE_COMPARISON_CSV, index=False)
    language_df.to_csv(LANGUAGE_BALANCED_BASELINE_BY_LANGUAGE_CSV, index=False)
    LANGUAGE_BALANCED_BASELINE_REPORT_MD.write_text(_build_report(overall_df, language_df), encoding="utf-8")

    print(overall_df.to_string(index=False))
    print(f"Saved overall comparison: {LANGUAGE_BALANCED_BASELINE_COMPARISON_CSV}")
    print(f"Saved by-language comparison: {LANGUAGE_BALANCED_BASELINE_BY_LANGUAGE_CSV}")
    print(f"Saved report: {LANGUAGE_BALANCED_BASELINE_REPORT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
