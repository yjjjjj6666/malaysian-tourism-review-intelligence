"""Run a lightweight multi-label complaint-topic baseline.

This is a P2 pilot, not a replacement for the frozen single-label thesis
results. It trains TF-IDF + One-vs-Rest Logistic Regression on the multi-label
dataset created by scripts/build_complaint_multilabel_round4.py.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "complaint_multilabel_round4"
OUT_DIR = ROOT / "results" / "complaint_multilabel_baseline"

LABELS = [
    "food",
    "service",
    "facility_condition",
    "cleanliness",
    "value",
    "location_access",
    "other",
]
ML_COLUMNS = [f"ml_{label}" for label in LABELS]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument(
        "--tune-threshold",
        action="store_true",
        default=True,
        help="Tune a global threshold on validation macro-F1.",
    )
    parser.add_argument("--no-tune-threshold", action="store_false", dest="tune_threshold")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def load_split(data_dir: Path, split: str) -> pd.DataFrame:
    path = data_dir / f"{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run build_complaint_multilabel_round4.py first.")
    df = pd.read_csv(path)
    df["text"] = df["text"].fillna("").astype(str)
    for col in ML_COLUMNS:
        if col not in df.columns:
            raise ValueError(f"Missing multi-label column: {col}")
    return df


def get_xy(df: pd.DataFrame) -> tuple[pd.Series, np.ndarray]:
    return df["text"], df[ML_COLUMNS].astype(int).to_numpy()


def make_model() -> Pipeline:
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=60000,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                OneVsRestClassifier(
                    LogisticRegression(
                        solver="liblinear",
                        class_weight="balanced",
                        max_iter=2000,
                        random_state=20260508,
                    )
                ),
            ),
        ]
    )


def ensure_at_least_one_label(scores: np.ndarray, preds: np.ndarray) -> np.ndarray:
    fixed = preds.copy()
    empty = fixed.sum(axis=1) == 0
    if empty.any():
        best = np.argmax(scores[empty], axis=1)
        fixed[np.where(empty)[0], best] = 1
    return fixed


def predict_with_threshold(model: Pipeline, texts: pd.Series, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(texts)
    else:
        raw = model.decision_function(texts)
        scores = 1.0 / (1.0 + np.exp(-raw))
    preds = (scores >= threshold).astype(int)
    preds = ensure_at_least_one_label(scores, preds)
    return scores, preds


def label_list(row: np.ndarray) -> str:
    return ";".join(label for label, value in zip(LABELS, row) if int(value) == 1)


def evaluate(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray | None = None) -> dict[str, object]:
    result: dict[str, object] = {
        "n": int(len(y_true)),
        "subset_accuracy": float(accuracy_score(y_true, y_pred)),
        "hamming_loss": float(hamming_loss(y_true, y_pred)),
        "micro_precision": float(precision_score(y_true, y_pred, average="micro", zero_division=0)),
        "micro_recall": float(recall_score(y_true, y_pred, average="micro", zero_division=0)),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "samples_f1": float(f1_score(y_true, y_pred, average="samples", zero_division=0)),
        "true_label_cardinality": float(y_true.sum(axis=1).mean()),
        "pred_label_cardinality": float(y_pred.sum(axis=1).mean()),
        "label_cardinality_mae": float(np.abs(y_true.sum(axis=1) - y_pred.sum(axis=1)).mean()),
    }
    per_label = {}
    for idx, label in enumerate(LABELS):
        per_label[label] = {
            "support": int(y_true[:, idx].sum()),
            "predicted": int(y_pred[:, idx].sum()),
            "precision": float(precision_score(y_true[:, idx], y_pred[:, idx], zero_division=0)),
            "recall": float(recall_score(y_true[:, idx], y_pred[:, idx], zero_division=0)),
            "f1": float(f1_score(y_true[:, idx], y_pred[:, idx], zero_division=0)),
        }
    result["per_label"] = per_label
    return result


def tune_threshold(model: Pipeline, x_val: pd.Series, y_val: np.ndarray) -> tuple[float, list[dict[str, float]]]:
    records = []
    best_threshold = 0.50
    best_score = -1.0
    for threshold in np.arange(0.15, 0.86, 0.05):
        scores, preds = predict_with_threshold(model, x_val, float(threshold))
        macro_f1 = f1_score(y_val, preds, average="macro", zero_division=0)
        micro_f1 = f1_score(y_val, preds, average="micro", zero_division=0)
        records.append(
            {
                "threshold": float(round(threshold, 2)),
                "macro_f1": float(macro_f1),
                "micro_f1": float(micro_f1),
                "label_cardinality": float(preds.sum(axis=1).mean()),
            }
        )
        if macro_f1 > best_score:
            best_score = macro_f1
            best_threshold = float(threshold)
    return best_threshold, records


def write_predictions(
    out_path: Path,
    df: pd.DataFrame,
    scores: np.ndarray,
    preds: np.ndarray,
) -> None:
    out = df.copy()
    true_y = df[ML_COLUMNS].astype(int).to_numpy()
    out["true_label_set"] = [label_list(row) for row in true_y]
    out["pred_label_set"] = [label_list(row) for row in preds]
    out["exact_match"] = (true_y == preds).all(axis=1)
    for idx, label in enumerate(LABELS):
        out[f"score_{label}"] = scores[:, idx]
        out[f"pred_{label}"] = preds[:, idx]
    keep = [
        col
        for col in [
            "row_num",
            "text",
            "primary_label",
            "secondary_topic_optional",
            "multi_label_set",
            "true_label_set",
            "pred_label_set",
            "exact_match",
            "lang_group_final",
            "domain",
        ]
        if col in out.columns
    ]
    keep += [f"score_{label}" for label in LABELS] + [f"pred_{label}" for label in LABELS]
    out[keep].to_csv(out_path, index=False, encoding="utf-8-sig")


def main() -> int:
    args = parse_args()
    train_df = load_split(args.data_dir, "train")
    val_df = load_split(args.data_dir, "val")
    test_df = load_split(args.data_dir, "test")
    audit_df = load_split(args.data_dir, "natural_audit")

    x_train, y_train = get_xy(train_df)
    x_val, y_val = get_xy(val_df)
    x_test, y_test = get_xy(test_df)
    x_audit, y_audit = get_xy(audit_df)

    if args.dry_run:
        print(f"train={len(train_df)} val={len(val_df)} test={len(test_df)} audit={len(audit_df)}")
        print(f"label columns={ML_COLUMNS}")
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model = make_model()
    model.fit(x_train, y_train)

    if args.threshold is not None:
        threshold = args.threshold
        threshold_records = []
    elif args.tune_threshold:
        threshold, threshold_records = tune_threshold(model, x_val, y_val)
    else:
        threshold = 0.50
        threshold_records = []

    metrics: dict[str, object] = {
        "model": "TF-IDF + OneVsRest LogisticRegression",
        "task": "multi-label complaint topic pilot",
        "labels": LABELS,
        "threshold": float(threshold),
        "threshold_tuning": threshold_records,
        "note": (
            "This is a lightweight P2 pilot using primary + optional secondary labels. "
            "It is not directly comparable with the frozen single-label macro-F1."
        ),
    }

    for split, df, x, y in [
        ("val", val_df, x_val, y_val),
        ("test", test_df, x_test, y_test),
        ("natural_audit", audit_df, x_audit, y_audit),
    ]:
        scores, preds = predict_with_threshold(model, x, threshold)
        metrics[split] = evaluate(y, preds, scores)
        write_predictions(args.out_dir / f"{split}_predictions.csv", df, scores, preds)

    (args.out_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    joblib.dump(model, args.out_dir / "tfidf_ovr_logreg_multilabel.joblib")

    report = [
        "# Multi-label Complaint Topic Pilot",
        "",
        f"Threshold: {threshold:.2f}",
        "",
        "## Test Results",
        "",
        f"- Micro-F1: {metrics['test']['micro_f1']:.4f}",
        f"- Macro-F1: {metrics['test']['macro_f1']:.4f}",
        f"- Samples-F1: {metrics['test']['samples_f1']:.4f}",
        f"- Subset accuracy: {metrics['test']['subset_accuracy']:.4f}",
        f"- Hamming loss: {metrics['test']['hamming_loss']:.4f}",
        "",
        "## Note",
        "",
        "This pilot evaluates whether the project should move from single-label to multi-label complaint topic identification.",
    ]
    (args.out_dir / "report.md").write_text("\n".join(report), encoding="utf-8")

    print(json.dumps({"threshold": threshold, "test": metrics["test"]}, ensure_ascii=False, indent=2))
    print(f"Wrote {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
