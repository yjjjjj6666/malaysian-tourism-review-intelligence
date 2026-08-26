"""
Run TF-IDF + Logistic Regression baseline for complaint-topic classification.

This is the required non-neural baseline for the thesis/journal experiment.
It uses the Round-4 manually verified complaint-topic gold set:

- train: data/complaint_gold_round4/complaint_gold_neg_only_train.csv
- val:   data/complaint_gold_round4/complaint_gold_neg_only_val.csv
- test:  data/complaint_gold_round4/complaint_gold_neg_only_test.csv

Evaluation buckets are fixed to:

- en
- zh
- ms_related

The single "other" language row is excluded from reported evaluation.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "complaint_gold_round4"
OUT_DIR = ROOT / "results" / "complaint_topic_training_round4" / "tfidf_logreg"
OUT_DIR.mkdir(parents=True, exist_ok=True)

LABELS = [
    "food",
    "service",
    "facility_condition",
    "cleanliness",
    "value",
    "location_access",
    "other",
]
LANG_BUCKETS = ["en", "zh", "ms_related"]


def load_split(name: str) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / f"complaint_gold_neg_only_{name}.csv", encoding="utf-8-sig")
    df["text"] = df["text"].fillna("").astype(str)
    df["label"] = df["verified_complaint_topic"].astype(str)
    df["lang_bucket"] = df["lang_group_final"].astype(str)
    df = df[df["label"].isin(LABELS)].copy()
    return df.reset_index(drop=True)


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    if n == 0:
        return {"n": 0, "score": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    scores: list[float] = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        scores.append(metric_fn(y_true[idx], y_pred[idx]))
    score = metric_fn(y_true, y_pred)
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return {"n": int(n), "score": float(score), "ci_low": float(lo), "ci_high": float(hi)}


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0))


def class_f1(label: str) -> Callable[[np.ndarray, np.ndarray], float]:
    return lambda yt, yp: float(f1_score(yt, yp, labels=[label], average="macro", zero_division=0))


def evaluate(df: pd.DataFrame, pred: np.ndarray, split_name: str) -> dict:
    y = df["label"].to_numpy()
    pred = np.asarray(pred)
    metrics: dict = {
        "split": split_name,
        "n": int(len(df)),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": macro_f1(y, pred),
        "weighted_f1": float(f1_score(y, pred, labels=LABELS, average="weighted", zero_division=0)),
        "bootstrap_overall_macro_f1": bootstrap_ci(y, pred, macro_f1),
        "per_language": {},
        "per_class": {},
    }
    for lang in LANG_BUCKETS:
        mask = df["lang_bucket"].eq(lang).to_numpy()
        metrics["per_language"][lang] = bootstrap_ci(y[mask], pred[mask], macro_f1)
    for label in LABELS:
        metrics["per_class"][label] = bootstrap_ci(y, pred, class_f1(label))
    return metrics


def save_predictions(df: pd.DataFrame, pred: np.ndarray, split: str) -> None:
    out = df.copy()
    out["pred_complaint_topic"] = pred
    out["correct"] = out["pred_complaint_topic"].eq(out["label"])
    out.to_csv(OUT_DIR / f"{split}_predictions.csv", index=False, encoding="utf-8-sig")


def main() -> None:
    train = load_split("train")
    val = load_split("val")
    test = load_split("test")

    # Keep all train rows, but report only the three thesis buckets.
    train_report = train[train["lang_bucket"].isin(LANG_BUCKETS)]
    val = val[val["lang_bucket"].isin(LANG_BUCKETS)].reset_index(drop=True)
    test = test[test["lang_bucket"].isin(LANG_BUCKETS)].reset_index(drop=True)

    print("[data]")
    print(f"  train={len(train)} (reported buckets={len(train_report)})")
    print(f"  val={len(val)} test={len(test)}")
    print("[train topics]")
    print(train["label"].value_counts().to_string())

    # Character n-grams are robust for Chinese, English and Malay/code-switching.
    # Word n-grams help English/Malay phrase-level cues.
    vectorizer = FeatureUnion(
        [
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=1,
                    max_features=120_000,
                    sublinear_tf=True,
                ),
            ),
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    token_pattern=r"(?u)\b\w+\b",
                    min_df=1,
                    max_features=80_000,
                    sublinear_tf=True,
                    lowercase=True,
                ),
            ),
        ]
    )
    x_train = vectorizer.fit_transform(train["text"])
    x_val = vectorizer.transform(val["text"])
    x_test = vectorizer.transform(test["text"])
    assert sparse.issparse(x_train)

    clf = OneVsRestClassifier(
        LogisticRegression(
            class_weight="balanced",
            C=2.0,
            max_iter=2000,
            solver="liblinear",
            random_state=42,
        )
    )
    clf.fit(x_train, train["label"])

    pred_val = clf.predict(x_val)
    pred_test = clf.predict(x_test)
    save_predictions(val, pred_val, "val")
    save_predictions(test, pred_test, "test")

    metrics = {
        "model": "TF-IDF(char 3-5 + word 1-2) + LogisticRegression(class_weight=balanced)",
        "labels": LABELS,
        "language_buckets": LANG_BUCKETS,
        "train_distribution": train["label"].value_counts().to_dict(),
        "val": evaluate(val, pred_val, "val"),
        "test": evaluate(test, pred_test, "test"),
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    report = classification_report(test["label"], pred_test, labels=LABELS, zero_division=0)
    (OUT_DIR / "classification_report_test.txt").write_text(report, encoding="utf-8")

    summary_rows = [
        {
            "model": "tfidf_logreg",
            "split": "val",
            "n": metrics["val"]["n"],
            "accuracy": metrics["val"]["accuracy"],
            "macro_f1": metrics["val"]["macro_f1"],
            "weighted_f1": metrics["val"]["weighted_f1"],
            "neutral_f1": None,
            "ci_low": metrics["val"]["bootstrap_overall_macro_f1"]["ci_low"],
            "ci_high": metrics["val"]["bootstrap_overall_macro_f1"]["ci_high"],
        },
        {
            "model": "tfidf_logreg",
            "split": "test",
            "n": metrics["test"]["n"],
            "accuracy": metrics["test"]["accuracy"],
            "macro_f1": metrics["test"]["macro_f1"],
            "weighted_f1": metrics["test"]["weighted_f1"],
            "neutral_f1": None,
            "ci_low": metrics["test"]["bootstrap_overall_macro_f1"]["ci_low"],
            "ci_high": metrics["test"]["bootstrap_overall_macro_f1"]["ci_high"],
        },
    ]
    pd.DataFrame(summary_rows).to_csv(OUT_DIR / "main_table.csv", index=False, encoding="utf-8-sig")

    run_manifest = {
        "run_name": "complaint_topic_round4_tfidf_logreg",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "script": str(Path(__file__).relative_to(ROOT)),
        "data_dir": str(DATA_DIR.relative_to(ROOT)),
        "output_dir": str(OUT_DIR.relative_to(ROOT)),
        "model": metrics["model"],
        "labels": LABELS,
        "language_buckets": LANG_BUCKETS,
        "train_rows_total": int(len(train)),
        "train_rows_reported_buckets": int(len(train_report)),
        "val_rows": int(len(val)),
        "test_rows": int(len(test)),
    }
    (OUT_DIR / "run_manifest.json").write_text(json.dumps(run_manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# TF-IDF + Logistic Regression Complaint Topic Baseline",
        "",
        f"- val macro-F1: {metrics['val']['macro_f1']:.4f}",
        f"- test macro-F1: {metrics['test']['macro_f1']:.4f}",
        f"- test accuracy: {metrics['test']['accuracy']:.4f}",
        "",
        "## Test Macro-F1 Bootstrap 95% CI",
        "```",
        json.dumps(metrics["test"]["bootstrap_overall_macro_f1"], ensure_ascii=False, indent=2),
        "```",
        "",
        "## Test Per-Language Macro-F1",
        "```",
    ]
    for lang, item in metrics["test"]["per_language"].items():
        lines.append(f"{lang:<12} n={item['n']:<4} score={item['score']:.4f} CI=[{item['ci_low']:.4f}, {item['ci_high']:.4f}]")
    lines.extend(["```", "", "## Test Per-Class F1", "```"])
    for label, item in metrics["test"]["per_class"].items():
        lines.append(f"{label:<20} score={item['score']:.4f} CI=[{item['ci_low']:.4f}, {item['ci_high']:.4f}]")
    lines.extend(["```", "", "## Classification Report", "```", report, "```"])
    (OUT_DIR / "README_RESULTS.md").write_text("\n".join(lines), encoding="utf-8")

    print("[done]")
    print(f"  val macro-F1={metrics['val']['macro_f1']:.4f}")
    print(f"  test macro-F1={metrics['test']['macro_f1']:.4f}")
    print(f"  outputs -> {OUT_DIR}")


if __name__ == "__main__":
    main()
