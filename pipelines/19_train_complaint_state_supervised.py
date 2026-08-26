from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import MODELS_DIR, RESULTS_DIR
from pipelines.common import PipelineSpec, build_parser, print_spec
from supervised_model_support import TextSelector


ANNOTATION_DIR = RESULTS_DIR / "annotation_packs"
COMPLAINT_PACK_CSV = ANNOTATION_DIR / "complaint_state_supervised_annotation_pack.csv"
MODEL_PATH = MODELS_DIR / "complaint_state_supervised_linear_svc.joblib"
METRICS_JSON = RESULTS_DIR / "complaint_state_supervised_metrics.json"
PREDICTIONS_CSV = RESULTS_DIR / "complaint_state_supervised_predictions.csv"
LABEL_ORDER = ["general_opinion", "complaint", "unresolved_or_escalated"]

SPEC = PipelineSpec(
    name="19_train_complaint_state_supervised",
    description="Train a standalone supervised complaint-state model from the reviewed annotation pack.",
    notebook_sections=(
        "Supervised upgrade: standalone complaint-state classifier",
        "Engineering support: local classical model fallback before GPU transformer retraining",
    ),
    inputs=(COMPLAINT_PACK_CSV,),
    outputs=(MODEL_PATH, METRICS_JSON, PREDICTIONS_CSV),
)

def _load_annotations() -> pd.DataFrame:
    df = pd.read_csv(COMPLAINT_PACK_CSV, encoding="utf-8-sig")
    df["gold_complaint_state"] = df.get("gold_complaint_state", "").fillna("").astype(str).str.strip()
    df["text"] = df.get("text", "").fillna("").astype(str)
    df = df[df["gold_complaint_state"].isin(LABEL_ORDER)].copy()
    return df.reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser(SPEC)
    args = parser.parse_args(argv)
    print_spec(SPEC)
    if args.describe:
        return 0

    df = _load_annotations()
    if df.empty:
        print("No reviewed complaint-state labels found. Fill gold_complaint_state first.")
        return 1
    if df["gold_complaint_state"].nunique() < 2:
        print("At least two complaint-state labels are required for supervised training.")
        return 1

    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        random_state=20260409,
        stratify=df["gold_complaint_state"],
    )

    model = Pipeline(
        [
            (
                "features",
                FeatureUnion(
                    [
                        (
                            "word",
                            Pipeline(
                                [
                                    ("select", TextSelector("text")),
                                    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=40000)),
                                ]
                            ),
                        ),
                        (
                            "char",
                            Pipeline(
                                [
                                    ("select", TextSelector("text")),
                                    ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=40000)),
                                ]
                            ),
                        ),
                    ]
                ),
            ),
            ("clf", LogisticRegression(max_iter=4000, class_weight="balanced")),
        ]
    )
    model.fit(train_df, train_df["gold_complaint_state"])

    pred = model.predict(test_df)
    predictions = test_df.copy()
    predictions["predicted_complaint_state"] = pred
    predictions.to_csv(PREDICTIONS_CSV, index=False, encoding="utf-8-sig")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    metrics = {
        "rows_used": int(len(df)),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "accuracy": float(accuracy_score(test_df["gold_complaint_state"], pred)),
        "macro_f1": float(f1_score(test_df["gold_complaint_state"], pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(test_df["gold_complaint_state"], pred, average="weighted", zero_division=0)),
        "model_family": "word+char_tfidf_logistic_regression",
        "label_order": LABEL_ORDER,
        "confusion_matrix": confusion_matrix(test_df["gold_complaint_state"], pred, labels=LABEL_ORDER).tolist(),
        "classification_report": classification_report(
            test_df["gold_complaint_state"],
            pred,
            labels=LABEL_ORDER,
            output_dict=True,
            zero_division=0,
        ),
        "language_distribution": df["final_lang"].fillna("unknown").astype(str).value_counts().to_dict(),
    }
    METRICS_JSON.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Saved complaint-state model: {MODEL_PATH}")
    print(f"Saved complaint-state metrics: {METRICS_JSON}")
    print(f"Saved complaint-state predictions: {PREDICTIONS_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
