from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import MODELS_DIR, RESULTS_DIR
from pipelines.common import PipelineSpec, build_parser, print_spec
from supervised_model_support import TextSelector


ANNOTATION_DIR = RESULTS_DIR / "annotation_packs"
THEME_PACK_CSV = ANNOTATION_DIR / "theme_routing_supervised_annotation_pack.csv"
MODEL_PATH = MODELS_DIR / "theme_routing_supervised_linear_svc.joblib"
METRICS_JSON = RESULTS_DIR / "theme_routing_supervised_metrics.json"
PREDICTIONS_CSV = RESULTS_DIR / "theme_routing_supervised_predictions.csv"

SPEC = PipelineSpec(
    name="20_train_theme_routing_supervised",
    description="Train a standalone supervised broad-theme classifier from the reviewed annotation pack.",
    notebook_sections=(
        "Supervised upgrade: standalone broad-theme classifier",
        "Engineering support: local classical theme-routing baseline before GPU retraining",
    ),
    inputs=(THEME_PACK_CSV,),
    outputs=(MODEL_PATH, METRICS_JSON, PREDICTIONS_CSV),
)

def _load_annotations() -> pd.DataFrame:
    df = pd.read_csv(THEME_PACK_CSV, encoding="utf-8-sig")
    df["gold_broad_theme"] = df.get("gold_broad_theme", "").fillna("").astype(str).str.strip()
    df["text"] = df.get("text", "").fillna("").astype(str)
    df = df[df["gold_broad_theme"] != ""].copy()
    return df.reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser(SPEC)
    args = parser.parse_args(argv)
    print_spec(SPEC)
    if args.describe:
        return 0

    df = _load_annotations()
    if df.empty:
        print("No reviewed theme labels found. Fill gold_broad_theme first.")
        return 1
    if df["gold_broad_theme"].nunique() < 2:
        print("At least two theme labels are required for supervised training.")
        return 1

    label_counts = df["gold_broad_theme"].value_counts()
    valid_labels = label_counts[label_counts >= 2].index.tolist()
    filtered = df[df["gold_broad_theme"].isin(valid_labels)].copy()
    if filtered["gold_broad_theme"].nunique() < 2:
        print("Need at least two themes with 2 or more reviewed rows each.")
        return 1

    train_df, test_df = train_test_split(
        filtered,
        test_size=0.2,
        random_state=20260409,
        stratify=filtered["gold_broad_theme"],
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
                                    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000)),
                                ]
                            ),
                        ),
                        (
                            "char",
                            Pipeline(
                                [
                                    ("select", TextSelector("text")),
                                    ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=50000)),
                                ]
                            ),
                        ),
                    ]
                ),
            ),
            ("clf", LinearSVC(class_weight="balanced", random_state=20260409)),
        ]
    )
    model.fit(train_df, train_df["gold_broad_theme"])

    pred = model.predict(test_df)
    predictions = test_df.copy()
    predictions["predicted_broad_theme"] = pred
    predictions.to_csv(PREDICTIONS_CSV, index=False, encoding="utf-8-sig")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    label_order = sorted(filtered["gold_broad_theme"].unique().tolist())
    metrics = {
        "rows_used": int(len(filtered)),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "accuracy": float(accuracy_score(test_df["gold_broad_theme"], pred)),
        "macro_f1": float(f1_score(test_df["gold_broad_theme"], pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(test_df["gold_broad_theme"], pred, average="weighted", zero_division=0)),
        "model_family": "word+char_tfidf_linear_svc",
        "label_order": label_order,
        "confusion_matrix": confusion_matrix(test_df["gold_broad_theme"], pred, labels=label_order).tolist(),
        "classification_report": classification_report(
            test_df["gold_broad_theme"],
            pred,
            labels=label_order,
            output_dict=True,
            zero_division=0,
        ),
        "language_distribution": filtered["final_lang"].fillna("unknown").astype(str).value_counts().to_dict(),
    }
    METRICS_JSON.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Saved theme model: {MODEL_PATH}")
    print(f"Saved theme metrics: {METRICS_JSON}")
    print(f"Saved theme predictions: {PREDICTIONS_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
