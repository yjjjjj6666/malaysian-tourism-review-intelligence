from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import (
    MBERT_TEST_PREDICTIONS_CSV,
    MBERT_TRAINED_MODEL_DIR,
    MBERT_VAL_PREDICTIONS_CSV,
    PROCESSED_TEST_CSV,
    PROCESSED_VAL_CSV,
    RESULTS_DIR,
)
from review_lab_analysis import build_clause_sentiment


LABEL_MAP = {0: "neg", 1: "neu", 2: "pos"}
SPLIT_FILES = {
    "Validation": (PROCESSED_VAL_CSV, MBERT_VAL_PREDICTIONS_CSV),
    "Test": (PROCESSED_TEST_CSV, MBERT_TEST_PREDICTIONS_CSV),
}
OUTPUT_DIR = RESULTS_DIR


def compute_summary(y_true: pd.Series, y_pred: pd.Series) -> dict[str, float]:
    report = classification_report(
        y_true,
        y_pred,
        labels=["neg", "neu", "pos"],
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 6),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 6),
        "neutral_f1": round(float(report["neu"]["f1-score"]), 6),
        "neutral_precision": round(float(report["neu"]["precision"]), 6),
        "neutral_recall": round(float(report["neu"]["recall"]), 6),
        "support": int(len(y_true)),
    }


def evaluate_by_language(df: pd.DataFrame, model_name: str, split_name: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for language, lang_df in df.groupby("final_lang", dropna=False):
        if lang_df.empty:
            continue
        language_name = str(language or "unknown")
        summary = compute_summary(lang_df["label"], lang_df["pred_label"])
        rows.append(
            {
                "Model": model_name,
                "Split": split_name,
                "Language": language_name,
                "Support": int(len(lang_df)),
                "Accuracy": summary["accuracy"],
                "Macro_F1": summary["macro_f1"],
                "Weighted_F1": summary["weighted_f1"],
                "Neutral_F1": summary["neutral_f1"],
            }
        )
    return rows


def run_clause_predictions(split_name: str, split_df: pd.DataFrame, tokenizer, model) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    total = len(split_df)
    for idx, row in split_df.iterrows():
        if idx and idx % 250 == 0:
            print(f"[{split_name}] clause inference {idx}/{total}")
        result = build_clause_sentiment(
            text=str(row["text"]),
            tokenizer=tokenizer,
            model=model,
            label_map=LABEL_MAP,
        )
        rows.append(
            {
                "review_id": row["review_id"],
                "pred_label": result["sentiment_label"],
                "prob_neg": result["neg_prob"],
                "prob_neu": result["neu_prob"],
                "prob_pos": result["pos_prob"],
                "aggregation_mode": result["aggregation_mode"],
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    print("Loading mBERT model...")
    tokenizer = AutoTokenizer.from_pretrained(MBERT_TRAINED_MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MBERT_TRAINED_MODEL_DIR)
    model.eval()
    torch.set_grad_enabled(False)

    overall_rows: list[dict[str, object]] = []
    by_language_rows: list[dict[str, object]] = []

    for split_name, (split_path, whole_review_pred_path) in SPLIT_FILES.items():
        print(f"Reading {split_name} split from {split_path}")
        split_df = pd.read_csv(split_path)
        split_df["label"] = split_df["label"].astype(str)
        split_df["final_lang"] = split_df["final_lang"].fillna("unknown").astype(str)

        whole_df = pd.read_csv(whole_review_pred_path)[["review_id", "pred_label", "prob_neg", "prob_neu", "prob_pos"]]
        whole_df = whole_df.rename(
            columns={
                "pred_label": "whole_pred_label",
                "prob_neg": "whole_prob_neg",
                "prob_neu": "whole_prob_neu",
                "prob_pos": "whole_prob_pos",
            }
        )
        merged_whole = split_df.merge(whole_df, on="review_id", how="left", validate="one_to_one")
        merged_whole["pred_label"] = merged_whole["whole_pred_label"]
        whole_summary = compute_summary(merged_whole["label"], merged_whole["pred_label"])
        overall_rows.append(
            {
                "Model_Variant": "Plain review-level mBERT",
                "Split": split_name,
                **whole_summary,
            }
        )
        by_language_rows.extend(evaluate_by_language(merged_whole, "Plain review-level mBERT", split_name))

        print(f"Running clause-level inference for {split_name}...")
        clause_pred_df = run_clause_predictions(split_name, split_df, tokenizer, model)
        clause_path = OUTPUT_DIR / f"mbert_{split_name.lower()}_clause_weighted_predictions.csv"
        clause_pred_df.to_csv(clause_path, index=False)
        print(f"Saved clause-level predictions to {clause_path}")

        merged_clause = split_df.merge(clause_pred_df, on="review_id", how="left", validate="one_to_one")
        clause_summary = compute_summary(merged_clause["label"], merged_clause["pred_label"])
        overall_rows.append(
            {
                "Model_Variant": "Clause-level aggregation mBERT",
                "Split": split_name,
                **clause_summary,
            }
        )
        by_language_rows.extend(evaluate_by_language(merged_clause, "Clause-level aggregation mBERT", split_name))

    overall_df = pd.DataFrame(overall_rows)
    by_language_df = pd.DataFrame(by_language_rows)
    overall_out = OUTPUT_DIR / "mbert_clause_vs_review_summary.csv"
    by_language_out = OUTPUT_DIR / "mbert_clause_vs_review_by_language.csv"
    overall_df.to_csv(overall_out, index=False)
    by_language_df.to_csv(by_language_out, index=False)
    print(f"Saved overall comparison to {overall_out}")
    print(f"Saved language comparison to {by_language_out}")
    print(overall_df.to_string(index=False))


if __name__ == "__main__":
    main()
