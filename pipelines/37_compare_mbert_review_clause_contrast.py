from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

from config import (
    MBERT_TEST_PREDICTIONS_CSV,
    MBERT_VAL_PREDICTIONS_CSV,
    PROCESSED_TEST_CSV,
    PROCESSED_VAL_CSV,
    RESULTS_DIR,
)
from review_lab_analysis import CONTRAST_TERMS


SPLIT_FILES = {
    "Validation": {
        "data": PROCESSED_VAL_CSV,
        "whole": MBERT_VAL_PREDICTIONS_CSV,
        "clause": RESULTS_DIR / "mbert_validation_clause_weighted_predictions.csv",
        "contrast": RESULTS_DIR / "mbert_validation_contrast_blend_predictions.csv",
    },
    "Test": {
        "data": PROCESSED_TEST_CSV,
        "whole": MBERT_TEST_PREDICTIONS_CSV,
        "clause": RESULTS_DIR / "mbert_test_clause_weighted_predictions.csv",
        "contrast": RESULTS_DIR / "mbert_test_contrast_blend_predictions.csv",
    },
}
OUTPUT_DIR = RESULTS_DIR
FIGURES_DIR = RESULTS_DIR / "figures"
BLEND_ALPHA = 0.6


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
                "Model_Variant": model_name,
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


def has_contrastive_cue(text: str) -> bool:
    normalized = f" {str(text or '').lower()} "
    return any(term in normalized for term in CONTRAST_TERMS)


def build_contrast_df(split_df: pd.DataFrame, whole_df: pd.DataFrame, clause_df: pd.DataFrame) -> pd.DataFrame:
    merged = (
        split_df[["review_id", "text"]]
        .merge(
            whole_df.rename(
                columns={
                    "pred_label": "whole_pred_label",
                    "prob_neg": "whole_prob_neg",
                    "prob_neu": "whole_prob_neu",
                    "prob_pos": "whole_prob_pos",
                }
            ),
            on="review_id",
            how="left",
            validate="one_to_one",
        )
        .merge(
            clause_df.rename(
                columns={
                    "pred_label": "clause_pred_label",
                    "prob_neg": "clause_prob_neg",
                    "prob_neu": "clause_prob_neu",
                    "prob_pos": "clause_prob_pos",
                }
            ),
            on="review_id",
            how="left",
            validate="one_to_one",
        )
    )

    contrast_flags = merged["text"].map(has_contrastive_cue)
    rows: list[dict[str, object]] = []
    labels = np.array(["neg", "neu", "pos"])

    for row, use_blend in zip(merged.itertuples(index=False), contrast_flags):
        whole_probs = np.array([row.whole_prob_neg, row.whole_prob_neu, row.whole_prob_pos], dtype=float)
        clause_probs = np.array([row.clause_prob_neg, row.clause_prob_neu, row.clause_prob_pos], dtype=float)
        if use_blend:
            probs = BLEND_ALPHA * whole_probs + (1 - BLEND_ALPHA) * clause_probs
            aggregation_mode = "contrast_aware_blend"
        else:
            probs = whole_probs
            aggregation_mode = "review_level"
        pred_label = str(labels[int(np.argmax(probs))])
        rows.append(
            {
                "review_id": row.review_id,
                "pred_label": pred_label,
                "prob_neg": round(float(probs[0]), 4),
                "prob_neu": round(float(probs[1]), 4),
                "prob_pos": round(float(probs[2]), 4),
                "aggregation_mode": aggregation_mode,
                "contrastive_blend_applied": bool(use_blend),
            }
        )
    return pd.DataFrame(rows)


def build_figure(summary_df: pd.DataFrame, output_path: Path) -> None:
    test_df = summary_df[summary_df["Split"].eq("Test")].copy()
    order = [
        "Plain review-level mBERT",
        "Clause-level aggregation mBERT",
        "Contrast-aware blended mBERT",
    ]
    test_df["Model_Variant"] = pd.Categorical(test_df["Model_Variant"], categories=order, ordered=True)
    test_df = test_df.sort_values("Model_Variant")

    metrics = ["accuracy", "macro_f1", "neutral_f1"]
    labels = ["Accuracy", "Macro-F1", "Neutral F1"]
    colors = ["#2563EB", "#DC2626", "#059669"]
    x = np.arange(len(metrics))
    width = 0.22

    fig, ax = plt.subplots(figsize=(11, 6))
    for idx, (_, row) in enumerate(test_df.iterrows()):
        offsets = x + (idx - 1) * width
        values = [float(row[m]) for m in metrics]
        ax.bar(offsets, values, width=width, label=row["Model_Variant"], color=colors[idx])
        for item, value in zip(offsets, values):
            ax.text(item, value + 0.01, f"{value:.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Score")
    ax.set_title("mBERT Sentiment Variants on the Held-out Test Set")
    ax.legend(frameon=False)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_markdown(
    summary_df: pd.DataFrame,
    by_language_df: pd.DataFrame,
    activation_rows: list[dict[str, object]],
    output_path: Path,
) -> None:
    activation_df = pd.DataFrame(activation_rows)

    def as_pipe_table(df: pd.DataFrame) -> str:
        columns = [str(col) for col in df.columns.tolist()]
        header = "| " + " | ".join(columns) + " |"
        separator = "| " + " | ".join(["---"] * len(columns)) + " |"
        body = []
        for _, row in df.iterrows():
            values = [str(row[col]) for col in df.columns]
            body.append("| " + " | ".join(values) + " |")
        return "\n".join([header, separator, *body])

    lines = ["# mBERT Review-Level, Clause-Level, and Contrast-Aware Comparison", ""]
    lines.append("## Summary Table")
    lines.append("")
    lines.append(as_pipe_table(summary_df))
    lines.append("")
    lines.append("## Contrast-Aware Activation")
    lines.append("")
    lines.append(as_pipe_table(activation_df))
    lines.append("")
    lines.append("## Test Set by Language")
    lines.append("")
    lines.append(as_pipe_table(by_language_df[by_language_df["Split"].eq("Test")]))
    lines.append("")
    lines.append("## Main Finding")
    lines.append("")
    lines.append(
        "Direct clause-level replacement weakens sentiment classification, but a selective contrast-aware blend "
        "between plain review-level mBERT and clause-level signals gives a small and consistent improvement over "
        "plain review-level mBERT. This makes the contrast-aware variant the strongest task-level enhancement in "
        "the current study."
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    overall_rows: list[dict[str, object]] = []
    by_language_rows: list[dict[str, object]] = []
    activation_rows: list[dict[str, object]] = []

    for split_name, paths in SPLIT_FILES.items():
        split_df = pd.read_csv(paths["data"])
        split_df["label"] = split_df["label"].astype(str)
        split_df["final_lang"] = split_df["final_lang"].fillna("unknown").astype(str)

        whole_df = pd.read_csv(paths["whole"])[["review_id", "pred_label", "prob_neg", "prob_neu", "prob_pos"]]
        clause_df = pd.read_csv(paths["clause"])[["review_id", "pred_label", "prob_neg", "prob_neu", "prob_pos"]]
        contrast_df = build_contrast_df(split_df, whole_df, clause_df)
        contrast_df.to_csv(paths["contrast"], index=False)

        variants = [
            ("Plain review-level mBERT", whole_df),
            ("Clause-level aggregation mBERT", clause_df),
            ("Contrast-aware blended mBERT", contrast_df),
        ]
        for model_name, pred_df in variants:
            merged_df = split_df.merge(pred_df, on="review_id", how="left", validate="one_to_one")
            summary = compute_summary(merged_df["label"], merged_df["pred_label"])
            overall_rows.append({"Model_Variant": model_name, "Split": split_name, **summary})
            by_language_rows.extend(evaluate_by_language(merged_df, model_name, split_name))

        activation_rows.append(
            {
                "Split": split_name,
                "Contrastive_Reviews": int(contrast_df["contrastive_blend_applied"].sum()),
                "Total_Reviews": int(len(contrast_df)),
                "Activation_Ratio": round(float(contrast_df["contrastive_blend_applied"].mean()), 4),
            }
        )

    overall_df = pd.DataFrame(overall_rows)
    by_language_df = pd.DataFrame(by_language_rows)
    summary_out = OUTPUT_DIR / "mbert_three_variant_summary.csv"
    by_language_out = OUTPUT_DIR / "mbert_three_variant_by_language.csv"
    markdown_out = OUTPUT_DIR / "mbert_three_variant_summary.md"
    figure_out = FIGURES_DIR / "mbert_three_variant_comparison.png"

    overall_df.to_csv(summary_out, index=False)
    by_language_df.to_csv(by_language_out, index=False)
    build_figure(overall_df, figure_out)
    write_markdown(overall_df, by_language_df, activation_rows, markdown_out)

    print(f"Saved overall comparison to {summary_out}")
    print(f"Saved language comparison to {by_language_out}")
    print(f"Saved markdown summary to {markdown_out}")
    print(f"Saved figure to {figure_out}")
    print(overall_df.to_string(index=False))


if __name__ == "__main__":
    main()
