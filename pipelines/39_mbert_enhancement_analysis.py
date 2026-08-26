from __future__ import annotations

from pathlib import Path
import random
import statistics

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score


RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
OUTPUT_MD = RESULTS_DIR / "mbert_enhancement_analysis.md"
OUTPUT_CSV = RESULTS_DIR / "mbert_enhancement_error_cases.csv"


def compute_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict[str, float]:
    report = classification_report(
        y_true,
        y_pred,
        labels=["neg", "neu", "pos"],
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "neutral_f1": float(report["neu"]["f1-score"]),
    }


def bootstrap_metric_delta(
    y_true: list[str],
    y_a: list[str],
    y_b: list[str],
    *,
    n_bootstrap: int = 1500,
    seed: int = 42,
) -> dict[str, tuple[float, float, float]]:
    rng = random.Random(seed)
    n = len(y_true)
    deltas = {"accuracy": [], "macro_f1": [], "neutral_f1": []}
    for _ in range(n_bootstrap):
        indices = [rng.randrange(n) for _ in range(n)]
        yt = [y_true[i] for i in indices]
        ya = [y_a[i] for i in indices]
        yb = [y_b[i] for i in indices]
        ma = compute_metrics(pd.Series(yt), pd.Series(ya))
        mb = compute_metrics(pd.Series(yt), pd.Series(yb))
        for key in deltas:
            deltas[key].append(mb[key] - ma[key])

    summary: dict[str, tuple[float, float, float]] = {}
    for key, values in deltas.items():
        values = sorted(values)
        lower = values[int(0.025 * len(values))]
        upper = values[int(0.975 * len(values))]
        summary[key] = (statistics.mean(values), lower, upper)
    return summary


def build_error_cases() -> pd.DataFrame:
    test_df = pd.read_csv("data/processed/test.csv")[["review_id", "text", "label", "final_lang"]]
    plain_df = pd.read_csv(RESULTS_DIR / "mbert_test_predictions.csv")[
        ["review_id", "pred_label", "prob_neg", "prob_neu", "prob_pos"]
    ].rename(
        columns={
            "pred_label": "plain_pred_label",
            "prob_neg": "plain_prob_neg",
            "prob_neu": "plain_prob_neu",
            "prob_pos": "plain_prob_pos",
        }
    )
    contrast_df = pd.read_csv(RESULTS_DIR / "mbert_test_contrast_blend_predictions.csv")[
        ["review_id", "pred_label", "prob_neg", "prob_neu", "prob_pos", "contrastive_blend_applied"]
    ].rename(
        columns={
            "pred_label": "contrast_pred_label",
            "prob_neg": "contrast_prob_neg",
            "prob_neu": "contrast_prob_neu",
            "prob_pos": "contrast_prob_pos",
        }
    )

    merged = test_df.merge(plain_df, on="review_id").merge(contrast_df, on="review_id")
    merged["plain_correct"] = merged["label"] == merged["plain_pred_label"]
    merged["contrast_correct"] = merged["label"] == merged["contrast_pred_label"]

    improved = merged[(~merged["plain_correct"]) & (merged["contrast_correct"])].copy()
    worsened = merged[(merged["plain_correct"]) & (~merged["contrast_correct"])].copy()

    improved["change_type"] = "improved_by_contrast_blend"
    worsened["change_type"] = "worsened_by_contrast_blend"
    output = pd.concat([improved, worsened], ignore_index=True)
    output["text_preview"] = output["text"].fillna("").astype(str).str.slice(0, 240)
    keep_cols = [
        "change_type",
        "review_id",
        "final_lang",
        "label",
        "plain_pred_label",
        "contrast_pred_label",
        "contrastive_blend_applied",
        "plain_prob_neg",
        "plain_prob_neu",
        "plain_prob_pos",
        "contrast_prob_neg",
        "contrast_prob_neu",
        "contrast_prob_pos",
        "text_preview",
    ]
    output = output[keep_cols].sort_values(["change_type", "final_lang", "review_id"]).reset_index(drop=True)
    return output


def main() -> None:
    test_gold = pd.read_csv("data/processed/test.csv")[["review_id", "label"]]
    plain = pd.read_csv(RESULTS_DIR / "mbert_test_predictions.csv")[["review_id", "pred_label"]].rename(
        columns={"pred_label": "plain_pred_label"}
    )
    contrast = pd.read_csv(RESULTS_DIR / "mbert_test_contrast_blend_predictions.csv")[["review_id", "pred_label"]].rename(
        columns={"pred_label": "contrast_pred_label"}
    )
    merged = test_gold.merge(plain, on="review_id").merge(contrast, on="review_id")

    plain_metrics = compute_metrics(merged["label"], merged["plain_pred_label"])
    contrast_metrics = compute_metrics(merged["label"], merged["contrast_pred_label"])

    plain_correct = merged["label"] == merged["plain_pred_label"]
    contrast_correct = merged["label"] == merged["contrast_pred_label"]
    b = int(((plain_correct) & (~contrast_correct)).sum())
    c = int(((~plain_correct) & (contrast_correct)).sum())
    net_gain = c - b

    delta_summary = bootstrap_metric_delta(
        merged["label"].tolist(),
        merged["plain_pred_label"].tolist(),
        merged["contrast_pred_label"].tolist(),
    )

    error_cases = build_error_cases()
    error_cases.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

    lines = [
        "# mBERT Enhancement Analysis",
        "",
        "## Test Metrics",
        "",
        f"- Plain review-level mBERT: accuracy `{plain_metrics['accuracy']:.6f}`, macro-F1 `{plain_metrics['macro_f1']:.6f}`, neutral-F1 `{plain_metrics['neutral_f1']:.6f}`",
        f"- Contrast-aware blended mBERT: accuracy `{contrast_metrics['accuracy']:.6f}`, macro-F1 `{contrast_metrics['macro_f1']:.6f}`, neutral-F1 `{contrast_metrics['neutral_f1']:.6f}`",
        "",
        "## Pairwise Correctness Shift",
        "",
        f"- Cases improved by contrast-aware blend (`plain wrong -> contrast correct`): `{c}`",
        f"- Cases worsened by contrast-aware blend (`plain correct -> contrast wrong`): `{b}`",
        f"- Net gain in correctly classified reviews: `{net_gain}`",
        "",
        "## Bootstrap Delta Summary (contrast-aware minus plain review-level)",
        "",
    ]
    for metric in ["accuracy", "macro_f1", "neutral_f1"]:
        mean_delta, lower, upper = delta_summary[metric]
        lines.append(
            f"- {metric}: mean delta `{mean_delta:.6f}`, 95% bootstrap interval `[{lower:.6f}, {upper:.6f}]`"
        )
    lines += [
        "",
        "## Interpretation",
        "",
        "The contrast-aware blended variant gives a small positive change in all three headline metrics on the held-out test set. "
        "The gain is modest, so it should be described as a lightweight task-level enhancement rather than as a major architectural improvement. "
        "The direct clause-level replacement remains clearly weaker and should be treated only as an interpretive layer.",
        "",
        f"Detailed changed cases were exported to `{OUTPUT_CSV.name}` for qualitative error analysis.",
    ]

    OUTPUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved enhancement analysis summary to {OUTPUT_MD}")
    print(f"Saved changed-case table to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
