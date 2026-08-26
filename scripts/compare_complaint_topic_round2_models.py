from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
RESULT_ROOT = ROOT / "results" / "complaint_topic_training_round2"
NEURAL_DIR = RESULT_ROOT / "neural_colab_20260423_055316"
OUT_DIR = RESULT_ROOT / "model_decision_round2"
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

MODEL_FILES = {
    "tfidf_logreg": RESULT_ROOT / "tfidf_logreg" / "test_predictions.csv",
    "mbert_baseline": NEURAL_DIR / "mbert_baseline" / "test_predictions.csv",
    "xlmr_baseline": NEURAL_DIR / "xlmr_baseline" / "test_predictions.csv",
    "xlmr_langgate": NEURAL_DIR / "xlmr_langgate" / "test_predictions.csv",
}
LABEL_INDEX = {label: idx for idx, label in enumerate(LABELS)}


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    f1s = []
    for label in LABELS:
        tp = np.sum((y_true == label) & (y_pred == label))
        fp = np.sum((y_true != label) & (y_pred == label))
        fn = np.sum((y_true == label) & (y_pred != label))
        denom = 2 * tp + fp + fn
        f1s.append(0.0 if denom == 0 else (2 * tp) / denom)
    return float(np.mean(f1s))


def paired_bootstrap_diff(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    *,
    seed: int = 42,
    n_resamples: int = 1000,
) -> dict[str, float | int]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        diffs.append(macro_f1(y_true[idx], pred_a[idx]) - macro_f1(y_true[idx], pred_b[idx]))
    diffs_arr = np.asarray(diffs)
    observed = macro_f1(y_true, pred_a) - macro_f1(y_true, pred_b)
    return {
        "n": int(n),
        "diff_macro_f1": float(observed),
        "ci_low": float(np.percentile(diffs_arr, 2.5)),
        "ci_high": float(np.percentile(diffs_arr, 97.5)),
        "prob_a_gt_b": float(np.mean(diffs_arr > 0)),
    }


def load_predictions() -> dict[str, pd.DataFrame]:
    dfs = {}
    for name, path in MODEL_FILES.items():
        df = pd.read_csv(path)
        df = df[df["lang_bucket"].isin(LANG_BUCKETS)].reset_index(drop=True)
        required = {"text", "label", "lang_bucket", "pred_complaint_topic"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        dfs[name] = df

    reference = dfs["tfidf_logreg"][["text", "label", "lang_bucket"]].reset_index(drop=True)
    for name, df in dfs.items():
        comparable = df[["text", "label", "lang_bucket"]].reset_index(drop=True)
        if not comparable.equals(reference):
            raise ValueError(f"Prediction rows are not aligned for {name}")
    return dfs


def markdown_table(df: pd.DataFrame, float_digits: int = 4) -> str:
    def fmt(value: object) -> str:
        if isinstance(value, float):
            return f"{value:.{float_digits}f}"
        return str(value)

    columns = list(df.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(fmt(row[col]) for col in columns) + " |")
    return "\n".join(lines)


def main() -> None:
    dfs = load_predictions()
    ref = dfs["tfidf_logreg"]
    y_true = ref["label"].to_numpy()

    score_rows = []
    for name, df in dfs.items():
        pred = df["pred_complaint_topic"].to_numpy()
        row = {
            "model": name,
            "test_macro_f1": macro_f1(y_true, pred),
        }
        for lang in LANG_BUCKETS:
            mask = ref["lang_bucket"].eq(lang).to_numpy()
            row[f"{lang}_macro_f1"] = macro_f1(y_true[mask], pred[mask])
        score_rows.append(row)

    score_df = pd.DataFrame(score_rows).sort_values("test_macro_f1", ascending=False)
    score_df.to_csv(OUT_DIR / "test_score_summary.csv", index=False, encoding="utf-8-sig")

    pair_rows = []
    comparisons = [
        ("xlmr_baseline", "tfidf_logreg", "main_baseline_gain"),
        ("xlmr_baseline", "mbert_baseline", "strongest_neural_baseline_check"),
        ("xlmr_langgate", "xlmr_baseline", "proposed_vs_best_baseline"),
        ("xlmr_langgate", "mbert_baseline", "proposed_vs_mbert"),
    ]
    for a, b, comparison in comparisons:
        pred_a = dfs[a]["pred_complaint_topic"].to_numpy()
        pred_b = dfs[b]["pred_complaint_topic"].to_numpy()
        overall = paired_bootstrap_diff(y_true, pred_a, pred_b)
        pair_rows.append({"comparison": comparison, "bucket": "overall", "model_a": a, "model_b": b, **overall})
        for lang in LANG_BUCKETS:
            mask = ref["lang_bucket"].eq(lang).to_numpy()
            stats = paired_bootstrap_diff(y_true[mask], pred_a[mask], pred_b[mask])
            pair_rows.append({"comparison": comparison, "bucket": lang, "model_a": a, "model_b": b, **stats})

    pair_df = pd.DataFrame(pair_rows)
    pair_df.to_csv(OUT_DIR / "paired_bootstrap_differences.csv", index=False, encoding="utf-8-sig")

    best_model = score_df.iloc[0]["model"]
    report_lines = [
        "# Round 2 Complaint Topic Model Decision",
        "",
        "## Test Macro-F1 Summary",
        "",
        markdown_table(score_df),
        "",
        "## Paired Bootstrap Differences",
        "",
        "Positive `diff_macro_f1` means `model_a` outperforms `model_b`; an interval crossing 0 is not a stable improvement.",
        "",
        markdown_table(pair_df),
        "",
        "## Decision",
        "",
        f"- Strongest baseline by test macro-F1: `{best_model}`.",
        "- `xlmr_baseline` is the current final model candidate because it has the highest overall macro-F1.",
        "- `xlmr_langgate` should not be claimed as an overall improvement over `xlmr_baseline` unless a later run reverses the paired difference.",
        "- The next research step should target minority-topic robustness, not more generic model comparison.",
    ]
    (OUT_DIR / "MODEL_DECISION_REPORT.md").write_text("\n".join(report_lines), encoding="utf-8")

    print(json.dumps({"out_dir": str(OUT_DIR), "best_model": best_model}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
