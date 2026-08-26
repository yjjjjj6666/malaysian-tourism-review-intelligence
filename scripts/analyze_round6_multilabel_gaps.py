from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, hamming_loss, precision_recall_fscore_support


LABELS = [
    "food",
    "service",
    "facility_condition",
    "cleanliness",
    "value",
    "location_access",
    "other",
]
MODELS = ["xlmr_ml", "my_tourxlm_r_ml"]
SEEDS = [13, 42, 77, 123, 3407]
SPLIT_FILES = {
    "test": "test_predictions.csv",
    "natural_audit": "natural_audit_predictions.csv",
}


def parse_label_set(value: object) -> set[str]:
    if value is None or pd.isna(value):
        return set()
    labels = {item.strip() for item in str(value).split(";") if item.strip()}
    return {label for label in labels if label in LABELS}


def matrix_from_sets(series: pd.Series) -> np.ndarray:
    rows = []
    for value in series:
        labels = parse_label_set(value)
        rows.append([1 if label in labels else 0 for label in LABELS])
    return np.asarray(rows, dtype=int)


def compute_metrics(df: pd.DataFrame) -> dict[str, float | int]:
    y_true = matrix_from_sets(df["true_label_set"])
    y_pred = matrix_from_sets(df["pred_label_set"])
    return {
        "n": int(len(df)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "samples_f1": float(f1_score(y_true, y_pred, average="samples", zero_division=0)),
        "subset_accuracy": float((y_true == y_pred).all(axis=1).mean()),
        "hamming_loss": float(hamming_loss(y_true, y_pred)),
        "true_label_cardinality": float(y_true.sum(axis=1).mean()),
        "pred_label_cardinality": float(y_pred.sum(axis=1).mean()),
    }


def load_predictions(result_dir: Path) -> pd.DataFrame:
    frames = []
    for model in MODELS:
        for seed in SEEDS:
            for split, file_name in SPLIT_FILES.items():
                path = result_dir / model / f"seed_{seed}" / file_name
                if not path.exists():
                    raise FileNotFoundError(path)
                frame = pd.read_csv(path)
                frame["model"] = model
                frame["seed"] = seed
                frame["split"] = split
                frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def summarize_overall(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (split, model, seed), group in predictions.groupby(["split", "model", "seed"], sort=True):
        row = {"split": split, "model": model, "seed": seed}
        row.update(compute_metrics(group))
        rows.append(row)
    per_seed = pd.DataFrame(rows)
    metric_cols = [
        "macro_f1",
        "micro_f1",
        "samples_f1",
        "subset_accuracy",
        "hamming_loss",
        "true_label_cardinality",
        "pred_label_cardinality",
    ]
    output = (
        per_seed.groupby(["split", "model"], as_index=False)
        .agg({**{col: "mean" for col in metric_cols}, "n": "first"})
        .sort_values(["split", "model"])
    )
    return output


def summarize_groups(predictions: pd.DataFrame, group_col: str) -> pd.DataFrame:
    rows = []
    for (split, model, seed, group_value), group in predictions.groupby(["split", "model", "seed", group_col], dropna=False, sort=True):
        if len(group) < 5:
            continue
        row = {
            "split": split,
            "model": model,
            "seed": seed,
            group_col: str(group_value),
        }
        row.update(compute_metrics(group))
        rows.append(row)
    per_seed = pd.DataFrame(rows)
    if per_seed.empty:
        return per_seed
    metric_cols = [
        "macro_f1",
        "micro_f1",
        "samples_f1",
        "subset_accuracy",
        "hamming_loss",
        "true_label_cardinality",
        "pred_label_cardinality",
    ]
    return (
        per_seed.groupby(["split", "model", group_col], as_index=False)
        .agg({**{col: "mean" for col in metric_cols}, "n": "first"})
        .sort_values(["split", group_col, "model"])
    )


def summarize_labels(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (split, model, seed), group in predictions.groupby(["split", "model", "seed"], sort=True):
        y_true = matrix_from_sets(group["true_label_set"])
        y_pred = matrix_from_sets(group["pred_label_set"])
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true,
            y_pred,
            average=None,
            zero_division=0,
        )
        pred_count = y_pred.sum(axis=0)
        for idx, label in enumerate(LABELS):
            rows.append(
                {
                    "split": split,
                    "model": model,
                    "seed": seed,
                    "label": label,
                    "precision": float(precision[idx]),
                    "recall": float(recall[idx]),
                    "f1": float(f1[idx]),
                    "support": int(support[idx]),
                    "pred_count": int(pred_count[idx]),
                }
            )
    per_seed = pd.DataFrame(rows)
    return (
        per_seed.groupby(["split", "model", "label"], as_index=False)
        .agg(
            precision=("precision", "mean"),
            recall=("recall", "mean"),
            f1=("f1", "mean"),
            support=("support", "mean"),
            pred_count=("pred_count", "mean"),
        )
        .sort_values(["split", "model", "f1"])
    )


def compare_models(group_summary: pd.DataFrame, key_col: str) -> pd.DataFrame:
    if group_summary.empty:
        return group_summary
    base = group_summary[group_summary["model"].eq("xlmr_ml")].copy()
    mine = group_summary[group_summary["model"].eq("my_tourxlm_r_ml")].copy()
    merged = mine.merge(base, on=["split", key_col], suffixes=("_my", "_xlmr"))
    merged["macro_f1_delta_my_minus_xlmr"] = merged["macro_f1_my"] - merged["macro_f1_xlmr"]
    merged["micro_f1_delta_my_minus_xlmr"] = merged["micro_f1_my"] - merged["micro_f1_xlmr"]
    merged["subset_accuracy_delta_my_minus_xlmr"] = merged["subset_accuracy_my"] - merged["subset_accuracy_xlmr"]
    return merged.sort_values(["split", "macro_f1_delta_my_minus_xlmr"])


def write_report(
    output_dir: Path,
    overall: pd.DataFrame,
    by_lang_delta: pd.DataFrame,
    by_domain_delta: pd.DataFrame,
    label_summary: pd.DataFrame,
    report_title: str,
    current_model_description: str,
    report_file_name: str,
) -> None:
    def markdown_table(frame: pd.DataFrame, floatfmt: str = ".4f") -> str:
        if frame.empty:
            return "_No rows._"
        display = frame.copy()
        for col in display.columns:
            if pd.api.types.is_float_dtype(display[col]):
                display[col] = display[col].map(lambda value: format(float(value), floatfmt) if pd.notna(value) else "")
        headers = list(display.columns)
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        for _, row in display.iterrows():
            lines.append("| " + " | ".join(str(row[col]) for col in headers) + " |")
        return "\n".join(lines)

    lines = [
        f"# {report_title}",
        "",
        "This report diagnoses the current P2 working model without running new GPU training.",
        "",
        current_model_description,
        "",
        "## Overall 5-seed Mean",
        "",
        markdown_table(overall),
        "",
        "## Language Gaps: MY-TourXLM-R-ML minus XLM-R-ML",
        "",
        markdown_table(by_lang_delta[
            [
                "split",
                "lang_group_final",
                "n_my",
                "macro_f1_my",
                "macro_f1_xlmr",
                "macro_f1_delta_my_minus_xlmr",
                "micro_f1_delta_my_minus_xlmr",
                "subset_accuracy_delta_my_minus_xlmr",
            ]
        ]),
        "",
        "## Domain Gaps: MY-TourXLM-R-ML minus XLM-R-ML",
        "",
        markdown_table(by_domain_delta[
            [
                "split",
                "domain",
                "n_my",
                "macro_f1_my",
                "macro_f1_xlmr",
                "macro_f1_delta_my_minus_xlmr",
                "micro_f1_delta_my_minus_xlmr",
                "subset_accuracy_delta_my_minus_xlmr",
            ]
        ]),
        "",
        "## Weakest MY-TourXLM-R-ML Labels",
        "",
        markdown_table(
            label_summary[label_summary["model"].eq("my_tourxlm_r_ml")]
            .sort_values(["split", "f1"])
            .groupby("split")
            .head(7)
        ),
        "",
        "## Practical Next Step",
        "",
        "Use this report to decide whether the next P2 step should be more annotation for weak language-label cells, threshold calibration, or a label-correlation model.",
    ]
    (output_dir / report_file_name).write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--result-dir",
        default="results/round6_targeted_eval_outputs/round6_targeted_eval_5seed_len256_ep12_per_label",
    )
    parser.add_argument("--out-dir", default="results/round6_targeted_eval_diagnostics")
    parser.add_argument("--file-prefix", default="round6")
    parser.add_argument("--round-label", default="Round 6")
    parser.add_argument(
        "--current-model-description",
        default=(
            "Current model: `MY-TourXLM-R-ML`, Round 6 targeted evaluation, "
            "`max_len=256`, `epochs=12`, `patience=3`, `threshold_mode=per_label`."
        ),
    )
    args = parser.parse_args()

    result_dir = Path(args.result_dir)
    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    predictions = load_predictions(result_dir)
    overall = summarize_overall(predictions)
    by_lang = summarize_groups(predictions, "lang_group_final")
    by_domain = summarize_groups(predictions, "domain")
    labels = summarize_labels(predictions)
    by_lang_delta = compare_models(by_lang, "lang_group_final")
    by_domain_delta = compare_models(by_domain, "domain")

    prefix = args.file_prefix
    report_file_name = f"{prefix}_multilabel_gap_report.md"

    predictions.to_csv(output_dir / f"{prefix}_all_seed_predictions_long.csv", index=False)
    overall.to_csv(output_dir / f"{prefix}_overall_5seed_mean.csv", index=False)
    by_lang.to_csv(output_dir / f"{prefix}_by_language_5seed_mean.csv", index=False)
    by_domain.to_csv(output_dir / f"{prefix}_by_domain_5seed_mean.csv", index=False)
    labels.to_csv(output_dir / f"{prefix}_by_label_5seed_mean.csv", index=False)
    by_lang_delta.to_csv(output_dir / f"{prefix}_by_language_delta.csv", index=False)
    by_domain_delta.to_csv(output_dir / f"{prefix}_by_domain_delta.csv", index=False)
    write_report(
        output_dir,
        overall,
        by_lang_delta,
        by_domain_delta,
        labels,
        report_title=f"{args.round_label} Multilabel Gap Diagnostics",
        current_model_description=args.current_model_description,
        report_file_name=report_file_name,
    )

    print(f"Wrote diagnostics to {output_dir}")
    print((output_dir / report_file_name).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
