"""Diagnose P2 multi-label complaint model failures by slice.

This script is intentionally read-only. It reads existing prediction CSV files
from a completed multi-label run and writes compact diagnostic tables.

Default input:
    results/round5_expanded1500_multilabel/expanded1500_5seed_len192_per_label

Default output:
    results/p2_multilabel_diagnostics/expanded1500_len192_per_label
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
)


ROOT = Path(__file__).resolve().parent.parent

LABELS = [
    "food",
    "service",
    "facility_condition",
    "cleanliness",
    "value",
    "location_access",
    "other",
]
PRED_COLUMNS = [f"pred_{label}" for label in LABELS]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=ROOT
        / "results"
        / "round5_expanded1500_multilabel"
        / "expanded1500_5seed_len192_per_label",
        help="Run directory containing model/seed_*/prediction CSV files.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["xlmr_ml", "my_tourxlm_r_ml"],
        help="Model folder names to compare.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["test", "natural_audit"],
        choices=["test", "natural_audit"],
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT
        / "results"
        / "p2_multilabel_diagnostics"
        / "expanded1500_len192_per_label",
    )
    parser.add_argument("--min-slice-n", type=int, default=10)
    return parser.parse_args()


def parse_label_set(value: object) -> list[str]:
    if pd.isna(value):
        return []
    parts = [part.strip() for part in str(value).split(";")]
    return [part for part in parts if part in LABELS]


def labels_to_matrix(series: pd.Series) -> np.ndarray:
    rows = []
    for value in series:
        labels = set(parse_label_set(value))
        rows.append([1 if label in labels else 0 for label in LABELS])
    return np.asarray(rows, dtype=int)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int]:
    return {
        "n": int(len(y_true)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "samples_f1": float(f1_score(y_true, y_pred, average="samples", zero_division=0)),
        "subset_accuracy": float(accuracy_score(y_true, y_pred)),
        "hamming_loss": float(hamming_loss(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "true_cardinality": float(y_true.sum(axis=1).mean()) if len(y_true) else 0.0,
        "pred_cardinality": float(y_pred.sum(axis=1).mean()) if len(y_pred) else 0.0,
        "cardinality_mae": float(np.abs(y_true.sum(axis=1) - y_pred.sum(axis=1)).mean())
        if len(y_true)
        else 0.0,
    }


def per_label_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> list[dict[str, float | int | str]]:
    rows = []
    for idx, label in enumerate(LABELS):
        true_col = y_true[:, idx]
        pred_col = y_pred[:, idx]
        tp = int(((true_col == 1) & (pred_col == 1)).sum())
        fp = int(((true_col == 0) & (pred_col == 1)).sum())
        fn = int(((true_col == 1) & (pred_col == 0)).sum())
        rows.append(
            {
                "label": label,
                "support": int(true_col.sum()),
                "predicted": int(pred_col.sum()),
                "precision": float(precision_score(true_col, pred_col, zero_division=0)),
                "recall": float(recall_score(true_col, pred_col, zero_division=0)),
                "f1": float(f1_score(true_col, pred_col, zero_division=0)),
                "false_positive": fp,
                "false_negative": fn,
                "true_positive": tp,
            }
        )
    return rows


def add_slice_columns(df: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    out = df.copy()
    true_count = y_true.sum(axis=1)
    pred_count = y_pred.sum(axis=1)
    out["true_label_count"] = true_count
    out["pred_label_count"] = pred_count
    out["true_cardinality_bucket"] = np.where(true_count <= 1, "1", np.where(true_count == 2, "2", "3+"))
    out["pred_cardinality_bucket"] = np.where(pred_count <= 1, "1", np.where(pred_count == 2, "2", "3+"))
    out["is_true_multilabel"] = np.where(true_count > 1, "yes", "no")
    return out


def load_prediction(path: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    df = pd.read_csv(path)
    missing_pred = [col for col in PRED_COLUMNS if col not in df.columns]
    if missing_pred:
        raise ValueError(f"{path} missing prediction columns: {missing_pred}")
    if "true_label_set" not in df.columns:
        raise ValueError(f"{path} missing true_label_set")
    y_true = labels_to_matrix(df["true_label_set"])
    y_pred = df[PRED_COLUMNS].astype(int).to_numpy()
    df = add_slice_columns(df, y_true, y_pred)
    return df, y_true, y_pred


def prediction_path(run_dir: Path, model: str, seed_dir: Path, split: str) -> Path:
    filename = "test_predictions.csv" if split == "test" else "natural_audit_predictions.csv"
    return run_dir / model / seed_dir.name / filename


def collect_records(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    overall_rows = []
    slice_rows = []
    label_rows = []
    stable_rows = []
    group_cols = [
        "lang_group_final",
        "domain",
        "primary_label",
        "true_cardinality_bucket",
        "is_true_multilabel",
    ]

    for model in args.models:
        model_dir = args.run_dir / model
        if not model_dir.exists():
            raise FileNotFoundError(f"Model directory not found: {model_dir}")
        seed_dirs = sorted(path for path in model_dir.glob("seed_*") if path.is_dir())
        if not seed_dirs:
            raise FileNotFoundError(f"No seed_* directories found under {model_dir}")

        for seed_dir in seed_dirs:
            seed_text = seed_dir.name.replace("seed_", "")
            try:
                seed = int(seed_text)
            except ValueError:
                seed = seed_text
            for split in args.splits:
                path = prediction_path(args.run_dir, model, seed_dir, split)
                if not path.exists():
                    continue
                df, y_true, y_pred = load_prediction(path)
                metrics = compute_metrics(y_true, y_pred)
                overall_rows.append({"model": model, "seed": seed, "split": split, **metrics})

                for record in per_label_metrics(y_true, y_pred):
                    label_rows.append({"model": model, "seed": seed, "split": split, **record})

                for group_col in group_cols:
                    if group_col not in df.columns:
                        continue
                    for group_value, group_df in df.groupby(group_col, dropna=False):
                        idx = group_df.index.to_numpy()
                        group_metrics = compute_metrics(y_true[idx], y_pred[idx])
                        slice_rows.append(
                            {
                                "model": model,
                                "seed": seed,
                                "split": split,
                                "slice_type": group_col,
                                "slice_value": str(group_value),
                                **group_metrics,
                            }
                        )

                wrong = (y_true != y_pred).any(axis=1)
                wrong_df = df.loc[wrong, ["row_num", "text", "true_label_set", "pred_label_set"]].copy()
                wrong_df["model"] = model
                wrong_df["seed"] = seed
                wrong_df["split"] = split
                stable_rows.append(wrong_df)

    stable_errors = summarize_stable_errors(pd.concat(stable_rows, ignore_index=True)) if stable_rows else pd.DataFrame()
    return (
        pd.DataFrame(overall_rows),
        pd.DataFrame(slice_rows),
        pd.DataFrame(label_rows),
        stable_errors,
    )


def summarize_stable_errors(error_df: pd.DataFrame) -> pd.DataFrame:
    if error_df.empty:
        return error_df
    grouped = (
        error_df.groupby(["model", "split", "row_num"], dropna=False)
        .agg(
            n_wrong=("seed", "nunique"),
            text=("text", "first"),
            true_label_set=("true_label_set", "first"),
            pred_label_sets=("pred_label_set", lambda values: " | ".join(sorted(set(map(str, values))))),
        )
        .reset_index()
    )
    return grouped.sort_values(["split", "model", "n_wrong", "row_num"], ascending=[True, True, False, True])


def aggregate_numeric(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [col for col in numeric_cols if col not in {"seed"}]
    agg = df.groupby(group_cols, dropna=False)[numeric_cols].agg(["mean", "std"]).reset_index()
    agg.columns = [
        "_".join([part for part in col if part]) if isinstance(col, tuple) else col
        for col in agg.columns.to_flat_index()
    ]
    return agg


def build_delta(slice_mean: pd.DataFrame, model_a: str, model_b: str) -> pd.DataFrame:
    a = slice_mean[slice_mean["model"] == model_a].copy()
    b = slice_mean[slice_mean["model"] == model_b].copy()
    keys = ["split", "slice_type", "slice_value"]
    keep_cols = [
        "n_mean",
        "macro_f1_mean",
        "micro_f1_mean",
        "samples_f1_mean",
        "subset_accuracy_mean",
        "hamming_loss_mean",
        "cardinality_mae_mean",
    ]
    merged = a[keys + keep_cols].merge(
        b[keys + keep_cols],
        on=keys,
        suffixes=(f"_{model_a}", f"_{model_b}"),
    )
    for metric in [
        "macro_f1",
        "micro_f1",
        "samples_f1",
        "subset_accuracy",
        "hamming_loss",
        "cardinality_mae",
    ]:
        merged[f"delta_{metric}_{model_b}_minus_{model_a}"] = (
            merged[f"{metric}_mean_{model_b}"] - merged[f"{metric}_mean_{model_a}"]
        )
    return merged.sort_values(["split", "slice_type", "delta_macro_f1_my_tourxlm_r_ml_minus_xlmr_ml"])


def top_weak_slices(delta_df: pd.DataFrame, min_slice_n: int) -> pd.DataFrame:
    if delta_df.empty:
        return delta_df
    n_col = "n_mean_my_tourxlm_r_ml"
    macro_col = "macro_f1_mean_my_tourxlm_r_ml"
    delta_col = "delta_macro_f1_my_tourxlm_r_ml_minus_xlmr_ml"
    weak = delta_df[(delta_df[n_col] >= min_slice_n) & ((delta_df[delta_col] <= 0) | (delta_df[macro_col] < 0.55))]
    return weak.sort_values(["split", delta_col, macro_col])


def to_markdown_table(df: pd.DataFrame, cols: list[str], n: int = 20) -> str:
    if df.empty:
        return "_No rows._"
    view = df[cols].head(n).copy()
    for col in view.columns:
        if pd.api.types.is_float_dtype(view[col]):
            view[col] = view[col].map(lambda value: f"{value:.4f}")
    headers = [str(col) for col in view.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in view.iterrows():
        values = [str(row[col]).replace("\n", " ") for col in view.columns]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_report(
    args: argparse.Namespace,
    overall_mean: pd.DataFrame,
    label_mean: pd.DataFrame,
    delta_df: pd.DataFrame,
    weak_df: pd.DataFrame,
    stable_errors: pd.DataFrame,
) -> None:
    model_a, model_b = args.models[0], args.models[1]
    lines = [
        "# P2 Multi-label Diagnostic Report",
        "",
        f"- Run directory: `{args.run_dir}`",
        f"- Compared models: `{model_a}` vs `{model_b}`",
        f"- Splits: {', '.join(args.splits)}",
        "",
        "## Overall Mean Across Seeds",
        "",
        to_markdown_table(
            overall_mean,
            [
                "model",
                "split",
                "n_mean",
                "macro_f1_mean",
                "micro_f1_mean",
                "samples_f1_mean",
                "subset_accuracy_mean",
                "hamming_loss_mean",
                "cardinality_mae_mean",
            ],
            n=50,
        ),
        "",
        "## Slice Deltas: MY-TourXLM-R-ML Minus XLM-R-ML",
        "",
        to_markdown_table(
            delta_df,
            [
                "split",
                "slice_type",
                "slice_value",
                "n_mean_my_tourxlm_r_ml",
                "macro_f1_mean_xlmr_ml",
                "macro_f1_mean_my_tourxlm_r_ml",
                "delta_macro_f1_my_tourxlm_r_ml_minus_xlmr_ml",
            ],
            n=80,
        ),
        "",
        "## Weak Slices",
        "",
        "A weak slice has at least the configured minimum sample size and either non-positive macro-F1 gain or MY-TourXLM-R-ML macro-F1 below 0.55.",
        "",
        to_markdown_table(
            weak_df,
            [
                "split",
                "slice_type",
                "slice_value",
                "n_mean_my_tourxlm_r_ml",
                "macro_f1_mean_my_tourxlm_r_ml",
                "delta_macro_f1_my_tourxlm_r_ml_minus_xlmr_ml",
            ],
            n=80,
        ),
        "",
        "## Per-label Mean Metrics for MY-TourXLM-R-ML",
        "",
        to_markdown_table(
            label_mean[label_mean["model"] == model_b],
            ["split", "label", "support_mean", "predicted_mean", "precision_mean", "recall_mean", "f1_mean"],
            n=50,
        ),
        "",
        "## Stable Error Candidates",
        "",
        "Rows below are wrong in the largest number of seeds. These are useful for next annotation or error review.",
        "",
        to_markdown_table(
            stable_errors[stable_errors["model"] == model_b],
            ["split", "row_num", "n_wrong", "true_label_set", "pred_label_sets", "text"],
            n=30,
        ),
        "",
    ]
    (args.out_dir / "diagnostic_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.run_dir = args.run_dir.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    overall, slices, labels, stable_errors = collect_records(args)
    overall_mean = aggregate_numeric(overall, ["model", "split"])
    slice_mean = aggregate_numeric(slices, ["model", "split", "slice_type", "slice_value"])
    label_mean = aggregate_numeric(labels, ["model", "split", "label"])

    delta_df = pd.DataFrame()
    weak_df = pd.DataFrame()
    if len(args.models) >= 2:
        delta_df = build_delta(slice_mean, args.models[0], args.models[1])
        weak_df = top_weak_slices(delta_df, args.min_slice_n)

    overall.to_csv(args.out_dir / "overall_metrics_by_seed.csv", index=False, encoding="utf-8-sig")
    overall_mean.to_csv(args.out_dir / "overall_metrics_mean.csv", index=False, encoding="utf-8-sig")
    slices.to_csv(args.out_dir / "slice_metrics_by_seed.csv", index=False, encoding="utf-8-sig")
    slice_mean.to_csv(args.out_dir / "slice_metrics_mean.csv", index=False, encoding="utf-8-sig")
    labels.to_csv(args.out_dir / "per_label_metrics_by_seed.csv", index=False, encoding="utf-8-sig")
    label_mean.to_csv(args.out_dir / "per_label_metrics_mean.csv", index=False, encoding="utf-8-sig")
    stable_errors.to_csv(args.out_dir / "stable_error_candidates.csv", index=False, encoding="utf-8-sig")
    if not delta_df.empty:
        delta_df.to_csv(args.out_dir / "slice_deltas_my_minus_xlmr.csv", index=False, encoding="utf-8-sig")
    if not weak_df.empty:
        weak_df.to_csv(args.out_dir / "weak_slices.csv", index=False, encoding="utf-8-sig")

    summary = {
        "run_dir": str(args.run_dir),
        "out_dir": str(args.out_dir.resolve()),
        "models": args.models,
        "splits": args.splits,
        "n_overall_rows": int(len(overall)),
        "n_slice_rows": int(len(slices)),
        "n_label_rows": int(len(labels)),
        "n_weak_slices": int(len(weak_df)),
        "n_stable_error_candidates": int(len(stable_errors)),
        "outputs": [
            "overall_metrics_by_seed.csv",
            "overall_metrics_mean.csv",
            "slice_metrics_by_seed.csv",
            "slice_metrics_mean.csv",
            "per_label_metrics_by_seed.csv",
            "per_label_metrics_mean.csv",
            "slice_deltas_my_minus_xlmr.csv",
            "weak_slices.csv",
            "stable_error_candidates.csv",
            "diagnostic_summary.md",
        ],
    }
    (args.out_dir / "diagnostic_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_report(args, overall_mean, label_mean, delta_df, weak_df, stable_errors)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
