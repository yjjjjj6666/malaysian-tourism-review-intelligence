"""Paired bootstrap CI for two multi-label complaint models.

Expected model directory shape:

model_dir/
  seed_13/test_predictions.csv
  seed_42/test_predictions.csv
  ...

The prediction CSVs are produced by train_complaint_multilabel_transformer.py.
They must contain true_label_set plus pred_<label> columns.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, hamming_loss


LABELS = ["food", "service", "facility_condition", "cleanliness", "value", "location_access", "other"]
DEFAULT_SEEDS = [13, 42, 77, 123, 3407]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-a", type=Path, required=True, help="Baseline model directory, e.g. .../xlmr_ml")
    parser.add_argument("--model-b", type=Path, required=True, help="Comparison model directory, e.g. .../my_tourxlm_r_ml")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--split",
        default="test",
        help="Prediction prefix, e.g. test, natural_audit, or native_malay_heldout.",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260509)
    return parser.parse_args()


def prediction_file(model_dir: Path, seed: int, split: str) -> Path:
    return model_dir / f"seed_{seed}" / f"{split}_predictions.csv"


def load_arrays(model_dir: Path, seed: int, split: str) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    path = prediction_file(model_dir, seed, split)
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    if "true_label_set" not in df.columns:
        raise ValueError(f"{path} is missing true_label_set")
    missing = [f"pred_{label}" for label in LABELS if f"pred_{label}" not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing prediction columns: {missing}")

    true_sets = df["true_label_set"].fillna("").astype(str).str.split(";")
    y_true = np.stack(
        [true_sets.apply(lambda items, lab=label: int(lab in items)).to_numpy(dtype=np.int8) for label in LABELS],
        axis=1,
    )
    y_pred = np.stack([df[f"pred_{label}"].astype(np.int8).to_numpy() for label in LABELS], axis=1)
    return y_true, y_pred, df


def point_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    supported_indices: np.ndarray,
) -> dict[str, float]:
    supported_macro = float(
        f1_score(
            y_true[:, supported_indices],
            y_pred[:, supported_indices],
            average="macro",
            zero_division=0,
        )
    )
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "supported_macro_f1": supported_macro,
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "samples_f1": float(f1_score(y_true, y_pred, average="samples", zero_division=0)),
        "subset_accuracy": float(accuracy_score(y_true, y_pred)),
        "hamming_loss": float(hamming_loss(y_true, y_pred)),
    }


def row_components(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, ...]:
    tp = ((y_true == 1) & (y_pred == 1)).astype(np.int16)
    fp = ((y_true == 0) & (y_pred == 1)).astype(np.int16)
    fn = ((y_true == 1) & (y_pred == 0)).astype(np.int16)
    exact = (y_true == y_pred).all(axis=1).astype(np.float64)
    denom = y_true.sum(axis=1) + y_pred.sum(axis=1)
    overlap = tp.sum(axis=1)
    samples_f1 = np.divide(2.0 * overlap, denom, out=np.zeros_like(denom, dtype=np.float64), where=denom != 0)
    wrong_labels = (fp + fn).sum(axis=1)
    return tp, fp, fn, exact, samples_f1, wrong_labels


def bootstrap_seed_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    counts: np.ndarray,
    supported_indices: np.ndarray,
) -> dict[str, np.ndarray]:
    n_bootstrap, n_rows = counts.shape
    tp, fp, fn, exact, samples_f1, wrong_labels = row_components(y_true, y_pred)

    tp_b = counts @ tp
    fp_b = counts @ fp
    fn_b = counts @ fn
    denom = 2 * tp_b + fp_b + fn_b
    per_label_f1 = np.divide(2 * tp_b, denom, out=np.zeros_like(denom, dtype=np.float64), where=denom != 0)
    macro_f1 = per_label_f1.mean(axis=1)
    supported_macro_f1 = per_label_f1[:, supported_indices].mean(axis=1)

    tp_micro = tp_b.sum(axis=1)
    fp_micro = fp_b.sum(axis=1)
    fn_micro = fn_b.sum(axis=1)
    micro_denom = 2 * tp_micro + fp_micro + fn_micro
    micro_f1 = np.divide(2 * tp_micro, micro_denom, out=np.zeros(n_bootstrap), where=micro_denom != 0)

    return {
        "macro_f1": macro_f1,
        "supported_macro_f1": supported_macro_f1,
        "micro_f1": micro_f1,
        "samples_f1": (counts @ samples_f1) / n_rows,
        "subset_accuracy": (counts @ exact) / n_rows,
        "hamming_loss": (counts @ wrong_labels) / (n_rows * len(LABELS)),
    }


def main() -> int:
    args = parse_args()
    if not args.split or not args.split.replace("_", "").isalnum():
        raise ValueError("--split must contain only letters, numbers, and underscores")
    rng = np.random.default_rng(args.bootstrap_seed)

    model_a = {}
    model_b = {}
    row_count = None
    supported_indices = None
    for seed in args.seeds:
        y_true_a, y_pred_a, df_a = load_arrays(args.model_a, seed, args.split)
        y_true_b, y_pred_b, df_b = load_arrays(args.model_b, seed, args.split)
        if not np.array_equal(y_true_a, y_true_b):
            raise ValueError(f"Gold labels differ for seed {seed}")
        if len(df_a) != len(df_b):
            raise ValueError(f"Row count differs for seed {seed}")
        if row_count is None:
            row_count = len(df_a)
            supported_indices = np.where(y_true_a.sum(axis=0) > 0)[0]
            if len(supported_indices) == 0:
                raise ValueError("The supplied split has no supported labels")
        elif row_count != len(df_a):
            raise ValueError(f"Row count differs across seeds at seed {seed}")
        model_a[seed] = (y_true_a, y_pred_a)
        model_b[seed] = (y_true_b, y_pred_b)

    if row_count is None:
        raise ValueError("No seeds loaded")

    sampled = rng.integers(0, row_count, size=(args.n_bootstrap, row_count), endpoint=False)
    counts = np.zeros((args.n_bootstrap, row_count), dtype=np.int16)
    for idx, rows in enumerate(sampled):
        counts[idx] = np.bincount(rows, minlength=row_count)

    point_estimates: dict[str, dict[str, float]] = {}
    seed_rows = []
    if supported_indices is None:
        raise ValueError("No supported labels were found")
    metric_names = [
        "macro_f1",
        "supported_macro_f1",
        "micro_f1",
        "samples_f1",
        "subset_accuracy",
        "hamming_loss",
    ]
    for metric_name in metric_names:
        point_estimates[metric_name] = {"model_a": [], "model_b": []}

    boot_deltas = {metric_name: [] for metric_name in metric_names}
    for seed in args.seeds:
        y_true_a, y_pred_a = model_a[seed]
        _y_true_b, y_pred_b = model_b[seed]
        metrics_a = point_metrics(y_true_a, y_pred_a, supported_indices)
        metrics_b = point_metrics(y_true_a, y_pred_b, supported_indices)
        seed_rows.append(
            {
                "seed": seed,
                "model_a_macro_f1": metrics_a["macro_f1"],
                "model_b_macro_f1": metrics_b["macro_f1"],
                "delta_macro_f1": metrics_b["macro_f1"] - metrics_a["macro_f1"],
                "model_a_supported_macro_f1": metrics_a["supported_macro_f1"],
                "model_b_supported_macro_f1": metrics_b["supported_macro_f1"],
                "delta_supported_macro_f1": (
                    metrics_b["supported_macro_f1"] - metrics_a["supported_macro_f1"]
                ),
            }
        )
        for metric_name in metric_names:
            point_estimates[metric_name]["model_a"].append(metrics_a[metric_name])
            point_estimates[metric_name]["model_b"].append(metrics_b[metric_name])

        boot_a = bootstrap_seed_metrics(y_true_a, y_pred_a, counts, supported_indices)
        boot_b = bootstrap_seed_metrics(y_true_a, y_pred_b, counts, supported_indices)
        for metric_name in metric_names:
            boot_deltas[metric_name].append(boot_b[metric_name] - boot_a[metric_name])

    point_summary = {}
    for metric_name, values in point_estimates.items():
        a_mean = float(np.mean(values["model_a"]))
        b_mean = float(np.mean(values["model_b"]))
        point_summary[metric_name] = {
            "model_a": a_mean,
            "model_b": b_mean,
            "delta_model_b_minus_model_a": b_mean - a_mean,
        }

    bootstrap_summary = {}
    for metric_name, arrays in boot_deltas.items():
        arr = np.mean(np.stack(arrays, axis=0), axis=0)
        bootstrap_summary[metric_name] = {
            "mean_delta": float(np.mean(arr)),
            "ci_low": float(np.quantile(arr, 0.025)),
            "ci_high": float(np.quantile(arr, 0.975)),
            "frac_positive": float(np.mean(arr > 0)),
        }

    result = {
        "model_a": str(args.model_a),
        "model_b": str(args.model_b),
        "comparison": "model_b minus model_a",
        "split": args.split,
        "labels": LABELS,
        "supported_labels": [LABELS[index] for index in supported_indices],
        "n_rows": row_count,
        "seeds": args.seeds,
        "n_bootstrap": args.n_bootstrap,
        "bootstrap_seed": args.bootstrap_seed,
        "point_estimates": point_summary,
        "bootstrap": bootstrap_summary,
        "seed_level_macro_f1": seed_rows,
        "seed_wins_macro_f1": {
            "wins": int(sum(row["delta_macro_f1"] > 0 for row in seed_rows)),
            "losses": int(sum(row["delta_macro_f1"] < 0 for row in seed_rows)),
            "ties": int(sum(row["delta_macro_f1"] == 0 for row in seed_rows)),
        },
        "seed_wins_supported_macro_f1": {
            "wins": int(sum(row["delta_supported_macro_f1"] > 0 for row in seed_rows)),
            "losses": int(sum(row["delta_supported_macro_f1"] < 0 for row in seed_rows)),
            "ties": int(sum(row["delta_supported_macro_f1"] == 0 for row in seed_rows)),
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {args.out}")
    print(json.dumps(result["bootstrap"]["macro_f1"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
