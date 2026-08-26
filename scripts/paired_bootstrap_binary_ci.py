#!/usr/bin/env python3
"""Paired row-bootstrap confidence intervals for two binary gate models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_SEEDS = [13, 42, 77, 123, 3407]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-a", type=Path, required=True)
    parser.add_argument("--model-b", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260807)
    return parser.parse_args()


def load_arrays(model_dir: Path, seed: int, split: str) -> tuple[np.ndarray, np.ndarray]:
    path = model_dir / f"seed_{seed}" / f"{split}_predictions.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path, keep_default_na=False, encoding="utf-8-sig")
    required = {"is_complaint", "pred_is_complaint"}
    if not required.issubset(frame.columns):
        raise ValueError(f"{path} is missing {sorted(required - set(frame.columns))}")
    y_true = pd.to_numeric(frame["is_complaint"], errors="raise").to_numpy(dtype=np.int8)
    y_pred = pd.to_numeric(frame["pred_is_complaint"], errors="raise").to_numpy(dtype=np.int8)
    return y_true, y_pred


def components(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    return np.column_stack(
        [
            ((y_true == 1) & (y_pred == 1)).astype(np.int8),
            ((y_true == 0) & (y_pred == 1)).astype(np.int8),
            ((y_true == 1) & (y_pred == 0)).astype(np.int8),
            ((y_true == 0) & (y_pred == 0)).astype(np.int8),
        ]
    )


def metrics_from_counts(counts: np.ndarray) -> dict[str, np.ndarray]:
    tp, fp, fn, tn = [counts[..., index] for index in range(4)]
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp, dtype=float), where=(tp + fp) > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp, dtype=float), where=(tp + fn) > 0)
    specificity = np.divide(tn, tn + fp, out=np.zeros_like(tp, dtype=float), where=(tn + fp) > 0)
    f1 = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros_like(tp, dtype=float), where=(2 * tp + fp + fn) > 0)
    accuracy = np.divide(tp + tn, tp + fp + fn + tn)
    return {
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "accuracy": accuracy,
        "balanced_accuracy": (recall + specificity) / 2,
    }


def main() -> int:
    args = parse_args()
    if not args.split or not args.split.replace("_", "").isalnum():
        raise ValueError("--split must contain only letters, numbers, and underscores")
    model_a: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    model_b: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    row_count = None
    for seed in args.seeds:
        true_a, pred_a = load_arrays(args.model_a, seed, args.split)
        true_b, pred_b = load_arrays(args.model_b, seed, args.split)
        if not np.array_equal(true_a, true_b):
            raise ValueError(f"Gold labels differ for seed {seed}")
        if row_count is None:
            row_count = len(true_a)
        elif row_count != len(true_a):
            raise ValueError(f"Row count differs across seeds at seed {seed}")
        model_a[seed] = (true_a, pred_a)
        model_b[seed] = (true_b, pred_b)
    if row_count is None:
        raise ValueError("No seeds loaded")

    rng = np.random.default_rng(args.bootstrap_seed)
    sampled = rng.integers(0, row_count, size=(args.n_bootstrap, row_count))
    bootstrap_counts = np.zeros((args.n_bootstrap, row_count), dtype=np.int16)
    for index, rows in enumerate(sampled):
        bootstrap_counts[index] = np.bincount(rows, minlength=row_count)

    metric_names = ["f1", "precision", "recall", "accuracy", "balanced_accuracy"]
    point = {name: {"model_a": [], "model_b": []} for name in metric_names}
    deltas = {name: [] for name in metric_names}
    seed_rows = []
    for seed in args.seeds:
        y_true, pred_a = model_a[seed]
        _y_true, pred_b = model_b[seed]
        component_a = components(y_true, pred_a)
        component_b = components(y_true, pred_b)
        metrics_a = metrics_from_counts(component_a.sum(axis=0))
        metrics_b = metrics_from_counts(component_b.sum(axis=0))
        seed_rows.append(
            {
                "seed": seed,
                "model_a_f1": float(metrics_a["f1"]),
                "model_b_f1": float(metrics_b["f1"]),
                "delta_f1": float(metrics_b["f1"] - metrics_a["f1"]),
            }
        )
        boot_a = metrics_from_counts(bootstrap_counts @ component_a)
        boot_b = metrics_from_counts(bootstrap_counts @ component_b)
        for name in metric_names:
            point[name]["model_a"].append(float(metrics_a[name]))
            point[name]["model_b"].append(float(metrics_b[name]))
            deltas[name].append(boot_b[name] - boot_a[name])

    point_summary = {}
    bootstrap_summary = {}
    for name in metric_names:
        mean_a = float(np.mean(point[name]["model_a"]))
        mean_b = float(np.mean(point[name]["model_b"]))
        point_summary[name] = {
            "model_a": mean_a,
            "model_b": mean_b,
            "delta_model_b_minus_model_a": mean_b - mean_a,
        }
        delta = np.mean(np.stack(deltas[name]), axis=0)
        bootstrap_summary[name] = {
            "mean_delta": float(delta.mean()),
            "ci_low": float(np.quantile(delta, 0.025)),
            "ci_high": float(np.quantile(delta, 0.975)),
            "frac_positive": float(np.mean(delta > 0)),
        }

    result = {
        "model_a": str(args.model_a),
        "model_b": str(args.model_b),
        "comparison": "model_b minus model_a",
        "split": args.split,
        "n_rows": row_count,
        "seeds": args.seeds,
        "n_bootstrap": args.n_bootstrap,
        "bootstrap_seed": args.bootstrap_seed,
        "point_estimates": point_summary,
        "bootstrap": bootstrap_summary,
        "seed_level_f1": seed_rows,
        "seed_wins_f1": {
            "wins": int(sum(row["delta_f1"] > 0 for row in seed_rows)),
            "losses": int(sum(row["delta_f1"] < 0 for row in seed_rows)),
            "ties": int(sum(row["delta_f1"] == 0 for row in seed_rows)),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result["bootstrap"]["f1"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
