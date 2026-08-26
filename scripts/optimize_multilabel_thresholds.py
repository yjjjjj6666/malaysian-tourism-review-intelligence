"""Evaluate post-training threshold strategies for multi-label complaint models.

This is a lightweight P2 calibration experiment. It does not retrain or modify
model weights. It reads saved validation/test/audit prediction CSV files that
contain score_* columns, tunes thresholds on validation, and evaluates on test
and natural audit.

Example:
    python scripts/optimize_multilabel_thresholds.py \
        --prediction-root models/my_tourxlm_r_ml_round5_expanded1500_seed42/seed_42 \
        --out-dir results/p2_threshold_optimization/expanded1500_seed42
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, hamming_loss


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
SCORE_COLUMNS = [f"score_{label}" for label in LABELS]
PRED_COLUMNS = [f"pred_{label}" for label in LABELS]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--prediction-root",
        type=Path,
        default=ROOT / "models" / "my_tourxlm_r_ml_round5_expanded1500_seed42" / "seed_42",
        help="A seed directory or a parent directory containing seed_* subdirectories.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "results" / "p2_threshold_optimization" / "expanded1500_seed42",
    )
    parser.add_argument("--metric", choices=["macro_f1", "micro_f1", "samples_f1"], default="macro_f1")
    parser.add_argument("--min-group-n", type=int, default=20)
    parser.add_argument("--threshold-start", type=float, default=0.10)
    parser.add_argument("--threshold-stop", type=float, default=0.90)
    parser.add_argument("--threshold-step", type=float, default=0.025)
    return parser.parse_args()


def parse_label_set(value: object) -> list[str]:
    if pd.isna(value):
        return []
    labels = []
    for part in str(value).split(";"):
        label = part.strip()
        if label in LABELS:
            labels.append(label)
    return labels


def labels_to_matrix(series: pd.Series) -> np.ndarray:
    rows = []
    for value in series:
        labels = set(parse_label_set(value))
        rows.append([1 if label in labels else 0 for label in LABELS])
    return np.asarray(rows, dtype=int)


def ensure_one(scores: np.ndarray, preds: np.ndarray) -> np.ndarray:
    fixed = preds.copy()
    empty_rows = np.where(fixed.sum(axis=1) == 0)[0]
    if len(empty_rows):
        best = np.argmax(scores[empty_rows], axis=1)
        fixed[empty_rows, best] = 1
    return fixed


def cap_predictions(scores: np.ndarray, preds: np.ndarray, max_labels: int | None) -> np.ndarray:
    if max_labels is None:
        return preds
    capped = preds.copy()
    for row_idx in range(len(capped)):
        positive = np.where(capped[row_idx] == 1)[0]
        if len(positive) > max_labels:
            keep = positive[np.argsort(scores[row_idx, positive])[-max_labels:]]
            capped[row_idx, :] = 0
            capped[row_idx, keep] = 1
    return ensure_one(scores, capped)


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int]:
    return {
        "n": int(len(y_true)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "samples_f1": float(f1_score(y_true, y_pred, average="samples", zero_division=0)),
        "subset_accuracy": float(accuracy_score(y_true, y_pred)),
        "hamming_loss": float(hamming_loss(y_true, y_pred)),
        "true_cardinality": float(y_true.sum(axis=1).mean()) if len(y_true) else 0.0,
        "pred_cardinality": float(y_pred.sum(axis=1).mean()) if len(y_pred) else 0.0,
        "cardinality_mae": float(np.abs(y_true.sum(axis=1) - y_pred.sum(axis=1)).mean()) if len(y_true) else 0.0,
    }


def thresholds(args: argparse.Namespace) -> np.ndarray:
    stop = args.threshold_stop + args.threshold_step / 2
    return np.arange(args.threshold_start, stop, args.threshold_step)


def apply_vector_threshold(scores: np.ndarray, threshold: float | np.ndarray, max_labels: int | None = None) -> np.ndarray:
    preds = (scores >= threshold).astype(int)
    preds = ensure_one(scores, preds)
    return cap_predictions(scores, preds, max_labels)


def tune_global(y_true: np.ndarray, scores: np.ndarray, args: argparse.Namespace) -> dict[str, object]:
    best = {"threshold": 0.5, "val_score": -1.0}
    for threshold in thresholds(args):
        preds = apply_vector_threshold(scores, float(threshold))
        score = float(metrics(y_true, preds)[args.metric])
        if score > best["val_score"]:
            best = {"threshold": float(threshold), "val_score": score}
    return best


def tune_per_label(y_true: np.ndarray, scores: np.ndarray, args: argparse.Namespace) -> dict[str, object]:
    tuned = np.full(len(LABELS), 0.5, dtype=float)
    per_label = []
    for idx, label in enumerate(LABELS):
        best_threshold = 0.5
        best_score = -1.0
        for threshold in thresholds(args):
            pred_col = (scores[:, idx] >= threshold).astype(int)
            score = float(f1_score(y_true[:, idx], pred_col, zero_division=0))
            if score > best_score:
                best_threshold = float(threshold)
                best_score = score
        tuned[idx] = best_threshold
        per_label.append({"label": label, "threshold": best_threshold, "val_f1": best_score})
    preds = apply_vector_threshold(scores, tuned)
    return {"thresholds": tuned.tolist(), "per_label": per_label, "val_score": float(metrics(y_true, preds)[args.metric])}


def tune_group_thresholds(
    val_df: pd.DataFrame,
    y_true: np.ndarray,
    scores: np.ndarray,
    group_col: str,
    fallback_thresholds: np.ndarray,
    args: argparse.Namespace,
) -> dict[str, object]:
    groups: dict[str, list[float]] = {}
    details = []
    for group_value, group_df in val_df.groupby(group_col, dropna=False):
        idx_rows = group_df.index.to_numpy()
        group_name = str(group_value)
        if len(idx_rows) < args.min_group_n:
            groups[group_name] = fallback_thresholds.tolist()
            details.append({"group": group_name, "n": int(len(idx_rows)), "mode": "fallback"})
            continue
        group_thresholds = np.full(len(LABELS), 0.5, dtype=float)
        for label_idx, label in enumerate(LABELS):
            best_threshold = fallback_thresholds[label_idx]
            best_score = -1.0
            for threshold in thresholds(args):
                pred_col = (scores[idx_rows, label_idx] >= threshold).astype(int)
                score = float(f1_score(y_true[idx_rows, label_idx], pred_col, zero_division=0))
                if score > best_score:
                    best_threshold = float(threshold)
                    best_score = score
            group_thresholds[label_idx] = best_threshold
        groups[group_name] = group_thresholds.tolist()
        details.append({"group": group_name, "n": int(len(idx_rows)), "mode": "tuned"})
    return {"group_col": group_col, "groups": groups, "details": details, "fallback": fallback_thresholds.tolist()}


def apply_group_thresholds(
    df: pd.DataFrame,
    scores: np.ndarray,
    config: dict[str, object],
    max_labels: int | None = None,
) -> np.ndarray:
    group_col = str(config["group_col"])
    groups = config["groups"]
    fallback = np.asarray(config["fallback"], dtype=float)
    preds = np.zeros_like(scores, dtype=int)
    for row_idx, row in df.reset_index(drop=True).iterrows():
        group_value = str(row.get(group_col, ""))
        threshold = np.asarray(groups.get(group_value, fallback), dtype=float)
        preds[row_idx] = (scores[row_idx] >= threshold).astype(int)
    preds = ensure_one(scores, preds)
    return cap_predictions(scores, preds, max_labels)


def load_split(seed_dir: Path, split: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    filename = f"{split}_predictions.csv"
    path = seed_dir / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}")
    df = pd.read_csv(path)
    missing_scores = [col for col in SCORE_COLUMNS if col not in df.columns]
    missing_preds = [col for col in PRED_COLUMNS if col not in df.columns]
    if missing_scores or missing_preds:
        raise ValueError(f"{path} missing columns: {missing_scores + missing_preds}")
    y_true = labels_to_matrix(df["true_label_set"])
    scores = df[SCORE_COLUMNS].astype(float).to_numpy()
    current_preds = df[PRED_COLUMNS].astype(int).to_numpy()
    return df, y_true, scores, current_preds


def seed_dirs(root: Path) -> list[Path]:
    if (root / "val_predictions.csv").exists():
        return [root]
    dirs = sorted(path for path in root.glob("seed_*") if path.is_dir())
    if not dirs:
        raise FileNotFoundError(f"No val_predictions.csv or seed_* folders found under {root}")
    return dirs


def evaluate_seed(seed_dir: Path, args: argparse.Namespace) -> tuple[list[dict[str, object]], dict[str, object]]:
    val_df, y_val, val_scores, val_current = load_split(seed_dir, "val")
    per_label_cfg = tune_per_label(y_val, val_scores, args)
    per_label_thresholds = np.asarray(per_label_cfg["thresholds"], dtype=float)
    global_cfg = tune_global(y_val, val_scores, args)

    strategies: dict[str, dict[str, object]] = {
        "current_saved": {"type": "current"},
        "global": {"type": "vector", "threshold": float(global_cfg["threshold"])},
        "per_label": {"type": "vector", "threshold": per_label_thresholds.tolist()},
        "per_label_cap2": {"type": "vector", "threshold": per_label_thresholds.tolist(), "max_labels": 2},
        "per_label_cap3": {"type": "vector", "threshold": per_label_thresholds.tolist(), "max_labels": 3},
        "language_aware": {
            "type": "group",
            **tune_group_thresholds(val_df, y_val, val_scores, "lang_group_final", per_label_thresholds, args),
        },
        "domain_aware": {
            "type": "group",
            **tune_group_thresholds(val_df, y_val, val_scores, "domain", per_label_thresholds, args),
        },
        "language_aware_cap2": {
            "type": "group",
            "max_labels": 2,
            **tune_group_thresholds(val_df, y_val, val_scores, "lang_group_final", per_label_thresholds, args),
        },
        "domain_aware_cap2": {
            "type": "group",
            "max_labels": 2,
            **tune_group_thresholds(val_df, y_val, val_scores, "domain", per_label_thresholds, args),
        },
    }

    split_cache = {
        "val": (val_df, y_val, val_scores, val_current),
        "test": load_split(seed_dir, "test"),
        "natural_audit": load_split(seed_dir, "natural_audit"),
    }
    records = []
    seed_name = seed_dir.name
    for strategy_name, strategy in strategies.items():
        for split, (df, y_true, scores, current_preds) in split_cache.items():
            if strategy["type"] == "current":
                preds = current_preds
            elif strategy["type"] == "vector":
                threshold = np.asarray(strategy["threshold"], dtype=float)
                preds = apply_vector_threshold(scores, threshold, strategy.get("max_labels"))
            elif strategy["type"] == "group":
                preds = apply_group_thresholds(df, scores, strategy, strategy.get("max_labels"))
            else:
                raise ValueError(f"Unknown strategy type: {strategy['type']}")
            records.append(
                {
                    "seed": seed_name,
                    "strategy": strategy_name,
                    "split": split,
                    **metrics(y_true, preds),
                }
            )
    metadata = {
        "seed": seed_name,
        "global_threshold": global_cfg,
        "per_label_thresholds": per_label_cfg,
        "strategies": strategies,
    }
    return records, metadata


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = [col for col in df.select_dtypes(include=[np.number]).columns if col != "seed"]
    agg = df.groupby(["strategy", "split"], dropna=False)[numeric_cols].agg(["mean", "std"]).reset_index()
    agg.columns = [
        "_".join([part for part in col if part]) if isinstance(col, tuple) else col
        for col in agg.columns.to_flat_index()
    ]
    return agg


def write_markdown(summary: pd.DataFrame, out_path: Path) -> None:
    cols = [
        "strategy",
        "split",
        "macro_f1_mean",
        "micro_f1_mean",
        "samples_f1_mean",
        "subset_accuracy_mean",
        "hamming_loss_mean",
        "pred_cardinality_mean",
        "cardinality_mae_mean",
    ]
    lines = [
        "# P2 Threshold Optimization Report",
        "",
        "Thresholds are tuned on validation predictions only. No model weights are changed.",
        "",
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    view = summary[cols].sort_values(["split", "macro_f1_mean"], ascending=[True, False])
    for _, row in view.iterrows():
        values = []
        for col in cols:
            value = row[col]
            if isinstance(value, float):
                values.append(f"{value:.4f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    root = args.prediction_root.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    all_records = []
    all_metadata = []
    for seed_dir in seed_dirs(root):
        records, metadata = evaluate_seed(seed_dir, args)
        all_records.extend(records)
        all_metadata.append(metadata)

    by_seed = pd.DataFrame(all_records)
    summary = aggregate(by_seed)
    by_seed.to_csv(args.out_dir / "threshold_strategy_by_seed.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(args.out_dir / "threshold_strategy_summary.csv", index=False, encoding="utf-8-sig")
    (args.out_dir / "threshold_metadata.json").write_text(json.dumps(all_metadata, indent=2), encoding="utf-8")
    write_markdown(summary, args.out_dir / "threshold_strategy_summary.md")

    best = {}
    for split, group in summary.groupby("split"):
        ranked = group.sort_values(f"{args.metric}_mean", ascending=False)
        best[split] = ranked.iloc[0].to_dict()
    (args.out_dir / "best_threshold_strategy.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
    print(json.dumps({"out_dir": str(args.out_dir.resolve()), "best": best}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
