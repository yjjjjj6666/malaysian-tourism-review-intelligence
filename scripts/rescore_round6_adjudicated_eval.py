"""Rescore saved multi-label predictions using Round 6 targeted adjudication labels.

This script does not retrain models. It updates the evaluation labels for rows
covered by the targeted Round 6 adjudication file and recomputes metrics for
existing saved predictions.

The result is diagnostic, not a replacement for a fully unbiased benchmark,
because the adjudication set was sampled from stable model errors.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, hamming_loss, precision_score, recall_score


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
    )
    parser.add_argument(
        "--round6-gold",
        type=Path,
        default=ROOT
        / "data"
        / "p2_targeted_adjudication"
        / "round6_candidate_gold_2026-05-16"
        / "p2_targeted_round6_candidate_gold.csv",
    )
    parser.add_argument("--models", nargs="+", default=["xlmr_ml", "my_tourxlm_r_ml"])
    parser.add_argument("--splits", nargs="+", default=["test", "natural_audit"], choices=["test", "natural_audit"])
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "results" / "round6_targeted_adjudicated_eval" / "expanded1500_len192_per_label",
    )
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


def label_list(row: np.ndarray) -> str:
    return ";".join(label for label, value in zip(LABELS, row) if int(value) == 1)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, object]:
    metrics: dict[str, object] = {
        "n": int(len(y_true)),
        "subset_accuracy": float(accuracy_score(y_true, y_pred)),
        "hamming_loss": float(hamming_loss(y_true, y_pred)),
        "micro_precision": float(precision_score(y_true, y_pred, average="micro", zero_division=0)),
        "micro_recall": float(recall_score(y_true, y_pred, average="micro", zero_division=0)),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "samples_f1": float(f1_score(y_true, y_pred, average="samples", zero_division=0)),
        "true_label_cardinality": float(y_true.sum(axis=1).mean()),
        "pred_label_cardinality": float(y_pred.sum(axis=1).mean()),
        "label_cardinality_mae": float(np.abs(y_true.sum(axis=1) - y_pred.sum(axis=1)).mean()),
    }
    per_label = {}
    for idx, label in enumerate(LABELS):
        per_label[label] = {
            "support": int(y_true[:, idx].sum()),
            "predicted": int(y_pred[:, idx].sum()),
            "precision": float(precision_score(y_true[:, idx], y_pred[:, idx], zero_division=0)),
            "recall": float(recall_score(y_true[:, idx], y_pred[:, idx], zero_division=0)),
            "f1": float(f1_score(y_true[:, idx], y_pred[:, idx], zero_division=0)),
        }
    metrics["per_label"] = per_label
    return metrics


def load_round6_map(path: Path) -> dict[tuple[str, int], str]:
    df = pd.read_csv(path)
    mapping = {}
    for _, row in df.iterrows():
        split = str(row["source_split"])
        row_num = int(row["row_num"])
        label_set = str(row["round6_final_label_set"])
        mapping[(split, row_num)] = label_set
    return mapping


def prediction_filename(split: str) -> str:
    return "test_predictions.csv" if split == "test" else "natural_audit_predictions.csv"


def rescore_file(path: Path, split: str, label_map: dict[tuple[str, int], str], out_path: Path) -> dict[str, object]:
    df = pd.read_csv(path)
    old_true = df["true_label_set"].copy()
    updated = 0
    for idx, row in df.iterrows():
        key = (split, int(row["row_num"]))
        if key in label_map:
            df.at[idx, "true_label_set"] = label_map[key]
            updated += 1
    y_true = labels_to_matrix(df["true_label_set"])
    y_pred = df[PRED_COLUMNS].astype(int).to_numpy()
    df["round6_label_updated"] = old_true != df["true_label_set"]
    df["exact_match"] = (y_true == y_pred).all(axis=1)
    # Keep the true label set canonical after normalization.
    df["true_label_set"] = [label_list(row) for row in y_true]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    metrics = compute_metrics(y_true, y_pred)
    metrics["n_round6_label_updated"] = int(updated)
    return metrics


def aggregate(run_dir: Path, records: list[dict[str, object]]) -> dict[str, object]:
    df = pd.DataFrame(
        {
            "model": rec["model"],
            "seed": rec["seed"],
            "split": rec["split"],
            "macro_f1": rec["metrics"]["macro_f1"],
            "micro_f1": rec["metrics"]["micro_f1"],
            "samples_f1": rec["metrics"]["samples_f1"],
            "subset_accuracy": rec["metrics"]["subset_accuracy"],
            "hamming_loss": rec["metrics"]["hamming_loss"],
            "label_cardinality_mae": rec["metrics"]["label_cardinality_mae"],
            "n_round6_label_updated": rec["metrics"]["n_round6_label_updated"],
        }
        for rec in records
    )
    df.to_csv(run_dir / "per_seed_rescored_summary.csv", index=False, encoding="utf-8-sig")
    summary: dict[str, object] = {}
    for (model, split), group in df.groupby(["model", "split"]):
        summary.setdefault(model, {})[split] = {
            f"{col}_mean": float(group[col].mean())
            for col in [
                "macro_f1",
                "micro_f1",
                "samples_f1",
                "subset_accuracy",
                "hamming_loss",
                "label_cardinality_mae",
                "n_round6_label_updated",
            ]
        } | {
            f"{col}_std": float(group[col].std(ddof=0))
            for col in [
                "macro_f1",
                "micro_f1",
                "samples_f1",
                "subset_accuracy",
                "hamming_loss",
                "label_cardinality_mae",
            ]
        }
    return summary


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    label_map = load_round6_map(args.round6_gold)
    records = []
    for model in args.models:
        model_dir = args.run_dir / model
        for seed_dir in sorted(model_dir.glob("seed_*")):
            seed = seed_dir.name.replace("seed_", "")
            for split in args.splits:
                src = seed_dir / prediction_filename(split)
                if not src.exists():
                    continue
                dst = args.out_dir / model / seed_dir.name / prediction_filename(split)
                metrics = rescore_file(src, split, label_map, dst)
                (dst.parent / f"{split}_metrics_round6.json").write_text(
                    json.dumps(metrics, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                records.append({"model": model, "seed": seed, "split": split, "metrics": metrics})
    summary = aggregate(args.out_dir, records)
    meta = {
        "run_dir": str(args.run_dir),
        "round6_gold": str(args.round6_gold),
        "out_dir": str(args.out_dir),
        "note": "Diagnostic rescore only. Round 6 adjudication rows were sampled from stable errors.",
        "summary": summary,
    }
    (args.out_dir / "round6_rescore_summary.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
