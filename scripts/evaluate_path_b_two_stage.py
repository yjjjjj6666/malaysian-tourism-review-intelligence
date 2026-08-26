#!/usr/bin/env python3
"""Evaluate gate, topic, and combined two-stage predictions on locked Path B."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, hamming_loss, precision_score, recall_score


LABELS = [
    "food",
    "service",
    "facility_condition",
    "cleanliness",
    "value",
    "location_access",
    "other",
]
TRUE_COLUMNS = [f"ml_{label}" for label in LABELS]
PRED_COLUMNS = [f"pred_{label}" for label in LABELS]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate-predictions", type=Path, required=True)
    parser.add_argument("--topic-predictions", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260806)
    return parser.parse_args()


def multilabel_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, object]:
    per_label = {}
    for index, label in enumerate(LABELS):
        support = int(y_true[:, index].sum())
        per_label[label] = {
            "support": support,
            "precision": float(precision_score(y_true[:, index], y_pred[:, index], zero_division=0)),
            "recall": float(recall_score(y_true[:, index], y_pred[:, index], zero_division=0)),
            "f1": float(f1_score(y_true[:, index], y_pred[:, index], zero_division=0)),
        }
    supported = [index for index in range(len(LABELS)) if int(y_true[:, index].sum()) > 0]
    supported_macro = float(np.mean([per_label[LABELS[index]]["f1"] for index in supported])) if supported else None
    return {
        "n": int(len(y_true)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "supported_label_macro_f1": supported_macro,
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        # An all-zero prediction is correct for a true no-complaint row.
        "samples_f1": float(f1_score(y_true, y_pred, average="samples", zero_division=1)),
        "subset_accuracy": float(accuracy_score(y_true, y_pred)),
        "hamming_loss": float(hamming_loss(y_true, y_pred)),
        "true_label_cardinality": float(y_true.sum(axis=1).mean()),
        "pred_label_cardinality": float(y_pred.sum(axis=1).mean()),
        "per_label": per_label,
    }


def scalar_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, object]:
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "support_positive": int(y_true.sum()),
        "support_negative": int((1 - y_true).sum()),
        "false_positive": int(((y_pred == 1) & (y_true == 0)).sum()),
        "false_negative": int(((y_pred == 0) & (y_true == 1)).sum()),
    }


def metric_value(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if name == "macro_f1":
        return float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    if name == "micro_f1":
        return float(f1_score(y_true, y_pred, average="micro", zero_division=0))
    if name == "samples_f1":
        return float(f1_score(y_true, y_pred, average="samples", zero_division=1))
    if name == "subset_accuracy":
        return float(accuracy_score(y_true, y_pred))
    if name == "hamming_loss":
        return float(hamming_loss(y_true, y_pred))
    raise KeyError(name)


def bootstrap_delta(
    y_true: np.ndarray,
    baseline: np.ndarray,
    two_stage: np.ndarray,
    iterations: int,
    seed: int,
) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    metrics = ["macro_f1", "micro_f1", "samples_f1", "subset_accuracy", "hamming_loss"]
    samples = {metric: [] for metric in metrics}
    for _ in range(iterations):
        indices = rng.integers(0, len(y_true), size=len(y_true))
        for metric in metrics:
            delta = metric_value(metric, y_true[indices], two_stage[indices]) - metric_value(
                metric, y_true[indices], baseline[indices]
            )
            samples[metric].append(float(delta))
    return {
        metric: {
            "point_delta_two_stage_minus_single_stage": metric_value(metric, y_true, two_stage)
            - metric_value(metric, y_true, baseline),
            "bootstrap_mean_delta": float(np.mean(values)),
            "ci_low": float(np.percentile(values, 2.5)),
            "ci_high": float(np.percentile(values, 97.5)),
        }
        for metric, values in samples.items()
    }


def main() -> int:
    args = parse_args()
    gate = pd.read_csv(args.gate_predictions, keep_default_na=False, encoding="utf-8-sig")
    topic = pd.read_csv(args.topic_predictions, keep_default_na=False, encoding="utf-8-sig")
    required_gate = {"public_id", "is_complaint", "pred_is_complaint", "lang_group_final"}
    required_topic = {"public_id", *TRUE_COLUMNS, *PRED_COLUMNS}
    if not required_gate.issubset(gate.columns):
        raise ValueError(f"Gate predictions missing: {sorted(required_gate - set(gate.columns))}")
    if not required_topic.issubset(topic.columns):
        raise ValueError(f"Topic predictions missing: {sorted(required_topic - set(topic.columns))}")
    if gate["public_id"].duplicated().any() or topic["public_id"].duplicated().any():
        raise ValueError("Duplicate Path B public IDs in predictions")
    gate_for_merge = gate.drop(columns=[*TRUE_COLUMNS, *PRED_COLUMNS], errors="ignore")
    merged = gate_for_merge.merge(
        topic[["public_id", *TRUE_COLUMNS, *PRED_COLUMNS]],
        on="public_id",
        how="inner",
        validate="one_to_one",
    ).reset_index(drop=True)
    if len(merged) != len(gate) or len(merged) != len(topic):
        raise ValueError("Gate and topic Path B predictions do not cover the same rows")

    y_complaint = pd.to_numeric(merged["is_complaint"], errors="raise").astype(int).to_numpy()
    gate_pred = pd.to_numeric(merged["pred_is_complaint"], errors="raise").astype(int).to_numpy()
    y_true = merged[TRUE_COLUMNS].astype(int).to_numpy()
    single_stage = merged[PRED_COLUMNS].astype(int).to_numpy()
    two_stage = single_stage * gate_pred[:, None]
    complaint_mask = y_complaint == 1

    report: dict[str, object] = {
        "evaluation_scope": "Locked Path B same-domain public-source held-out set",
        "rows": int(len(merged)),
        "gate": scalar_metrics(y_complaint, gate_pred),
        "topic_on_true_complaints_only": multilabel_metrics(y_true[complaint_mask], single_stage[complaint_mask]),
        "single_stage_topic_on_all_reviews": multilabel_metrics(y_true, single_stage),
        "two_stage_gate_plus_topic_on_all_reviews": multilabel_metrics(y_true, two_stage),
        "two_stage_vs_single_stage_bootstrap": bootstrap_delta(
            y_true, single_stage, two_stage, args.bootstrap, args.bootstrap_seed
        ),
        "per_language_two_stage": {},
        "reporting_note": (
            "Path B is evaluation-only and was not used for training, validation, threshold selection, "
            "TAPT, or error-driven repair. Chinese support is one no-complaint row, so no Chinese topic "
            "generalisation claim is permitted."
        ),
    }
    for language, group in merged.groupby("lang_group_final"):
        indices = group.index.to_numpy()
        report["per_language_two_stage"][str(language)] = multilabel_metrics(y_true[indices], two_stage[indices])

    merged_out = merged.copy()
    for index, label in enumerate(LABELS):
        merged_out[f"two_stage_pred_{label}"] = two_stage[:, index]
    merged_out["two_stage_pred_label_set"] = [
        ";".join(label for label, value in zip(LABELS, row) if int(value) == 1) for row in two_stage
    ]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    merged_out.to_csv(args.out_dir / "path_b_two_stage_predictions.csv", index=False, encoding="utf-8-sig")
    (args.out_dir / "path_b_two_stage_metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    two = report["two_stage_gate_plus_topic_on_all_reviews"]
    single = report["single_stage_topic_on_all_reviews"]
    lines = [
        "# Path B Two-Stage Evaluation",
        "",
        "Path B is a locked same-domain public-source held-out set.",
        "",
        f"- Gate F1: {report['gate']['f1']:.4f}",
        f"- Topic macro-F1 on true complaints: {report['topic_on_true_complaints_only']['macro_f1']:.4f}",
        f"- Single-stage all-review macro-F1: {single['macro_f1']:.4f}",
        f"- Two-stage all-review macro-F1: {two['macro_f1']:.4f}",
        f"- Single-stage subset accuracy: {single['subset_accuracy']:.4f}",
        f"- Two-stage subset accuracy: {two['subset_accuracy']:.4f}",
        "",
        "Chinese support is insufficient for a Chinese topic generalisation claim.",
        "",
    ]
    (args.out_dir / "PATH_B_TWO_STAGE_EVALUATION.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
