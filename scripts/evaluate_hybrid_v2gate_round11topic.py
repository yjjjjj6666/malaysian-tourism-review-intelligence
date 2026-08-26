#!/usr/bin/env python3
"""Evaluate the v2-gate + Round-11-topic deployment candidate.

This is an operational seed-42 comparison. It never tunes a threshold on an
evaluation split. Each checkpoint keeps the threshold selected on its own
validation data.

The rebuilt controlled test overlaps the historical Round 11 training data.
For cross-generation comparisons, the script therefore evaluates only the
rows unseen by both Round 11 training/validation pipelines. The full overlap
audit is written with the results.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, DataCollatorWithPadding


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import train_complaint_multilabel_transformer as topic_training  # noqa: E402
from scripts import train_no_complaint_gate_transformer as gate_training  # noqa: E402


LABELS = topic_training.LABELS
TRUE_COLUMNS = topic_training.ML_COLUMNS

DEFAULT_BENCHMARK = ROOT / "data" / "path_ab_native_malay_expanded_benchmark_20260807"
DEFAULT_ROUND10 = (
    ROOT / "data" / "new_audit_like_2026" / "annotation" / "round10_new_audit_like_eval_ready.csv"
)
DEFAULT_ROUND11_TOPIC = (
    ROOT / "models" / "round11_multilabel_my_tourxlm_r_ml_seed42" / "seed_42"
)
DEFAULT_ROUND11_GATE = (
    ROOT / "models" / "round11_no_complaint_gate_my_tourxlm_r_seed42" / "seed_42"
)
DEFAULT_V2_TOPIC = (
    ROOT / "models" / "my_tourxlm_r_ml_path_ab_native_malay_v2_seed42" / "seed_42"
)
DEFAULT_V2_GATE = (
    ROOT / "models" / "my_tourxlm_r_gate_path_ab_native_malay_v2_seed42" / "seed_42"
)
DEFAULT_OUT = ROOT / "results" / "hybrid_v2gate_r11topic_20260808"

CANDIDATE_NAMES = {
    "single_stage_v2_topic": "Single-stage v2 topic",
    "round11_full": "Round 11 gate + Round 11 topic",
    "v2_full": "v2 gate + v2 topic",
    "hybrid_v2gate_round11topic": "v2 gate + Round 11 topic",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-dir", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--round10", type=Path, default=DEFAULT_ROUND10)
    parser.add_argument("--round11-topic", type=Path, default=DEFAULT_ROUND11_TOPIC)
    parser.add_argument("--round11-gate", type=Path, default=DEFAULT_ROUND11_GATE)
    parser.add_argument("--v2-topic", type=Path, default=DEFAULT_V2_TOPIC)
    parser.add_argument("--v2-gate", type=Path, default=DEFAULT_V2_GATE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260808)
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def normalize_text(value: object) -> str:
    text = unicodedata.normalize("NFKC", str(value)).casefold()
    return re.sub(r"\s+", " ", text).strip()


def text_hash(value: object) -> str:
    return hashlib.sha256(normalize_text(value).encode("utf-8")).hexdigest()


def read_frame(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path, keep_default_na=False, encoding="utf-8-sig")
    required = {"text", *TRUE_COLUMNS}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    frame["text"] = frame["text"].astype(str)
    if (frame["text"].str.strip() == "").any():
        raise ValueError(f"{path} contains empty review text")
    for column in TRUE_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="raise").astype(int)
        if not frame[column].isin([0, 1]).all():
            raise ValueError(f"{path}: non-binary values in {column}")
    if "is_complaint" not in frame.columns:
        frame["is_complaint"] = 1
    frame["is_complaint"] = pd.to_numeric(frame["is_complaint"], errors="raise").astype(int)
    if not frame["is_complaint"].isin([0, 1]).all():
        raise ValueError(f"{path}: non-binary is_complaint values")
    label_count = frame[TRUE_COLUMNS].sum(axis=1)
    if ((frame["is_complaint"] == 0) & (label_count > 0)).any():
        raise ValueError(f"{path}: a no-complaint row has a positive topic label")
    if ((frame["is_complaint"] == 1) & (label_count == 0)).any():
        raise ValueError(f"{path}: a complaint row has no topic label")
    frame["_text_hash"] = frame["text"].map(text_hash)
    return frame.reset_index(drop=True)


def hash_union(paths: list[Path]) -> set[str]:
    result: set[str] = set()
    for path in paths:
        frame = pd.read_csv(path, usecols=["text"], keep_default_na=False, encoding="utf-8-sig")
        result.update(frame["text"].map(text_hash))
    return result


def build_evaluation_frames(args: argparse.Namespace) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    source_paths = {
        "controlled_test_full": args.benchmark_dir / "gate_model" / "test.csv",
        "path_b_mixed": args.benchmark_dir / "gate_model" / "natural_audit.csv",
        "native_malay_heldout": args.benchmark_dir / "gate_model" / "native_malay_heldout.csv",
        "round10_external": args.round10,
    }
    frames = {name: read_frame(path) for name, path in source_paths.items()}

    round11_topic_trainval = hash_union(
        [
            ROOT / "data" / "complaint_multilabel_round11_train_extension" / "train.csv",
            ROOT / "data" / "complaint_multilabel_round11_train_extension" / "val.csv",
        ]
    )
    round11_gate_trainval = hash_union(
        [
            ROOT / "data" / "no_complaint_gate_round11" / "train.csv",
            ROOT / "data" / "no_complaint_gate_round11" / "val.csv",
        ]
    )
    v2_topic_trainval = hash_union(
        [
            args.benchmark_dir / "topic_model" / "train.csv",
            args.benchmark_dir / "topic_model" / "val.csv",
        ]
    )
    v2_gate_trainval = hash_union(
        [
            args.benchmark_dir / "gate_model" / "train.csv",
            args.benchmark_dir / "gate_model" / "val.csv",
        ]
    )
    training_sets = {
        "round11_topic_trainval": round11_topic_trainval,
        "round11_gate_trainval": round11_gate_trainval,
        "v2_topic_trainval": v2_topic_trainval,
        "v2_gate_trainval": v2_gate_trainval,
    }

    audit_rows = []
    for dataset, frame in frames.items():
        hashes = set(frame["_text_hash"])
        row = {"dataset": dataset, "rows": len(frame), "unique_text_hashes": len(hashes)}
        for training_name, training_hashes in training_sets.items():
            row[f"overlap_{training_name}"] = len(hashes & training_hashes)
        audit_rows.append(row)
    audit = pd.DataFrame(audit_rows)

    controlled = frames.pop("controlled_test_full")
    historical_seen = round11_topic_trainval | round11_gate_trainval
    controlled_unseen = controlled[~controlled["_text_hash"].isin(historical_seen)].copy()
    if controlled_unseen.empty:
        raise ValueError("No controlled-test rows remain after Round 11 overlap exclusion")
    frames["controlled_round11_unseen"] = controlled_unseen.reset_index(drop=True)

    for dataset, frame in frames.items():
        frame["dataset"] = dataset
        if "public_id" in frame.columns:
            base_id = frame["public_id"].astype(str)
        elif "source_record_id" in frame.columns:
            base_id = frame["source_record_id"].astype(str)
        else:
            base_id = frame.index.astype(str)
        frame["evaluation_id"] = dataset + ":" + base_id
        if frame["evaluation_id"].duplicated().any():
            frame["evaluation_id"] = dataset + ":row:" + frame.index.astype(str)
        frame["lang_group_final"] = frame.get("lang_group_final", "unknown").replace("", "unknown")
    return frames, audit


def load_checkpoint_metadata(model_dir: Path) -> dict[str, object]:
    required = [model_dir / "metrics.json", model_dir / "model_state.pt", model_dir / "tokenizer"]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("; ".join(missing))
    return json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))


class EncodedTextDataset(Dataset):
    def __init__(self, encoded: dict[str, list[list[int]]], order: np.ndarray):
        self.encoded = encoded
        self.order = order

    def __len__(self) -> int:
        return len(self.order)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        source_index = int(self.order[index])
        return {key: values[source_index] for key, values in self.encoded.items()}


def build_dynamic_loader(
    frame: pd.DataFrame,
    tokenizer: AutoTokenizer,
    max_len: int,
    batch_size: int,
) -> tuple[DataLoader, np.ndarray]:
    encoded = tokenizer(
        frame["text"].tolist(),
        truncation=True,
        max_length=max_len,
        padding=False,
    )
    lengths = np.asarray([len(ids) for ids in encoded["input_ids"]], dtype=int)
    order = np.argsort(lengths, kind="stable")
    inverse_order = np.empty_like(order)
    inverse_order[order] = np.arange(len(order))
    dataset = EncodedTextDataset(encoded, order)
    collator = DataCollatorWithPadding(tokenizer=tokenizer, padding=True, return_tensors="pt")
    return (
        DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collator),
        inverse_order,
    )


def infer_topic(
    frame: pd.DataFrame,
    model_dir: Path,
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    metadata = load_checkpoint_metadata(model_dir)
    config = metadata.get("config", {})
    tokenizer = AutoTokenizer.from_pretrained(model_dir / "tokenizer", local_files_only=True)
    loader, inverse_order = build_dynamic_loader(
        frame,
        tokenizer,
        int(config.get("max_len", 256)),
        batch_size,
    )
    model_args = SimpleNamespace(
        dropout=float(config.get("dropout", 0.20)),
        label_dim=int(config.get("label_dim", 128)),
        label_corr_scale=float(config.get("label_corr_scale", 0.20)),
    )
    model = topic_training.build_model(
        topic_training.MODEL_SPECS["my_tourxlm_r_ml"], model_args
    ).to(device)
    model.load_state_dict(torch.load(model_dir / "model_state.pt", map_location=device))
    model.eval()
    logits_batches = []
    with torch.inference_mode():
        for batch in loader:
            logits_batches.append(
                model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                )
                .cpu()
                .numpy()
            )
    logits = np.vstack(logits_batches)[inverse_order]
    scores = topic_training.sigmoid_np(logits)
    threshold = np.asarray(metadata["threshold"], dtype=float)
    predictions = topic_training.apply_threshold(scores, threshold)

    del model, loader, tokenizer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return scores, predictions.astype(int), metadata


def infer_gate(
    frame: pd.DataFrame,
    model_dir: Path,
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    metadata = load_checkpoint_metadata(model_dir)
    config = metadata.get("config", {})
    tokenizer = AutoTokenizer.from_pretrained(model_dir / "tokenizer", local_files_only=True)
    loader, inverse_order = build_dynamic_loader(
        frame,
        tokenizer,
        int(config.get("max_len", 256)),
        batch_size,
    )
    backbone = gate_training.MODEL_SPECS["my_tourxlm_r_gate"]["backbone"]
    model = gate_training.GateClassifier(backbone, float(config.get("dropout", 0.20))).to(device)
    model.load_state_dict(torch.load(model_dir / "model_state.pt", map_location=device))
    model.eval()
    score_batches = []
    with torch.inference_mode():
        for batch in loader:
            logits = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
            score_batches.append(torch.sigmoid(logits).cpu().numpy())
    scores = np.concatenate(score_batches)[inverse_order]
    threshold = float(metadata["threshold"])
    predictions = (scores >= threshold).astype(int)

    del model, loader, tokenizer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return scores, predictions, metadata


def multilabel_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, object]:
    per_label = {}
    for index, label in enumerate(LABELS):
        per_label[label] = {
            "support": int(y_true[:, index].sum()),
            "predicted": int(y_pred[:, index].sum()),
            "precision": float(
                precision_score(y_true[:, index], y_pred[:, index], zero_division=0)
            ),
            "recall": float(recall_score(y_true[:, index], y_pred[:, index], zero_division=0)),
            "f1": float(f1_score(y_true[:, index], y_pred[:, index], zero_division=0)),
        }
    supported = [index for index in range(len(LABELS)) if int(y_true[:, index].sum()) > 0]
    return {
        "n": int(len(y_true)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "supported_label_macro_f1": (
            float(np.mean([per_label[LABELS[index]]["f1"] for index in supported]))
            if supported
            else None
        ),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        # Correct all-zero output on a true no-complaint row counts as one.
        "samples_f1": float(f1_score(y_true, y_pred, average="samples", zero_division=1)),
        "subset_accuracy": float(accuracy_score(y_true, y_pred)),
        "hamming_loss": float(hamming_loss(y_true, y_pred)),
        "true_label_cardinality": float(y_true.sum(axis=1).mean()),
        "pred_label_cardinality": float(y_pred.sum(axis=1).mean()),
        "supported_labels": [LABELS[index] for index in supported],
        "per_label": per_label,
    }


def gate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, object]:
    positives = int(y_true.sum())
    negatives = int((1 - y_true).sum())
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    specificity = (
        float(((y_pred == 0) & (y_true == 0)).sum() / negatives) if negatives else None
    )
    result: dict[str, object] = {
        "n": int(len(y_true)),
        "support_positive": positives,
        "support_negative": negatives,
        "recall": recall,
        "false_negative": int(((y_pred == 0) & (y_true == 1)).sum()),
    }
    if negatives:
        result.update(
            {
                "accuracy": float(accuracy_score(y_true, y_pred)),
                "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                "f1": float(f1_score(y_true, y_pred, zero_division=0)),
                "specificity": specificity,
                "balanced_accuracy": float((recall + specificity) / 2),
                "false_positive": int(((y_pred == 1) & (y_true == 0)).sum()),
            }
        )
    return result


def format_optional_metric(value: object) -> str:
    return "N/A" if value is None else f"{float(value):.4f}"


def fast_metric_values(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    supported_mask: np.ndarray | None = None,
) -> dict[str, float]:
    tp = ((y_true == 1) & (y_pred == 1)).sum(axis=0).astype(float)
    fp = ((y_true == 0) & (y_pred == 1)).sum(axis=0).astype(float)
    fn = ((y_true == 1) & (y_pred == 0)).sum(axis=0).astype(float)
    denom = (2 * tp) + fp + fn
    label_f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    supported = y_true.sum(axis=0) > 0 if supported_mask is None else supported_mask
    micro_denom = float((2 * tp.sum()) + fp.sum() + fn.sum())
    row_tp = ((y_true == 1) & (y_pred == 1)).sum(axis=1).astype(float)
    row_denom = y_true.sum(axis=1).astype(float) + y_pred.sum(axis=1).astype(float)
    row_f1 = np.divide(2 * row_tp, row_denom, out=np.ones_like(row_tp), where=row_denom > 0)
    return {
        "macro_f1": float(label_f1.mean()),
        "supported_label_macro_f1": float(label_f1[supported].mean()) if supported.any() else 0.0,
        "micro_f1": float((2 * tp.sum()) / micro_denom) if micro_denom else 0.0,
        "samples_f1": float(row_f1.mean()),
        "subset_accuracy": float((y_true == y_pred).all(axis=1).mean()),
        "hamming_loss": float((y_true != y_pred).mean()),
    }


def paired_bootstrap(
    y_true: np.ndarray,
    baseline: np.ndarray,
    candidate: np.ndarray,
    iterations: int,
    seed: int,
) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    supported = y_true.sum(axis=0) > 0
    point_a = fast_metric_values(y_true, baseline, supported)
    point_b = fast_metric_values(y_true, candidate, supported)
    samples = {name: np.empty(iterations, dtype=float) for name in point_a}
    for iteration in range(iterations):
        index = rng.integers(0, len(y_true), size=len(y_true))
        sampled_a = fast_metric_values(y_true[index], baseline[index], supported)
        sampled_b = fast_metric_values(y_true[index], candidate[index], supported)
        for name in samples:
            samples[name][iteration] = sampled_b[name] - sampled_a[name]
    return {
        "interpretation": "candidate minus baseline; lower is better only for hamming_loss",
        "n": int(len(y_true)),
        "iterations": iterations,
        "seed": seed,
        "metrics": {
            name: {
                "baseline": point_a[name],
                "candidate": point_b[name],
                "point_delta": point_b[name] - point_a[name],
                "bootstrap_mean_delta": float(values.mean()),
                "ci_low": float(np.percentile(values, 2.5)),
                "ci_high": float(np.percentile(values, 97.5)),
                "fraction_positive": float((values > 0).mean()),
            }
            for name, values in samples.items()
        },
    }


def write_round10_attribution(out_dir: Path) -> dict[str, object]:
    source = (
        ROOT
        / "results"
        / "round10_v2_eval_20260807"
        / "round10_round9_vs_v2_per_label.csv"
    )
    frame = pd.read_csv(source)
    frame["macro_f1_contribution"] = frame["delta_f1"] / len(LABELS)
    frame.to_csv(out_dir / "round10_round9_vs_v2_per_label_attribution.csv", index=False)
    value_row = frame.loc[frame["label"] == "value"].iloc[0]
    report = {
        "source": str(source),
        "sum_macro_f1_contributions": float(frame["macro_f1_contribution"].sum()),
        "rare_support_labels": frame.loc[frame["support"] < 20, "label"].tolist(),
        "high_support_regression": {
            "label": "value",
            "support": int(value_row["support"]),
            "delta_f1": float(value_row["delta_f1"]),
            "round9_recall": float(value_row["round9_recall"]),
            "v2_recall": float(value_row["v2_recall"]),
        },
        "conclusion": (
            "The Round 10 macro regression is not a rare-label-only effect. Food, facility condition, "
            "and location access have low support and are unstable, but value has support 111 and also "
            "regresses because recall falls. Service improves strongly and other improves slightly."
        ),
    }
    lines = [
        "# Round 10 Per-Label Attribution",
        "",
        "This analysis compares the frozen Round 9 topic predictions with the v2 topic predictions. "
        "No threshold was selected or changed on Round 10.",
        "",
        "| Label | Support | Round 9 P/R/F1 | v2 P/R/F1 | Delta F1 | Macro contribution |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in frame.itertuples(index=False):
        lines.append(
            f"| {row.label} | {int(row.support)} | {row.round9_precision:.4f} / "
            f"{row.round9_recall:.4f} / {row.round9_f1:.4f} | {row.v2_precision:.4f} / "
            f"{row.v2_recall:.4f} / {row.v2_f1:.4f} | {row.delta_f1:+.4f} | "
            f"{row.macro_f1_contribution:+.4f} |"
        )
    lines.extend(
        [
            "",
            "## Mechanism conclusion",
            "",
            report["conclusion"],
            "",
            "The evidence therefore rejects the stronger claim that the macro-F1 reduction is caused "
            "only by rare labels. Validation-only threshold analysis remains methodologically possible, "
            "but Round 10 must remain frozen and must not be used to choose thresholds.",
            "",
        ]
    )
    (out_dir / "ROUND10_PER_LABEL_ATTRIBUTION.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    return report


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    frames, overlap_audit = build_evaluation_frames(args)
    overlap_audit.to_csv(args.out_dir / "supervised_overlap_audit.csv", index=False)

    combined = pd.concat(frames.values(), ignore_index=True, sort=False)
    if combined["evaluation_id"].duplicated().any():
        raise ValueError("Duplicate evaluation_id values across evaluation sets")
    y_true_all = combined[TRUE_COLUMNS].astype(int).to_numpy()
    y_gate_all = combined["is_complaint"].astype(int).to_numpy()

    print(f"Evaluation device: {device}; rows: {len(combined)}")
    print("Inferring Round 11 topic...")
    r11_topic_scores, r11_topic_pred, r11_topic_meta = infer_topic(
        combined, args.round11_topic, device, args.batch_size
    )
    print("Inferring v2 topic...")
    v2_topic_scores, v2_topic_pred, v2_topic_meta = infer_topic(
        combined, args.v2_topic, device, args.batch_size
    )
    print("Inferring Round 11 gate...")
    r11_gate_scores, r11_gate_pred, r11_gate_meta = infer_gate(
        combined, args.round11_gate, device, args.batch_size
    )
    print("Inferring v2 gate...")
    v2_gate_scores, v2_gate_pred, v2_gate_meta = infer_gate(
        combined, args.v2_gate, device, args.batch_size
    )

    candidate_predictions = {
        "single_stage_v2_topic": v2_topic_pred,
        "round11_full": r11_topic_pred * r11_gate_pred[:, None],
        "v2_full": v2_topic_pred * v2_gate_pred[:, None],
        "hybrid_v2gate_round11topic": r11_topic_pred * v2_gate_pred[:, None],
    }
    dataset_indices = {
        dataset: np.flatnonzero(combined["dataset"].to_numpy() == dataset)
        for dataset in frames
    }

    report: dict[str, object] = {
        "evaluation_scope": "seed-42 operational comparison with sample-level paired bootstrap",
        "device": str(device),
        "threshold_policy": (
            "Each topic and gate checkpoint uses its saved validation-selected threshold. No evaluation "
            "split was used for threshold tuning."
        ),
        "controlled_test_policy": (
            "The rebuilt controlled test has supervised overlap with Round 11. Formal cross-generation "
            "comparison uses only rows unseen by both Round 11 topic and gate train/validation sets."
        ),
        "five_seed_boundary": (
            "This is not a five-seed hybrid comparison because only the deployed Round 11 seed-42 "
            "topic and gate weights are available locally."
        ),
        "checkpoint_thresholds": {
            "round11_topic": r11_topic_meta["threshold"],
            "v2_topic": v2_topic_meta["threshold"],
            "round11_gate": r11_gate_meta["threshold"],
            "v2_gate": v2_gate_meta["threshold"],
        },
        "datasets": {},
        "bootstrap": {},
    }
    decision_rows = []
    per_label_rows = []
    language_rows = []

    output_predictions = combined[
        [
            "evaluation_id",
            "dataset",
            "text",
            "is_complaint",
            "lang_group_final",
            *TRUE_COLUMNS,
        ]
    ].copy()
    output_predictions["round11_gate_score"] = r11_gate_scores
    output_predictions["round11_gate_pred"] = r11_gate_pred
    output_predictions["v2_gate_score"] = v2_gate_scores
    output_predictions["v2_gate_pred"] = v2_gate_pred
    for index, label in enumerate(LABELS):
        output_predictions[f"round11_topic_score_{label}"] = r11_topic_scores[:, index]
        output_predictions[f"v2_topic_score_{label}"] = v2_topic_scores[:, index]
        for candidate, predictions in candidate_predictions.items():
            output_predictions[f"{candidate}_pred_{label}"] = predictions[:, index]

    for dataset, index in dataset_indices.items():
        y_true = y_true_all[index]
        y_gate = y_gate_all[index]
        dataset_report: dict[str, object] = {
            "rows": int(len(index)),
            "complaints": int(y_gate.sum()),
            "no_complaints": int((1 - y_gate).sum()),
            "gate": {
                "round11": gate_metrics(y_gate, r11_gate_pred[index]),
                "v2": gate_metrics(y_gate, v2_gate_pred[index]),
            },
            "candidates": {},
        }
        for candidate, predictions in candidate_predictions.items():
            pred = predictions[index]
            metrics = multilabel_metrics(y_true, pred)
            dataset_report["candidates"][candidate] = metrics
            decision_rows.append(
                {
                    "dataset": dataset,
                    "candidate": candidate,
                    "candidate_display": CANDIDATE_NAMES[candidate],
                    "n": len(index),
                    "complaints": int(y_gate.sum()),
                    "no_complaints": int((1 - y_gate).sum()),
                    **{
                        name: metrics[name]
                        for name in [
                            "macro_f1",
                            "supported_label_macro_f1",
                            "micro_f1",
                            "samples_f1",
                            "subset_accuracy",
                            "hamming_loss",
                            "pred_label_cardinality",
                        ]
                    },
                }
            )
            for label in LABELS:
                per_label_rows.append(
                    {
                        "dataset": dataset,
                        "candidate": candidate,
                        "label": label,
                        **metrics["per_label"][label],
                    }
                )
            dataset_frame = combined.iloc[index]
            for language, group in dataset_frame.groupby("lang_group_final"):
                local_index = group.index.to_numpy()
                local_metrics = multilabel_metrics(
                    y_true_all[local_index], predictions[local_index]
                )
                language_rows.append(
                    {
                        "dataset": dataset,
                        "candidate": candidate,
                        "language": language,
                        "n": len(local_index),
                        **{
                            name: local_metrics[name]
                            for name in [
                                "macro_f1",
                                "supported_label_macro_f1",
                                "micro_f1",
                                "samples_f1",
                                "subset_accuracy",
                                "hamming_loss",
                            ]
                        },
                    }
                )
        report["datasets"][dataset] = dataset_report
        report["bootstrap"][dataset] = {}
        for comparison_number, baseline in enumerate(
            ["round11_full", "v2_full", "single_stage_v2_topic"]
        ):
            comparison = f"hybrid_minus_{baseline}"
            report["bootstrap"][dataset][comparison] = paired_bootstrap(
                y_true,
                candidate_predictions[baseline][index],
                candidate_predictions["hybrid_v2gate_round11topic"][index],
                args.bootstrap,
                args.bootstrap_seed + comparison_number,
            )

    decision = pd.DataFrame(decision_rows)
    decision.to_csv(args.out_dir / "four_candidate_four_set_decision_matrix.csv", index=False)
    pd.DataFrame(per_label_rows).to_csv(
        args.out_dir / "four_candidate_per_label_metrics.csv", index=False
    )
    pd.DataFrame(language_rows).to_csv(
        args.out_dir / "four_candidate_by_language_metrics.csv", index=False
    )
    output_predictions.to_csv(
        args.out_dir / "four_candidate_predictions_seed42.csv",
        index=False,
        encoding="utf-8-sig",
    )

    report["round10_per_label_attribution"] = write_round10_attribution(args.out_dir)
    report["supervised_overlap_audit"] = overlap_audit.to_dict(orient="records")
    (args.out_dir / "hybrid_v2gate_r11topic_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# Hybrid v2 Gate + Round 11 Topic Evaluation",
        "",
        "## Evidence boundary",
        "",
        "- This is a seed-42 operational comparison with sample-level paired bootstrap confidence intervals.",
        "- It is not a five-seed hybrid comparison because five loadable Round 11 deployment checkpoints are unavailable.",
        "- Every checkpoint keeps its own validation-selected threshold. No held-out threshold tuning was performed.",
        f"- The formal controlled row uses only the {len(frames['controlled_round11_unseen'])} rebuilt-test rows unseen by both Round 11 train/validation pipelines.",
        "- Round 10 has no verified negatives. Its gate result is complaint recall only, not gate precision, specificity, or mixed-stream F1.",
        "",
        "## Four-candidate decision matrix",
        "",
        "| Dataset | Candidate | N | Macro-F1 | Supported macro-F1 | Micro-F1 | Samples-F1 | Subset accuracy | Hamming loss |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in decision.itertuples(index=False):
        lines.append(
            f"| {row.dataset} | {row.candidate_display} | {row.n} | {row.macro_f1:.4f} | "
            f"{row.supported_label_macro_f1:.4f} | {row.micro_f1:.4f} | {row.samples_f1:.4f} | "
            f"{row.subset_accuracy:.4f} | {row.hamming_loss:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Gate comparison",
            "",
            "| Dataset | Gate | Positive/negative support | Recall | Precision | Specificity | F1 |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for dataset, dataset_report in report["datasets"].items():
        for gate_name in ["round11", "v2"]:
            metric = dataset_report["gate"][gate_name]
            lines.append(
                f"| {dataset} | {gate_name} | {metric['support_positive']}/{metric['support_negative']} | "
                f"{metric['recall']:.4f} | "
                f"{format_optional_metric(metric.get('precision'))} | "
                f"{format_optional_metric(metric.get('specificity'))} | "
                f"{format_optional_metric(metric.get('f1'))} |"
            )
    lines.extend(
        [
            "",
            "Detailed paired-bootstrap intervals are stored in `hybrid_v2gate_r11topic_report.json`.",
            "The live Streamlit application and thesis database were not changed by this evaluation.",
            "",
        ]
    )
    (args.out_dir / "HYBRID_V2GATE_R11TOPIC_EVALUATION.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print(f"Created: {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
