#!/usr/bin/env python3
"""Evaluate Path A/B + Native Malay v2 on the frozen Round 10 set.

Round 10 contains 300 rows with at least one adjudicated topic label. It has no
verified no-complaint class. The topic comparison is therefore valid, while the
gate is reported only as a complaint-recall stress test.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, hamming_loss
from torch.utils.data import DataLoader
from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import train_complaint_multilabel_transformer as topic_training  # noqa: E402
from scripts import train_no_complaint_gate_transformer as gate_training  # noqa: E402


LABELS = topic_training.LABELS
TRUE_COLUMNS = topic_training.ML_COLUMNS
PRED_COLUMNS = [f"pred_{label}" for label in LABELS]
DEFAULT_GOLD = (
    ROOT
    / "data"
    / "new_audit_like_2026"
    / "annotation"
    / "round10_new_audit_like_eval_ready.csv"
)
DEFAULT_ROUND9_PREDICTIONS = (
    ROOT
    / "results"
    / "round10_new_audit_like_eval"
    / "round10_new_audit_like_predictions_seed42.csv"
)
DEFAULT_ROUND11_GATE_PREDICTIONS = (
    ROOT
    / "models"
    / "round11_no_complaint_gate_my_tourxlm_r_seed42"
    / "seed_42"
    / "natural_audit_predictions.csv"
)
DEFAULT_V2_TOPIC = (
    ROOT / "models" / "my_tourxlm_r_ml_path_ab_native_malay_v2_seed42" / "seed_42"
)
DEFAULT_V2_GATE = (
    ROOT / "models" / "my_tourxlm_r_gate_path_ab_native_malay_v2_seed42" / "seed_42"
)
DEFAULT_OUT = ROOT / "results" / "round10_v2_eval_20260807"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    parser.add_argument("--round9-predictions", type=Path, default=DEFAULT_ROUND9_PREDICTIONS)
    parser.add_argument(
        "--round11-gate-predictions",
        type=Path,
        default=DEFAULT_ROUND11_GATE_PREDICTIONS,
    )
    parser.add_argument("--v2-topic-model", type=Path, default=DEFAULT_V2_TOPIC)
    parser.add_argument("--v2-gate-model", type=Path, default=DEFAULT_V2_GATE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260807)
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_gold(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, keep_default_na=False, encoding="utf-8-sig")
    required = {"row_num", "text", "lang_group_final", "platform", *TRUE_COLUMNS}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Round 10 gold is missing columns: {sorted(missing)}")
    if frame.empty or frame["row_num"].duplicated().any():
        raise ValueError("Round 10 gold must be non-empty with unique row_num values")
    frame["text"] = frame["text"].fillna("").astype(str)
    for column in TRUE_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="raise").astype(int)
        if not frame[column].isin([0, 1]).all():
            raise ValueError(f"Non-binary values in {column}")
    label_counts = frame[TRUE_COLUMNS].sum(axis=1)
    if (label_counts == 0).any():
        raise ValueError("Round 10 unexpectedly contains all-zero topic labels")
    frame["is_complaint"] = 1
    frame["lang_group_final"] = frame["lang_group_final"].replace("", "unknown")
    frame["platform"] = frame["platform"].replace("", "unknown")
    return frame.reset_index(drop=True)


def load_metrics(model_dir: Path) -> dict[str, object]:
    required = [
        model_dir / "metrics.json",
        model_dir / "model_state.pt",
        model_dir / "tokenizer" / "tokenizer.json",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("; ".join(missing))
    return json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))


def predict_topic(
    frame: pd.DataFrame,
    model_dir: Path,
    device: torch.device,
    batch_size: int,
) -> tuple[pd.DataFrame, dict[str, object], np.ndarray, np.ndarray]:
    saved = load_metrics(model_dir)
    config = saved.get("config", {})
    tokenizer = AutoTokenizer.from_pretrained(model_dir / "tokenizer", local_files_only=True)
    dataset = topic_training.MultiLabelComplaintDataset(
        frame,
        tokenizer,
        int(config.get("max_len", 256)),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    model_args = SimpleNamespace(
        dropout=float(config.get("dropout", 0.20)),
        label_dim=int(config.get("label_dim", 128)),
        label_corr_scale=float(config.get("label_corr_scale", 0.20)),
    )
    model = topic_training.build_model(
        topic_training.MODEL_SPECS["my_tourxlm_r_ml"], model_args
    ).to(device)
    model.load_state_dict(torch.load(model_dir / "model_state.pt", map_location=device))
    logits, y_true = topic_training.predict_logits(model, loader, device)
    scores = topic_training.sigmoid_np(logits)
    threshold_value = saved["threshold"]
    threshold = np.asarray(threshold_value, dtype=float)
    y_pred = topic_training.apply_threshold(scores, threshold)

    output = frame.copy()
    output["true_label_set"] = [topic_training.label_list(row) for row in y_true]
    output["pred_label_set"] = [topic_training.label_list(row) for row in y_pred]
    output["exact_match"] = (y_true == y_pred).all(axis=1)
    for index, label in enumerate(LABELS):
        output[f"score_{label}"] = scores[:, index]
        output[f"pred_{label}"] = y_pred[:, index]

    del model, loader, dataset, tokenizer
    gc.collect()
    return output, saved, y_true.astype(int), y_pred.astype(int)


def predict_gate(
    frame: pd.DataFrame,
    model_dir: Path,
    device: torch.device,
    batch_size: int,
) -> tuple[pd.DataFrame, dict[str, object], np.ndarray]:
    saved = load_metrics(model_dir)
    config = saved.get("config", {})
    tokenizer = AutoTokenizer.from_pretrained(model_dir / "tokenizer", local_files_only=True)
    dataset = gate_training.GateDataset(frame, tokenizer, int(config.get("max_len", 256)))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    backbone = gate_training.MODEL_SPECS["my_tourxlm_r_gate"]["backbone"]
    model = gate_training.GateClassifier(backbone, float(config.get("dropout", 0.20))).to(device)
    model.load_state_dict(torch.load(model_dir / "model_state.pt", map_location=device))
    scores, y_true = gate_training.predict_scores(model, loader, device)
    if not np.all(y_true == 1):
        raise ValueError("Round 10 gate stress unexpectedly contains a verified negative row")
    threshold = float(saved["threshold"])
    y_pred = (scores >= threshold).astype(int)
    output = frame.copy()
    output["complaint_probability"] = scores
    output["pred_is_complaint"] = y_pred

    del model, loader, dataset, tokenizer
    gc.collect()
    return output, saved, y_pred


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, object]:
    result = topic_training.compute_metrics(y_true, y_pred)
    supported = [index for index in range(len(LABELS)) if int(y_true[:, index].sum()) > 0]
    result["supported_labels"] = [LABELS[index] for index in supported]
    result["zero_support_labels"] = [
        LABELS[index] for index in range(len(LABELS)) if index not in supported
    ]
    result["supported_label_macro_f1"] = (
        float(np.mean([result["per_label"][LABELS[index]]["f1"] for index in supported]))
        if supported
        else None
    )
    return result


def scalar_metric(
    name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    supported: list[int],
) -> float:
    if name == "macro_f1":
        return float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    if name == "supported_label_macro_f1":
        return float(
            np.mean(
                [
                    f1_score(y_true[:, index], y_pred[:, index], zero_division=0)
                    for index in supported
                ]
            )
        )
    if name == "micro_f1":
        return float(f1_score(y_true, y_pred, average="micro", zero_division=0))
    if name == "samples_f1":
        return float(f1_score(y_true, y_pred, average="samples", zero_division=0))
    if name == "subset_accuracy":
        return float(accuracy_score(y_true, y_pred))
    if name == "hamming_loss":
        return float(hamming_loss(y_true, y_pred))
    raise KeyError(name)


def paired_bootstrap(
    y_true: np.ndarray,
    model_a: np.ndarray,
    model_b: np.ndarray,
    iterations: int,
    seed: int,
) -> dict[str, object]:
    supported = [index for index in range(len(LABELS)) if int(y_true[:, index].sum()) > 0]
    metric_names = [
        "macro_f1",
        "supported_label_macro_f1",
        "micro_f1",
        "samples_f1",
        "subset_accuracy",
        "hamming_loss",
    ]
    rng = np.random.default_rng(seed)
    samples = {name: [] for name in metric_names}
    for _ in range(iterations):
        indices = rng.integers(0, len(y_true), size=len(y_true))
        for name in metric_names:
            delta = scalar_metric(name, y_true[indices], model_b[indices], supported) - scalar_metric(
                name, y_true[indices], model_a[indices], supported
            )
            samples[name].append(float(delta))
    return {
        "comparison": "model_b minus model_a",
        "n": int(len(y_true)),
        "n_bootstrap": iterations,
        "bootstrap_seed": seed,
        "metrics": {
            name: {
                "model_a": scalar_metric(name, y_true, model_a, supported),
                "model_b": scalar_metric(name, y_true, model_b, supported),
                "point_delta": scalar_metric(name, y_true, model_b, supported)
                - scalar_metric(name, y_true, model_a, supported),
                "bootstrap_mean_delta": float(np.mean(values)),
                "ci_low": float(np.percentile(values, 2.5)),
                "ci_high": float(np.percentile(values, 97.5)),
                "fraction_positive": float(np.mean(np.asarray(values) > 0)),
            }
            for name, values in samples.items()
        },
    }


def gate_recall_bootstrap(
    old_pred: np.ndarray,
    v2_pred: np.ndarray,
    iterations: int,
    seed: int,
) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(iterations):
        indices = rng.integers(0, len(v2_pred), size=len(v2_pred))
        deltas.append(float(v2_pred[indices].mean() - old_pred[indices].mean()))
    return {
        "metric": "complaint_recall_on_all-positive_topic-labelled_rows",
        "round11_gate_recall": float(old_pred.mean()),
        "v2_gate_recall": float(v2_pred.mean()),
        "point_delta_v2_minus_round11": float(v2_pred.mean() - old_pred.mean()),
        "bootstrap_mean_delta": float(np.mean(deltas)),
        "ci_low": float(np.percentile(deltas, 2.5)),
        "ci_high": float(np.percentile(deltas, 97.5)),
        "n_bootstrap": iterations,
        "bootstrap_seed": seed,
        "warning": "Round 10 has no verified gate negatives; precision, specificity, and mixed-stream gate F1 cannot be estimated.",
    }


def load_old_topic_predictions(path: Path, gold: pd.DataFrame) -> np.ndarray:
    frame = pd.read_csv(path, keep_default_na=False, encoding="utf-8-sig")
    required = {"row_num", "text", *PRED_COLUMNS}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Round 9 predictions missing: {sorted(missing)}")
    merged = gold[["row_num", "text"]].merge(
        frame[["row_num", "text", *PRED_COLUMNS]],
        on="row_num",
        suffixes=("_gold", "_old"),
        validate="one_to_one",
    )
    if len(merged) != len(gold) or not (merged["text_gold"] == merged["text_old"]).all():
        raise ValueError("Round 9 predictions do not align exactly with Round 10 gold")
    return merged[PRED_COLUMNS].astype(int).to_numpy()


def load_round11_gate_predictions(path: Path, gold: pd.DataFrame) -> np.ndarray:
    frame = pd.read_csv(path, keep_default_na=False, encoding="utf-8-sig")
    required = {"text", "is_complaint", "pred_is_complaint"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Round 11 gate predictions missing: {sorted(missing)}")
    if len(frame) != len(gold) or not (frame["text"].astype(str).to_numpy() == gold["text"].to_numpy()).all():
        raise ValueError("Round 11 gate predictions do not align exactly with Round 10 gold")
    if not (pd.to_numeric(frame["is_complaint"], errors="raise").astype(int) == 1).all():
        raise ValueError("Round 11 gate file unexpectedly contains verified negative rows")
    return pd.to_numeric(frame["pred_is_complaint"], errors="raise").astype(int).to_numpy()


def grouped_metrics(
    frame: pd.DataFrame,
    y_true: np.ndarray,
    old_pred: np.ndarray,
    v2_pred: np.ndarray,
    group_column: str,
) -> pd.DataFrame:
    rows = []
    for value, indices in frame.groupby(group_column, sort=True).groups.items():
        positions = np.asarray(list(indices), dtype=int)
        old = metrics(y_true[positions], old_pred[positions])
        new = metrics(y_true[positions], v2_pred[positions])
        rows.append(
            {
                group_column: value if str(value).strip() else "unknown",
                "n": int(len(positions)),
                "round9_macro_f1": old["macro_f1"],
                "v2_macro_f1": new["macro_f1"],
                "delta_macro_f1": new["macro_f1"] - old["macro_f1"],
                "round9_supported_macro_f1": old["supported_label_macro_f1"],
                "v2_supported_macro_f1": new["supported_label_macro_f1"],
                "round9_micro_f1": old["micro_f1"],
                "v2_micro_f1": new["micro_f1"],
                "round9_samples_f1": old["samples_f1"],
                "v2_samples_f1": new["samples_f1"],
                "round9_subset_accuracy": old["subset_accuracy"],
                "v2_subset_accuracy": new["subset_accuracy"],
                "round9_hamming_loss": old["hamming_loss"],
                "v2_hamming_loss": new["hamming_loss"],
                "supported_labels": ";".join(new["supported_labels"]),
            }
        )
    return pd.DataFrame(rows)


def comparison_frame(old: dict[str, object], new: dict[str, object]) -> pd.DataFrame:
    names = [
        "macro_f1",
        "supported_label_macro_f1",
        "micro_f1",
        "samples_f1",
        "subset_accuracy",
        "hamming_loss",
    ]
    return pd.DataFrame(
        [
            {
                "metric": name,
                "round9_seed42": old[name],
                "v2_seed42": new[name],
                "delta_v2_minus_round9": new[name] - old[name],
            }
            for name in names
        ]
    )


def main() -> int:
    args = parse_args()
    for path in [
        args.gold,
        args.round9_predictions,
        args.round11_gate_predictions,
        args.v2_topic_model,
        args.v2_gate_model,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, min(6, torch.get_num_threads())))
    device = resolve_device(args.device)
    gold = load_gold(args.gold)
    y_true = gold[TRUE_COLUMNS].astype(int).to_numpy()
    round9_pred = load_old_topic_predictions(args.round9_predictions, gold)
    round11_gate_pred = load_round11_gate_predictions(args.round11_gate_predictions, gold)

    topic_output, topic_saved, inferred_true, v2_pred = predict_topic(
        gold, args.v2_topic_model, device, args.batch_size
    )
    if not np.array_equal(y_true, inferred_true):
        raise ValueError("Topic inference labels do not match Round 10 gold")
    gate_output, gate_saved, v2_gate_pred = predict_gate(
        gold, args.v2_gate_model, device, args.batch_size
    )

    topic_output.to_csv(
        args.out_dir / "round10_v2_topic_predictions_seed42.csv",
        index=False,
        encoding="utf-8-sig",
    )
    gate_output.to_csv(
        args.out_dir / "round10_v2_gate_predictions_seed42.csv",
        index=False,
        encoding="utf-8-sig",
    )

    round9_metrics = metrics(y_true, round9_pred)
    v2_metrics = metrics(y_true, v2_pred)
    two_stage_pred = v2_pred * v2_gate_pred[:, None]
    two_stage_metrics = metrics(y_true, two_stage_pred)
    two_stage_output = topic_output.copy()
    two_stage_output["gate_pred_is_complaint"] = v2_gate_pred
    for index, label in enumerate(LABELS):
        two_stage_output[f"two_stage_pred_{label}"] = two_stage_pred[:, index]
    two_stage_output["two_stage_pred_label_set"] = [
        topic_training.label_list(row) for row in two_stage_pred
    ]
    two_stage_output.to_csv(
        args.out_dir / "round10_v2_complaint_only_two_stage_predictions_seed42.csv",
        index=False,
        encoding="utf-8-sig",
    )

    topic_bootstrap = paired_bootstrap(
        y_true,
        round9_pred,
        v2_pred,
        args.bootstrap,
        args.bootstrap_seed,
    )
    two_stage_bootstrap = paired_bootstrap(
        y_true,
        v2_pred,
        two_stage_pred,
        args.bootstrap,
        args.bootstrap_seed + 1,
    )
    gate_bootstrap = gate_recall_bootstrap(
        round11_gate_pred,
        v2_gate_pred,
        args.bootstrap,
        args.bootstrap_seed + 2,
    )

    by_language = grouped_metrics(
        gold, y_true, round9_pred, v2_pred, "lang_group_final"
    )
    by_platform = grouped_metrics(gold, y_true, round9_pred, v2_pred, "platform")
    by_language.to_csv(
        args.out_dir / "round10_round9_vs_v2_by_language.csv",
        index=False,
        encoding="utf-8-sig",
    )
    by_platform.to_csv(
        args.out_dir / "round10_round9_vs_v2_by_platform.csv",
        index=False,
        encoding="utf-8-sig",
    )
    comparison = comparison_frame(round9_metrics, v2_metrics)
    comparison.to_csv(
        args.out_dir / "round10_round9_vs_v2_metric_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )
    per_label = pd.DataFrame(
        [
            {
                "label": label,
                "support": v2_metrics["per_label"][label]["support"],
                "round9_precision": round9_metrics["per_label"][label]["precision"],
                "round9_recall": round9_metrics["per_label"][label]["recall"],
                "round9_f1": round9_metrics["per_label"][label]["f1"],
                "v2_precision": v2_metrics["per_label"][label]["precision"],
                "v2_recall": v2_metrics["per_label"][label]["recall"],
                "v2_f1": v2_metrics["per_label"][label]["f1"],
                "delta_f1": v2_metrics["per_label"][label]["f1"]
                - round9_metrics["per_label"][label]["f1"],
            }
            for label in LABELS
        ]
    )
    per_label.to_csv(
        args.out_dir / "round10_round9_vs_v2_per_label.csv",
        index=False,
        encoding="utf-8-sig",
    )

    report = {
        "evaluation_scope": "Frozen Round 10 external audit-like complaint-topic set",
        "gold": str(args.gold.relative_to(ROOT)),
        "rows": int(len(gold)),
        "platform_counts": gold["platform"].value_counts().to_dict(),
        "language_counts": gold["lang_group_final"].value_counts().to_dict(),
        "all_rows_have_at_least_one_topic_label": True,
        "verified_gate_negative_rows": 0,
        "round9_topic": {
            "checkpoint": "models/my_tourxlm_r_ml_round9_targeted_eval_len256_ep12_seed42/seed_42",
            "metrics": round9_metrics,
        },
        "v2_topic": {
            "checkpoint": str(args.v2_topic_model.relative_to(ROOT)),
            "threshold_source": "saved v2 validation per-label thresholds; no Round 10 tuning",
            "threshold": topic_saved["threshold"],
            "metrics": v2_metrics,
        },
        "round9_vs_v2_topic_sample_bootstrap": topic_bootstrap,
        "gate_complaint_recall_stress": {
            "round11_checkpoint": "models/round11_no_complaint_gate_my_tourxlm_r_seed42/seed_42",
            "v2_checkpoint": str(args.v2_gate_model.relative_to(ROOT)),
            "v2_threshold_source": "saved v2 validation threshold; no Round 10 tuning",
            "v2_threshold": gate_saved["threshold"],
            "round11_false_negatives": int((round11_gate_pred == 0).sum()),
            "v2_false_negatives": int((v2_gate_pred == 0).sum()),
            "bootstrap": gate_bootstrap,
        },
        "v2_complaint_only_filtering_stress": {
            "single_stage_topic": v2_metrics,
            "gate_plus_topic": two_stage_metrics,
            "sample_bootstrap": two_stage_bootstrap,
            "warning": (
                "This is not a fair mixed-traffic end-to-end test because Round 10 has no verified "
                "no-complaint rows. Path B remains the valid two-stage mixed-stream evaluation."
            ),
        },
        "claim_boundary": (
            "This is a seed-42 operational comparison with sample-level bootstrap confidence intervals, "
            "not a five-seed model comparison."
        ),
    }
    report_path = args.out_dir / "round10_v2_external_eval_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out_dir / "round10_round9_vs_v2_topic_bootstrap.json").write_text(
        json.dumps(topic_bootstrap, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.out_dir / "round10_round11_vs_v2_gate_recall_bootstrap.json").write_text(
        json.dumps(gate_bootstrap, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    topic_ci = topic_bootstrap["metrics"]["macro_f1"]
    two_ci = two_stage_bootstrap["metrics"]["macro_f1"]
    lines = [
        "# Round 10 v2 External Evaluation",
        "",
        "Round 10 is frozen and was not used for v2 training, validation, threshold selection, or label repair.",
        "The v2 per-label thresholds come only from the v2 validation split.",
        "",
        "## Topic model comparison",
        "",
        "| Metric | Round 9 seed 42 | v2 seed 42 | Delta v2 - Round 9 |",
        "|---|---:|---:|---:|",
    ]
    for row in comparison.to_dict("records"):
        lines.append(
            f"| {row['metric']} | {row['round9_seed42']:.4f} | {row['v2_seed42']:.4f} | {row['delta_v2_minus_round9']:+.4f} |"
        )
    lines.extend(
        [
            "",
            (
                f"Macro-F1 delta sample-level 95% CI: [{topic_ci['ci_low']:.4f}, "
                f"{topic_ci['ci_high']:.4f}]."
            ),
            "",
            "## Gate and two-stage boundary",
            "",
            f"- Round 11 gate complaint recall: {gate_bootstrap['round11_gate_recall']:.4f}.",
            f"- v2 gate complaint recall: {gate_bootstrap['v2_gate_recall']:.4f}.",
            f"- v2 gate false negatives: {int((v2_gate_pred == 0).sum())}/300.",
            (
                f"- v2 single-stage macro-F1: {v2_metrics['macro_f1']:.4f}; complaint-only "
                f"gate-plus-topic macro-F1: {two_stage_metrics['macro_f1']:.4f}; delta CI "
                f"[{two_ci['ci_low']:.4f}, {two_ci['ci_high']:.4f}]."
            ),
            "",
            "Round 10 has no verified gate negatives. Gate precision, specificity, mixed-stream F1, and a fair routing benefit cannot be estimated here. Path B remains the valid mixed-stream two-stage evaluation.",
            "",
            "## Claim discipline",
            "",
            "This is a seed-42 operational comparison with sample-level bootstrap confidence intervals. It is not a five-seed model comparison and does not replace the controlled-test claim.",
        ]
    )
    (args.out_dir / "ROUND10_V2_EXTERNAL_EVALUATION.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "round9_macro_f1": round9_metrics["macro_f1"],
                "v2_macro_f1": v2_metrics["macro_f1"],
                "delta_macro_f1": v2_metrics["macro_f1"] - round9_metrics["macro_f1"],
                "macro_f1_ci": [topic_ci["ci_low"], topic_ci["ci_high"]],
                "round11_gate_recall": gate_bootstrap["round11_gate_recall"],
                "v2_gate_recall": gate_bootstrap["v2_gate_recall"],
                "report": str(report_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
